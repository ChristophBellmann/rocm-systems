// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// ROCTX bridge for PyTorch's RecordFunction callback. Subscribes to
// FUNCTION and BACKWARD_FUNCTION scopes and re-seeds the autograd
// worker's marker stack via two correlation channels:
//
//   1. RecordFunction::seqNr()                forward op  -> backward Node
//   2. c10::ThreadLocalDebugInfo (PRODUCER)   main thread -> autograd
//                                             worker USER_SCOPE chain
//
// Python API (pybind11):
//   install()                    -> int   CallbackHandle (returns the
//                                         existing handle on second call;
//                                         never 0)
//   uninstall()                  -> None
//   is_installed()               -> bool
//   push_user_scope(marker, ctx) -> None  main-thread structural wraps
//   pop_user_scope()             -> None
//   dump_stats()                 -> dict
//   start_capture()              -> None  test hook (off by default)
//   stop_capture()               -> List[str]
//
// Wire format (consumed by utils_analysis.py:process_torch_trace_output):
//   "op1/op2:#1@file:line/#1@aten:0"
// Split on the literal ":#" -> (Operator_Name, Context_Id); each side
// is "/"-delimited. The leaf context segment is one of:
//   aten:0            top-level ATen op (no enclosing USER_SCOPE)
//   aten.nested:0     ATen op nested under USER_SCOPE or another ATen op
//   autograd.engine:0 autograd evaluator record (no forward seqNr)
//   autograd.bwd:0    autograd Node body with a forward seqNr match
//
// Counter identity (dump_stats):
//   snapshots_saved == snapshots_consumed
//                    + snapshots_dropped     (soft-cap evictions)
//                    + snapshots_pending     (current residue)
//                    + overwrites            (same-seqNr saves; not surfaced)

// We intentionally do NOT #include <torch/extension.h>. That header is
// the kitchen-sink umbrella for torch C++ extensions and its very first
// line is `#include <torch/all.h>`. Some ROCm nightly torch wheels ship
// extension.h but strip all.h (and most of the rest of the umbrella) to
// shrink wheel size, which makes any extension that pulls extension.h
// uncompilable against those wheels -- with a misleading
//   "fatal error: torch/all.h: No such file or directory"
// even though THIS file never mentions all.h.
//
// We only need three torch-side things, all reachable via narrower
// includes that don't transit the umbrella:
//
//   * ATen RecordFunction API (RecordFunction, RecordScope,
//     addThreadLocalCallback, removeCallback) -- <ATen/record_function.h>
//   * c10 ThreadLocalDebugInfo for the autograd-worker chain -- 
//     <c10/util/ThreadLocalDebugInfo.h>
//   * pybind11 for the Python module surface -- pybind11 ships embedded
//     under torch/include/pybind11/ in every torch wheel that publishes
//     a Python API at all (including the stripped ROCm nightlies),
//     so <pybind11/pybind11.h> is reachable from torch's own include
//     path without depending on torch/all.h.
//
// pybind11/stl.h covers the std::vector<std::string> return from
// stop_capture; without it pybind11 has no caster registered for that
// container and the binding fails at module-init time.
//
// If a future change actually needs torch types (torch::Tensor, etc.),
// add the SPECIFIC <torch/csrc/...> headers it requires -- do not
// re-add <torch/extension.h>, even though it would compile on a
// healthy wheel. The umbrella is a portability landmine that we
// already learned about the hard way; the regression test
// test_roctx_recordfn_avoids_torch_umbrella_header pins this
// invariant.
#include <ATen/record_function.h>
#include <c10/util/ThreadLocalDebugInfo.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" {
#include <rocprofiler-sdk-roctx/roctx.h>
}

namespace {

// One stack entry: marker segment + matching context segment.
struct StackEntry {
    std::string marker;
    std::string context;
};

// Per-OS-thread marker stack. RecordFunctionTLS propagates the *callback
// registration* to the autograd worker, but not this per-callback state;
// the worker thread starts with g_stack empty and is re-seeded from the
// seqNr snapshot map and the TLS DebugInfo USER_SCOPE chain in start_cb.
thread_local std::vector<StackEntry> g_stack;

// Number of snapshot frames pushed by start_cb on top of its leaf, so
// end_cb knows how many extras to pop.
thread_local std::vector<std::size_t> g_snapshot_frame_counts;

// TLS DebugInfo subclass carrying the main-thread USER_SCOPE chain.
// Captured at push_user_scope() time and read by start_cb() on the
// autograd worker so backward Nodes inherit their launching user scope
// (e.g. a `with training_step():` block wrapping loss.backward()).
class RoctxUserScopeChain : public c10::DebugInfoBase {
public:
    explicit RoctxUserScopeChain(std::vector<StackEntry> c)
        : chain(std::move(c)) {}
    std::vector<StackEntry> chain;
};

// PRODUCER_INFO is the lowest enum value -- universally present across
// PyTorch releases -- and is unused by non-JIT training scripts, which
// is the only workflow rocprof-compute --torch-trace targets. In a JIT
// inference workflow our push would shadow the JIT producer info for
// the duration of the USER_SCOPE; that is an accepted limitation
// documented in inject_roctx.py.
constexpr c10::DebugInfoKind kRoctxDbgKind = c10::DebugInfoKind::PRODUCER_INFO;

// LIFO stack of TLS DebugInfo guards so push_user_scope() / pop_user_scope()
// can drive non-RAII lifetimes through DebugInfoGuard's RAII contract.
// Strict LIFO is preserved as long as the Python-side push/pop pairs
// nest (every structural wrap does).
thread_local std::vector<std::unique_ptr<c10::DebugInfoGuard>> g_dbg_guards;

// Sharded seqNr -> stack snapshot. 64 shards is well past the contention
// point for highly parallel data-loader / worker setups.
constexpr std::size_t NUM_SHARDS = 64;

struct Shard {
    std::mutex mu;
    std::unordered_map<std::int64_t, std::vector<StackEntry>> snapshots;
};

std::array<Shard, NUM_SHARDS> g_shards;

// Soft cap per shard. Forwards whose backward never fires (detached
// tensors) leak entries; at the cap we drop the whole shard rather than
// implement an LRU, trading rare missed correlation for bounded memory.
constexpr std::size_t SHARD_SOFT_CAP = 10000;

std::atomic<at::CallbackHandle> g_handle{at::INVALID_CALLBACK_HANDLE};
std::atomic<bool> g_installed{false};

// dump_stats() counters.
std::atomic<std::uint64_t> g_n_pushes{0};
std::atomic<std::uint64_t> g_n_pops{0};
std::atomic<std::uint64_t> g_n_snapshots_saved{0};
std::atomic<std::uint64_t> g_n_snapshots_consumed{0};
std::atomic<std::uint64_t> g_n_snapshots_dropped{0};
std::atomic<std::uint64_t> g_n_callback_errors{0};
std::atomic<std::uint64_t> g_n_user_scope_pushes{0};
std::atomic<std::uint64_t> g_n_user_scope_pops{0};
std::atomic<std::uint64_t> g_n_userscope_inherits{0};

// Opt-in marker capture for tests. Off by default; zero overhead when off
// (one relaxed atomic load per emitted marker).
std::atomic<bool> g_capturing{false};
std::mutex g_capture_mu;
std::vector<std::string> g_captured;
constexpr std::size_t CAPTURE_CAP = 4096;

void maybe_capture(const std::string& s) {
    if (!g_capturing.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> guard(g_capture_mu);
    if (g_captured.size() < CAPTURE_CAP) {
        g_captured.push_back(s);
    }
}

// Leaf context label classifier. See file header for the label catalogue.
const char* default_leaf_context(at::RecordScope scope,
                                 std::int64_t seq,
                                 bool stack_was_empty) {
    if (scope == at::RecordScope::BACKWARD_FUNCTION) {
        return (seq >= 0) ? "#1@autograd.bwd:0" : "#1@autograd.engine:0";
    }
    // at::RecordScope::FUNCTION.
    return stack_was_empty ? "#1@aten:0" : "#1@aten.nested:0";
}

// Assemble the wire string: markers joined by "/", then ":", then contexts
// joined by "/". See file header for the parser contract.
std::string build_marker_string(const std::vector<StackEntry>& stack) {
    std::size_t marker_len = 0;
    std::size_t ctx_len = 0;
    for (const auto& e : stack) {
        marker_len += e.marker.size() + 1;
        ctx_len += e.context.size() + 1;
    }
    std::string out;
    out.reserve(marker_len + ctx_len + 1);

    bool first = true;
    for (const auto& e : stack) {
        if (!first) out += '/';
        out += e.marker;
        first = false;
    }
    out += ':';
    first = true;
    for (const auto& e : stack) {
        if (!first) out += '/';
        out += e.context;
        first = false;
    }
    return out;
}

void save_snapshot(std::int64_t seq, const std::vector<StackEntry>& stack) {
    auto& shard = g_shards[static_cast<std::size_t>(seq) % NUM_SHARDS];
    std::lock_guard<std::mutex> guard(shard.mu);
    if (shard.snapshots.size() >= SHARD_SOFT_CAP) {
        g_n_snapshots_dropped.fetch_add(shard.snapshots.size(),
                                        std::memory_order_relaxed);
        shard.snapshots.clear();
    }
    shard.snapshots[seq] = stack;
    g_n_snapshots_saved.fetch_add(1, std::memory_order_relaxed);
}

bool consume_snapshot(std::int64_t seq, std::vector<StackEntry>* out) {
    auto& shard = g_shards[static_cast<std::size_t>(seq) % NUM_SHARDS];
    std::lock_guard<std::mutex> guard(shard.mu);
    auto it = shard.snapshots.find(seq);
    if (it == shard.snapshots.end()) return false;
    *out = std::move(it->second);
    shard.snapshots.erase(it);
    g_n_snapshots_consumed.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Push entries from `chain` onto g_stack, skipping any leading entries
// that are byte-identical (marker + context) to g_stack's current
// prefix. Matching on BOTH fields avoids spurious dedup when the user
// happens to push two distinct scopes that share a marker name but
// differ in call-site context. Returns the number of entries pushed.
std::size_t push_with_prefix_dedup(const std::vector<StackEntry>& chain) {
    const std::size_t maxc = std::min(chain.size(), g_stack.size());
    std::size_t common = 0;
    for (; common < maxc; ++common) {
        if (chain[common].marker != g_stack[common].marker ||
            chain[common].context != g_stack[common].context) {
            break;
        }
    }
    std::size_t pushed = 0;
    for (std::size_t i = common; i < chain.size(); ++i) {
        g_stack.push_back(chain[i]);
        ++pushed;
    }
    return pushed;
}

// Layer the backward-time USER_SCOPE chain (read from TLS DebugInfo) on
// top of whatever is currently in g_stack. Called only at the start of
// a backward subtree on this worker (stack_was_empty == true), so the
// dedup inside push_with_prefix_dedup is defensive: g_stack is empty
// in current usage.
std::size_t apply_userscope_overlay() {
    auto* base = c10::ThreadLocalDebugInfo::get(kRoctxDbgKind);
    auto* chain_info = dynamic_cast<const RoctxUserScopeChain*>(base);
    if (chain_info == nullptr || chain_info->chain.empty()) {
        return 0;
    }
    const std::size_t pushed = push_with_prefix_dedup(chain_info->chain);
    if (pushed > 0) {
        g_n_userscope_inherits.fetch_add(1, std::memory_order_relaxed);
    }
    return pushed;
}

std::unique_ptr<at::ObserverContext> start_cb(const at::RecordFunction& fn) {
    try {
        const at::RecordScope scope = fn.scope();
        const std::int64_t seq = fn.seqNr();
        const char* name = fn.name();
        if (name == nullptr || name[0] == '\0') {
            name = "<anonymous>";
        }

        const bool stack_was_empty = g_stack.empty();
        std::size_t snapshot_frames_pushed = 0;
        // Tracks whether g_stack is empty AT THE POINT WE COMPUTE THE
        // LEAF CONTEXT, i.e. AFTER any overlay/snapshot frames have been
        // pushed. default_leaf_context() uses this to choose between
        // "aten:0" (no enclosing USER_SCOPE) and "aten.nested:0" (some
        // parent context is on the stack). Initialised from the pre-
        // overlay state, flipped to false below if the overlay actually
        // contributed frames.
        bool stack_was_empty_for_leaf = stack_was_empty;

        // USER_SCOPE TLS overlay -- apply at the FIRST record on this
        // thread, regardless of scope.
        //
        // Architectural note: PyTorch's autograd engine wraps each
        // backward Node body in an OUTER record named
        //     "autograd::engine::evaluate_function: <Node>"
        // that fires under at::RecordScope::FUNCTION (NOT
        // BACKWARD_FUNCTION). The Node's own apply() then fires under
        // BACKWARD_FUNCTION with a seqNr matching the forward op.
        // (Verified empirically and consistent with the
        // record_function call sites in torch/csrc/autograd/engine.cpp
        // for current PyTorch versions.)
        //
        // A prior implementation gated the TLS overlay on
        // BACKWARD_FUNCTION only. That worked for the inner Node body
        // record but left the OUTER FUNCTION-scope evaluator with an
        // empty g_stack, which produced two visible defects:
        //
        //   1. The evaluator's leaf context was "aten:0" (top-level
        //      ATen, no enclosing USER_SCOPE) instead of
        //      "aten.nested:0". Downstream analyses that bucket markers
        //      by the first context segment grouped the entire backward
        //      subtree under "aten:0" instead of under the file:line of
        //      the loss.backward() call site, orphaning the whole
        //      backward pass from its launching user scope in the call
        //      tree.
        //
        //   2. The inner BACKWARD_FUNCTION record's
        //      `apply_userscope_overlay()` call became unreachable in
        //      practice: by the time the inner record fires, the outer
        //      FUNCTION evaluator's leaf is already on g_stack so
        //      stack_was_empty == false, and the overlay block was
        //      skipped. The forward-seqNr snapshot restored the
        //      forward USER_SCOPE chain (`nn.Module.Net.forward`, etc.)
        //      but the backward-launching USER_SCOPE
        //      (`torch.Tensor.backward` from main thread) was lost.
        //
        // Applying the overlay at the first record on the thread
        // regardless of scope fixes both. Subsequent records inherit
        // the overlaid frames through g_stack, so the overlay is
        // idempotent within a subtree (push_with_prefix_dedup against a
        // non-empty g_stack reduces to a no-op).
        //
        // Safety on the main thread: when stack_was_empty == true on
        // the main thread we either have no published TLS DebugInfo
        // (no push_user_scope on the calling path -> overlay reads
        // nothing -> 0 frames pushed -> no behaviour change) OR the
        // main-thread g_stack would not be empty in the first place
        // (push_user_scope pushes to BOTH g_stack and TLS), so this
        // branch is functionally worker-thread-only by construction.
        if (stack_was_empty) {
            const std::size_t overlay_frames = apply_userscope_overlay();
            snapshot_frames_pushed += overlay_frames;
            if (overlay_frames > 0) {
                stack_was_empty_for_leaf = false;
            }
        }

        // Backward Node body: restore the forward-time chain via the
        // seqNr-keyed snapshot. The snapshot includes the forward
        // USER_SCOPE chain captured at save time; push_with_prefix_dedup
        // ensures any frames already present (from the TLS overlay
        // above, or from the outer evaluator's still-open leaf) are
        // not duplicated when forward and backward share the same
        // launching USER_SCOPE.
        if (scope == at::RecordScope::BACKWARD_FUNCTION && seq >= 0) {
            std::vector<StackEntry> snapshot;
            if (consume_snapshot(seq, &snapshot)) {
                snapshot_frames_pushed += push_with_prefix_dedup(snapshot);
            }
        }

        // Push the leaf. USER_SCOPE pushes use push_user_scope() instead
        // and are intentionally not enrolled in install().
        StackEntry leaf;
        leaf.marker = name;
        leaf.context =
            default_leaf_context(scope, seq, stack_was_empty_for_leaf);
        g_stack.push_back(std::move(leaf));
        g_snapshot_frame_counts.push_back(snapshot_frames_pushed);

        // Forward op with seqNr -> save the whole stack for the matching
        // backward Node (including any USER_SCOPE parents).
        if (scope == at::RecordScope::FUNCTION && seq >= 0) {
            save_snapshot(seq, g_stack);
        }

        const std::string full = build_marker_string(g_stack);
        roctxRangePushA(full.c_str());
        maybe_capture(full);
        g_n_pushes.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
        g_n_callback_errors.fetch_add(1, std::memory_order_relaxed);
    }
    return nullptr;
}

void end_cb(const at::RecordFunction& /*fn*/, at::ObserverContext* /*ctx*/) {
    try {
        roctxRangePop();
        g_n_pops.fetch_add(1, std::memory_order_relaxed);

        // Pop the leaf this scope pushed.
        if (!g_stack.empty()) {
            g_stack.pop_back();
        }

        // Pop snapshot frames added by the matching start_cb. They never
        // had their own roctxRangePushA -- they only fed the leaf's label.
        if (!g_snapshot_frame_counts.empty()) {
            const std::size_t n = g_snapshot_frame_counts.back();
            g_snapshot_frame_counts.pop_back();
            for (std::size_t i = 0; i < n && !g_stack.empty(); ++i) {
                g_stack.pop_back();
            }
        }
    } catch (...) {
        g_n_callback_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

// Python-side USER_SCOPE push from main-thread structural wraps. A
// dedicated entry (instead of record_function) is needed because the
// context segment cannot be carried through RecordFunction::name(), and
// the autograd worker needs the chain via TLS DebugInfo for proper
// backward-time attribution.
void push_user_scope(const std::string& marker, const std::string& context) {
    try {
        StackEntry e;
        e.marker = marker;
        e.context = context;
        g_stack.push_back(std::move(e));
        g_snapshot_frame_counts.push_back(0);

        // Publish the current chain into TLS DebugInfo so the autograd
        // worker can pick it up. DebugInfoGuard RAII guarantees the slot
        // is restored on pop_user_scope().
        try {
            auto info = std::make_shared<RoctxUserScopeChain>(g_stack);
            g_dbg_guards.push_back(
                std::make_unique<c10::DebugInfoGuard>(kRoctxDbgKind,
                                                     std::move(info)));
        } catch (...) {
            // Push a sentinel so pop_user_scope() pops the right slot.
            g_dbg_guards.push_back(nullptr);
        }

        const std::string full = build_marker_string(g_stack);
        roctxRangePushA(full.c_str());
        maybe_capture(full);
        g_n_user_scope_pushes.fetch_add(1, std::memory_order_relaxed);
        g_n_pushes.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
        g_n_callback_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

void pop_user_scope() {
    try {
        roctxRangePop();
        g_n_user_scope_pops.fetch_add(1, std::memory_order_relaxed);
        g_n_pops.fetch_add(1, std::memory_order_relaxed);
        if (!g_stack.empty()) {
            g_stack.pop_back();
        }
        if (!g_snapshot_frame_counts.empty()) {
            g_snapshot_frame_counts.pop_back();
        }
        if (!g_dbg_guards.empty()) {
            // unique_ptr dtor restores the previous TLS DebugInfo head.
            g_dbg_guards.pop_back();
        }
    } catch (...) {
        g_n_callback_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

std::int64_t install() {
    bool expected = false;
    if (!g_installed.compare_exchange_strong(expected, true)) {
        return static_cast<std::int64_t>(g_handle.load());
    }
    const auto handle = at::addThreadLocalCallback(
        at::RecordFunctionCallback(start_cb, end_cb)
            .scopes({at::RecordScope::FUNCTION,
                     at::RecordScope::BACKWARD_FUNCTION}));
    g_handle.store(handle);
    return static_cast<std::int64_t>(handle);
}

void uninstall() {
    const auto handle = g_handle.load();
    if (handle != at::INVALID_CALLBACK_HANDLE) {
        at::removeCallback(handle);
        g_handle.store(at::INVALID_CALLBACK_HANDLE);
        g_installed.store(false);
    }
}

bool is_installed() { return g_installed.load(); }

pybind11::dict dump_stats() {
    pybind11::dict d;
    d["installed"] = g_installed.load();
    d["pushes"] = g_n_pushes.load();
    d["pops"] = g_n_pops.load();
    d["user_scope_pushes"] = g_n_user_scope_pushes.load();
    d["user_scope_pops"] = g_n_user_scope_pops.load();
    d["user_scope_inherits"] = g_n_userscope_inherits.load();
    d["snapshots_saved"] = g_n_snapshots_saved.load();
    d["snapshots_consumed"] = g_n_snapshots_consumed.load();
    d["snapshots_dropped"] = g_n_snapshots_dropped.load();
    d["callback_errors"] = g_n_callback_errors.load();

    std::size_t pending = 0;
    for (auto& shard : g_shards) {
        std::lock_guard<std::mutex> guard(shard.mu);
        pending += shard.snapshots.size();
    }
    d["snapshots_pending"] = pending;
    return d;
}

void start_capture() {
    std::lock_guard<std::mutex> guard(g_capture_mu);
    g_captured.clear();
    g_capturing.store(true, std::memory_order_release);
}

std::vector<std::string> stop_capture() {
    g_capturing.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> guard(g_capture_mu);
    auto out = g_captured;
    g_captured.clear();
    return out;
}

}  // namespace

PYBIND11_MODULE(roctx_recordfn, m) {
    m.doc() =
        "ROCTX bridge for PyTorch's RecordFunction callback. "
        "See roctx_recordfn.cpp for the wire-format contract and the "
        "two-channel correlation (seqNr + TLS DebugInfo) it implements.";

    m.def("install", &install,
          "Install the thread-local RecordFunction callback. Returns the "
          "CallbackHandle; on a second call returns the existing handle "
          "(never 0) without re-registering.");
    m.def("uninstall", &uninstall, "Remove the registered callback.");
    m.def("is_installed", &is_installed, "True if the callback is installed.");
    m.def("push_user_scope", &push_user_scope,
          pybind11::arg("marker"), pybind11::arg("context"),
          "Push a USER_SCOPE-equivalent frame, emit a ROCTX range, and "
          "publish the current chain into TLS DebugInfo so the autograd "
          "worker can inherit it.");
    m.def("pop_user_scope", &pop_user_scope,
          "Pop the most recent push_user_scope() frame on this thread "
          "(also restores the previous TLS DebugInfo head).");
    m.def("dump_stats", &dump_stats,
          "Return internal counters for tests and debugging.");
    m.def("start_capture", &start_capture,
          "Begin recording every assembled wire string (test hook).");
    m.def("stop_capture", &stop_capture,
          "Stop recording and return the captured wire strings.");
}
