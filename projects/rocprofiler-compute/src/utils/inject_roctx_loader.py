# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa
"""Resolve and load the roctx_recordfn pybind11 extension.

Resolution order (first hit wins):
    1. prebuilt .so under ./roctx_recordfn/prebuilt/ matching a tag
       derived from the running interpreter's torch install AND a
       SHA-256 fingerprint of the C++ build inputs (see compute_tag).
       This tier is opt-in for packagers: rocprof-compute does NOT
       depend on PyTorch at install time, so a default install ships
       this directory empty. Distros that bundle a fixed (python,
       torch, abi) matrix (e.g. a ROCm docker image with rocm-pytorch
       preinstalled) can pre-populate it via cmake
       -DTORCH_TRACE_PREBUILT=ON -DTORCH_TRACE_PYTHON=<python>; see
       src/utils/roctx_recordfn/CMakeLists.txt. The same
       _source_fingerprint() function is called from there,
       guaranteeing the install-time filename byte-matches what this
       module resolves.
    2. JIT-cached .so under ~/.cache/rocprofiler-compute/. The
       expected steady-state hit after a user has run --torch-trace
       once in their PyTorch env: the first invocation builds and
       caches; every subsequent invocation in the same (python,
       torch, abi, source) cell loads from here in O(ms) with no
       compile work.
    3a. cmake build via the project's own roctx_recordfn/CMakeLists.txt
       (default Make generator, no ninja). The primary cold-start
       path: it uses the tools rocprof-compute already declares as
       build-time dependencies (cmake, a C++ compiler) and crucially
       does NOT require ninja, so it works on PyTorch >= 2.9 hosts
       where cpp_extension.load fails. Requires cmake on PATH; if
       absent we fall through to tier 3b.
    3b. fresh JIT compile via torch.utils.cpp_extension.load. The
       fallback cold-start path for hosts that lack cmake but have
       ninja (or an older PyTorch that still accepts use_ninja=False
       and falls back to distutils). When this tier fails -- typical
       on PyTorch >= 2.9 ninja-less hosts -- a negative-cache marker
       short-circuits future attempts in the same cell; see the
       failure-marker section below.
    4. None -- caller falls back to the Python-only ROCTX injector
       (worker-thread context degrades to single-level labels). The
       tool stays functional; only nested op labels are lost.

The source-fingerprint suffix in the cache tag is what protects against
stale cached / prebuilt .so files surviving a source edit or
build-config change. The previous cache only keyed on the ABI tuple
(python minor, torch version, _GLIBCXX_USE_CXX11_ABI), so a modified
roctx_recordfn.cpp would load the previous compile silently.

Only files that actually affect the .so contents are folded into the
fingerprint. Bumping the tool's VERSION without touching the C++
build inputs deliberately does NOT invalidate the cache; that avoids
both a spurious recompile on every release and the discoverability
problem of pip wheels that don't ship a repo-root VERSION at the
expected path. For the rare case where a staleness vector the
fingerprint cannot see (compiler upgrade, ROCm symlink retarget,
suspected partial cache corruption) needs to be flushed, export
``ROCPROFCOMPUTE_REBUILD_ROCTX=1``; load() then bypasses both the
prebuilt and JIT-cached paths AND clears the negative cache (see
next paragraph) before running a fresh build (cmake first, then
cpp_extension) for the current tag, overwriting the cached .so.

When EITHER build tier (3a or 3b) fails for a given tag, a single
tag-scoped ``roctx_recordfn-{tag}.build-failed`` marker is dropped
beside the cached .so. The marker records WHICH tier failed and the
tail of its stderr; subsequent processes for the same tag
short-circuit BOTH tiers instead of repeating a doomed build. This
collapses the per-PMC-pass diagnostic noise from O(passes) WARNING
lines down to a single user-facing one emitted by inject_roctx.py.
Sharing one marker across tiers is intentional: if you can't build
via cmake on this host you almost certainly can't build via
cpp_extension either, and vice versa, so retrying the other tier
each time is just noise. A source edit (different ``_src{hex}``)
automatically retries because the marker filename changes; an
environmental fix is signalled by the REBUILD env var above.

Module API: see roctx_recordfn/roctx_recordfn.cpp.
"""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Reachable from src/utils when launched directly by rocprofv3.
_THIS_DIR = Path(__file__).resolve().parent
_SO_SOURCE_DIR = _THIS_DIR / "roctx_recordfn"
_SO_SOURCE = _SO_SOURCE_DIR / "roctx_recordfn.cpp"
_SO_BUILDFILE = _SO_SOURCE_DIR / "CMakeLists.txt"
_PREBUILT_DIR = _SO_SOURCE_DIR / "prebuilt"

# Discriminators recorded in the negative-cache marker file so a
# post-mortem reader can see WHICH build tier produced the failure
# without having to re-run with -VVV. The string is matched
# case-sensitively in tests, so don't reword without updating them.
_CMAKE_TIER_NAME = "cmake-build"
_CPPEXT_TIER_NAME = "cpp-extension"

# Tier names recorded in _LAST_LOADED_TIER. These are the keys returned
# from loaded_tier() and consume_diagnostics(); analyzers (e.g. the
# coverage test) key off them to distinguish "C++ tier loaded" from
# "Python fallback". Order matches the resolution order in load().
TIER_PREBUILT = "prebuilt"
TIER_JIT_CACHED = "jit_cached"
TIER_CMAKE_BUILD = "cmake_build"
TIER_CPP_EXTENSION = "cpp_extension"

# Tiers whose successful load yields the C++ tier on the consumer side.
# Encoded once here so call-site checks (using_c_tier(), the coverage
# test, etc.) can ask "is this a C++ tier?" without re-enumerating
# the literals.
C_TIER_NAMES = frozenset(
    (TIER_PREBUILT, TIER_JIT_CACHED, TIER_CMAKE_BUILD, TIER_CPP_EXTENSION)
)


# Per-process diagnostic accumulator. Every _safe_log call appends to
# _LAST_LOAD_DIAGNOSTICS so callers (inject_roctx.py) can fold the
# full diagnostic trail into a single user-facing WARNING. This is
# what makes "why did the C++ tier fall back?" visible in default
# subprocess logs without raising the per-line log level (which
# would multiply noise on multi-pass PMC sweeps).
#
# load() clears both globals at entry; each tier's successful load
# stamps _LAST_LOADED_TIER from load() itself, so tier-resolution tests
# that monkeypatch the _try_* helpers still produce the right value.
_LAST_LOAD_DIAGNOSTICS: List[Tuple[str, str]] = []
_LAST_LOADED_TIER: Optional[str] = None

# Files folded into the source fingerprint. ONLY include things that
# actually affect the .so contents -- C++ sources, headers, and build
# config. Order matters for hash stability across runs; adding a file
# here later is a one-time cache miss for every user. If a private
# header is introduced under _SO_SOURCE_DIR it MUST be appended to
# this tuple, otherwise edits to it will silently load a stale .so.
_FINGERPRINT_INPUTS = (_SO_SOURCE, _SO_BUILDFILE)

# Environment variable that bypasses both prebuilt and JIT-cached paths.
# When set to "1" load() force-runs _try_jit_build for the current tag,
# which writes a fresh .so into the cache directory.
_REBUILD_ENV_VAR = "ROCPROFCOMPUTE_REBUILD_ROCTX"


def _safe_log(level, msg):
    """Log via utils.logger if importable, else stderr.

    Every call also appends to ``_LAST_LOAD_DIAGNOSTICS`` so the caller
    can drain the full trail with consume_diagnostics() and fold it
    into a single user-facing WARNING. The tee is unconditional on
    purpose: skipping it for already-noisy levels would create a state
    where the diagnostic trail is missing exactly the lines a user
    needs to debug a fallback.
    """
    _LAST_LOAD_DIAGNOSTICS.append((level, msg))
    try:
        from utils.logger import console_log, console_warning, console_error

        emit = {"log": console_log, "warning": console_warning, "error": console_error}[level]
        emit("torch trace loader", msg)
    except Exception:
        sys.stderr.write(f"[torch trace loader] {level.upper()}: {msg}\n")


def loaded_tier() -> Optional[str]:
    """Return the tier that won on the most recent load(), or None.

    A None return means every tier missed and the caller is on the
    Python-only injector. The returned token is one of the
    ``TIER_*`` constants above; ``token in C_TIER_NAMES`` is the
    canonical "did the C++ tier load?" check.

    Non-draining: safe to call from multiple readers (e.g. tests +
    inject_roctx.py) without affecting one another. consume_diagnostics()
    is the draining variant for the single-shot warning-folding path.
    """
    return _LAST_LOADED_TIER


def consume_diagnostics() -> Tuple[Optional[str], List[Tuple[str, str]]]:
    """Drain the accumulator. Returns (tier_loaded, [(level, msg), ...]).

    Intended for the one user-facing site (inject_roctx.py) that wants
    to fold the full loader trail into a single WARNING. The drain is
    one-way: a subsequent call returns ([] for the diagnostic list and
    the still-current tier, since reading the tier doesn't change it).

    Any call site that wants to peek without consuming should use
    loaded_tier() instead.
    """
    diagnostics = list(_LAST_LOAD_DIAGNOSTICS)
    _LAST_LOAD_DIAGNOSTICS.clear()
    return _LAST_LOADED_TIER, diagnostics


def format_load_diagnostic_trail(
    diagnostics: List[Tuple[str, str]],
    *,
    max_lines: int = 24,
) -> str:
    """Render a (level, msg) trail as one indented block per line.

    Used by inject_roctx.py to embed the loader trail into its single
    user-facing WARNING when the C++ tier didn't load. The cap on
    max_lines is defensive: a pathological diagnostic burst should not
    drown the surrounding context.
    """
    if not diagnostics:
        return ""
    rendered = [f"  [{lvl}] {msg}" for lvl, msg in diagnostics[-max_lines:]]
    return "\n".join(rendered)


def _source_fingerprint():
    """First 12 hex chars of SHA-256 over the inputs that affect build
    output: C++ source and CMakeLists.txt.

    Missing inputs are skipped (a wheel may ship only prebuilt .so
    files and strip the C++ sources). If every input is missing the
    function returns the sentinel ``"missing"`` so the cache key still
    has a stable shape; that scenario only ever hits the prebuilt
    resolution path, which is what its filenames are expected to
    match.
    """
    h = hashlib.sha256()
    seen = 0
    for path in _FINGERPRINT_INPUTS:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        # Length-delimit so concatenation can't collide across input
        # boundaries (a single edit moving N bytes between files
        # would otherwise produce the same hash).
        h.update(f"{path.name}:{len(data)}\n".encode("ascii"))
        h.update(data)
        seen += 1
    if seen == 0:
        return "missing"
    return h.hexdigest()[:12]


def compute_tag():
    """``py{X}.{Y}_torch{Z}_abi{0|1}_src{12-hex}`` for the running
    interpreter, or None if torch is not importable.

    The ``_src`` suffix is a SHA-256 fingerprint over the inputs in
    ``_FINGERPRINT_INPUTS`` (C++ source + CMakeLists.txt). Any edit
    to those inputs lands the next run in a fresh cache slot, so a
    stale .so can never silently survive a source change.
    """
    try:
        import torch
        import torch._C
    except Exception:
        return None

    py_major = sys.version_info.major
    py_minor = sys.version_info.minor
    torch_version = torch.__version__
    try:
        cxx11_abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    except Exception:
        cxx11_abi = 1
    fingerprint = _source_fingerprint()
    return (
        f"py{py_major}.{py_minor}_torch{torch_version}"
        f"_abi{cxx11_abi}_src{fingerprint}"
    )


def _import_module_from_path(name, path):
    """Import a .so from a filesystem path."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to build importlib spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _try_prebuilt(tag):
    so_path = _PREBUILT_DIR / f"roctx_recordfn-{tag}.so"
    if not so_path.exists():
        return None
    try:
        mod = _import_module_from_path("roctx_recordfn", so_path)
        _safe_log("log", f"loaded pre-built .so: {so_path}")
        return mod
    except Exception as e:
        _safe_log("warning", f"pre-built .so at {so_path} failed to load: {e}")
        return None


def _jit_cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    d = Path(base) / "rocprofiler-compute" / "roctx_recordfn"
    d.mkdir(parents=True, exist_ok=True)
    return d


_PREBUILT_HINT = (
    "ship a prebuilt roctx_recordfn-{tag}.so under "
    "src/utils/roctx_recordfn/prebuilt/ so the loader's first "
    "tier matches"
)


def _explain_cppext_failure(err):
    """Classify a torch.utils.cpp_extension failure into (reason, hint).

    The hint NEVER recommends installing ninja: rocprof-compute's
    Profile Mode Dependency Policy (see CONTRIBUTING.md) excludes
    ninja from requirements, so the supported recoveries are (a) a
    prebuilt .so under roctx_recordfn/prebuilt/, (b) making the
    cmake build tier viable instead (install cmake + a C++ compiler).
    """
    text = str(err).lower()
    if "ninja" in text:
        return (
            "torch.utils.cpp_extension.load on this PyTorch build "
            "requires the ninja build backend, which rocprof-compute "
            "does not list as a dependency",
            "install cmake to enable the cmake build tier (which does "
            "not need ninja); alternatively, " + _PREBUILT_HINT,
        )
    if "torch/extension.h" in text or "torch/torch.h" in text:
        return (
            "libtorch headers not found via torch.utils.cpp_extension",
            "ensure torch is fully installed (the official wheels "
            "ship the headers under site-packages/torch/include); "
            "alternatively, " + _PREBUILT_HINT,
        )
    if any(tok in text for tok in ("g++", "gcc", "clang", "no such file", "command not found")):
        return (
            "host C++ compiler not found or non-functional",
            "ensure a working g++ or clang is on PATH; alternatively, "
            + _PREBUILT_HINT,
        )
    return (
        "torch.utils.cpp_extension.load raised an unrecognised error",
        "see the torch exception above; if the failure is environmental, "
        + _PREBUILT_HINT,
    )


def _explain_cmake_failure(phase, err, stderr_tail):
    """Classify a cmake-tier failure into (reason, hint).

    ``phase`` is one of "invoke" (cmake binary couldn't even start),
    "configure", "build", "missing-output", "load" (the .so was
    produced but failed to import).
    """
    text = (str(err) + "\n" + (stderr_tail or "")).lower()
    if "could not find torch" in text or "torch_dir" in text:
        return (
            f"cmake {phase}: libtorch package not visible to cmake",
            "ensure the running interpreter's torch wheel is fully "
            "installed; alternatively, " + _PREBUILT_HINT,
        )
    if "rocprofiler-sdk-roctx" in text or "roctx.h" in text:
        return (
            f"cmake {phase}: rocprofiler-sdk-roctx headers/library "
            f"not found",
            "set ROCM_PATH to your ROCm install root (default: "
            "/opt/rocm); alternatively, " + _PREBUILT_HINT,
        )
    if any(
        tok in text
        for tok in (
            "no cmake_cxx_compiler",
            "is not able to compile",
            "no such file",
            "command not found",
        )
    ):
        return (
            f"cmake {phase}: host C++ compiler not found or "
            f"non-functional",
            "ensure a working g++ or clang is on PATH; alternatively, "
            + _PREBUILT_HINT,
        )
    return (
        f"cmake {phase} failed",
        "see the cmake stderr above; if the failure is environmental, "
        + _PREBUILT_HINT,
    )


def _log_cppext_failure(err):
    """Emit a single, classified cpp_extension failure at LOG level.

    The user-facing Python-only-tier WARNING is emitted exactly once
    by src/utils/inject_roctx.py when the resolution chain settles to
    Python; this helper produces the supporting diagnostic at LOG
    level so a multi-pass workload (e.g. 13x PMC sweeps) doesn't
    multiply the warning count by the pass count.
    """
    reason, hint = _explain_cppext_failure(err)
    _safe_log("log", f"cpp_extension JIT skipped: {reason}: {err}")
    _safe_log("log", f"to enable the C++ tier, {hint}")


def _log_cmake_failure(phase, err, stderr_tail):
    """Same contract as _log_cppext_failure, but for the cmake tier.

    Prints the last ~12 lines of cmake stderr so a misconfigured
    ROCM_PATH or missing libtorch shows up directly in the log
    instead of being buried under a generic rc!=0 RuntimeError.
    """
    reason, hint = _explain_cmake_failure(phase, err, stderr_tail or "")
    _safe_log("log", f"cmake build skipped: {reason}: {err}")
    if stderr_tail:
        tail = "\n".join(stderr_tail.strip().splitlines()[-12:])
        if tail:
            _safe_log("log", f"cmake stderr (tail):\n{tail}")
    _safe_log("log", f"to enable the C++ tier, {hint}")


def _jit_compile_viable(cpp_ext):
    """Probe whether torch.utils.cpp_extension.load is expected to
    succeed without rocprof-compute itself depending on ninja.

    Returns True iff at least one of:
      * the running cpp_extension still accepts ``use_ninja=False``
        (older PyTorch where the distutils backend is selectable), or
      * ninja happens to be on PATH on the host (rocprof-compute
        never installs it, but happily consumes it if the operator
        has it for unrelated reasons).

    When both are absent the JIT tier is non-viable on this host;
    the loader short-circuits to the prebuilt / Python paths instead
    of paying the cost of a doomed cpp_extension.load() invocation.
    This is a heuristic; the actual cpp_extension.load() call below
    is still wrapped in try/except so a False here only changes
    *when* we give up, never *whether* we give up.
    """
    import inspect
    import shutil
    try:
        if "use_ninja" in inspect.signature(cpp_ext.load).parameters:
            return True
    except (TypeError, ValueError):
        # Couldn't introspect (C-implemented or stubbed); fall through
        # to the PATH probe so we don't lock the JIT path out by
        # mistake.
        pass
    return shutil.which("ninja") is not None


def _jit_failure_marker(tag):
    """Path of the tag-scoped failure marker dropped by
    _record_jit_failure. Co-located with the cached .so so cache
    cleanup hits both with a single ``rm`` of _jit_cache_dir().
    """
    return _jit_cache_dir() / f"roctx_recordfn-{tag}.build-failed"


def _record_jit_failure(tag, err, reason=_CPPEXT_TIER_NAME, stderr=""):
    """Best-effort tag-scoped negative cache.

    One marker file is shared by both build tiers (3a cmake, 3b
    cpp_extension): a failure in either short-circuits both on
    subsequent processes for the same tag, because in practice if
    one tier can't produce a working .so on this host neither can
    the other, and retrying the second every time is just noise.
    ``reason`` records which tier wrote the marker so a post-mortem
    reader can see what was tried; ``stderr`` is folded in as a tail
    of up to 20 lines for the same reason.

    Tag-scoping means a source edit (new fingerprint) automatically
    retries without manual cleanup; the ROCPROFCOMPUTE_REBUILD_ROCTX
    escape hatch clears the marker before invoking the build tiers,
    so explicit user retries also bypass it.
    """
    try:
        payload = f"{reason}: {type(err).__name__}: {err}\n"
        if stderr:
            tail = "\n".join(stderr.strip().splitlines()[-20:])
            if tail:
                payload += f"--- stderr tail ---\n{tail}\n"
        _jit_failure_marker(tag).write_text(payload)
    except Exception:
        pass


def _previous_jit_failure(tag):
    """Return the cached failure summary for this tag, or None.

    A non-None return is what _try_jit_build uses to short-circuit
    repeated build attempts across a multi-process run. The
    ROCPROFCOMPUTE_REBUILD_ROCTX=1 escape hatch calls
    _clear_jit_failure() before invoking _try_jit_build() so the
    forced-rebuild flow ignores the marker.
    """
    try:
        marker = _jit_failure_marker(tag)
        if marker.exists():
            return marker.read_text().strip() or None
    except Exception:
        pass
    return None


def _clear_jit_failure(tag):
    """Remove the failure marker (best-effort). Called on a
    successful build, and from the REBUILD env-var path so the user's
    explicit retry signal also clears any stale negative cache.
    """
    try:
        _jit_failure_marker(tag).unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _install_cached_so(src_so, cached_so):
    """Copy ``src_so`` onto ``cached_so`` so the next run hits the
    JIT cache instead of recompiling. Always overwrites an existing
    cached .so: under ``ROCPROFCOMPUTE_REBUILD_ROCTX=1`` the cached
    artifact under this tag is by definition the stale binary the
    user asked us to refresh.

    Best-effort -- a failure to copy never propagates out, because the
    in-memory module is already loaded and the cache is just a
    next-run optimisation.
    """
    if not src_so.exists():
        return
    try:
        shutil.copy2(src_so, cached_so)
    except Exception:
        pass


def _try_jit_cached(tag):
    cache_dir = _jit_cache_dir()
    so_path = cache_dir / f"roctx_recordfn-{tag}.so"
    if not so_path.exists():
        return None
    try:
        mod = _import_module_from_path("roctx_recordfn", so_path)
        _safe_log("log", f"loaded JIT-cached .so: {so_path}")
        return mod
    except Exception as e:
        _safe_log("warning", f"JIT-cached .so at {so_path} failed to load: {e}")
        try:
            so_path.unlink()
        except Exception:
            pass
        return None


def _cmake_executable():
    """Return the cmake binary the cmake tier should invoke, or None.

    Pull from the CMAKE env var first (matches the convention used by
    CMake itself and by torch.utils.cpp_extension), falling back to
    shutil.which('cmake'). Surfaced as a function so tests can
    monkeypatch a single seam.
    """
    return shutil.which(os.environ.get("CMAKE", "cmake"))


def _try_cmake_build(tag):
    """Build the .so via our own CMakeLists.txt with cmake's default
    generator (Make on Linux). This is the primary cold-start path:
    cmake is already a build-time dependency of rocprof-compute and
    crucially does NOT pull ninja, so it works on PyTorch >= 2.9
    hosts where cpp_extension.load fails.

    On any failure -- cmake missing, configure rc!=0, build rc!=0,
    .so not produced where expected, .so fails to import -- the
    function returns None so the caller falls through to the
    cpp_extension fallback. The negative-cache marker is shared
    with that fallback; see _record_jit_failure.
    """
    if not _SO_SOURCE.exists() or not _SO_BUILDFILE.exists():
        _safe_log(
            "log",
            f"sources missing under {_SO_SOURCE_DIR}; skipping cmake tier",
        )
        return None

    cmake_exe = _cmake_executable()
    if cmake_exe is None:
        _safe_log(
            "log",
            "cmake not on PATH; skipping cmake tier (set $CMAKE or "
            "install cmake to enable it)",
        )
        return None

    # Shared negative cache: if EITHER tier (3a/3b) already failed
    # for this tag in a sibling process, don't pay the cost again.
    # Tag-scoping means a source edit (new _src{hex}) automatically
    # retries; the REBUILD env var clears the marker before reaching
    # us, so explicit user retries bypass it.
    prior = _previous_jit_failure(tag)
    if prior is not None:
        _safe_log(
            "log",
            f"skipping cmake build (prior failure cached for tag "
            f"{tag}): {prior}",
        )
        return None

    build_dir = _jit_cache_dir() / f"cmake-build-{tag}"
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _log_cmake_failure("setup", e, "")
        _record_jit_failure(tag, e, reason=_CMAKE_TIER_NAME)
        return None

    # -DTORCH_TRACE_PYTHON=sys.executable is what guarantees the
    # CMake-side computed tag matches the loader-side compute_tag()
    # for this process: both compute against the same interpreter and
    # the same torch wheel and the same source fingerprint. Without
    # this the produced .so might land at a different filename than
    # what _import_module_from_path goes looking for.
    configure_argv = [
        cmake_exe,
        "-S", str(_SO_SOURCE_DIR),
        "-B", str(build_dir),
        "-DTORCH_TRACE_PREBUILT=ON",
        f"-DTORCH_TRACE_PYTHON={sys.executable}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    try:
        configure = subprocess.run(
            configure_argv,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as e:
        _log_cmake_failure("invoke", e, "")
        _record_jit_failure(tag, e, reason=_CMAKE_TIER_NAME)
        return None

    if configure.returncode != 0:
        err = RuntimeError(
            f"cmake configure exited with rc={configure.returncode}"
        )
        _log_cmake_failure("configure", err, configure.stderr)
        _record_jit_failure(
            tag, err, reason=_CMAKE_TIER_NAME, stderr=configure.stderr,
        )
        return None

    try:
        build = subprocess.run(
            [cmake_exe, "--build", str(build_dir), "-j"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as e:
        _log_cmake_failure("invoke", e, "")
        _record_jit_failure(tag, e, reason=_CMAKE_TIER_NAME)
        return None

    if build.returncode != 0:
        err = RuntimeError(
            f"cmake --build exited with rc={build.returncode}"
        )
        _log_cmake_failure("build", err, build.stderr)
        _record_jit_failure(
            tag, err, reason=_CMAKE_TIER_NAME, stderr=build.stderr,
        )
        return None

    produced = build_dir / "prebuilt" / f"roctx_recordfn-{tag}.so"
    if not produced.is_file():
        err = RuntimeError(
            f"cmake build succeeded but expected .so missing at "
            f"{produced}"
        )
        _log_cmake_failure("missing-output", err, "")
        _record_jit_failure(tag, err, reason=_CMAKE_TIER_NAME)
        return None

    cached_so = _jit_cache_dir() / f"roctx_recordfn-{tag}.so"
    _install_cached_so(produced, cached_so)

    try:
        mod = _import_module_from_path("roctx_recordfn", cached_so)
    except Exception as e:
        _log_cmake_failure("load", e, "")
        _record_jit_failure(tag, e, reason=_CMAKE_TIER_NAME)
        return None

    _clear_jit_failure(tag)

    # The build dir has served its purpose: the .so we care about is
    # now in the long-lived cache. Each (python, torch, abi, src)
    # cell would otherwise leave ~tens of MB of object files behind
    # forever. Kept on failure (above) so it's available for
    # post-mortem.
    shutil.rmtree(build_dir, ignore_errors=True)

    _safe_log("log", f"cmake-built roctx_recordfn.so for {tag}")
    return mod


def _try_jit_build(tag):
    """Fallback cold-start path: torch.utils.cpp_extension.load.

    Only reached when the cmake tier (3a) couldn't run (cmake absent)
    or the operator forced this path via REBUILD env var and cmake
    didn't succeed. Skipped silently when ninja-only PyTorch (>=2.9)
    is paired with a host that doesn't already have ninja on PATH
    for some unrelated reason -- rocprof-compute's Profile Mode
    Dependency Policy forbids us pulling ninja ourselves.
    """
    if not _SO_SOURCE.exists():
        _safe_log("log", f"source not found at {_SO_SOURCE}; cannot JIT-compile")
        return None

    prior = _previous_jit_failure(tag)
    if prior is not None:
        _safe_log(
            "log",
            f"skipping JIT build (prior failure cached for tag {tag}): {prior}",
        )
        return None

    try:
        import torch.utils.cpp_extension as cpp_ext
    except Exception as e:
        _log_cppext_failure(e)
        _record_jit_failure(tag, e, reason=_CPPEXT_TIER_NAME)
        return None

    # Profile Mode Dependency Policy (CONTRIBUTING.md): rocprof-compute
    # MUST NOT add ninja to its requirements. The pre-PyTorch-2.9
    # distutils backend works without ninja, and is selected below via
    # use_ninja=False; PyTorch >= 2.9 removed that kwarg AND made the
    # underlying build path require ninja, so on those versions the
    # JIT tier is intentionally non-viable when ninja isn't already on
    # PATH for some unrelated reason. We never install or pull in
    # ninja to fix this -- the supported recovery is the cmake build
    # tier above (3a), or a prebuilt .so under roctx_recordfn/prebuilt/
    # matching the current tag (see compute_tag()).
    if not _jit_compile_viable(cpp_ext):
        err = RuntimeError(
            "the running PyTorch's torch.utils.cpp_extension.load "
            "requires the ninja build backend, which rocprof-compute "
            "does not depend on; the cpp_extension tier is skipped on "
            "this host (the cmake tier 3a is the supported alternative)"
        )
        _log_cppext_failure(err)
        _record_jit_failure(tag, err, reason=_CPPEXT_TIER_NAME)
        return None

    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    extra_include_paths = [os.path.join(rocm_path, "include")]
    extra_ldflags = [
        f"-L{os.path.join(rocm_path, 'lib')}",
        "-lrocprofiler-sdk-roctx",
    ]
    extra_cflags = ["-O2", "-fvisibility=hidden", "-Wno-deprecated-declarations"]

    build_dir = _jit_cache_dir() / f"build-{tag}"
    build_dir.mkdir(parents=True, exist_ok=True)

    # use_ninja=False is an opportunistic preference for the distutils
    # backend on PyTorch versions that still accept the kwarg. It is
    # NOT a workaround that requires ninja anywhere -- if the kwarg
    # was removed (TypeError below), we retry without it; if at that
    # point ninja is needed and absent, _jit_compile_viable above
    # would already have returned False and we wouldn't be here.
    load_kwargs = dict(
        name="roctx_recordfn",
        sources=[str(_SO_SOURCE)],
        extra_include_paths=extra_include_paths,
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        build_directory=str(build_dir),
        with_cuda=False,
        verbose=False,
        use_ninja=False,
    )
    try:
        mod = cpp_ext.load(**load_kwargs)
    except TypeError as type_err:
        if "use_ninja" not in str(type_err):
            _log_cppext_failure(type_err)
            _record_jit_failure(tag, type_err, reason=_CPPEXT_TIER_NAME)
            return None
        load_kwargs.pop("use_ninja", None)
        try:
            mod = cpp_ext.load(**load_kwargs)
        except Exception as e:
            _log_cppext_failure(e)
            _record_jit_failure(tag, e, reason=_CPPEXT_TIER_NAME)
            return None
    except Exception as e:
        _log_cppext_failure(e)
        _record_jit_failure(tag, e, reason=_CPPEXT_TIER_NAME)
        return None

    _install_cached_so(
        build_dir / "roctx_recordfn.so",
        _jit_cache_dir() / f"roctx_recordfn-{tag}.so",
    )
    _clear_jit_failure(tag)

    _safe_log("log", f"JIT-compiled roctx_recordfn.so for {tag}")
    return mod


def load(force_python_fallback=False):
    """Return the roctx_recordfn module, or None to fall back to the
    Python-only ROCTX injector.

    force_python_fallback=True is for tests exercising the Python tier.

    When ROCPROFCOMPUTE_REBUILD_ROCTX=1 is set, both the prebuilt and
    JIT-cached paths are skipped and load() invokes the build tiers
    directly (cmake first, cpp_extension as fallback). Use this when
    a staleness vector that the source fingerprint can't see --
    compiler upgrade, ROCm SDK retarget, suspected partial cache
    corruption -- is suspected.

    Side effects on module-level diagnostic state:
      * _LAST_LOAD_DIAGNOSTICS and _LAST_LOADED_TIER are reset on entry
        and updated as resolution proceeds. consume_diagnostics() and
        loaded_tier() expose them; inject_roctx.py drains them once
        per process to fold a structured trail into its single
        user-facing WARNING when the resolution chain settles on the
        Python tier.
    """
    global _LAST_LOADED_TIER
    _LAST_LOAD_DIAGNOSTICS.clear()
    _LAST_LOADED_TIER = None

    if force_python_fallback:
        _safe_log("log", "force_python_fallback=True; declining to load .so")
        return None

    tag = compute_tag()
    if tag is None:
        _safe_log("warning", "torch not importable; using Python-only injector")
        return None

    if os.environ.get(_REBUILD_ENV_VAR) == "1":
        _safe_log(
            "warning",
            f"{_REBUILD_ENV_VAR}=1: bypassing prebuilt and JIT-cached "
            f".so, forcing fresh build for tag {tag}",
        )
        # The REBUILD signal is the user explicitly saying "ignore
        # cached state". That has to include the negative cache, or
        # a previous failure would silently veto the forced rebuild.
        _clear_jit_failure(tag)
        for tier_name, step in (
            (TIER_CMAKE_BUILD, _try_cmake_build),
            (TIER_CPP_EXTENSION, _try_jit_build),
        ):
            mod = step(tag)
            if mod is not None:
                _LAST_LOADED_TIER = tier_name
                return mod
        return None

    # Tier order: prebuilt -> cached -> cmake build -> cpp_extension
    # build. The cmake tier is the primary cold-start path (does not
    # need ninja, works on PyTorch >= 2.9); cpp_extension is retained
    # as a fallback for ninja-but-no-cmake hosts and older PyTorch
    # versions whose distutils backend still works without ninja.
    for tier_name, step in (
        (TIER_PREBUILT, _try_prebuilt),
        (TIER_JIT_CACHED, _try_jit_cached),
        (TIER_CMAKE_BUILD, _try_cmake_build),
        (TIER_CPP_EXTENSION, _try_jit_build),
    ):
        mod = step(tag)
        if mod is not None:
            _LAST_LOADED_TIER = tier_name
            return mod

    # Demoted from WARNING to LOG: the user-facing "Coverage tier:
    # Python-only injector ..." WARNING is emitted exactly once by
    # src/utils/inject_roctx.py when this returns None. Repeating it
    # at WARNING here multiplied the noise by the PMC pass count on
    # multi-sweep workloads (e.g. 39 lines on a 13-pass MNIST run).
    # The trail accumulator above keeps the per-tier WHY lines
    # available for inject_roctx.py to fold into that single WARNING.
    _safe_log(
        "log",
        "no roctx_recordfn .so available; falling back to the "
        "Python-only injector (see earlier [torch trace loader] log "
        "lines for the underlying cause).",
    )
    return None
