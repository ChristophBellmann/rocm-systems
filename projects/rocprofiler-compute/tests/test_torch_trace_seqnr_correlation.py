# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT
"""Stress tests for roctx_recordfn's seqNr forward-to-backward correlation.

Covers three conditions known to break similar tracers:
  * many matched fwd/bwd pairs across training steps;
  * detached graphs (forward snapshots whose backward never fires);
  * concurrent Python threads exercising the shard mutexes.

Counters from dump_stats() are the source of truth; wire strings are
covered by test_torch_trace_coverage.py.
"""

import threading

import pytest

import common  # noqa: F401  -- adds src/ to sys.path

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

from utils import inject_roctx_loader


@pytest.fixture(scope="module")
def mod():
    m = inject_roctx_loader.load()
    if m is None:
        pytest.skip("roctx_recordfn.so unavailable")
    m.install()
    yield m
    try:
        m.uninstall()
    except Exception:
        pass


def _tiny_train_step():
    x = torch.randn(128, 128, device="cuda", requires_grad=True)
    y = ((x @ x) + x).sum()
    y.backward()


def test_correlation_under_many_steps(mod):
    """Most saved snapshots should be consumed (>=50%) and the soft cap
    must not fire on a workload this small."""
    N_STEPS = 16
    before = mod.dump_stats()
    for _ in range(N_STEPS):
        _tiny_train_step()
    torch.cuda.synchronize()
    after = mod.dump_stats()

    delta_saved = after["snapshots_saved"] - before["snapshots_saved"]
    delta_consumed = after["snapshots_consumed"] - before["snapshots_consumed"]
    delta_dropped = after["snapshots_dropped"] - before["snapshots_dropped"]
    delta_errors = after["callback_errors"] - before["callback_errors"]

    assert delta_saved > 0
    assert delta_consumed >= int(0.5 * delta_saved), (
        f"only {delta_consumed}/{delta_saved} correlated -- worker callback "
        f"is not re-seeding the marker stack"
    )
    assert delta_errors == 0
    assert delta_dropped == 0, f"soft cap fired unexpectedly: {delta_dropped}"


def test_detached_forward_does_not_explode(mod):
    """Detached forwards leak snapshots by design; the soft cap
    (10k/shard * 64 shards = 640k slots) must hold and the callback
    must not crash."""
    before = mod.dump_stats()
    for _ in range(50):
        x = torch.randn(32, 32, device="cuda", requires_grad=True)
        y = (x @ x).sum().detach()
        del x, y
    torch.cuda.synchronize()
    after = mod.dump_stats()
    delta_saved = after["snapshots_saved"] - before["snapshots_saved"]
    delta_errors = after["callback_errors"] - before["callback_errors"]

    assert delta_saved > 0
    assert delta_errors == 0
    assert after["snapshots_pending"] < 640_000


def test_concurrent_threads_no_callback_errors(mod):
    """Concurrent fwd+bwd on N Python threads: no callback errors, no
    deadlock, global push/pop balance preserved. Per-thread correlation
    may be lower because backward saves can race against same-seqNr
    consumes -- that is acceptable."""
    before = mod.dump_stats()

    def worker():
        for _ in range(4):
            x = torch.randn(64, 64, device="cuda", requires_grad=True)
            (x @ x).sum().backward()
        torch.cuda.synchronize()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive(), "worker thread deadlocked"

    after = mod.dump_stats()
    assert (after["callback_errors"] - before["callback_errors"]) == 0
    assert after["pops"] == after["pushes"]
