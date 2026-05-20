# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""ROCTX marker coverage test for inject_roctx.py.

Samples ATen operators and structural patterns (nn.Module forward,
Optimizer.step, autograd/compile/jit/distributed/cuda surfaces), generates
a workload + a ground-truth runner that profiles each op with
torch.profiler, runs rocprof-compute --torch-trace on the workload, then
compares ROCTX markers and kernel correlations against the ground truth.

Sampling controlled by --coverage-seed / --coverage-n (see conftest.py).
On ground-truth subprocess failure, the generated workload and runner are
copied to the pytest cwd as failed_torch_trace_coverage_{workload,runner}.py.

Torch-dependent helpers live in torch_trace_coverage_utils and are
imported lazily inside the test body, after require_torch_gpu has run.
"""

import json
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import common
import pytest

COVERAGE_TEST_CONFIG: Dict[str, Any] = {"cleanup": True}


# -- Main test --


@pytest.fixture
def torch_trace_coverage_sampling(request):
    """Return (seed, sample_budget) for test_random_operator_kernel_coverage."""
    seed = request.config.getoption("--coverage-seed")
    n = request.config.getoption("--coverage-n")
    if n < 0:
        pytest.fail("--coverage-n must be non-negative")
    return seed, n


@pytest.mark.torch_trace
def test_random_operator_kernel_coverage(
    require_torch_gpu,
    request,
    binary_handler_profile_rocprof_compute,
    torch_trace_coverage_sampling,
):
    """Verify --torch-trace ROCTX output matches profiler ground truth.

    Steps: sample ops → emit workload + runner → run runner for JSON → run
    rocprof-compute on the workload → parse CSVs → compare per op. Per-op
    mismatches are reported (stdout + UserWarning) but do not
    individually fail the test item; the test fails only if no sampled
    operator passes (a regression guard while coverage gaps remain).
    """
    from collections import Counter, defaultdict

    from utils import inject_roctx_loader

    from torch_trace_coverage_utils import (
        C_TIER_BACKWARD_SENTINELS,
        categorize_skip_reason,
        compare_single_op,
        detect_cpp_tier_signature,
        discover_operators,
        format_cpp_tier_signature_report,
        format_missing_arg_builder_report,
        format_skip_breakdown_lines,
        multiline_coverage_failure_warning,
        parse_roctx_markers,
        print_torch_trace_coverage_session_header,
        run_ground_truth_torch_profiler_subprocess,
        unique_get_output_param_id,
        write_coverage_workload_artifacts,
    )

    seed, sample_budget = torch_trace_coverage_sampling
    rng = random.Random(seed)

    # Resolve the C++ tier requirement flags upfront. The
    # --require-cpp-tier-backward variant implies --require-cpp-tier
    # (you can't validate backward sentinels without first validating
    # the C++ tier loaded at all), so collapse them here so the rest
    # of the test body only has to read two booleans.
    require_cpp_tier = bool(request.config.getoption("--require-cpp-tier"))
    require_cpp_tier_backward = bool(
        request.config.getoption("--require-cpp-tier-backward"),
    )
    if require_cpp_tier_backward:
        require_cpp_tier = True

    # -- Pre-flight: in-process .so + tier probe -----------------------
    #
    # The workload subprocess re-runs inject_roctx_loader.load() against
    # the same JIT cache and the same source fingerprint as this Python
    # process. Probing the loader here is therefore a near-certain
    # predictor of the subprocess's tier outcome (modulo a different
    # Python env across the subprocess boundary, which would be a
    # configuration error of its own).
    #
    # Two distinct validation axes:
    #   1. CAN the .so load at all in this Python env? Answered by
    #      inject_roctx_loader.load() returning a non-None module AND
    #      loaded_tier() returning a name from C_TIER_NAMES. If this
    #      fails we can stop here without spending minutes on a
    #      workload + rocprof-compute run that we already know will
    #      drop to the Python fallback (and we have a clean diagnostic
    #      trail to embed in the failure message).
    #
    #   2. DID the subprocess actually emit C++ tier markers? Answered
    #      by the post-workload detect_cpp_tier_signature() check
    #      below. Necessary because (1) is a parent-process probe and
    #      can't see e.g. an install() failure inside the subprocess.
    #
    # Both are gated on --require-cpp-tier for hard failure; without
    # the flag we always report + warn so a degraded run is visible
    # in CI logs but doesn't fail the suite.
    # load()'s return value is irrelevant in the parent process (the
    # workload runs in a separate subprocess that re-invokes load());
    # we call it purely for the side effect of populating
    # _LAST_LOADED_TIER + _LAST_LOAD_DIAGNOSTICS, which we then read
    # via the dedicated APIs below.
    inject_roctx_loader.load()
    loader_tier = inject_roctx_loader.loaded_tier()
    _, loader_diagnostic_trail = inject_roctx_loader.consume_diagnostics()
    loader_cpp_tier_active = loader_tier in inject_roctx_loader.C_TIER_NAMES

    print(
        f"\n  Loader (this process): tier="
        f"{loader_tier if loader_tier else 'NONE (Python fallback)'}"
    )
    if loader_diagnostic_trail:
        trail_str = inject_roctx_loader.format_load_diagnostic_trail(
            loader_diagnostic_trail,
        )
        if trail_str:
            print(f"  Loader trail:\n{trail_str}")
    print()

    if not loader_cpp_tier_active:
        warnings.warn(
            "torch_trace coverage: inject_roctx_loader.load() returned "
            f"the Python fallback in the test runner's env "
            f"(loaded_tier={loader_tier!r}). The workload subprocess "
            "uses the same JIT cache + source fingerprint, so its "
            "loader will almost certainly fall through too. Re-run "
            "with --require-cpp-tier to fail the test on this "
            "condition; see preceding [torch trace loader] trail for "
            "the underlying cause.",
            UserWarning,
            stacklevel=1,
        )

    # Fail fast under --require-cpp-tier when the loader can't even
    # produce a .so in this Python env. Spending minutes on a workload
    # we already know will degrade is wasteful, AND the loader-side
    # trail here is the cleanest diagnostic we'll get (the subprocess
    # variant gets fragmented across [torch trace loader] / [torch
    # trace] WARNINGs in the rocprofv3-launched child).
    if require_cpp_tier and not loader_cpp_tier_active:
        trail_str = inject_roctx_loader.format_load_diagnostic_trail(
            loader_diagnostic_trail,
        )
        pytest.fail(
            "--require-cpp-tier: pre-flight loader probe in the test "
            f"runner's Python env returned loaded_tier={loader_tier!r} "
            "(Python fallback). The subprocess uses the same JIT "
            "cache and the same source fingerprint, so spending "
            "minutes on a workload to confirm what we already know "
            "would be wasted work. Fix the .so build first, then "
            "re-run.\n"
            f"Loader trail:\n{trail_str or '  (no diagnostic lines captured)'}"
        )

    # discover_operators drops hardware-incompatible CUDA-only ATen ops
    # (CUTLASS / cuDNN / xFormers / cuSPARSELt / FlashAttention / fp8 /
    # packed int4-int8 / grouped matmul); the count is reported in the
    # session header.
    aten_ops, structural_ops, excluded_aten_ops = discover_operators()

    # sample_budget caps only the ATen sample; every structural entry is
    # always included. When the budget is smaller than len(structural_ops)
    # the resulting sample size equals len(structural_ops); see the
    # --coverage-n help text in conftest.py.
    n_aten = min(
        max(0, sample_budget - len(structural_ops)),
        len(aten_ops),
    )
    sampled = rng.sample(aten_ops, n_aten) + structural_ops

    print_torch_trace_coverage_session_header(
        seed,
        sample_budget,
        len(sampled),
        len(aten_ops),
        len(structural_ops),
        len(excluded_aten_ops),
    )

    gt_work_dir = common.get_output_dir(
        param_id=unique_get_output_param_id("torch_trace_gt"),
        suffix="_tmp",
        clean_existing=True,
    )
    workload_dir = common.get_output_dir(
        param_id=unique_get_output_param_id("random_op_coverage"),
        clean_existing=True,
    )
    Path(gt_work_dir).mkdir(parents=True, exist_ok=True)
    Path(workload_dir).mkdir(parents=True, exist_ok=True)

    ground_truth_path = str(Path(gt_work_dir) / "ground_truth.json")
    workload_script_path = str(Path(gt_work_dir) / "coverage_workload.py")
    ground_truth_runner_script_path = str(
        Path(gt_work_dir) / "coverage_ground_truth_runner.py"
    )

    try:
        write_coverage_workload_artifacts(
            sampled,
            workload_script_path,
            ground_truth_runner_script_path,
        )

        # Run 1: torch.profiler ground truth (runner loads workload module)
        run_ground_truth_torch_profiler_subprocess(
            ground_truth_runner_script_path,
            workload_script_path,
            ground_truth_path,
            coverage_seed=seed,
            coverage_sample_budget=sample_budget,
        )
        with open(ground_truth_path) as f:
            ground_truth = json.load(f)

        # Run 2: rocprof-compute --torch-trace (profiled app is minimal workload)
        binary_handler_profile_rocprof_compute(
            {
                **COVERAGE_TEST_CONFIG,
                "coverage_workload": [
                    sys.executable,
                    workload_script_path,
                ],
            },
            workload_dir,
            ["--experimental", "--torch-trace", "--iteration-multiplexing"],
            check_success=False,
            app_name="coverage_workload",
        )

        roctx_kernels_map, roctx_marker_names = parse_roctx_markers(workload_dir)

        # Detect the C++ RecordFunction tier signature in the raw
        # marker stream. compare_single_op()'s PASS criterion is
        # marker-presence + kernel-correlation, which BOTH tiers can
        # satisfy: a Python-tier-only run can still PASS hundreds of
        # ops despite the .so never loading. This separate check
        # answers "did the marker stream actually carry the C++ tier
        # shape?" by scanning for sentinels the Python tier can't emit
        # (aten:0 / aten.nested:0 / autograd.engine:0 / autograd.bwd:0).
        cpp_tier_active, cpp_tier_sentinel_counts = detect_cpp_tier_signature(
            workload_dir,
        )
        cpp_tier_backward_active = any(
            cpp_tier_sentinel_counts.get(name, 0) > 0
            for name in C_TIER_BACKWARD_SENTINELS
        )

        # Cross-check the two probes. If the parent-process loader
        # succeeded (loader_cpp_tier_active) but the subprocess emitted
        # no C++ tier sentinels (not cpp_tier_active), that's a
        # specific class of failure: same env, same cache, but the
        # .so didn't take effect in the subprocess. Usual suspects:
        # the subprocess used a different sys.executable, install()
        # raised inside inject_roctx.py, or the workload silently
        # bypassed inject_roctx.py entirely. Surface it explicitly so
        # the user doesn't have to cross-reference two report blocks
        # to spot the discrepancy.
        loader_subprocess_mismatch = (
            loader_cpp_tier_active and not cpp_tier_active
        )

        # Per-operator comparison
        failure_detail: List[Tuple[str, str]] = []
        skip_categories: "Counter[str]" = Counter()
        skip_op_names: Dict[str, List[str]] = defaultdict(list)
        passed = skipped = 0
        for op in sampled:
            outcome = compare_single_op(
                op,
                ground_truth,
                roctx_marker_names,
                roctx_kernels_map,
            )
            for line in outcome.log_lines:
                print(line)
            if outcome.status == "pass":
                passed += 1
            elif outcome.status == "fail":
                failure_detail.append((op.name, outcome.reason))
            else:
                skipped += 1
                category = categorize_skip_reason(outcome.reason)
                skip_categories[category] += 1
                skip_op_names[category].append(op.name)

        print(
            f"\n  Summary: {len(sampled)} ops — "
            f"{passed} PASS, {len(failure_detail)} FAIL, {skipped} SKIP"
        )
        breakdown_lines = format_skip_breakdown_lines(
            dict(skip_categories),
            skip_op_names=dict(skip_op_names),
        )
        for line in breakdown_lines:
            print(line)
        print()

        # Family Pareto for the dominant SKIP bucket. Prints one row per
        # structural family (with count, examples, and the recommended
        # builder pattern) so the next builder PR can target the largest
        # families first.
        arg_gap_ops = skip_op_names.get("argument_builder_gap") or []
        if arg_gap_ops:
            for line in format_missing_arg_builder_report(arg_gap_ops):
                print(line)
            print()

        # C++ tier signature report: separate from PASS/FAIL/SKIP
        # because the marker-presence-based PASS criterion does NOT
        # require the C++ tier (see compare_single_op). A workload
        # that runs on the Python TorchDispatchMode fallback can have
        # hundreds of PASSes while the backward-pass propagation
        # contract is silently degraded; this report makes that
        # visible at the test level.
        for line in format_cpp_tier_signature_report(
            cpp_tier_active,
            cpp_tier_sentinel_counts,
        ):
            print(line)
        print()

        # Emit a UserWarning so a CI summary surfaces the degradation
        # even when --require-cpp-tier is not in effect. The warning
        # carries the same sentinel counts as the stdout report so a
        # log scanner that only sees warnings still has the data.
        if not cpp_tier_active:
            warnings.warn(
                "torch_trace coverage ran without the C++ RecordFunction "
                "tier in the workload subprocess: marker stream contains "
                "no aten:0 / aten.nested:0 / autograd.engine:0 / "
                "autograd.bwd:0 sentinels. The PASS count above only "
                "proves marker emission + kernel correlation; the "
                "autograd worker-thread context propagation contract is "
                "NOT exercised on this run. See the [torch trace loader] "
                "/ [torch trace] subprocess WARNINGs for the underlying "
                "cause; re-run with --require-cpp-tier to fail the test "
                "on this condition.",
                UserWarning,
                stacklevel=1,
            )

        if loader_subprocess_mismatch:
            warnings.warn(
                "torch_trace coverage: parent-process loader probe "
                f"loaded the C++ tier (loaded_tier={loader_tier!r}) but "
                "the workload subprocess emitted no C++ tier sentinels. "
                "Likely causes: subprocess uses a different "
                "sys.executable, .so install() raised inside "
                "inject_roctx.py, or the workload bypassed "
                "inject_roctx.py entirely. Check the [torch trace] "
                "subprocess banners for an `.so install() raised` "
                "warning, and verify the workload was launched via "
                "rocprofv3 (which exec's python inject_roctx.py main.py).",
                UserWarning,
                stacklevel=1,
            )

        # TODO: tighten to assert not failure_detail once every sampled
        # operator reliably matches a ROCTX marker and its kernels. The
        # current assertion guards only against total regression
        # (zero successes).
        if failure_detail:
            warnings.warn(
                multiline_coverage_failure_warning(
                    failure_detail,
                    max_ops=48,
                    seed=seed,
                    sample_budget=sample_budget,
                ),
                UserWarning,
                stacklevel=1,
            )
        assert passed > 0, (
            f"no operators PASSed ROCTX/kernel coverage "
            f"(sampled={len(sampled)}, FAIL={len(failure_detail)}, SKIP={skipped})"
        )
        # Tier assertions (gated on --require-cpp-tier). Ordered so
        # the failure message names the most specific axis first:
        #
        #   (a) loader-side .so check  -- already enforced as a
        #       pre-flight fail-fast above, so by the time we get here
        #       loader_cpp_tier_active is guaranteed True under
        #       --require-cpp-tier. We re-assert defensively as a
        #       belt-and-suspenders against a future refactor that
        #       moves the pre-flight check.
        #
        #   (b) marker-side signature check  -- the subprocess
        #       actually emitted C++ tier sentinels in its trace.
        #
        #   (c) backward-sentinel check  -- the marker stream
        #       includes autograd.engine:0 or autograd.bwd:0,
        #       proving backward-pass propagation specifically.
        if require_cpp_tier:
            assert loader_cpp_tier_active, (
                "--require-cpp-tier (loader axis): "
                f"inject_roctx_loader.loaded_tier()={loader_tier!r} "
                "in the test runner's Python env. The .so is not "
                "loadable here; the workload subprocess inherits the "
                "same cache + fingerprint and will also fall through. "
                "Defensive backstop -- the pre-flight probe at the "
                "top of the test should have failed first."
            )
            assert cpp_tier_active, (
                "--require-cpp-tier (subprocess axis): the workload "
                "subprocess's marker stream carried no C++ "
                "RecordFunction tier sentinel "
                "(aten:0 / aten.nested:0 / autograd.engine:0 / "
                "autograd.bwd:0). The parent-process loader probe "
                f"reported loaded_tier={loader_tier!r}, so the .so is "
                "buildable in this env -- the failure is specifically "
                "that the subprocess didn't use it. See [torch trace] "
                "subprocess banners for the failure cause "
                "(commonly: install() raised, or a different "
                "sys.executable in the subprocess)."
            )
        if require_cpp_tier_backward:
            assert cpp_tier_backward_active, (
                "--require-cpp-tier-backward: marker stream carried "
                "forward C++ sentinels but no backward ones "
                "(autograd.engine:0 / autograd.bwd:0). Either the "
                "workload triggered no autograd backward at all, or "
                "the backward-pass instrumentation regressed. "
                f"Observed sentinel counts: {cpp_tier_sentinel_counts}."
            )
    finally:
        common.clean_output_dir(
            COVERAGE_TEST_CONFIG["cleanup"],
            workload_dir,
        )
        common.clean_output_dir(
            COVERAGE_TEST_CONFIG["cleanup"],
            gt_work_dir,
        )
