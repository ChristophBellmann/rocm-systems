# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT
"""Unit tests for utils.inject_roctx_loader and the Python-tier fallback.

No GPU required. The loader's resolution order, tag computation, and the
Python tier are exercised by stubbing the loader. The JIT compile path
itself is covered end-to-end by test_torch_trace_worker_thread.py.
"""

import importlib
import sys

import pytest

import common  # noqa: F401  -- adds src/ to sys.path

from utils import inject_roctx_loader


def test_compute_tag_returns_well_formed_string():
    """tag is "py<X>.<Y>_torch<ver>_abi<0|1>_src<12-hex>" or None."""
    tag = inject_roctx_loader.compute_tag()
    if tag is None:
        pytest.skip("torch not importable")
    parts = tag.split("_")
    assert any(p.startswith("py") for p in parts)
    assert any(p.startswith("torch") for p in parts)
    assert any(p.startswith("abi") for p in parts)
    # _src{12 lowercase hex} is what guards against stale .so loads
    # surviving a source edit; older tags without it are not accepted.
    src_components = [p for p in parts if p.startswith("src")]
    assert len(src_components) == 1, (
        f"expected exactly one '_src...' component in tag {tag!r}"
    )
    src_value = src_components[0][len("src"):]
    # Either a 12-char lowercase hex fingerprint, or the "missing"
    # sentinel when none of the fingerprint inputs are readable.
    assert (
        src_value == "missing"
        or (len(src_value) == 12 and all(c in "0123456789abcdef" for c in src_value))
    ), f"unexpected src component {src_value!r} in tag {tag!r}"


def test_compute_tag_is_stable_across_calls():
    assert inject_roctx_loader.compute_tag() == inject_roctx_loader.compute_tag()


def test_source_fingerprint_changes_when_inputs_change(tmp_path, monkeypatch):
    """A one-byte edit to any fingerprint input must change the tag.

    This is the structural guarantee that the on-disk cache will miss
    after a source edit instead of silently loading a stale .so. The
    test deliberately mirrors the production tuple shape (cpp +
    CMakeLists.txt only) so a regression that re-adds an unrelated
    file to _FINGERPRINT_INPUTS shows up as a hash drift here too.
    """
    cpp = tmp_path / "roctx_recordfn.cpp"
    cmake = tmp_path / "CMakeLists.txt"
    cpp.write_text("// fingerprint test source\n")
    cmake.write_text("# fingerprint test buildfile\n")
    monkeypatch.setattr(
        inject_roctx_loader, "_FINGERPRINT_INPUTS", (cpp, cmake),
    )

    baseline = inject_roctx_loader._source_fingerprint()
    assert len(baseline) == 12

    # Mutate each input independently and confirm the fingerprint
    # diverges. Restoring the bytes returns it to baseline.
    for input_path in (cpp, cmake):
        original = input_path.read_bytes()
        input_path.write_bytes(original + b"\n# mutation\n")
        mutated = inject_roctx_loader._source_fingerprint()
        assert mutated != baseline, (
            f"editing {input_path.name} did not change the fingerprint; "
            f"cache will mistakenly survive the edit"
        )
        input_path.write_bytes(original)
        assert inject_roctx_loader._source_fingerprint() == baseline


def test_source_fingerprint_excludes_tool_version_file():
    """The tool VERSION file MUST NOT be in _FINGERPRINT_INPUTS.

    Including it would invalidate every user's cache on every release
    (forcing a recompile even when the C++ source is byte-identical)
    and would also break prebuilt-.so resolution in pip-installed
    layouts where the repo-root VERSION isn't shipped at the path the
    loader looks at. The escape hatch for "rebuild on tool upgrade"
    is the ROCPROFCOMPUTE_REBUILD_ROCTX env var, not the fingerprint.
    """
    for path in inject_roctx_loader._FINGERPRINT_INPUTS:
        assert path.name != "VERSION", (
            f"VERSION should not be in _FINGERPRINT_INPUTS; saw {path}"
        )


def test_source_fingerprint_is_missing_sentinel_when_no_inputs_readable(
    tmp_path, monkeypatch,
):
    """If every fingerprint input is unreadable (stripped install,
    permission error, ...), the tag still has a stable shape so
    prebuilt resolution by filename keeps working."""
    monkeypatch.setattr(
        inject_roctx_loader,
        "_FINGERPRINT_INPUTS",
        (tmp_path / "does_not_exist.cpp",),
    )
    assert inject_roctx_loader._source_fingerprint() == "missing"


def test_source_fingerprint_is_length_delimited(tmp_path, monkeypatch):
    """Moving bytes across a fingerprint-input boundary must change
    the hash. Without the per-file length prefix in the hash stream,
    swapping ``"AB" + "C"`` for ``"A" + "BC"`` would collide."""
    a = tmp_path / "a.cpp"
    b = tmp_path / "b.txt"
    monkeypatch.setattr(inject_roctx_loader, "_FINGERPRINT_INPUTS", (a, b))

    a.write_bytes(b"AB"); b.write_bytes(b"C")
    fp1 = inject_roctx_loader._source_fingerprint()
    a.write_bytes(b"A"); b.write_bytes(b"BC")
    fp2 = inject_roctx_loader._source_fingerprint()
    assert fp1 != fp2, (
        "fingerprint collided across an input boundary; bytes moving "
        "between files would survive the cache check"
    )


def test_force_python_fallback_returns_none():
    assert inject_roctx_loader.load(force_python_fallback=True) is None


def test_install_cached_so_overwrites_stale_artifact(tmp_path):
    """The cache copy must overwrite an existing cached .so.

    Without this, a forced JIT rebuild (ROCPROFCOMPUTE_REBUILD_ROCTX=1)
    would load fresh in-process but leave the previous binary on disk,
    so the very next run -- with the env var unset -- would silently
    load the stale .so again. That defeats the rebuild flag.
    """
    src = tmp_path / "build" / "roctx_recordfn.so"
    src.parent.mkdir()
    src.write_bytes(b"new content")
    cached = tmp_path / "cache" / "roctx_recordfn-tag.so"
    cached.parent.mkdir()
    cached.write_bytes(b"STALE content -- must be overwritten")

    inject_roctx_loader._install_cached_so(src, cached)
    assert cached.read_bytes() == b"new content", (
        "cache copy did not overwrite an existing cached .so; forced "
        "rebuild would silently revert on the next run"
    )


def test_cmake_and_runtime_compute_identical_fingerprint():
    """The CMake-side install target produces the prebuilt .so under
    ``roctx_recordfn-{tag}.so``, and the runtime loader resolves
    files by that exact tag. If the two compute different
    fingerprints the prebuilt is silently invisible and every
    --torch-trace run drops to the Python tier. This test pins the
    invariant: the loader's _source_fingerprint() is the single
    source of truth, and the CMake invocation that produces the
    install-time filename invokes the same function via sys.path
    manipulation (see src/utils/roctx_recordfn/CMakeLists.txt).

    Running here as a regression-shield: a future refactor that
    breaks the import path or changes the function name would only
    surface as a packaging failure otherwise.
    """
    import pathlib
    import subprocess

    cmake_dir = pathlib.Path(
        inject_roctx_loader.__file__,
    ).resolve().parent / "roctx_recordfn"
    assert cmake_dir.is_dir(), (
        f"expected the cmake source dir at {cmake_dir}; if the layout "
        f"moved, the CMakeLists.txt sys.path computation must move too"
    )

    # Mirror exactly the inline -c argument from CMakeLists.txt.
    snippet = (
        "import sys, pathlib; "
        f"sys.path.insert(0, str(pathlib.Path('{cmake_dir}/../..').resolve())); "
        "from utils.inject_roctx_loader import _source_fingerprint; "
        "print(_source_fingerprint())"
    )
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        check=True,
        capture_output=True,
        text=True,
    )
    cmake_side = result.stdout.strip()
    runtime_side = inject_roctx_loader._source_fingerprint()
    assert cmake_side == runtime_side, (
        f"install-time fingerprint {cmake_side!r} != runtime "
        f"fingerprint {runtime_side!r}; prebuilt .so will never be "
        f"resolved. Check the import path in "
        f"src/utils/roctx_recordfn/CMakeLists.txt."
    )


def test_roctx_recordfn_source_avoids_torch_umbrella_headers():
    """The C++ source must NOT pull <torch/extension.h>, <torch/all.h>,
    or <torch/torch.h>. Each of those is a "kitchen-sink" umbrella
    header; <torch/extension.h>'s first line is literally
        #include <torch/all.h>

    Some torch wheels (notably ROCm nightlies like 2.9.1+rocm7.12.0a*)
    ship the binding entry-point headers but strip the umbrella +
    most of its transitive includes to shrink the wheel. Including
    the umbrella turns a portability constraint into a compile-time
    failure with a misleading
        fatal error: torch/all.h: No such file or directory
    against any such wheel. This test pins the discipline: we only
    take the narrow ATen + c10 + pybind11 headers we actually use.

    If a future change genuinely needs torch types (torch::Tensor,
    torch::autograd::*, etc.), add the SPECIFIC <torch/csrc/...>
    header it requires, not the umbrella. The umbrella is a
    portability landmine we learned about the hard way.
    """
    from pathlib import Path

    cpp_path = (
        Path(inject_roctx_loader.__file__).resolve().parent
        / "roctx_recordfn" / "roctx_recordfn.cpp"
    )
    assert cpp_path.is_file(), f"expected the C++ source at {cpp_path}"
    # Filter out line comments so the file-level rationale comment in
    # roctx_recordfn.cpp (which deliberately names the forbidden
    # umbrella headers in prose) doesn't trip a substring match. The
    # rule is structurally about live #include directives, not about
    # what the source is allowed to discuss.
    active_lines = [
        line for line in cpp_path.read_text().splitlines()
        if not line.lstrip().startswith("//")
    ]
    active_src = "\n".join(active_lines)

    forbidden = (
        "<torch/extension.h>",
        "<torch/all.h>",
        "<torch/torch.h>",
    )
    for header in forbidden:
        directive = f"#include {header}"
        assert directive not in active_src, (
            f"roctx_recordfn.cpp must not include {header} -- the "
            f"umbrella headers pull <torch/all.h> and some ROCm "
            f"nightly torch wheels strip it. Use the narrower "
            f"<ATen/...>, <c10/...>, and <pybind11/...> includes "
            f"instead. See the file-level comment in "
            f"roctx_recordfn.cpp for the rationale and the list of "
            f"narrow replacements."
        )


def test_cmake_buildfile_does_not_override_output_name():
    """The CMakeLists.txt must NOT pin OUTPUT_NAME to a bare
    'roctx_recordfn' (or any other stem that strips the tag from the
    artifact filename).

    Why this matters: the runtime loader probes by tag across every
    resolution tier --
        prebuilt:    _PREBUILT_DIR / f"roctx_recordfn-{tag}.so"
        cmake-build: build_dir / "prebuilt" / f"roctx_recordfn-{tag}.so"
        jit-cache:   _jit_cache_dir() / f"roctx_recordfn-{tag}.so"
    A bare-named artifact is invisible to that probe, and the cmake
    build silently looks like it failed even though the .so is
    sitting next to the build dir. (We hit this exact bug once; the
    OUTPUT_NAME line was originally added for the standard
    `import roctx_recordfn` codepath, which the loader does not use.)

    We rely on CMake's default
        ${PREFIX}${TARGET_NAME}${SUFFIX}
    artifact rule with PREFIX="" to produce the tagged name from the
    target name `roctx_recordfn-${_tag}`. The matching positive
    test below pins the PREFIX="" half of that contract.
    """
    from pathlib import Path

    cmake_path = (
        Path(inject_roctx_loader.__file__).resolve().parent
        / "roctx_recordfn" / "CMakeLists.txt"
    )
    assert cmake_path.is_file(), f"expected CMakeLists.txt at {cmake_path}"
    # Strip line comments so the rationale text in the buildfile
    # (which discusses OUTPUT_NAME by name) doesn't false-positive.
    active_lines = [
        line for line in cmake_path.read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]
    active_src = "\n".join(active_lines)

    assert "OUTPUT_NAME" not in active_src, (
        "CMakeLists.txt must not set OUTPUT_NAME on the roctx_recordfn "
        "target -- doing so strips the tag from the artifact filename, "
        "which makes the loader's tag-keyed probes (prebuilt, "
        "cmake-build, jit-cache) all miss. See the file-level comment "
        "in CMakeLists.txt for the full rationale."
    )


def test_cmake_buildfile_strips_lib_prefix():
    """Counterpart: the buildfile MUST set PREFIX=\"\" so the artifact
    is `roctx_recordfn-${tag}.so` (matching what the loader probes
    for), not the CMake default `libroctx_recordfn-${tag}.so`. Like
    the OUTPUT_NAME ban above, this is one half of a contract; the
    artifact name has to be EXACTLY the target name with .so."""
    from pathlib import Path
    import re

    cmake_path = (
        Path(inject_roctx_loader.__file__).resolve().parent
        / "roctx_recordfn" / "CMakeLists.txt"
    )
    active_lines = [
        line for line in cmake_path.read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]
    active_src = "\n".join(active_lines)

    # Accept either PREFIX "" or PREFIX="" (CMake set_target_properties
    # uses space-separated key/value pairs). The regex is intentionally
    # narrow to avoid matching a comment that mentions PREFIX in prose.
    assert re.search(r'PREFIX\s+""', active_src), (
        "CMakeLists.txt must set PREFIX \"\" on the roctx_recordfn "
        "target so the artifact is named `roctx_recordfn-<tag>.so` "
        "rather than CMake's default `libroctx_recordfn-<tag>.so`. "
        "The loader's tag-keyed probes look for the un-prefixed name."
    )


def test_loader_and_cmake_agree_on_artifact_filename_shape():
    """End-to-end contract: the filename the loader's cmake tier looks
    for under the build directory's prebuilt/ MUST be exactly what
    CMakeLists.txt produces.

    Both sides reference the same shape:
        roctx_recordfn-${tag}.so
    where the tag is the loader's compute_tag(). This test
    re-derives that shape from the loader side and asserts it
    matches what the cmake-tier expected-output line constructs,
    catching any future drift where one side rotates and the other
    doesn't.
    """
    import inspect
    from pathlib import Path

    # The loader-side expected-output line lives in _try_cmake_build:
    #     produced = build_dir / "prebuilt" / f"roctx_recordfn-{tag}.so"
    # We don't want to invoke _try_cmake_build (it would spawn cmake);
    # we just inspect its source for the literal expectation. This is
    # fragile to refactors but exactly the kind of bug we want pinned
    # -- if someone changes the filename shape on one side and not
    # the other, the test fails and the message points at the right
    # commit.
    src = inspect.getsource(inject_roctx_loader._try_cmake_build)
    assert 'f"roctx_recordfn-{tag}.so"' in src, (
        "inject_roctx_loader._try_cmake_build no longer references "
        "the literal `roctx_recordfn-{tag}.so` filename shape. If "
        "this name shape moved (e.g. into a module-level constant), "
        "update this test to compare against the new source of "
        "truth. The corresponding cmake-side contract is enforced "
        "by test_cmake_buildfile_does_not_override_output_name and "
        "test_cmake_buildfile_strips_lib_prefix."
    )


def test_roctx_recordfn_source_uses_narrow_includes():
    """Counterpart to the umbrella-header ban: positively pin the
    narrow includes that replace it. Without this, a future refactor
    could pass the negative test by deleting <torch/extension.h>
    while also accidentally dropping <pybind11/pybind11.h>, leaving
    the source uncompilable for the opposite reason."""
    from pathlib import Path

    cpp_path = (
        Path(inject_roctx_loader.__file__).resolve().parent
        / "roctx_recordfn" / "roctx_recordfn.cpp"
    )
    src = cpp_path.read_text()

    required = (
        # ATen RecordFunction API.
        "#include <ATen/record_function.h>",
        # c10 ThreadLocalDebugInfo for the autograd-worker chain.
        "#include <c10/util/ThreadLocalDebugInfo.h>",
        # pybind11 module surface (replaces <torch/extension.h>).
        "#include <pybind11/pybind11.h>",
        # STL casters needed for std::vector<std::string> return from
        # stop_capture(); without this pybind11 has no registered
        # caster and the module-init fails at import time.
        "#include <pybind11/stl.h>",
    )
    for directive in required:
        assert directive in src, (
            f"roctx_recordfn.cpp must include {directive} -- it is "
            f"part of the narrow-include set that replaced "
            f"<torch/extension.h>. See the file-level comment in "
            f"roctx_recordfn.cpp for the full include rationale."
        )


def test_loader_source_never_recommends_installing_ninja():
    """rocprof-compute MUST NOT depend on or recommend ninja, per the
    Profile Mode Dependency Policy. This is the static audit: scan
    the loader's own source for any phrasing that would push the
    user toward installing ninja. The word ``ninja`` itself is
    allowed (we have to NAME it to explain its absence), but action
    verbs aimed at adding it are not.
    """
    import inspect as _stdlib_inspect

    src = _stdlib_inspect.getsource(inject_roctx_loader).lower()
    forbidden = (
        "pip install ninja",
        "apt install ninja",
        "apt-get install ninja",
        "install ninja",
        "add ninja to requirements",
        "ninja>=",
        "ninja==",
    )
    for token in forbidden:
        assert token not in src, (
            f"loader source contains {token!r}; this violates the "
            f"Profile Mode Dependency Policy (CONTRIBUTING.md). "
            f"Recovery messaging must direct users at the prebuilt "
            f".so path, never at expanding the dependency surface."
        )


def test_explain_cppext_failure_never_recommends_installing_ninja():
    """rocprof-compute's Profile Mode Dependency Policy excludes
    ninja from requirements. Recovery hints in user-visible logs
    MUST direct the user at the cmake tier or the prebuilt path,
    never at installing ninja. This test pins that contract -- the
    hint text is the only thing the user can act on, so a regression
    here would expand the tool's effective dependency surface."""
    samples = [
        RuntimeError("Ninja is required to load C++ extensions"),
        RuntimeError("ninja: command not found"),
        RuntimeError("Could not find ninja on PATH"),
    ]
    for err in samples:
        reason, hint = inject_roctx_loader._explain_cppext_failure(err)
        assert "ninja" in reason.lower(), (
            f"ninja-flavoured failure must be classified as such: {reason!r}"
        )
        forbidden = ("install ninja", "pip install ninja", "apt install ninja")
        joined = (reason + " " + hint).lower()
        for token in forbidden:
            assert token not in joined, (
                f"recovery hint must not recommend installing ninja "
                f"(found {token!r} in: {hint!r})"
            )
        # ninja-flavoured cppext failures should steer the user at
        # either the cmake build tier (3a, which does not need ninja)
        # or the prebuilt path; both are non-ninja recoveries.
        assert "cmake" in hint.lower() or "prebuilt" in hint.lower(), (
            f"ninja-class failure must steer the user at the cmake "
            f"tier or prebuilt path, saw hint: {hint!r}"
        )


def test_explain_cppext_failure_classifies_compiler_and_header_cases():
    """Non-ninja errors should still classify into actionable buckets
    so the diagnostic line names the actual missing prerequisite."""
    cases = [
        (RuntimeError("g++: command not found"), "compiler"),
        (RuntimeError("clang: not found"), "compiler"),
        (RuntimeError("fatal error: torch/extension.h: No such file"), "libtorch"),
    ]
    for err, expected_keyword in cases:
        reason, hint = inject_roctx_loader._explain_cppext_failure(err)
        assert expected_keyword in reason.lower(), (
            f"{err!r}: expected reason to mention {expected_keyword!r}, "
            f"got {reason!r}"
        )
        # Every classified hint should still mention prebuilt as a
        # fallback path that doesn't require fixing the environment.
        assert "prebuilt" in hint.lower(), (
            f"{err!r}: hint should mention prebuilt fallback: {hint!r}"
        )


def test_jit_compile_viable_true_when_use_ninja_in_signature(monkeypatch):
    """Older PyTorch (< 2.9) still exposes use_ninja=False, which
    routes through the distutils backend -- viable without ninja."""
    class FakeCppExt:
        @staticmethod
        def load(name, sources, use_ninja=False, **kwargs):
            pass
    assert inject_roctx_loader._jit_compile_viable(FakeCppExt) is True


def test_jit_compile_viable_falls_back_to_path_probe(monkeypatch):
    """PyTorch >= 2.9 removed use_ninja from the signature. With no
    ninja on PATH the JIT tier is non-viable (and we MUST NOT
    install ninja to make it viable -- the prebuilt path is the
    recovery)."""
    class FakeCppExt:
        @staticmethod
        def load(name, sources, **kwargs):
            pass

    import shutil as _shutil
    monkeypatch.setattr(_shutil, "which", lambda _exe: None)
    assert inject_roctx_loader._jit_compile_viable(FakeCppExt) is False

    # Same fake cpp_ext, ninja-on-PATH host: viable, because we
    # *consume* ninja if it's already there, we just don't depend on
    # it being there.
    monkeypatch.setattr(_shutil, "which", lambda exe: "/usr/bin/ninja")
    assert inject_roctx_loader._jit_compile_viable(FakeCppExt) is True


def test_jit_failure_marker_round_trip(monkeypatch, tmp_path):
    """record -> previous reads back the recorded reason. The marker
    is what lets sibling processes in a PMC sweep skip the second
    (and third, and 13th) doomed cpp_extension.load() attempt."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    tag = "py3.12_torch2.9_abi1_src000000000000"

    assert inject_roctx_loader._previous_jit_failure(tag) is None
    inject_roctx_loader._record_jit_failure(tag, RuntimeError("ninja missing"))
    recorded = inject_roctx_loader._previous_jit_failure(tag)
    assert recorded is not None
    assert "ninja missing" in recorded
    assert "RuntimeError" in recorded


def test_jit_failure_marker_cleared_on_demand(monkeypatch, tmp_path):
    """_clear_jit_failure() must remove the marker (used by the
    REBUILD env-var path and by the success branch of _try_jit_build).
    Idempotent: clearing a non-existent marker must not raise."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    tag = "py3.12_torch2.9_abi1_src000000000000"

    inject_roctx_loader._record_jit_failure(tag, RuntimeError("x"))
    assert inject_roctx_loader._previous_jit_failure(tag) is not None
    inject_roctx_loader._clear_jit_failure(tag)
    assert inject_roctx_loader._previous_jit_failure(tag) is None
    # No-op on already-cleared marker.
    inject_roctx_loader._clear_jit_failure(tag)


def test_rebuild_env_var_clears_failure_marker(monkeypatch, tmp_path):
    """ROCPROFCOMPUTE_REBUILD_ROCTX=1 is the user explicitly asking
    to retry. A stale failure marker (e.g. from a previous run before
    the operator dropped a prebuilt .so) must NOT veto that retry."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv(inject_roctx_loader._REBUILD_ENV_VAR, "1")

    inject_roctx_loader._record_jit_failure(_FAKE_TAG, RuntimeError("stale failure"))
    assert inject_roctx_loader._previous_jit_failure(_FAKE_TAG) is not None

    sentinel = object()
    monkeypatch.setattr(
        inject_roctx_loader, "_try_prebuilt",
        lambda _t: pytest.fail("prebuilt must be skipped under REBUILD"),
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_cached",
        lambda _t: pytest.fail("cached must be skipped under REBUILD"),
    )
    # The REBUILD path walks both build tiers in order. We let the
    # cmake tier "fail" (return None without recording, since the
    # negative-cache contract for this test concerns the PRE-EXISTING
    # marker that REBUILD must clear, not a new one) and assert that
    # control then reaches the cpp_extension tier which returns the
    # sentinel.
    monkeypatch.setattr(
        inject_roctx_loader, "_try_cmake_build",
        lambda _t: None,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_build",
        lambda _t: sentinel,
    )

    result = inject_roctx_loader.load()
    assert result is sentinel
    assert inject_roctx_loader._previous_jit_failure(_FAKE_TAG) is None, (
        "REBUILD env var must clear the negative cache so the forced "
        "rebuild path actually runs"
    )


def test_install_cached_so_is_a_noop_when_src_missing(tmp_path):
    """If the JIT build dir doesn't contain the expected .so (compile
    bailed before linking, build_directory mis-pointed, ...) the cache
    must remain untouched. Otherwise a partial state would replace a
    previously-good cached .so with nothing."""
    src = tmp_path / "build" / "does_not_exist.so"
    cached = tmp_path / "cache" / "roctx_recordfn-tag.so"
    cached.parent.mkdir()
    cached.write_bytes(b"good content")

    inject_roctx_loader._install_cached_so(src, cached)
    assert cached.read_bytes() == b"good content", (
        "missing src must leave cached .so untouched"
    )


# Synthetic tag for tests that exercise load()'s routing logic. Using
# a stubbed compute_tag keeps these tests torch-independent: load()'s
# tag computation is exercised by test_compute_tag_* above, so the
# routing tests don't need to drag a torch import into the test
# environment to validate the env-var / fallthrough behaviour.
_FAKE_TAG = "py3.12_torch2.9_abi1_src000000000000"


def test_rebuild_env_var_skips_prebuilt_and_cache(monkeypatch):
    """ROCPROFCOMPUTE_REBUILD_ROCTX=1 must route directly to the
    build tiers and skip both the prebuilt and JIT-cached paths.
    This is the escape hatch for staleness vectors the fingerprint
    cannot see (compiler upgrade, ROCm symlink retarget, ...).

    Build-tier order under REBUILD: cmake first, cpp_extension as
    fallback. Mirroring the default path's ordering keeps a
    forced-rebuild from accidentally selecting a different tier than
    a fresh install would have, which would otherwise be confusing
    when REBUILD is used to reproduce a user's symptom.
    """
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    calls = []
    monkeypatch.setattr(
        inject_roctx_loader, "_try_prebuilt",
        lambda tag: calls.append(("prebuilt", tag)) or None,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_cached",
        lambda tag: calls.append(("cached", tag)) or None,
    )
    sentinel = object()
    # cmake tier succeeds; cpp_extension must NOT be reached.
    monkeypatch.setattr(
        inject_roctx_loader, "_try_cmake_build",
        lambda tag: calls.append(("cmake_build", tag)) or sentinel,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_build",
        lambda tag: calls.append(("jit_build", tag)) or pytest.fail(
            "cpp_extension tier must not be reached when cmake succeeds",
        ),
    )
    monkeypatch.setenv(inject_roctx_loader._REBUILD_ENV_VAR, "1")

    result = inject_roctx_loader.load()
    assert result is sentinel
    assert [c[0] for c in calls] == ["cmake_build"], (
        f"expected only _try_cmake_build to fire under the rebuild "
        f"env var (cmake succeeded), saw {calls!r}"
    )
    assert calls[0][1] == _FAKE_TAG, "tag must propagate to the build step"


def test_rebuild_env_var_falls_through_to_cppext_when_cmake_fails(monkeypatch):
    """Under REBUILD, if the cmake tier returns None (cmake missing,
    configure failed, etc.), control must fall through to the
    cpp_extension tier. Otherwise hosts with ninja-but-no-cmake
    would have no working forced-rebuild path."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.setattr(inject_roctx_loader, "_try_prebuilt", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_cached", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_cmake_build", lambda _t: None)
    sentinel = object()
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_build", lambda _t: sentinel)
    monkeypatch.setenv(inject_roctx_loader._REBUILD_ENV_VAR, "1")
    assert inject_roctx_loader.load() is sentinel


def test_rebuild_env_var_returns_none_when_build_fails(monkeypatch):
    """If BOTH build tiers fail under the rebuild env var the loader
    must return None (caller drops to the Python tier). It must NOT
    fall back to prebuilt / cached -- that would defeat the override."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.setattr(
        inject_roctx_loader, "_try_prebuilt", lambda _t: pytest.fail(
            "_try_prebuilt called despite rebuild env var",
        ),
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_cached", lambda _t: pytest.fail(
            "_try_jit_cached called despite rebuild env var",
        ),
    )
    monkeypatch.setattr(inject_roctx_loader, "_try_cmake_build", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_build", lambda _t: None)
    monkeypatch.setenv(inject_roctx_loader._REBUILD_ENV_VAR, "1")
    assert inject_roctx_loader.load() is None


def test_default_load_path_still_tries_prebuilt_first(monkeypatch):
    """Without the rebuild env var, prebuilt short-circuits before
    cached / cmake_build / jit_build are even consulted. This locks
    the ordering against accidental rewiring."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    calls = []
    sentinel = object()
    monkeypatch.setattr(
        inject_roctx_loader, "_try_prebuilt",
        lambda tag: calls.append("prebuilt") or sentinel,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_cached",
        lambda tag: calls.append("cached") or None,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_cmake_build",
        lambda tag: calls.append("cmake_build") or None,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_build",
        lambda tag: calls.append("jit_build") or None,
    )
    assert inject_roctx_loader.load() is sentinel
    assert calls == ["prebuilt"], (
        f"expected prebuilt to short-circuit before cached/cmake/jit; "
        f"saw {calls!r}"
    )


def test_default_load_path_walks_all_four_tiers_in_order(monkeypatch):
    """When prebuilt and cached both miss, the loader must try the
    cmake tier BEFORE the cpp_extension tier. This is the central
    contract of the cmake tier: it exists to be the primary
    cold-start path on PyTorch >= 2.9 ninja-less hosts. A future
    refactor that puts cpp_extension first would silently regress
    those hosts to the Python tier even with cmake available.
    """
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    calls = []
    monkeypatch.setattr(
        inject_roctx_loader, "_try_prebuilt",
        lambda tag: calls.append("prebuilt") or None,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_cached",
        lambda tag: calls.append("cached") or None,
    )
    sentinel = object()
    monkeypatch.setattr(
        inject_roctx_loader, "_try_cmake_build",
        lambda tag: calls.append("cmake_build") or sentinel,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_build",
        lambda tag: calls.append("jit_build") or pytest.fail(
            "cpp_extension tier must not be reached when cmake succeeds",
        ),
    )
    assert inject_roctx_loader.load() is sentinel
    assert calls == ["prebuilt", "cached", "cmake_build"], (
        f"expected order prebuilt -> cached -> cmake_build, saw {calls!r}"
    )


def test_default_load_path_falls_through_to_cppext_when_cmake_misses(monkeypatch):
    """Hosts with ninja-but-no-cmake (rare but real: older PyTorch on
    a host that pulled ninja for unrelated reasons) need the
    cpp_extension tier as a fallback. This locks that fall-through."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    monkeypatch.setattr(inject_roctx_loader, "_try_prebuilt", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_cached", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_cmake_build", lambda _t: None)
    sentinel = object()
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_build", lambda _t: sentinel)
    assert inject_roctx_loader.load() is sentinel


def test_no_prebuilt_returns_none_for_unknown_tag(tmp_path, monkeypatch):
    """Empty / mismatched prebuilt dir -> None, no exception."""
    fake_dir = tmp_path / "prebuilt"
    fake_dir.mkdir()
    # Decoy with a non-matching tag.
    (fake_dir / "roctx_recordfn-py9.99_torchUNRELATED_abi1.so").write_bytes(b"")
    monkeypatch.setattr(inject_roctx_loader, "_PREBUILT_DIR", fake_dir)
    assert inject_roctx_loader._try_prebuilt("py3.10_torch2.9_abi1") is None


def test_jit_cache_dir_is_creatable(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    d = inject_roctx_loader._jit_cache_dir()
    assert d.exists() and d.is_dir()
    inject_roctx_loader._jit_cache_dir()  # idempotent


def test_load_does_not_raise_when_torch_missing(monkeypatch):
    """torch missing -> None, no exception."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: None)
    assert inject_roctx_loader.load() is None


def test_load_returns_module_or_none_no_raise():
    """load() never raises. Sanity-check the module API when available."""
    mod = inject_roctx_loader.load()
    if mod is not None:
        for sym in ("install", "uninstall", "is_installed",
                    "push_user_scope", "pop_user_scope", "dump_stats"):
            assert hasattr(mod, sym), f"loaded module is missing {sym}"


def test_python_fallback_path_is_silent_about_so(monkeypatch):
    """Stub the loader and re-import inject_roctx: using_c_tier() is
    False, dump_recordfn_stats() is None, push/pop still works."""
    # inject_roctx.py exits the process if torch isn't importable
    # (see inject_roctx.py:~94). On hosts without torch the test is
    # genuinely not runnable; convert to a clean skip rather than a
    # SystemExit traceback.
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch not importable; utils.inject_roctx module-load exits")
    monkeypatch.setattr(inject_roctx_loader, "load", lambda **kw: None)
    # Reset module state so subsequent tests start clean.
    if "utils.inject_roctx" in sys.modules:
        del sys.modules["utils.inject_roctx"]
    inject_roctx = importlib.import_module("utils.inject_roctx")
    try:
        assert inject_roctx.using_c_tier() is False
        assert inject_roctx.dump_recordfn_stats() is None
        inject_roctx._push_scope("py.tier.test", "#1@test:1")
        inject_roctx._pop_scope()
    finally:
        sys.modules.pop("utils.inject_roctx", None)


def test_python_fallback_uses_python_dispatch_sentinel(monkeypatch):
    """When the frame walker finds no user frame, the Python tier returns
    the 'python.dispatch:0' sentinel. The label is intentionally distinct
    from the C++ tier's aten:0 / autograd.bwd:0 / ... labels so analyzers
    can tell which tier produced the marker."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch not importable; utils.inject_roctx module-load exits")
    monkeypatch.setattr(inject_roctx_loader, "load", lambda **kw: None)
    if "utils.inject_roctx" in sys.modules:
        del sys.modules["utils.inject_roctx"]
    inject_roctx = importlib.import_module("utils.inject_roctx")
    try:
        # Force the walker to exit without finding a frame: no frame ->
        # while-loop never enters -> sentinel returned directly.
        monkeypatch.setattr("inspect.currentframe", lambda: None)
        assert inject_roctx.resolve_user_caller_location() == "python.dispatch:0"
        # Defensive: legacy literal must not survive in the module source.
        import inspect as _stdlib_inspect
        src = _stdlib_inspect.getsource(inject_roctx)
        assert "dispatcher:0" not in src, (
            "legacy 'dispatcher:0' sentinel still present in inject_roctx.py"
        )
    finally:
        sys.modules.pop("utils.inject_roctx", None)


def test_import_does_not_apply_global_patches(monkeypatch):
    """Plain ``import utils.inject_roctx`` (no __main__) must not mutate
    process-global PyTorch state. The structural patches now live behind
    install_global_wraps() and are invoked from __main__ only."""
    monkeypatch.setattr(inject_roctx_loader, "load", lambda **kw: None)
    if "utils.inject_roctx" in sys.modules:
        del sys.modules["utils.inject_roctx"]

    try:
        import torch  # noqa: F401
    except Exception:
        pytest.skip("torch not importable")

    # Snapshot a few process-global callables we are known to patch.
    import torch as _torch
    pre = {
        "compile": getattr(_torch, "compile", None),
    }

    inject_roctx = importlib.import_module("utils.inject_roctx")
    try:
        post = {
            "compile": getattr(_torch, "compile", None),
        }
        # install_global_wraps() must exist and be a no-op until called.
        assert hasattr(inject_roctx, "install_global_wraps")
        # No global patch applied on plain import.
        assert post["compile"] is pre["compile"], (
            "import-time side effect: torch.compile was replaced by "
            "patch_compile_callable() without entering __main__"
        )
    finally:
        sys.modules.pop("utils.inject_roctx", None)


# -----------------------------------------------------------------------------
# cmake build tier (3a) -- unit tests for _try_cmake_build and its helpers.
#
# These tests are torch-independent: they stub _SO_SOURCE / _SO_BUILDFILE /
# _PREBUILT_DIR via monkeypatch and intercept subprocess.run / shutil.which
# so a host without cmake, without torch, or without ROCm still exercises
# the code paths.
# -----------------------------------------------------------------------------


class _StubCompleted:
    """Minimal subprocess.CompletedProcess stand-in for monkeypatching
    subprocess.run. Carries returncode and (text-mode) stderr, which
    is all _try_cmake_build inspects."""

    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _set_so_inputs_present(monkeypatch, tmp_path):
    """Point the loader at synthetic source files so _try_cmake_build's
    "sources missing" early return doesn't fire. The files don't need
    valid C++; the cmake invocation itself is mocked."""
    src_dir = tmp_path / "roctx_recordfn"
    src_dir.mkdir(parents=True, exist_ok=True)
    cpp = src_dir / "roctx_recordfn.cpp"
    cml = src_dir / "CMakeLists.txt"
    cpp.write_text("// stub\n")
    cml.write_text("# stub\n")
    monkeypatch.setattr(inject_roctx_loader, "_SO_SOURCE_DIR", src_dir)
    monkeypatch.setattr(inject_roctx_loader, "_SO_SOURCE", cpp)
    monkeypatch.setattr(inject_roctx_loader, "_SO_BUILDFILE", cml)
    return src_dir


def test_cmake_executable_honors_env_var_then_falls_back(monkeypatch):
    """_cmake_executable is the single seam between the loader and the
    cmake binary on disk: tests mock it instead of polluting PATH."""
    seen = []

    def fake_which(name):
        seen.append(name)
        return f"/fake/bin/{name}"

    monkeypatch.setattr(inject_roctx_loader.shutil, "which", fake_which)
    monkeypatch.setenv("CMAKE", "my-custom-cmake")
    assert inject_roctx_loader._cmake_executable() == "/fake/bin/my-custom-cmake"
    assert seen[-1] == "my-custom-cmake"

    monkeypatch.delenv("CMAKE", raising=False)
    assert inject_roctx_loader._cmake_executable() == "/fake/bin/cmake"
    assert seen[-1] == "cmake"


def test_try_cmake_build_skips_when_sources_missing(monkeypatch, tmp_path):
    """If the C++ source or CMakeLists.txt isn't on disk (e.g. a pip
    wheel ships only prebuilts and strips the source dir), the cmake
    tier must short-circuit cleanly without invoking cmake."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(
        inject_roctx_loader, "_SO_SOURCE", tmp_path / "nonexistent.cpp",
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_SO_BUILDFILE", tmp_path / "nonexistent.txt",
    )

    def fail_subprocess(*_a, **_k):
        pytest.fail("subprocess.run must not be called when sources are missing")

    monkeypatch.setattr(inject_roctx_loader.subprocess, "run", fail_subprocess)
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None


def test_try_cmake_build_skips_when_cmake_not_on_path(monkeypatch, tmp_path):
    """No cmake on PATH is a clean fall-through to the cpp_extension
    tier (or to Python if that also fails). It must NOT write a
    failure marker -- absence-of-cmake is not a build failure that
    needs to veto the cpp_extension tier."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(inject_roctx_loader, "_cmake_executable", lambda: None)

    def fail_subprocess(*_a, **_k):
        pytest.fail("subprocess.run must not be called when cmake is absent")

    monkeypatch.setattr(inject_roctx_loader.subprocess, "run", fail_subprocess)
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None
    assert inject_roctx_loader._previous_jit_failure(_FAKE_TAG) is None, (
        "cmake-not-on-PATH must NOT veto the cpp_extension tier via "
        "the shared negative cache"
    )


def test_try_cmake_build_short_circuits_on_prior_failure(monkeypatch, tmp_path):
    """A negative-cache marker (recorded by either build tier) must
    veto _try_cmake_build before any cmake subprocess fires."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )
    inject_roctx_loader._record_jit_failure(
        _FAKE_TAG, RuntimeError("earlier failure"),
        reason=inject_roctx_loader._CPPEXT_TIER_NAME,
    )

    def fail_subprocess(*_a, **_k):
        pytest.fail("subprocess.run must not fire when marker is present")

    monkeypatch.setattr(inject_roctx_loader.subprocess, "run", fail_subprocess)
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None


def test_try_cmake_build_passes_runtime_python_to_cmake(monkeypatch, tmp_path):
    """The CMakeLists.txt computes its own tag from TORCH_TRACE_PYTHON;
    if that doesn't match sys.executable the produced .so would land
    at a different filename than the loader resolves and the cmake
    tier would be silently invisible. Lock the invariant."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )

    invocations = []

    def fake_run(argv, **_kw):
        invocations.append(list(argv))
        # Configure call succeeds; build call also succeeds. The .so
        # produced check (separate from subprocess.run) handles
        # cleanup below.
        return _StubCompleted(returncode=0)

    monkeypatch.setattr(inject_roctx_loader.subprocess, "run", fake_run)
    # Build call's expected .so path -- create it so the post-build
    # existence check passes and we get to the import step.
    cache_dir = inject_roctx_loader._jit_cache_dir()
    build_dir = cache_dir / f"cmake-build-{_FAKE_TAG}"
    produced = build_dir / "prebuilt" / f"roctx_recordfn-{_FAKE_TAG}.so"
    produced.parent.mkdir(parents=True, exist_ok=True)
    produced.write_bytes(b"stub-so")
    monkeypatch.setattr(
        inject_roctx_loader, "_import_module_from_path",
        lambda _n, _p: object(),
    )

    inject_roctx_loader._try_cmake_build(_FAKE_TAG)

    assert len(invocations) == 2, (
        f"expected exactly two cmake invocations (configure + build), "
        f"saw {invocations!r}"
    )
    configure_argv = invocations[0]
    assert "-DTORCH_TRACE_PREBUILT=ON" in configure_argv, (
        f"configure must turn the prebuilt target ON, saw {configure_argv!r}"
    )
    runtime_python_flag = f"-DTORCH_TRACE_PYTHON={sys.executable}"
    assert runtime_python_flag in configure_argv, (
        f"configure must pin TORCH_TRACE_PYTHON to sys.executable so "
        f"the cmake-side tag matches the loader's compute_tag, saw "
        f"{configure_argv!r}"
    )
    build_argv = invocations[1]
    assert build_argv[1] == "--build", (
        f"second invocation must be `cmake --build`, saw {build_argv!r}"
    )


def test_try_cmake_build_records_failure_marker_on_configure_failure(monkeypatch, tmp_path):
    """A non-zero cmake configure exit code must record a tag-scoped
    marker tagged with the cmake-build discriminator so the cppext
    tier sees and respects it on the next call."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )

    def fake_run(argv, **_kw):
        return _StubCompleted(
            returncode=1,
            stderr="CMake Error: Could not find Torch (missing: TORCH_DIR)\n",
        )

    monkeypatch.setattr(inject_roctx_loader.subprocess, "run", fake_run)
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None
    marker = inject_roctx_loader._previous_jit_failure(_FAKE_TAG)
    assert marker is not None
    assert inject_roctx_loader._CMAKE_TIER_NAME in marker, (
        f"marker must record which tier failed; saw {marker!r}"
    )
    assert "Could not find Torch" in marker, (
        f"marker must preserve stderr tail for post-mortem; saw {marker!r}"
    )


def test_try_cmake_build_records_failure_marker_on_build_failure(monkeypatch, tmp_path):
    """Configure succeeded but the build step (compile/link) failed.
    Same marker contract as the configure-failure case."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )

    call_count = [0]

    def fake_run(argv, **_kw):
        call_count[0] += 1
        if call_count[0] == 1:  # configure
            return _StubCompleted(returncode=0)
        # build
        return _StubCompleted(
            returncode=2,
            stderr="error: undefined reference to `roctxRangePushA'\n",
        )

    monkeypatch.setattr(inject_roctx_loader.subprocess, "run", fake_run)
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None
    marker = inject_roctx_loader._previous_jit_failure(_FAKE_TAG)
    assert marker is not None
    assert inject_roctx_loader._CMAKE_TIER_NAME in marker
    assert "undefined reference" in marker


def test_try_cmake_build_records_failure_marker_when_so_missing(monkeypatch, tmp_path):
    """Both cmake steps reported success but the expected .so isn't
    where the CMakeLists.txt promised to put it (e.g. the tag in the
    install rule drifted out of sync with the loader's compute_tag).
    Treat this as a failure so subsequent processes don't repeat
    a doomed build."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )
    monkeypatch.setattr(
        inject_roctx_loader.subprocess, "run",
        lambda *a, **k: _StubCompleted(returncode=0),
    )
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None
    marker = inject_roctx_loader._previous_jit_failure(_FAKE_TAG)
    assert marker is not None
    assert inject_roctx_loader._CMAKE_TIER_NAME in marker
    assert ".so missing" in marker or "missing" in marker


def test_try_cmake_build_cleans_build_dir_on_success(monkeypatch, tmp_path):
    """On success the build dir is no longer useful (the .so is now
    in the cache). Per-tag cells multiply over time -- leaving them
    behind would eventually waste hundreds of MB of disk."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )
    monkeypatch.setattr(
        inject_roctx_loader.subprocess, "run",
        lambda *a, **k: _StubCompleted(returncode=0),
    )

    cache_dir = inject_roctx_loader._jit_cache_dir()
    build_dir = cache_dir / f"cmake-build-{_FAKE_TAG}"
    produced = build_dir / "prebuilt" / f"roctx_recordfn-{_FAKE_TAG}.so"
    produced.parent.mkdir(parents=True, exist_ok=True)
    produced.write_bytes(b"stub-so")
    leftover = build_dir / "CMakeFiles"
    leftover.mkdir(exist_ok=True)
    (leftover / "stale.o").write_bytes(b"x")

    monkeypatch.setattr(
        inject_roctx_loader, "_import_module_from_path",
        lambda _n, _p: object(),
    )

    result = inject_roctx_loader._try_cmake_build(_FAKE_TAG)
    assert result is not None
    assert not build_dir.exists(), (
        "build dir must be removed on success to bound cache disk usage"
    )
    cached_so = cache_dir / f"roctx_recordfn-{_FAKE_TAG}.so"
    assert cached_so.exists() and cached_so.read_bytes() == b"stub-so", (
        "produced .so must have been copied to the cache before cleanup"
    )


def test_try_cmake_build_keeps_build_dir_on_failure(monkeypatch, tmp_path):
    """On failure we WANT the build dir preserved so the user can
    cd into it and inspect CMakeFiles/CMakeOutput.log, the failed
    object files, etc. Removing it would destroy the only evidence."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )
    monkeypatch.setattr(
        inject_roctx_loader.subprocess, "run",
        lambda *a, **k: _StubCompleted(returncode=1, stderr="boom\n"),
    )

    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None
    build_dir = inject_roctx_loader._jit_cache_dir() / f"cmake-build-{_FAKE_TAG}"
    assert build_dir.exists(), (
        "build dir must survive a failure so the operator can "
        "post-mortem CMakeOutput.log"
    )


def test_explain_cmake_failure_classifies_torch_not_found():
    reason, hint = inject_roctx_loader._explain_cmake_failure(
        "configure",
        RuntimeError("rc=1"),
        "CMake Error: Could not find Torch (missing: TORCH_DIR)\n",
    )
    assert "libtorch" in reason.lower()
    assert "torch" in hint.lower()


def test_explain_cmake_failure_classifies_roctx_not_found():
    reason, hint = inject_roctx_loader._explain_cmake_failure(
        "configure",
        RuntimeError("rc=1"),
        "find_library failed: rocprofiler-sdk-roctx not found\n",
    )
    assert "roctx" in reason.lower() or "rocprofiler-sdk-roctx" in reason.lower()
    assert "rocm_path" in hint.lower() or "/opt/rocm" in hint.lower()


def test_explain_cmake_failure_classifies_missing_cxx_compiler():
    reason, hint = inject_roctx_loader._explain_cmake_failure(
        "configure",
        RuntimeError("rc=1"),
        "No CMAKE_CXX_COMPILER could be found.\n",
    )
    assert "compiler" in reason.lower()
    assert "g++" in hint.lower() or "clang" in hint.lower()


def test_explain_cmake_failure_never_recommends_installing_ninja():
    """cmake-tier hints, like cppext-tier hints, must never recommend
    installing ninja. The whole point of the cmake tier is to be the
    no-ninja path."""
    samples = [
        (RuntimeError("rc=1"), "CMake Error: ninja not found"),
        (RuntimeError("rc=1"), "Could not find Torch"),
        (RuntimeError("rc=1"), ""),
    ]
    for err, stderr in samples:
        reason, hint = inject_roctx_loader._explain_cmake_failure(
            "configure", err, stderr,
        )
        forbidden = ("install ninja", "pip install ninja", "apt install ninja")
        joined = (reason + " " + hint).lower()
        for token in forbidden:
            assert token not in joined, (
                f"cmake-tier hint must not recommend installing ninja "
                f"(found {token!r} in: {hint!r})"
            )


# -----------------------------------------------------------------------------
# Diagnostic accumulator + loaded_tier API (consume_diagnostics).
#
# These tests pin the contract relied on by src/utils/inject_roctx.py:
# load() resets the accumulator at entry, every _safe_log call tees into
# it, and consume_diagnostics() drains the trail PLUS reports which tier
# (if any) won. Without this contract the "Python-only injector"
# user-facing WARNING in inject_roctx.py cannot embed the WHY -- which
# is the entire point of folding the trail into a single WARNING vs.
# emitting per-tier diagnostics at WARNING level (which would multiply
# noise by the PMC pass count on multi-sweep workloads).
# -----------------------------------------------------------------------------


def test_loaded_tier_records_successful_step(monkeypatch):
    """When a tier returns non-None, loaded_tier() reports its name.

    The TIER_* string constants are the public token names; tests and
    the coverage assertion key off them, so they're pinned here against
    accidental rewrites.
    """
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    sentinel = object()
    monkeypatch.setattr(inject_roctx_loader, "_try_prebuilt", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_cached", lambda _t: None)
    monkeypatch.setattr(
        inject_roctx_loader, "_try_cmake_build", lambda _t: sentinel,
    )
    monkeypatch.setattr(
        inject_roctx_loader, "_try_jit_build", lambda _t: pytest.fail(
            "cppext tier must not run when cmake succeeds",
        ),
    )
    assert inject_roctx_loader.load() is sentinel
    assert inject_roctx_loader.loaded_tier() == inject_roctx_loader.TIER_CMAKE_BUILD
    assert inject_roctx_loader.TIER_CMAKE_BUILD in inject_roctx_loader.C_TIER_NAMES


def test_loaded_tier_is_none_when_all_tiers_miss(monkeypatch):
    """Every tier returned None -> caller drops to the Python injector.
    loaded_tier() reflects that with None so inject_roctx.py can branch
    on a single state variable instead of cross-checking a tier name."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    for name in ("_try_prebuilt", "_try_jit_cached", "_try_cmake_build", "_try_jit_build"):
        monkeypatch.setattr(inject_roctx_loader, name, lambda _t: None)
    assert inject_roctx_loader.load() is None
    assert inject_roctx_loader.loaded_tier() is None


def test_load_resets_diagnostics_on_entry(monkeypatch):
    """Stale diagnostics from a prior load() must not bleed into the
    next call's trail. Otherwise consume_diagnostics() would return a
    superset that includes lines from a previous (possibly succeeded)
    invocation and inject_roctx.py would warn about failures that no
    longer apply."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    inject_roctx_loader._LAST_LOAD_DIAGNOSTICS.clear()
    inject_roctx_loader._LAST_LOAD_DIAGNOSTICS.append(("log", "STALE LINE"))

    monkeypatch.setattr(
        inject_roctx_loader, "_try_prebuilt", lambda _t: object(),
    )
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_cached", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_cmake_build", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_build", lambda _t: None)

    inject_roctx_loader.load()
    _tier, diagnostics = inject_roctx_loader.consume_diagnostics()
    for level, msg in diagnostics:
        assert "STALE LINE" not in msg, (
            f"pre-existing diagnostic leaked across load() boundary: "
            f"({level}, {msg!r})"
        )


def test_safe_log_tees_into_accumulator(monkeypatch):
    """Every _safe_log call must append to _LAST_LOAD_DIAGNOSTICS.

    This is the structural guarantee that consume_diagnostics() sees
    the full per-tier trail, not just the lines that happened to
    survive an INFO-vs-WARNING level filter on the logger side."""
    inject_roctx_loader._LAST_LOAD_DIAGNOSTICS.clear()
    inject_roctx_loader._safe_log("log", "tier A skipped")
    inject_roctx_loader._safe_log("warning", "tier B failed")
    inject_roctx_loader._safe_log("log", "final fallback engaged")

    captured = list(inject_roctx_loader._LAST_LOAD_DIAGNOSTICS)
    assert [lvl for lvl, _ in captured] == ["log", "warning", "log"]
    assert [msg for _, msg in captured] == [
        "tier A skipped", "tier B failed", "final fallback engaged",
    ]


def test_consume_diagnostics_drains_and_returns_tier(monkeypatch):
    """consume_diagnostics() returns (tier, trail) and clears the
    trail buffer. The tier value persists (loaded_tier() still works
    afterwards) because it's a single scalar, not a trail; only the
    list is drained."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    monkeypatch.setattr(inject_roctx_loader, "_try_prebuilt", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_cached", lambda _t: None)
    monkeypatch.setattr(
        inject_roctx_loader, "_try_cmake_build", lambda _t: object(),
    )
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_build", lambda _t: None)

    inject_roctx_loader.load()
    tier, trail = inject_roctx_loader.consume_diagnostics()
    assert tier == inject_roctx_loader.TIER_CMAKE_BUILD
    # Trail may be empty here (the _try_* stubs don't log) -- the
    # contract is that drain is one-way, not that the trail is non-empty.
    assert isinstance(trail, list)

    tier2, trail2 = inject_roctx_loader.consume_diagnostics()
    assert tier2 == tier, "tier scalar must persist across drains"
    assert trail2 == [], (
        "consume_diagnostics() must drain the trail; second call should "
        "see no leftover lines"
    )


def test_consume_diagnostics_returns_python_tier_failure_trail(monkeypatch):
    """When every tier misses, the trail returned by
    consume_diagnostics() should include the loader's terminal
    fallback line so inject_roctx.py's user-facing WARNING can embed
    it. This is the headline value: without this trail, the user sees
    only "Python-only injector" with no clue why."""
    monkeypatch.setattr(inject_roctx_loader, "compute_tag", lambda: _FAKE_TAG)
    monkeypatch.delenv(inject_roctx_loader._REBUILD_ENV_VAR, raising=False)
    monkeypatch.setattr(inject_roctx_loader, "_try_prebuilt", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_cached", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_cmake_build", lambda _t: None)
    monkeypatch.setattr(inject_roctx_loader, "_try_jit_build", lambda _t: None)

    inject_roctx_loader.load()
    tier, trail = inject_roctx_loader.consume_diagnostics()
    assert tier is None
    joined = " ".join(msg for _, msg in trail).lower()
    assert "python-only injector" in joined or "no roctx_recordfn" in joined, (
        f"terminal-fallback line missing from consumed trail: "
        f"{[(lvl, msg) for lvl, msg in trail]!r}"
    )


def test_format_load_diagnostic_trail_handles_empty():
    """Empty trail -> empty string. inject_roctx.py uses the falsiness
    of the returned string to decide whether to add a "Loader trail:"
    block to its WARNING."""
    assert inject_roctx_loader.format_load_diagnostic_trail([]) == ""


def test_format_load_diagnostic_trail_caps_lines():
    """Pathological diagnostic bursts must not flood the wrapping
    WARNING. The cap keeps the user's eyes on the last few lines,
    which are the ones nearest the failure."""
    trail = [("log", f"line {i}") for i in range(100)]
    rendered = inject_roctx_loader.format_load_diagnostic_trail(
        trail, max_lines=12,
    )
    lines = rendered.splitlines()
    assert len(lines) == 12, (
        f"expected max_lines=12 to cap output, saw {len(lines)} lines"
    )
    assert "line 99" in rendered, "must keep the trailing (latest) lines"
    assert "line 0" not in rendered, "must drop the leading (oldest) lines"


def test_format_load_diagnostic_trail_includes_level_per_line():
    """Each rendered line must carry its level. A renderer that drops
    the level makes it impossible to tell a tier-skipped INFO from a
    tier-failed WARNING in a folded WARNING block, which defeats the
    purpose of the trail."""
    trail = [
        ("log", "skipped tier A"),
        ("warning", "tier B failed"),
    ]
    rendered = inject_roctx_loader.format_load_diagnostic_trail(trail)
    assert "[log]" in rendered
    assert "[warning]" in rendered
    assert "skipped tier A" in rendered
    assert "tier B failed" in rendered


def test_cmake_failure_marker_vetoes_subsequent_cppext_attempt(monkeypatch, tmp_path):
    """The two build tiers share a single tag-scoped marker. A cmake
    failure must block the cpp_extension tier on the next call --
    otherwise the per-PMC-pass noise we collapse via the marker
    would reappear (each pass would re-attempt cppext)."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _set_so_inputs_present(monkeypatch, tmp_path)
    monkeypatch.setattr(
        inject_roctx_loader, "_cmake_executable", lambda: "/fake/cmake",
    )
    monkeypatch.setattr(
        inject_roctx_loader.subprocess, "run",
        lambda *a, **k: _StubCompleted(returncode=1, stderr="boom\n"),
    )

    # First call: cmake fails, marker dropped.
    assert inject_roctx_loader._try_cmake_build(_FAKE_TAG) is None
    assert inject_roctx_loader._previous_jit_failure(_FAKE_TAG) is not None

    # Second call to the CPP-EXT tier must short-circuit on the
    # cmake-recorded marker without ever importing cpp_extension.
    cppext_import_attempts = []
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def watching_import(name, *a, **kw):
        if "cpp_extension" in name:
            cppext_import_attempts.append(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(
        "builtins.__import__", watching_import,
    )
    assert inject_roctx_loader._try_jit_build(_FAKE_TAG) is None
    assert cppext_import_attempts == [], (
        f"cpp_extension import must not be attempted when the shared "
        f"marker already records a failure; saw {cppext_import_attempts!r}"
    )
