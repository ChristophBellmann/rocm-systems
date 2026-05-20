# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Two invocation modes share this file:
#
#   A. Subdirectory of the parent rocprof-compute build (the existing
#      add_subdirectory(src/utils/roctx_recordfn) call). The parent
#      project() has already established PROJECT_NAME, CXX language,
#      CMAKE_INSTALL_LIBEXECDIR, etc. We inherit them.
#
#   B. Standalone runtime invocation by inject_roctx_loader's cmake
#      tier. The loader calls `cmake -S <this dir> -B <build dir>`
#      with no parent project, so we need our own project() to make
#      PROJECT_NAME and CXX detection work. The standalone caller
#      never runs `cmake --install`, so the install(TARGETS ...)
#      block below is a no-op for it -- the loader picks the produced
#      .so out of ${CMAKE_CURRENT_BINARY_DIR}/prebuilt directly.
#
# Tag scheme is identical in both modes (uses the loader's
# _source_fingerprint), so the .so a packager bakes via mode A and
# the .so the loader builds via mode B are byte-name-identical and
# interchangeable in the runtime cache.
if(NOT PROJECT_NAME)
    cmake_minimum_required(VERSION 3.20)
    project(roctx_recordfn_runtime LANGUAGES CXX)
endif()

# OPT-IN pre-built roctx_recordfn.so for packagers with a fixed torch
# matrix (e.g. a docker image bundling rocprof-compute against a
# specific rocm-pytorch wheel). OFF by default because:
#
#   - rocprof-compute is a profiler; PyTorch is not a runtime
#     dependency of the tool as a whole, only of the --torch-trace
#     subcommand. Requiring torch at install time would pull a 2+ GB
#     wheel into every install path (distro packaging, ROCm
#     packaging, minimal CI, doc builds) for value that benefits one
#     subcommand.
#
#   - The install-time Python environment and the runtime PyTorch
#     environment are almost never the same wheel. Users routinely
#     install rocprof-compute system-wide, then activate a venv /
#     conda env / container layer with their training-stack torch
#     before running --torch-trace. A prebuilt produced against a
#     different (torch, abi) cell would never match compute_tag()
#     and would be silently invisible to the runtime loader.
#
# Default flow: rocprof-compute install never touches torch. At
# runtime, the loader resolves the .so via its JIT tiers
# (cpp_extension.load with a negative-cache marker; see
# inject_roctx_loader.py). The Python-only ROCTX tier exists as a
# clean fallback when JIT isn't viable.
#
# Opt-in flow (packagers): you have a fixed (python, torch, abi) you
# want to bake. Invoke once per cell with
#
#   cmake .. -DTORCH_TRACE_PREBUILT=ON -DTORCH_TRACE_PYTHON=<python>
#
# The build emits a .so named after the loader's _source_fingerprint()
# so the install-time filename is byte-identical to what the runtime
# resolves -- single source of truth for the tag scheme. Tag scheme:
#   roctx_recordfn-py{X}.{Y}_torch{ver}_abi{0|1}_src{12-hex}.so

option(TORCH_TRACE_PREBUILT
    "Pre-build roctx_recordfn.so against TORCH_TRACE_PYTHON's torch installation. OFF by default; opt-in for packagers with a fixed torch matrix."
    OFF
)

if(NOT TORCH_TRACE_PREBUILT)
    return()
endif()

# Opt-in path: the operator promised they have a torch-equipped
# Python and want the prebuilt produced. From here, missing torch is
# a real configuration error, not a routine condition -- if you said
# "build the prebuilt" you owe us the inputs to do it.

if(NOT TORCH_TRACE_PYTHON)
    message(FATAL_ERROR
        "TORCH_TRACE_PREBUILT=ON requires -DTORCH_TRACE_PYTHON=<python> "
        "pointing at the runtime interpreter you want to bake against. "
        "(The install-time interpreter and the runtime PyTorch env "
        "are almost never the same; pinning is mandatory.)"
    )
endif()

execute_process(
    COMMAND "${TORCH_TRACE_PYTHON}" -c "import torch"
    RESULT_VARIABLE _torch_present_rc
    OUTPUT_QUIET
    ERROR_QUIET
)
if(NOT _torch_present_rc EQUAL 0)
    message(FATAL_ERROR
        "TORCH_TRACE_PREBUILT=ON but ${TORCH_TRACE_PYTHON} cannot "
        "import torch. Either install torch into this interpreter, "
        "point TORCH_TRACE_PYTHON at one that has it, or drop the "
        "TORCH_TRACE_PREBUILT=ON flag (the runtime loader will JIT "
        "build at first --torch-trace use)."
    )
endif()

execute_process(
    COMMAND "${TORCH_TRACE_PYTHON}" -c
        "import sys,torch; \
print(sys.version_info.major); \
print(sys.version_info.minor); \
print(torch.__version__); \
print(int(torch._C._GLIBCXX_USE_CXX11_ABI)); \
import torch.utils.cpp_extension as e; \
print(';'.join(e.include_paths())); \
print(';'.join(e.library_paths()))"
    OUTPUT_VARIABLE _torch_probe
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _torch_probe_rc
)

if(NOT _torch_probe_rc EQUAL 0)
    message(FATAL_ERROR
        "TORCH_TRACE_PYTHON probe failed: ${TORCH_TRACE_PYTHON} could not "
        "report (python, torch, abi). This is a real configuration error "
        "(torch imported but the introspection script crashed); please "
        "report with the CMake log."
    )
endif()

string(REPLACE "\n" ";" _probe_list "${_torch_probe}")
list(GET _probe_list 0 _py_major)
list(GET _probe_list 1 _py_minor)
list(GET _probe_list 2 _torch_version)
list(GET _probe_list 3 _cxx11_abi)
list(GET _probe_list 4 _torch_includes)
list(GET _probe_list 5 _torch_libs)

# Compute the source-content fingerprint via the loader's own
# _source_fingerprint(). Keeping the formula in exactly one place
# means a future change to what counts as a "build input" (e.g.
# adding a private header) automatically rotates both the runtime
# resolved filename AND this install-time produced filename in lock
# step -- no risk of the two drifting and silently breaking the
# prebuilt tier.
execute_process(
    COMMAND "${TORCH_TRACE_PYTHON}" -c
        "import sys, pathlib; \
sys.path.insert(0, str(pathlib.Path('${CMAKE_CURRENT_SOURCE_DIR}/../..').resolve())); \
from utils.inject_roctx_loader import _source_fingerprint; \
print(_source_fingerprint())"
    OUTPUT_VARIABLE _src_fingerprint
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _fp_rc
)
if(NOT _fp_rc EQUAL 0)
    message(FATAL_ERROR
        "roctx_recordfn: failed to compute source fingerprint via "
        "${TORCH_TRACE_PYTHON}; cannot guarantee the prebuilt .so "
        "filename matches what the runtime loader resolves."
    )
endif()

set(_tag "py${_py_major}.${_py_minor}_torch${_torch_version}_abi${_cxx11_abi}_src${_src_fingerprint}")
set(_so_name "roctx_recordfn-${_tag}")

# Python development headers for pybind11.
find_package(Python3
    ${_py_major}.${_py_minor}
    REQUIRED
    COMPONENTS Interpreter Development.Module
)

find_library(ROCTX_LIB
    NAMES rocprofiler-sdk-roctx
    HINTS ENV ROCM_PATH /opt/rocm
    PATH_SUFFIXES lib lib64
    REQUIRED
)
find_path(ROCTX_INCLUDE_DIR
    NAMES rocprofiler-sdk-roctx/roctx.h
    HINTS ENV ROCM_PATH /opt/rocm
    PATH_SUFFIXES include
    REQUIRED
)

add_library(${_so_name} MODULE roctx_recordfn.cpp)

# pybind11 .so naming for this project: no "lib" prefix, .so suffix,
# AND keep the full tag in the filename (i.e. produce
# `roctx_recordfn-${_tag}.so`, NOT `roctx_recordfn.so`).
#
# Why preserve the tag in the filename instead of overriding
# OUTPUT_NAME to a bare "roctx_recordfn":
#
#   * The runtime loader (inject_roctx_loader.py) probes by tag
#     across all three resolution tiers -- prebuilt, JIT cache, and
#     cmake-build output. Each one looks for
#         <dir>/roctx_recordfn-${tag}.so
#     A bare `roctx_recordfn.so` is invisible to that probe and the
#     cmake build silently looks like it failed even though the .so
#     is sitting next to the build dir.
#
#   * The bare-name convention only matters for the standard
#         import roctx_recordfn
#     codepath that searches sys.path and matches by file stem.
#     We never use that -- the loader uses
#     importlib.util.spec_from_file_location("roctx_recordfn", path)
#     which passes the module name to Python explicitly. Python then
#     calls PyInit_roctx_recordfn inside the .so regardless of the
#     file stem, so a tagged filename loads cleanly.
#
#   * Including the tag in the on-disk filename is what makes
#     concurrent (python, torch, abi, src) cells coexist in the
#     same cache and prebuilt directory without collision. Drop the
#     tag and a packager who bakes two cells (e.g. py3.10 + py3.12)
#     ends up with the second one overwriting the first.
#
# We rely on CMake's default rule that the artifact filename is
# `${PREFIX}${TARGET_NAME}${SUFFIX}` for MODULE libraries, with
# PREFIX="" giving us exactly `roctx_recordfn-${_tag}.so`.
set_target_properties(${_so_name} PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/prebuilt"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(${_so_name} PRIVATE
    ${_torch_includes}
    ${ROCTX_INCLUDE_DIR}
    ${Python3_INCLUDE_DIRS}
)

# Resolve each torch shared library by full path via find_library()
# rather than relying on `-L<dir> -ltorch`-style discovery.
#
# Rationale: in earlier iterations we did
#     target_link_directories(... ${_torch_libs})
#     target_link_libraries(... torch torch_cpu torch_python c10 ...)
# which delegates lib resolution to /usr/bin/ld. That fails opaquely
# on ROCm wheels where library_paths() reports a directory that
# either does not exist or does not contain the conventionally-named
# libtorch*.so symlinks (the linker just says
#     /usr/bin/ld: cannot find -ltorch
# with no hint about WHICH directory it actually searched). Doing
# the resolution in CMake lets us:
#   * search the torch wheel's own lib dir (always next to
#     torch/__init__.py) as a fallback when library_paths() is empty
#     or stripped;
#   * fail the configure step with a clear FATAL_ERROR naming the
#     specific missing .so, so the loader's diagnostic trail surfaces
#     it instead of "ld returned 1";
#   * link by absolute path, which removes -rpath ambiguity and the
#     linker's library_dir search heuristics from the picture.
message(STATUS "roctx_recordfn: torch lib dirs reported by probe: ${_torch_libs}")

# Always fold in the wheel's own lib dir as a fallback. library_paths()
# is supposed to include it but some stripped ROCm nightlies have been
# observed to either omit it or report a sibling directory that lacks
# the libtorch*.so set; we'd rather over-search than fail opaquely.
execute_process(
    COMMAND "${TORCH_TRACE_PYTHON}" -c
        "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    OUTPUT_VARIABLE _torch_wheel_lib_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(_torch_lib_search_dirs ${_torch_libs} ${_torch_wheel_lib_dir})
list(REMOVE_DUPLICATES _torch_lib_search_dirs)
message(STATUS "roctx_recordfn: torch lib search dirs (probe + wheel fallback): ${_torch_lib_search_dirs}")

set(_torch_required_libs torch torch_cpu torch_python c10)
set(_torch_resolved_libs "")
foreach(_libname IN LISTS _torch_required_libs)
    # Per-library cache var so a later configure pass can't reuse a
    # stale find from a different torch wheel. The tag (which includes
    # the torch version + ABI + source fingerprint) makes the cache key
    # specific to this exact wheel.
    set(_cachevar "_TORCH_RESOLVED_${_libname}_${_tag}")
    find_library(${_cachevar}
        NAMES ${_libname}
        PATHS ${_torch_lib_search_dirs}
        NO_DEFAULT_PATH
    )
    if(NOT ${_cachevar})
        message(FATAL_ERROR
            "roctx_recordfn: could not find lib${_libname}.so in any of "
            "the torch lib search dirs:\n  ${_torch_lib_search_dirs}\n"
            "This is unusual -- libtorch wheels normally ship "
            "libtorch.so, libtorch_cpu.so, libtorch_python.so, and "
            "libc10.so under torch/lib/. If this is a stripped or "
            "partial wheel, the runtime loader cannot build the .so "
            "and torch_trace will fall back to the Python-only "
            "injector. Verify with: \n"
            "  ${TORCH_TRACE_PYTHON} -c \"import os, torch; "
            "p=os.path.join(os.path.dirname(torch.__file__), 'lib'); "
            "print(p, sorted(os.listdir(p)))\""
        )
    endif()
    message(STATUS "roctx_recordfn: resolved ${_libname} -> ${${_cachevar}}")
    list(APPEND _torch_resolved_libs ${${_cachevar}})
endforeach()

target_link_libraries(${_so_name} PRIVATE
    ${_torch_resolved_libs}
    ${ROCTX_LIB}
)

target_compile_definitions(${_so_name} PRIVATE
    _GLIBCXX_USE_CXX11_ABI=${_cxx11_abi}
)

target_compile_options(${_so_name} PRIVATE
    -fvisibility=hidden
    -Wno-deprecated-declarations
)

# Install under prebuilt/ next to the source; the runtime loader probes
# this directory first by tag.
install(TARGETS ${_so_name}
    LIBRARY DESTINATION
        ${CMAKE_INSTALL_LIBEXECDIR}/${PROJECT_NAME}/utils/roctx_recordfn/prebuilt
    COMPONENT main
)

message(STATUS "roctx_recordfn: pre-built target ${_so_name} configured")
