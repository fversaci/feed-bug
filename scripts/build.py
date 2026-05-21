#!/usr/bin/env python3
"""Build libfeedbug.so from CMake sources."""

import os
import pathlib
import shutil
import subprocess
import sys


def main() -> int:
    src_dir = pathlib.Path(__file__).parent.parent / "feedbug"
    build_dir = pathlib.Path(__file__).parent.parent / "build"
    output_dir = pathlib.Path(__file__).parent.parent

    cmake = shutil.which("cmake")
    if not cmake:
        print("error: cmake not found", file=sys.stderr)
        return 1

    # Ensure the build directory exists
    build_dir.mkdir(exist_ok=True)

    # Find Python executable in the current uv environment
    python = sys.executable

    # Query DALI paths via the uv environment's Python
    dali_include = subprocess.check_output(
        [python, "-c", "import nvidia.dali as dali; print(dali.sysconfig.get_include_dir())"],
        text=True,
    ).strip()
    dali_lib = subprocess.check_output(
        [python, "-c", "import nvidia.dali as dali; print(dali.sysconfig.get_lib_dir())"],
        text=True,
    ).strip()
    dali_cflags = subprocess.check_output(
        [python, "-c", "import nvidia.dali as dali; print(' '.join(dali.sysconfig.get_compile_flags()))"],
        text=True,
    ).strip()

    cmake_args = [
        cmake,
        "-S", str(src_dir),
        "-B", str(build_dir),
        "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=" + str(output_dir.absolute()),
        f"-DCMAKE_CXX_FLAGS={dali_cflags}",
    ]

    build_args = [cmake, "--build", str(build_dir), "--parallel"]

    # Add DALI include/lib to environment for cmake's execute_process
    env = {**os.environ, "DALI_INCLUDE_DIR": dali_include, "DALI_LIB_DIR": dali_lib}

    print("Running cmake configuration...")
    if subprocess.call(cmake_args, env=env) != 0:
        print("error: cmake configuration failed", file=sys.stderr)
        return 1

    print("Building libfeedbug.so...")
    if subprocess.call(build_args) != 0:
        print("error: build failed", file=sys.stderr)
        return 1

    dest_so = output_dir / "libfeedbug.so"
    if not dest_so.exists():
        print(f"error: {dest_so} not found after build", file=sys.stderr)
        return 1
    print(f"Created {dest_so}")
    return 0


if __name__ == "__main__":
    sys.exit(main())