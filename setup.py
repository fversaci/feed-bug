import os
import pathlib

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext as build_ext_orig


class CMakeExtension(Extension):
    def __init__(self, name):
        super().__init__(name, sources=[])


class build_ext(build_ext_orig):
    def run(self):
        # Ensure the venv Python is used by cmake
        venv = os.environ.get("VIRTUAL_ENV")
        if venv:
            os.environ["PATH"] = os.path.join(venv, "bin") + os.pathsep + os.environ["PATH"]
        for ext in self.extensions:
            self.build_cmake(ext)

    def build_cmake(self, ext):
        if not os.path.exists(self.build_temp):
            os.makedirs(self.build_temp)
        extdir = pathlib.Path(self.get_ext_fullpath(ext.name))
        cmake_args = [
            "-S", "feedbug",
            "-B", self.build_temp,
            "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=" + str(extdir.parent.absolute()),
        ]
        build_args = ["--build", self.build_temp]
        self.spawn(["cmake"] + cmake_args)
        self.spawn(["cmake"] + build_args)


setup(
    name="feedbug",
    version="0.1.0",
    description="Minimal reproducer for DALI feed_input crash",
    ext_modules=[CMakeExtension("feedbug")],
    cmdclass={"build_ext": build_ext},
    package_data={"feedbug": ["py.typed"]},
    zip_safe=False,
)