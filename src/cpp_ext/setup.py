"""
Build the C++ extension in place:
    cd src/cpp_ext
    python3 setup.py build_ext --inplace

This produces a greeks_hot_path*.so file importable directly from Python.
bindings.py wraps the import with a fallback so the rest of the project
still works if this hasn't been built (no C++ toolchain available, etc).
"""

from setuptools import setup, Extension
import pybind11

ext = Extension(
    "greeks_hot_path",
    sources=["greeks_hot_path.cpp"],
    include_dirs=[pybind11.get_include()],
    extra_compile_args=["-O3", "-std=c++14"],
    language="c++",
)

setup(
    name="greeks_hot_path",
    version="0.1",
    ext_modules=[ext],
)
