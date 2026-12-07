"""Build only in this experiment directory, without installing a package."""
from setuptools import Extension, setup


setup(name="scnet-native-submit", version="0.0.1",
      ext_modules=[Extension("scnet_native_submit", ["scnet_native_submit.c"],
                             extra_compile_args=["-O3"], libraries=["dl"] if __import__("sys").platform.startswith("linux") else [])])
