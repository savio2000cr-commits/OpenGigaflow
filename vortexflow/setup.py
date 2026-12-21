import sys

from setuptools import Extension, setup


# Apple clang has no -fopenmp; brew's libomp needs -Xpreprocessor -fopenmp -lomp there
openmp_compile_args = ["-Xpreprocessor", "-fopenmp"] if sys.platform == "darwin" else ["-fopenmp"]
openmp_link_args = ["-lomp"] if sys.platform == "darwin" else ["-fopenmp"]

setup(
    name="vortexflow",
    version="0.1.0",
    packages=["vortexflow"],
    package_dir={"vortexflow": "."},
    ext_modules=[
        Extension(
            "vortexflow._engine",
            sources=["engine/binding.c"],
            include_dirs=["engine"],
            extra_compile_args=["-O3", "-Wall", "-Wextra", "-Werror", "-std=c11", *openmp_compile_args],
            extra_link_args=openmp_link_args,
        )
    ],
)
