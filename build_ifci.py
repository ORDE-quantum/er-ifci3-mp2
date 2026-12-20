from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize

ext = Extension(
    "fast_ifci",
    sources=[str(Path(__file__).resolve().parent / "fast_ifci.pyx")],
    include_dirs=[str(Path(__file__).resolve().parent)],
    language="c++",
    extra_compile_args=[
        "-O3",
        "-g0",
        "-fvisibility=hidden",
        "-std=c++20",
        "-march=native",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fassociative-math",
        "-fno-signed-zeros",
        "-freciprocal-math",
        "-fno-ipa-cp-clone",
        "-fomit-frame-pointer",
        "-momit-leaf-frame-pointer",
        "-fno-stack-protector",
        "-fno-stack-clash-protection",
        "-U_FORTIFY_SOURCE",
        "-D_FORTIFY_SOURCE=0",
    ],
    extra_link_args=["-Wl,-z,relro,-z,now"],
)

setup(
    name="fast_ifci",
    py_modules=[],
    ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}),
)
