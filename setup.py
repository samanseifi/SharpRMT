from setuptools import setup

setup(
    name='sharprmt',
    version='0.1',
    description='Sharp-interface reference map technique for fluid-structure interaction',
    author='Saman Seifi',
    license='BSD-3-Clause',
    packages=['sharprmt'],
    python_requires='>=3.10',
    install_requires=[
        'numpy',
        'scipy',
        'matplotlib',
        'numba',
    ],
    extras_require={
        'test': ['pytest'],
    },
)
