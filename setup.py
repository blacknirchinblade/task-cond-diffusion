"""
setup.py — Task-Conditioned Efficient Diffusion for Universal Image Restoration

Installs the ``taskcond_diffusion`` package in editable mode so all
sub-packages (data, models, diffusion, losses, training, evaluation, inference)
are importable without path manipulation.

Usage::

    pip install -e .
"""

from setuptools import find_packages, setup

setup(
    name="taskcond_diffusion",
    version="0.1.0",
    description=(
        "Task-Conditioned Efficient Diffusion for Universal Image Restoration. "
        "Final project — Advanced Image Processing, 2026."
    ),
    author="Ganeshi",
    python_requires=">=3.11",
    packages=find_packages(
        exclude=["notebooks", "scripts", "results", "datasets", "Reference Papers"]
    ),
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "numpy>=1.26.0",
        "omegaconf>=2.3.0",
        "hydra-core>=1.3.0",
        "einops>=0.7.0",
        "Pillow>=10.0.0",
        "rich>=13.7.0",
        "tqdm>=4.66.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
