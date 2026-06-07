from setuptools import setup, find_packages
import os

setup(
    name="wombat",
    version="1.0.0",
    description="Wombat: Post-Quantum Blind Signature from Standard Group Action Assumptions",
    long_description=open("README.md", encoding="utf-8").read() if os.path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="Wombat Implementation",
    url="https://eprint.iacr.org/2026/928",
    packages=find_packages(),
    install_requires=[
        "galois>=0.4.0",
        "numpy>=1.24.0",
        "click>=8.0.0",
    ],
    python_requires=">=3.9",
    entry_points={
        "console_scripts": [
            "wombat=wombat.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Security :: Cryptography",
    ],
)
