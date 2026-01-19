#!/usr/bin/env python3
"""
Setup script for Legal Document Clustering package
"""

from setuptools import setup, find_packages
import os

# Read the contents of README file
this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

# Read version from __init__.py
with open(os.path.join(this_directory, '__init__.py'), encoding='utf-8') as f:
    for line in f:
        if line.startswith('__version__'):
            version = line.split('=')[1].strip().strip('"').strip("'")
            break

setup(
    name="legal-doc-clustering",
    version=version,
    author="Deepak Bastola, Woohyeok Choi",
    author_email="dxbastola@salisbury.edu",
    description="Modular implementation of Hybrid Topic-Semantic Labeling and Graph Embeddings for Unsupervised Legal Document Clustering",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/deepbas/clustgraph",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy==1.26.4",
        "pandas>=1.5.0",
        "scikit-learn>=1.2.0",
        "nltk>=3.8",
        "spacy>=3.5.0",
        "top2vec>=1.0.36",
        "sentence-transformers>=2.2.0",
        "node2vec>=0.5.0",
        "networkx>=3.1",
        "umap-learn>=0.5.1",
        "hdbscan>=0.8.27",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "scipy>=1.10.0",
        "gensim>=4.3.0",
        "datasets>=2.10.0",
        "requests>=2.28.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "gpu": [
            "torch>=2.0.0",
            "torch-geometric>=2.3.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "legal-doc-clustering=main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
