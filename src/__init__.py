"""
Country Data Clustering Analysis

A modular framework for clustering analysis of country-level socioeconomic indicators
using K-Means clustering with and without dimensionality reduction via PCA.
"""

__version__ = "1.0.0"
__author__ = "Country Data Analysis Team"

from .clustering import KMeansClusterer
from .preprocessing import DataPreprocessor
from .visualization import ClusterVisualizer
from .pca import PCAAnalyzer

__all__ = [
    "KMeansClusterer",
    "DataPreprocessor",
    "ClusterVisualizer",
    "PCAAnalyzer",
]
