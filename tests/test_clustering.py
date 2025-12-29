"""
Unit tests for KMeansClusterer class.
"""

import pytest
import numpy as np
from src.clustering import KMeansClusterer


class TestKMeansClusterer:
    
    def test_initialization(self):
        """Test KMeansClusterer initialization."""
        kmeans = KMeansClusterer(n_clusters=3, max_iterations=500)
        assert kmeans.n_clusters == 3
        assert kmeans.max_iterations == 500
        
    def test_fit_simple_data(self):
        """Test fitting on simple synthetic data."""
        # Create simple 2-cluster data
        np.random.seed(42)
        cluster1 = np.random.randn(20, 2) + [0, 0]
        cluster2 = np.random.randn(20, 2) + [5, 5]
        X = np.vstack([cluster1, cluster2])
        
        kmeans = KMeansClusterer(n_clusters=2, random_state=42)
        kmeans.fit(X)
        
        assert kmeans.cluster_centers is not None
        assert kmeans.labels is not None
        assert len(kmeans.labels) == 40
        
    def test_predict(self):
        """Test prediction on new data."""
        np.random.seed(42)
        X_train = np.random.randn(30, 2)
        X_test = np.random.randn(10, 2)
        
        kmeans = KMeansClusterer(n_clusters=3, random_state=42)
        kmeans.fit(X_train)
        labels = kmeans.predict(X_test)
        
        assert len(labels) == 10
        assert all(0 <= label < 3 for label in labels)
        
    def test_fit_predict(self):
        """Test fit_predict method."""
        np.random.seed(42)
        X = np.random.randn(30, 2)
        
        kmeans = KMeansClusterer(n_clusters=3, random_state=42)
        labels = kmeans.fit_predict(X)
        
        assert len(labels) == 30
        assert len(np.unique(labels)) <= 3
