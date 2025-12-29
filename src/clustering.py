"""
K-Means clustering implementation for country data analysis.
"""

import numpy as np
from typing import Tuple, Optional


class KMeansClusterer:
    """
    K-Means clustering algorithm implementation.
    
    Attributes:
        n_clusters: Number of clusters
        max_iterations: Maximum iterations for convergence
        random_state: Random seed for reproducibility
        cluster_centers: Final cluster centroids
        labels: Cluster assignments for each data point
    """
    
    def __init__(
        self,
        n_clusters: int = 3,
        max_iterations: int = 1000,
        random_state: Optional[int] = None,
        tolerance: float = 1e-12
    ):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.random_state = random_state
        self.tolerance = tolerance
        self.cluster_centers = None
        self.labels = None
        self.n_iterations = 0
        
    def _calculate_squared_distances(
        self,
        X: np.ndarray,
        centroids: np.ndarray
    ) -> np.ndarray:
        """
        Calculate squared Euclidean distances between data points and centroids.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            centroids: Centroid matrix of shape (n_clusters, n_features)
            
        Returns:
            Squared distance matrix of shape (n_samples, n_clusters)
        """
        sq_dist = (
            (-2 * X.dot(centroids.T) + 
             np.sum(np.multiply(centroids, centroids), axis=1).T).T + 
            np.sum(np.multiply(X, X), axis=1)
        ).T
        return sq_dist
    
    def _assign_clusters(self, sq_distances: np.ndarray) -> np.ndarray:
        """
        Assign each data point to the nearest cluster.
        
        Args:
            sq_distances: Squared distance matrix of shape (n_samples, n_clusters)
            
        Returns:
            Binary assignment matrix of shape (n_samples, n_clusters)
        """
        cluster_indices = np.argmin(sq_distances, axis=1)
        assignments = np.eye(sq_distances.shape[1])[cluster_indices]
        return assignments
    
    def _update_centroids(
        self,
        X: np.ndarray,
        assignments: np.ndarray
    ) -> np.ndarray:
        """
        Recalculate cluster centroids based on current assignments.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            assignments: Binary assignment matrix of shape (n_samples, n_clusters)
            
        Returns:
            Updated centroids of shape (n_clusters, n_features)
        """
        centroids = (
            np.divide(X.T.dot(assignments), np.sum(assignments, axis=0))
        ).T
        return centroids
    
    def fit(self, X: np.ndarray) -> 'KMeansClusterer':
        """
        Fit K-Means clustering to the data.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            
        Returns:
            self: Fitted clusterer instance
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
            
        n_samples, n_features = X.shape
        
        # Initialize centroids by randomly selecting data points
        rand_indices = np.random.permutation(n_samples)
        centroids = X[rand_indices[:self.n_clusters], :]
        
        # Iterative optimization
        for iteration in range(self.max_iterations):
            sq_distances = self._calculate_squared_distances(X, centroids)
            assignments = self._assign_clusters(sq_distances)
            centroids_old = centroids.copy()
            centroids = self._update_centroids(X, assignments)
            
            # Check convergence
            if np.sum(np.abs(centroids_old - centroids)) < self.tolerance:
                self.n_iterations = iteration + 1
                break
        
        self.cluster_centers = centroids
        self.labels = np.argmax(assignments, axis=1)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster assignments for new data.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            
        Returns:
            Cluster labels of shape (n_samples,)
        """
        if self.cluster_centers is None:
            raise ValueError("Model must be fitted before prediction")
            
        sq_distances = self._calculate_squared_distances(X, self.cluster_centers)
        return np.argmin(sq_distances, axis=1)
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and return cluster assignments.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            
        Returns:
            Cluster labels of shape (n_samples,)
        """
        self.fit(X)
        return self.labels
    
    def get_cluster_assignment_matrix(self) -> np.ndarray:
        """
        Get binary cluster assignment matrix.
        
        Returns:
            Binary matrix of shape (n_samples, n_clusters)
        """
        if self.labels is None:
            raise ValueError("Model must be fitted first")
            
        return np.eye(self.n_clusters)[self.labels]
