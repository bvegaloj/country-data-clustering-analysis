"""
PCA (Principal Component Analysis) implementation for dimensionality reduction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA as SklearnPCA
from typing import Optional, Tuple


class PCAAnalyzer:
    """
    Principal Component Analysis for dimensionality reduction.
    
    Attributes:
        n_components: Number of principal components to compute
        pca_model: Fitted sklearn PCA model
        transformed_data: Data projected onto principal components
        explained_variance_ratio: Proportion of variance explained by each component
    """
    
    def __init__(self, n_components: Optional[int] = None):
        self.n_components = n_components
        self.pca_model = None
        self.transformed_data = None
        self.explained_variance_ratio = None
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit PCA and transform the data.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            
        Returns:
            Transformed data of shape (n_samples, n_components)
        """
        self.pca_model = SklearnPCA(n_components=self.n_components)
        self.transformed_data = self.pca_model.fit_transform(X)
        self.explained_variance_ratio = self.pca_model.explained_variance_ratio_
        return self.transformed_data
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform new data using fitted PCA model.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            
        Returns:
            Transformed data
        """
        if self.pca_model is None:
            raise ValueError("PCA model must be fitted first")
            
        return self.pca_model.transform(X)
    
    def get_explained_variance_cumsum(self) -> np.ndarray:
        """
        Get cumulative explained variance.
        
        Returns:
            Cumulative sum of explained variance ratios
        """
        if self.explained_variance_ratio is None:
            raise ValueError("PCA model must be fitted first")
            
        return np.cumsum(self.explained_variance_ratio)
    
    def plot_scree(
        self,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot scree plot showing explained variance by component.
        
        Args:
            figsize: Figure size tuple
            save_path: Optional path to save the plot
        """
        if self.explained_variance_ratio is None:
            raise ValueError("PCA model must be fitted first")
            
        plt.figure(figsize=figsize)
        pc_values = np.arange(len(self.explained_variance_ratio)) + 1
        
        plt.plot(
            pc_values,
            self.explained_variance_ratio,
            'ro-',
            linewidth=2,
            markersize=8
        )
        plt.title('Scree Plot - Explained Variance by Component', fontsize=14)
        plt.xlabel('Principal Component', fontsize=12)
        plt.ylabel('Proportion of Variance Explained', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(pc_values)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_cumulative_variance(
        self,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot cumulative explained variance.
        
        Args:
            figsize: Figure size tuple
            save_path: Optional path to save the plot
        """
        if self.explained_variance_ratio is None:
            raise ValueError("PCA model must be fitted first")
            
        plt.figure(figsize=figsize)
        pc_values = np.arange(len(self.explained_variance_ratio)) + 1
        cumsum = self.get_explained_variance_cumsum()
        
        plt.plot(pc_values, cumsum, 'bo-', linewidth=2, markersize=8)
        plt.axhline(y=0.9, color='r', linestyle='--', label='90% Variance')
        plt.title('Cumulative Explained Variance', fontsize=14)
        plt.xlabel('Number of Components', fontsize=12)
        plt.ylabel('Cumulative Variance Explained', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.xticks(pc_values)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_component_loadings(self, feature_names: list) -> pd.DataFrame:
        """
        Get principal component loadings for interpretation.
        
        Args:
            feature_names: List of original feature names
            
        Returns:
            DataFrame with component loadings
        """
        if self.pca_model is None:
            raise ValueError("PCA model must be fitted first")
            
        loadings = pd.DataFrame(
            self.pca_model.components_.T,
            columns=[f'PC{i+1}' for i in range(self.pca_model.n_components_)],
            index=feature_names
        )
        return loadings
    
    def recommend_n_components(self, variance_threshold: float = 0.9) -> int:
        """
        Recommend number of components based on variance threshold.
        
        Args:
            variance_threshold: Minimum cumulative variance to retain
            
        Returns:
            Recommended number of components
        """
        if self.explained_variance_ratio is None:
            raise ValueError("PCA model must be fitted first")
            
        cumsum = self.get_explained_variance_cumsum()
        n_components = np.argmax(cumsum >= variance_threshold) + 1
        return n_components
