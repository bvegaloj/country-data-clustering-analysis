"""
Data preprocessing utilities for country analysis.
"""

import pandas as pd
import numpy as np
from sklearn import preprocessing
from typing import Tuple, Optional


class DataPreprocessor:
    """
    Handles data loading and preprocessing for country-level analysis.
    
    Attributes:
        data: Original DataFrame
        features: Feature matrix (numeric values only)
        country_names: Array of country names
        feature_names: List of feature column names
        scaled_features: Standardized feature matrix
    """
    
    def __init__(self):
        self.data = None
        self.features = None
        self.country_names = None
        self.feature_names = None
        self.scaled_features = None
        self._scaler = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load country data from CSV file.
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            Loaded DataFrame
        """
        self.data = pd.read_csv(filepath)
        return self.data
    
    def extract_features(
        self,
        country_column: str = 'country'
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Extract features and country names from data.
        
        Args:
            country_column: Name of the column containing country names
            
        Returns:
            Tuple of (features, country_names, feature_names)
        """
        if self.data is None:
            raise ValueError("Data must be loaded first using load_data()")
        
        # Extract country names
        self.country_names = self.data[country_column].values
        
        # Extract numeric features
        feature_df = self.data.drop(country_column, axis=1)
        self.feature_names = feature_df.columns.tolist()
        self.features = feature_df.values.astype(float)
        
        return self.features, self.country_names, self.feature_names
    
    def standardize_features(
        self,
        features: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Standardize features using z-score normalization.
        
        Args:
            features: Feature matrix to standardize (uses self.features if None)
            
        Returns:
            Standardized feature matrix
        """
        if features is None:
            if self.features is None:
                raise ValueError("Features must be extracted first")
            features = self.features
            
        self.scaled_features = preprocessing.scale(features)
        return self.scaled_features
    
    def get_scaled_dataframe(self) -> pd.DataFrame:
        """
        Get scaled features as a DataFrame with original column names.
        
        Returns:
            DataFrame with scaled features
        """
        if self.scaled_features is None:
            raise ValueError("Features must be standardized first")
            
        return pd.DataFrame(
            self.scaled_features,
            columns=self.feature_names
        )
    
    def get_feature_statistics(self) -> pd.DataFrame:
        """
        Calculate descriptive statistics for all features.
        
        Returns:
            DataFrame with feature statistics
        """
        if self.data is None:
            raise ValueError("Data must be loaded first")
            
        return self.data.describe()
    
    def check_missing_values(self) -> pd.Series:
        """
        Check for missing values in the dataset.
        
        Returns:
            Series with count of missing values per column
        """
        if self.data is None:
            raise ValueError("Data must be loaded first")
            
        return self.data.isnull().sum()
