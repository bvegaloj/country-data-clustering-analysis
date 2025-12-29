"""
Unit tests for DataPreprocessor class.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
from src.preprocessing import DataPreprocessor


class TestDataPreprocessor:
    
    def test_initialization(self):
        """Test DataPreprocessor initialization."""
        preprocessor = DataPreprocessor()
        assert preprocessor.data is None
        assert preprocessor.features is None
        
    def test_load_data(self):
        """Test loading data from CSV."""
        # Create temporary CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('country,feature1,feature2\n')
            f.write('A,1.0,2.0\n')
            f.write('B,3.0,4.0\n')
            temp_path = f.name
            
        try:
            preprocessor = DataPreprocessor()
            df = preprocessor.load_data(temp_path)
            
            assert df is not None
            assert len(df) == 2
            assert 'country' in df.columns
        finally:
            Path(temp_path).unlink()
            
    def test_extract_features(self):
        """Test feature extraction."""
        data = pd.DataFrame({
            'country': ['A', 'B', 'C'],
            'feature1': [1.0, 2.0, 3.0],
            'feature2': [4.0, 5.0, 6.0]
        })
        
        preprocessor = DataPreprocessor()
        preprocessor.data = data
        features, countries, names = preprocessor.extract_features()
        
        assert features.shape == (3, 2)
        assert len(countries) == 3
        assert names == ['feature1', 'feature2']
        
    def test_standardize_features(self):
        """Test feature standardization."""
        features = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        
        preprocessor = DataPreprocessor()
        preprocessor.features = features
        preprocessor.feature_names = ['f1', 'f2']
        
        scaled = preprocessor.standardize_features()
        
        # Check mean is approximately 0 and std is approximately 1
        assert np.allclose(np.mean(scaled, axis=0), 0, atol=1e-10)
        assert np.allclose(np.std(scaled, axis=0), 1, atol=1e-10)
