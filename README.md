# Country Data Clustering Analysis

Unsupervised learning analysis of 167 countries using K-Means clustering and PCA on socioeconomic indicators.

## Overview

This project clusters countries based on 9 socioeconomic features (GDP, health, education, mortality, etc.) using custom K-Means implementation and Principal Component Analysis. It demonstrates the critical impact of feature scaling and dimensionality reduction on clustering results.

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/country_clustering_analysis.ipynb
```

## How to Run

### Option 1: Interactive Notebook (Recommended)

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/country_clustering_analysis.ipynb

# Execute cells sequentially to see the complete analysis
```

The notebook includes:
- Data loading and exploration
- K-Means clustering (unscaled vs scaled)
- Interactive world maps
- PCA dimensionality reduction
- Comparative analysis with Adjusted Rand Index

### Option 2: Programmatic Usage

```python
import sys
sys.path.append('src')

from preprocessing import DataPreprocessor
from clustering import KMeansClusterer
from visualization import ClusterVisualizer

# Load data
preprocessor = DataPreprocessor()
preprocessor.load_data('data/Country-data.csv')
features, countries, _ = preprocessor.extract_features()
scaled_features = preprocessor.standardize_features()

# Cluster
kmeans = KMeansClusterer(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(scaled_features)
print(f"Converged in {kmeans.n_iterations} iterations")

# Visualize
visualizer = ClusterVisualizer()
visualizer.create_world_map(
    cluster_labels=labels,
    country_names=countries,
    countries_mapping_file='data/countries_ab.csv',
    output_file='outputs/world_map.svg'
)
```

### Option 3: Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
country-data-clustering-analysis/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt              # Python dependencies
├── setup.py                      # Package installation configuration
├── data/
│   ├── Country-data.csv          # Main dataset (167 countries, 9 features)
│   └── countries_ab.csv          # Country to ISO code mappings
├── src/
│   ├── __init__.py
│   ├── clustering.py             # K-Means implementation
│   ├── preprocessing.py          # Data loading and standardization
│   ├── pca.py                    # Principal Component Analysis
│   └── visualization.py          # Plots and world maps
├── tests/
│   ├── __init__.py
│   ├── test_clustering.py        # K-Means unit tests
│   └── test_preprocessing.py     # Preprocessing unit tests
├── notebooks/
│   └── country_clustering_analysis.ipynb  # Main analysis workflow
└── outputs/
    ├── cluster_sizes_*.png       # Cluster distribution plots
    ├── cluster_scatter_matrix.png
    ├── cluster_distributions.png
    ├── scree_plot.png            # PCA variance plots
    ├── cumulative_variance.png
    └── world_map_*.svg           # Interactive world maps
```

## Key Findings

- **167 countries** clustered into 3 development tiers: underdeveloped (45), developing (86), developed (36)
- **Feature scaling is critical**: Without scaling, economic indicators dominate (ARI 0.292 agreement)
- **PCA efficiency**: 5 components retain 94.53% variance, perfectly matching full clustering (ARI 1.000)
- **Fast convergence**: All methods converge in 12-18 iterations

## Dataset

9 socioeconomic indicators per country: child mortality, exports, health spending, imports, income, inflation, life expectancy, fertility rate, GDP per capita.

**Source**: [Kaggle - Unsupervised Learning on Country Data](https://www.kaggle.com/code/maryamnoroozi68/unsupervised-learning-on-country-data)

## Technical Decisions

### Algorithm Implementation
- **Custom K-Means**: Built from scratch using NumPy for educational transparency and full control over convergence criteria
- **Scikit-learn PCA**: Used established implementation for reliability and performance
- **Convergence criterion**: Centroid shift < 1e-4 with max 300 iterations

### Architecture Choices
- **Modular design**: Separate classes for preprocessing, clustering, PCA, and visualization enable reusability and testing
- **Type hints**: All public methods include type annotations for better IDE support and documentation
- **No external ML libraries for clustering**: Demonstrates understanding of core algorithms

### Data Preprocessing
- **Z-score standardization**: Chosen over min-max scaling to preserve outlier information and handle features with different distributions
- **No imputation needed**: Dataset is complete (verified in preprocessing step)

### Visualization Strategy
- **pygal world maps**: Interactive SVG maps with hover tooltips for country identification
- **Matplotlib/Seaborn**: Static plots for distributions and scatter matrices
- **Color consistency**: Same cluster colors across all visualizations

### Testing Approach
- **Unit tests**: Cover core functionality (clustering convergence, preprocessing transformations)
- **Integration via notebook**: Full pipeline validation with real data
- **No mocking**: Tests use actual small datasets for authentic behavior verification

### Performance Considerations
- **NumPy vectorization**: All distance calculations use matrix operations
- **PCA for scalability**: Reduces 9 features to 5 while retaining 94.53% variance
- **Lazy evaluation**: Visualizations only generated on explicit method calls

## License

Apache 2.0
