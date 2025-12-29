"""
Visualization utilities for clustering analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Dict
from pathlib import Path

try:
    import pygal
    from pygal.style import Style
    from pygal_maps_world.maps import World
    PYGAL_MAPS_AVAILABLE = True
except ImportError:
    PYGAL_MAPS_AVAILABLE = False


class ClusterVisualizer:
    """
    Visualization tools for clustering results.
    
    Provides methods for creating scatter plots, world maps, and other
    visualizations to interpret clustering results.
    """
    
    def __init__(self, style: str = 'white', font_scale: float = 1.2):
        sns.set(font_scale=font_scale, style=style)
        self.default_palette = ['red', 'blue', 'green', 'orange', 'purple']
        
    def plot_clusters_2d(
        self,
        data: pd.DataFrame,
        x_feature: str,
        y_feature: str,
        cluster_column: str = 'cluster',
        title: Optional[str] = None,
        figsize: tuple = (12, 8),
        save_path: Optional[str] = None
    ) -> None:
        """
        Create 2D scatter plot of clusters.
        
        Args:
            data: DataFrame containing features and cluster assignments
            x_feature: Column name for x-axis
            y_feature: Column name for y-axis
            cluster_column: Column name containing cluster labels
            title: Plot title
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=figsize)
        
        if title is None:
            title = f'Clustering by {y_feature.title()} and {x_feature.title()}'
            
        sns.scatterplot(
            x=x_feature,
            y=y_feature,
            hue=cluster_column,
            data=data,
            palette=self.default_palette[:data[cluster_column].nunique()],
            s=100,
            alpha=0.7
        )
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel(x_feature.replace('_', ' ').title(), fontsize=12)
        plt.ylabel(y_feature.replace('_', ' ').title(), fontsize=12)
        plt.legend(title='Cluster', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_multiple_cluster_views(
        self,
        data: pd.DataFrame,
        feature_pairs: List[tuple],
        cluster_column: str = 'cluster',
        figsize: tuple = (15, 10),
        save_path: Optional[str] = None
    ) -> None:
        """
        Create multiple cluster visualization subplots.
        
        Args:
            data: DataFrame containing features and cluster assignments
            feature_pairs: List of (x_feature, y_feature) tuples
            cluster_column: Column name containing cluster labels
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        n_plots = len(feature_pairs)
        n_cols = 2
        n_rows = (n_plots + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_plots > 1 else [axes]
        
        for idx, (x_feature, y_feature) in enumerate(feature_pairs):
            sns.scatterplot(
                x=x_feature,
                y=y_feature,
                hue=cluster_column,
                data=data,
                palette=self.default_palette[:data[cluster_column].nunique()],
                s=80,
                alpha=0.7,
                ax=axes[idx]
            )
            axes[idx].set_title(
                f'{y_feature.replace("_", " ").title()} vs {x_feature.replace("_", " ").title()}',
                fontsize=11,
                fontweight='bold'
            )
            axes[idx].grid(True, alpha=0.3)
            
        # Hide unused subplots
        for idx in range(n_plots, len(axes)):
            axes[idx].axis('off')
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def create_world_map(
        self,
        cluster_labels: np.ndarray,
        country_names: np.ndarray,
        countries_mapping_file: str,
        title: str = 'Country Clusters',
        output_file: str = 'cluster_map.svg',
        custom_colors: Optional[List[str]] = None
    ) -> None:
        """
        Create an interactive world map visualization of clusters.
        
        Args:
            cluster_labels: Array of cluster assignments
            country_names: Array of country names
            countries_mapping_file: Path to CSV mapping countries to codes
            title: Map title
            output_file: Output SVG filename
            custom_colors: Optional list of hex colors for clusters
        """
        if not PYGAL_MAPS_AVAILABLE:
            print("Error: pygal world maps not available.")
            print("Please install with: pip install pygal_maps_world")
            print("Then restart the kernel.")
            return
            
        # Load country code mapping
        countries_ab = pd.read_csv(countries_mapping_file)
        country_codes = countries_ab.to_numpy()
        
        # Organize countries by cluster
        n_clusters = len(np.unique(cluster_labels))
        cluster_lists = [[] for _ in range(n_clusters)]
        
        for i, country in enumerate(country_names):
            cluster_lists[cluster_labels[i]].append(country)
        
        # Map country names to ISO codes
        cluster_codes = [[] for _ in range(n_clusters)]
        
        for i, code_row in enumerate(country_codes):
            for cluster_idx in range(n_clusters):
                if code_row[1] in cluster_lists[cluster_idx]:
                    cluster_codes[cluster_idx].append(code_row[0].lower())
        
        # Create styled map
        if custom_colors is None:
            custom_colors = ['#FF0000', '#0000FF', '#00FF00', '#000000', '#FFA500']
            
        custom_style = Style(colors=tuple(custom_colors[:n_clusters]))
        worldmap = World(style=custom_style)
        worldmap.title = title
        
        for i in range(n_clusters):
            worldmap.add(f'Cluster {i+1}', cluster_codes[i])
        
        worldmap.render_to_file(output_file)
        print(f"World map saved to {output_file}")
    
    def _create_alternative_country_visualization(
        self,
        cluster_labels: np.ndarray,
        country_names: np.ndarray,
        title: str,
        output_file: str
    ) -> None:
        """
        Create alternative visualization when pygal maps unavailable.
        """
        import matplotlib.patches as mpatches
        
        n_clusters = len(np.unique(cluster_labels))
        colors = self.default_palette[:n_clusters]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Group countries by cluster
        for cluster_idx in range(n_clusters):
            cluster_countries = country_names[cluster_labels == cluster_idx]
            y_positions = np.arange(len(cluster_countries)) + cluster_idx * (len(cluster_countries) + 2)
            
            ax.barh(
                y_positions,
                [1] * len(cluster_countries),
                color=colors[cluster_idx],
                alpha=0.7,
                label=f'Cluster {cluster_idx + 1}'
            )
            
            for i, country in enumerate(cluster_countries):
                ax.text(
                    0.5, y_positions[i], country,
                    ha='center', va='center',
                    fontsize=8
                )
        
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Countries by Cluster', fontsize=12)
        ax.set_yticks([])
        ax.legend(loc='upper right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_file.replace('.svg', '.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Alternative visualization saved to {output_file.replace('.svg', '.png')}")
        
    def plot_cluster_distributions(
        self,
        data: pd.DataFrame,
        feature_columns: List[str],
        cluster_column: str = 'cluster',
        figsize: tuple = (15, 10),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot distribution of features across clusters using box plots.
        
        Args:
            data: DataFrame containing features and cluster assignments
            feature_columns: List of feature column names to plot
            cluster_column: Column name containing cluster labels
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        n_features = len(feature_columns)
        n_cols = 3
        n_rows = (n_features + 2) // 3
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, feature in enumerate(feature_columns):
            sns.boxplot(
                x=cluster_column,
                y=feature,
                data=data,
                palette=self.default_palette[:data[cluster_column].nunique()],
                ax=axes[idx]
            )
            axes[idx].set_title(
                feature.replace('_', ' ').title(),
                fontsize=11,
                fontweight='bold'
            )
            axes[idx].set_xlabel('Cluster', fontsize=10)
            
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_cluster_sizes(
        self,
        cluster_labels: np.ndarray,
        figsize: tuple = (10, 6),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot bar chart showing cluster sizes.
        
        Args:
            cluster_labels: Array of cluster assignments
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        unique, counts = np.unique(cluster_labels, return_counts=True)
        
        plt.figure(figsize=figsize)
        plt.bar(
            unique + 1,
            counts,
            color=self.default_palette[:len(unique)],
            alpha=0.7,
            edgecolor='black'
        )
        plt.title('Cluster Sizes', fontsize=14, fontweight='bold')
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Number of Countries', fontsize=12)
        plt.xticks(unique + 1)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, count in enumerate(counts):
            plt.text(i + 1, count + 0.5, str(count), ha='center', fontsize=11)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
