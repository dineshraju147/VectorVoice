"""
Exploratory Data Analysis (EDA) for SKU Segmentation Results

This script performs comprehensive EDA on the segmented items including:
- Segment counts and distributions
- Visualizations with charts and plots
- Analysis by category, department, store, and state
- Distribution analysis of sparsity and CV² metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Define file paths
INPUT_FILE = 'item_segmentation.csv'
OUTPUT_DIR = Path('eda_output')
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load the segmented data."""
    print("Loading segmented data...")
    df = pd.read_csv(INPUT_FILE)
    print(f"✓ Loaded {len(df):,} rows")
    return df


def print_summary_statistics(df):
    """Print comprehensive summary statistics."""
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"\nTotal SKUs analyzed: {len(df):,}")
    
    print("\n--- Segment Distribution ---")
    segment_counts = df['segment'].value_counts()
    segment_pct = df['segment'].value_counts(normalize=True) * 100
    
    for segment in segment_counts.index:
        print(f"{segment:25s}: {segment_counts[segment]:6,} ({segment_pct[segment]:5.2f}%)")
    
    print("\n--- Metric Statistics by Segment ---")
    for segment in df['segment'].unique():
        segment_data = df[df['segment'] == segment]
        print(f"\n{segment}:")
        print(f"  Sparsity - Mean: {segment_data['sparsity'].mean():.4f}, "
              f"Median: {segment_data['sparsity'].median():.4f}, "
              f"Std: {segment_data['sparsity'].std():.4f}")
        print(f"  CV² - Mean: {segment_data['cv_squared'].mean():.4f}, "
              f"Median: {segment_data['cv_squared'].median():.4f}, "
              f"Std: {segment_data['cv_squared'].std():.4f}")
    
    print("\n--- Overall Metric Statistics ---")
    print(f"Sparsity - Mean: {df['sparsity'].mean():.4f}, "
          f"Median: {df['sparsity'].median():.4f}, "
          f"Min: {df['sparsity'].min():.4f}, "
          f"Max: {df['sparsity'].max():.4f}")
    print(f"CV² - Mean: {df['cv_squared'].mean():.4f}, "
          f"Median: {df['cv_squared'].median():.4f}, "
          f"Min: {df['cv_squared'].min():.4f}, "
          f"Max: {df['cv_squared'].max():.4f}")


def plot_segment_counts(df):
    """Create bar chart and pie chart of segment counts."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar chart
    segment_counts = df['segment'].value_counts()
    colors = sns.color_palette("Set2", len(segment_counts))
    
    axes[0].bar(segment_counts.index, segment_counts.values, color=colors)
    axes[0].set_title('Segment Counts', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Segment', fontsize=12)
    axes[0].set_ylabel('Number of SKUs', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for i, (segment, count) in enumerate(segment_counts.items()):
        axes[0].text(i, count, f'{count:,}', ha='center', va='bottom', fontweight='bold')
    
    # Pie chart
    axes[1].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90, textprops={'fontsize': 11})
    axes[1].set_title('Segment Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'segment_counts.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved segment counts plot to {OUTPUT_DIR / 'segment_counts.png'}")
    plt.close()


def plot_metric_distributions(df):
    """Create distribution plots for sparsity and CV² by segment."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Sparsity distribution by segment
    for segment in df['segment'].unique():
        segment_data = df[df['segment'] == segment]
        axes[0, 0].hist(segment_data['sparsity'], bins=50, alpha=0.6, 
                       label=segment, density=True)
    axes[0, 0].set_title('Sparsity Distribution by Segment', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Sparsity', fontsize=12)
    axes[0, 0].set_ylabel('Density', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].axvline(x=0.30, color='red', linestyle='--', linewidth=2, label='Threshold (0.30)')
    axes[0, 0].legend()
    
    # CV² distribution by segment
    for segment in df['segment'].unique():
        segment_data = df[df['segment'] == segment]
        axes[0, 1].hist(segment_data['cv_squared'], bins=50, alpha=0.6, 
                       label=segment, density=True)
    axes[0, 1].set_title('CV² Distribution by Segment', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('CV²', fontsize=12)
    axes[0, 1].set_ylabel('Density', fontsize=12)
    axes[0, 1].legend()
    axes[0, 1].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Threshold (0.5)')
    axes[0, 1].legend()
    
    # Box plots for sparsity by segment
    sns.boxplot(data=df, x='segment', y='sparsity', ax=axes[1, 0])
    axes[1, 0].set_title('Sparsity by Segment (Box Plot)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Segment', fontsize=12)
    axes[1, 0].set_ylabel('Sparsity', fontsize=12)
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].axhline(y=0.30, color='red', linestyle='--', linewidth=2, label='Threshold (0.30)')
    axes[1, 0].legend()
    
    # Box plots for CV² by segment
    sns.boxplot(data=df, x='segment', y='cv_squared', ax=axes[1, 1])
    axes[1, 1].set_title('CV² by Segment (Box Plot)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Segment', fontsize=12)
    axes[1, 1].set_ylabel('CV²', fontsize=12)
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Threshold (0.5)')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'metric_distributions.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved metric distributions plot to {OUTPUT_DIR / 'metric_distributions.png'}")
    plt.close()


def plot_scatter_segmentation(df):
    """Create scatter plot of sparsity vs CV² colored by segment."""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Sample data if too large for better visualization
    if len(df) > 10000:
        sample_df = df.sample(n=10000, random_state=42)
        print(f"  (Sampling 10,000 points for visualization)")
    else:
        sample_df = df
    
    # Create scatter plot with different colors for each segment
    segments = df['segment'].unique()
    colors = sns.color_palette("Set2", len(segments))
    
    for i, segment in enumerate(segments):
        segment_data = sample_df[sample_df['segment'] == segment]
        ax.scatter(segment_data['sparsity'], segment_data['cv_squared'], 
                  alpha=0.5, s=20, label=segment, color=colors[i])
    
    # Add threshold lines
    ax.axvline(x=0.30, color='red', linestyle='--', linewidth=2, label='Sparsity Threshold (0.30)')
    ax.axhline(y=0.5, color='blue', linestyle='--', linewidth=2, label='CV² Threshold (0.5)')
    
    # Add quadrant labels
    ax.text(0.15, 0.25, 'Dense-Smooth', fontsize=12, ha='center', 
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.text(0.15, 0.75, 'Dense-Erratic', fontsize=12, ha='center',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.text(0.65, 0.25, 'Intermittent-Smooth', fontsize=12, ha='center',
           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax.text(0.65, 0.75, 'Intermittent-Erratic', fontsize=12, ha='center',
           bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    ax.set_xlabel('Sparsity', fontsize=12)
    ax.set_ylabel('CV²', fontsize=12)
    ax.set_title('SKU Segmentation: Sparsity vs CV²', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'scatter_segmentation.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved scatter plot to {OUTPUT_DIR / 'scatter_segmentation.png'}")
    plt.close()


def plot_segment_by_category(df):
    """Analyze segment distribution by category, department, store, and state."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    
    # By Category
    cat_segment = pd.crosstab(df['cat_id'], df['segment'], normalize='index') * 100
    cat_segment.plot(kind='bar', ax=axes[0, 0], stacked=True, colormap='Set2')
    axes[0, 0].set_title('Segment Distribution by Category', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Category', fontsize=12)
    axes[0, 0].set_ylabel('Percentage (%)', fontsize=12)
    axes[0, 0].legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0, 0].tick_params(axis='x', rotation=0)
    
    # By Department
    dept_segment = pd.crosstab(df['dept_id'], df['segment'], normalize='index') * 100
    dept_segment.plot(kind='bar', ax=axes[0, 1], stacked=True, colormap='Set2')
    axes[0, 1].set_title('Segment Distribution by Department', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Department', fontsize=12)
    axes[0, 1].set_ylabel('Percentage (%)', fontsize=12)
    axes[0, 1].legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # By State
    state_segment = pd.crosstab(df['state_id'], df['segment'], normalize='index') * 100
    state_segment.plot(kind='bar', ax=axes[1, 0], stacked=True, colormap='Set2')
    axes[1, 0].set_title('Segment Distribution by State', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('State', fontsize=12)
    axes[1, 0].set_ylabel('Percentage (%)', fontsize=12)
    axes[1, 0].legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1, 0].tick_params(axis='x', rotation=0)
    
    # By Store (top 10 stores by SKU count)
    store_counts = df['store_id'].value_counts().head(10)
    top_stores = store_counts.index
    store_segment = pd.crosstab(df[df['store_id'].isin(top_stores)]['store_id'], 
                                df[df['store_id'].isin(top_stores)]['segment'], 
                                normalize='index') * 100
    store_segment.plot(kind='bar', ax=axes[1, 1], stacked=True, colormap='Set2')
    axes[1, 1].set_title('Segment Distribution by Store (Top 10)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Store', fontsize=12)
    axes[1, 1].set_ylabel('Percentage (%)', fontsize=12)
    axes[1, 1].legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'segment_by_dimensions.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved segment by dimensions plot to {OUTPUT_DIR / 'segment_by_dimensions.png'}")
    plt.close()


def plot_heatmap_correlation(df):
    """Create heatmap showing segment distribution across categories and states."""
    # Create pivot table for category vs state
    pivot_data = pd.crosstab([df['cat_id'], df['segment']], df['state_id'])
    
    # Create a simplified heatmap: segment distribution by category and state
    fig, axes = plt.subplots(2, 1, figsize=(14, 16))
    
    # Heatmap 1: Segment count by Category and State
    cat_state = pd.crosstab(df['cat_id'], df['state_id'])
    sns.heatmap(cat_state, annot=True, fmt='d', cmap='YlOrRd', ax=axes[0])
    axes[0].set_title('SKU Count by Category and State', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('State', fontsize=12)
    axes[0].set_ylabel('Category', fontsize=12)
    
    # Heatmap 2: Percentage of each segment by Category
    segment_cat = pd.crosstab(df['cat_id'], df['segment'], normalize='index') * 100
    sns.heatmap(segment_cat, annot=True, fmt='.1f', cmap='RdYlGn', ax=axes[1])
    axes[1].set_title('Segment Percentage by Category (%)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Segment', fontsize=12)
    axes[1].set_ylabel('Category', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'heatmap_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved heatmap analysis to {OUTPUT_DIR / 'heatmap_analysis.png'}")
    plt.close()


def create_summary_table(df):
    """Create and save summary tables."""
    print("\n--- Creating summary tables ---")
    
    # Segment distribution by category
    cat_summary = pd.crosstab(df['cat_id'], df['segment'], margins=True)
    cat_summary.to_csv(OUTPUT_DIR / 'segment_by_category.csv')
    print(f"✓ Saved segment by category table to {OUTPUT_DIR / 'segment_by_category.csv'}")
    
    # Segment distribution by department
    dept_summary = pd.crosstab(df['dept_id'], df['segment'], margins=True)
    dept_summary.to_csv(OUTPUT_DIR / 'segment_by_department.csv')
    print(f"✓ Saved segment by department table to {OUTPUT_DIR / 'segment_by_department.csv'}")
    
    # Segment distribution by state
    state_summary = pd.crosstab(df['state_id'], df['segment'], margins=True)
    state_summary.to_csv(OUTPUT_DIR / 'segment_by_state.csv')
    print(f"✓ Saved segment by state table to {OUTPUT_DIR / 'segment_by_state.csv'}")
    
    # Segment distribution by store
    store_summary = pd.crosstab(df['store_id'], df['segment'], margins=True)
    store_summary.to_csv(OUTPUT_DIR / 'segment_by_store.csv')
    print(f"✓ Saved segment by store table to {OUTPUT_DIR / 'segment_by_store.csv'}")


def main():
    """Main execution function."""
    print("=" * 80)
    print("SKU SEGMENTATION - EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    
    # Load data
    df = load_data()
    
    # Print summary statistics
    print_summary_statistics(df)
    
    # Create visualizations
    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)
    
    print("\n1. Segment counts and distribution...")
    plot_segment_counts(df)
    
    print("\n2. Metric distributions by segment...")
    plot_metric_distributions(df)
    
    print("\n3. Scatter plot: Sparsity vs CV²...")
    plot_scatter_segmentation(df)
    
    print("\n4. Segment distribution by dimensions...")
    plot_segment_by_category(df)
    
    print("\n5. Heatmap analysis...")
    plot_heatmap_correlation(df)
    
    # Create summary tables
    print("\n" + "=" * 80)
    print("CREATING SUMMARY TABLES")
    print("=" * 80)
    create_summary_table(df)
    
    print("\n" + "=" * 80)
    print("EDA COMPLETE!")
    print("=" * 80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated files:")
    print("  - segment_counts.png")
    print("  - metric_distributions.png")
    print("  - scatter_segmentation.png")
    print("  - segment_by_dimensions.png")
    print("  - heatmap_analysis.png")
    print("  - segment_by_category.csv")
    print("  - segment_by_department.csv")
    print("  - segment_by_state.csv")
    print("  - segment_by_store.csv")


if __name__ == "__main__":
    main()

