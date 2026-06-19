"""
Visualization Module for Log Anomaly Detection
Creates comprehensive visualizations for anomaly analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class AnomalyVisualizer:
    """Create visualizations for anomaly detection results"""
    
    def __init__(self, output_dir='outputs'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save visualization outputs
        """
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
    
    def plot_anomaly_scores_distribution(self, scores, predictions, model_name, save=True):
        """
        Plot distribution of anomaly scores
        
        Args:
            scores: Anomaly scores
            predictions: Binary predictions (0=normal, 1=anomaly)
            model_name: Name of the model
            save: Whether to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Histogram with separate colors for normal and anomaly
        normal_scores = scores[predictions == 0]
        anomaly_scores = scores[predictions == 1]
        
        axes[0].hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='green', edgecolor='black')
        axes[0].hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red', edgecolor='black')
        axes[0].set_xlabel('Anomaly Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'{model_name} - Anomaly Score Distribution')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Box plot comparison
        data_for_box = pd.DataFrame({
            'Score': np.concatenate([normal_scores, anomaly_scores]),
            'Category': ['Normal'] * len(normal_scores) + ['Anomaly'] * len(anomaly_scores)
        })
        
        sns.boxplot(data=data_for_box, x='Category', y='Score', ax=axes[1], palette={'Normal': 'green', 'Anomaly': 'red'})
        axes[1].set_title(f'{model_name} - Score Comparison')
        axes[1].set_ylabel('Anomaly Score')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'{model_name.lower().replace(" ", "_")}_score_distribution.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_anomaly_timeline(self, df, predictions, model_name, save=True):
        """
        Plot timeline of detected anomalies
        
        Args:
            df: DataFrame with timestamp column
            predictions: Binary predictions (0=normal, 1=anomaly)
            model_name: Name of the model
            save: Whether to save the plot
        """
        # Create a copy of the dataframe with predictions
        plot_df = df.copy()
        plot_df['prediction'] = predictions
        plot_df['timestamp'] = pd.to_datetime(plot_df['timestamp'])
        
        # Create figure with multiple subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                f'{model_name} - Anomaly Detection Timeline',
                'Hourly Anomaly Count',
                'Daily Anomaly Count'
            ),
            vertical_spacing=0.1,
            row_heights=[0.5, 0.25, 0.25]
        )
        
        # Plot 1: Scatter plot of all logs over time
        normal_df = plot_df[plot_df['prediction'] == 0]
        anomaly_df = plot_df[plot_df['prediction'] == 1]
        
        fig.add_trace(
            go.Scatter(
                x=normal_df['timestamp'],
                y=normal_df.index,
                mode='markers',
                name='Normal',
                marker=dict(size=4, color='green', opacity=0.6)
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=anomaly_df['timestamp'],
                y=anomaly_df.index,
                mode='markers',
                name='Anomaly',
                marker=dict(size=8, color='red', symbol='x', opacity=0.8)
            ),
            row=1, col=1
        )
        
        # Plot 2: Hourly anomaly count
        plot_df['hour'] = plot_df['timestamp'].dt.floor('H')
        hourly_counts = plot_df[plot_df['prediction'] == 1].groupby('hour').size()
        
        fig.add_trace(
            go.Bar(
                x=hourly_counts.index,
                y=hourly_counts.values,
                name='Hourly Anomalies',
                marker=dict(color='orange')
            ),
            row=2, col=1
        )
        
        # Plot 3: Daily anomaly count
        plot_df['date'] = plot_df['timestamp'].dt.date
        daily_counts = plot_df[plot_df['prediction'] == 1].groupby('date').size()
        
        fig.add_trace(
            go.Bar(
                x=daily_counts.index,
                y=daily_counts.values,
                name='Daily Anomalies',
                marker=dict(color='red')
            ),
            row=3, col=1
        )
        
        # Update layout
        fig.update_xaxes(title_text="Timestamp", row=1, col=1)
        fig.update_yaxes(title_text="Log Entry Index", row=1, col=1)
        fig.update_xaxes(title_text="Hour", row=2, col=1)
        fig.update_yaxes(title_text="Count", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Count", row=3, col=1)
        
        fig.update_layout(height=900, showlegend=True, title_text=f"{model_name} - Temporal Analysis")
        
        if save:
            filename = os.path.join(self.output_dir, f'{model_name.lower().replace(" ", "_")}_timeline.html')
            fig.write_html(filename)
            print(f"Saved: {filename}")
            
            # Also save as static image
            static_filename = os.path.join(self.output_dir, f'{model_name.lower().replace(" ", "_")}_timeline.png')
            fig.write_image(static_filename, width=1200, height=900)
            print(f"Saved: {static_filename}")
        
        fig.show()
    
    def plot_anomalies_by_user(self, df, predictions, top_n=15, save=True):
        """
        Plot anomaly count by user
        
        Args:
            df: DataFrame with user column
            predictions: Binary predictions
            top_n: Number of top users to show
            save: Whether to save the plot
        """
        # Create a copy with predictions
        plot_df = df.copy()
        plot_df['prediction'] = predictions
        
        # Count anomalies per user
        user_anomaly_counts = plot_df[plot_df['prediction'] == 1].groupby('user').size()
        user_total_counts = plot_df.groupby('user').size()
        
        # Calculate anomaly rate per user
        user_anomaly_rate = (user_anomaly_counts / user_total_counts * 100).fillna(0)
        
        # Get top users by anomaly count
        top_users = user_anomaly_counts.nlargest(top_n)
        
        # Create figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        
        # Plot 1: Bar chart of anomaly counts
        axes[0].barh(range(len(top_users)), top_users.values, color='red', alpha=0.7, edgecolor='black')
        axes[0].set_yticks(range(len(top_users)))
        axes[0].set_yticklabels(top_users.index)
        axes[0].set_xlabel('Number of Anomalies')
        axes[0].set_ylabel('User')
        axes[0].set_title(f'Top {top_n} Users by Anomaly Count')
        axes[0].grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top_users.values):
            axes[0].text(v, i, f' {v}', va='center', fontsize=9)
        
        # Plot 2: Anomaly rate
        top_users_rate = user_anomaly_rate.loc[top_users.index]
        axes[1].barh(range(len(top_users_rate)), top_users_rate.values, color='orange', alpha=0.7, edgecolor='black')
        axes[1].set_yticks(range(len(top_users_rate)))
        axes[1].set_yticklabels(top_users_rate.index)
        axes[1].set_xlabel('Anomaly Rate (%)')
        axes[1].set_ylabel('User')
        axes[1].set_title(f'Top {top_n} Users by Anomaly Rate')
        axes[1].grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top_users_rate.values):
            axes[1].text(v, i, f' {v:.1f}%', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, 'anomalies_by_user.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_anomalies_by_ip(self, df, predictions, top_n=15, save=True):
        """
        Plot anomaly count by IP address
        
        Args:
            df: DataFrame with source_ip column
            predictions: Binary predictions
            top_n: Number of top IPs to show
            save: Whether to save the plot
        """
        # Create a copy with predictions
        plot_df = df.copy()
        plot_df['prediction'] = predictions
        
        # Count anomalies per IP
        ip_anomaly_counts = plot_df[plot_df['prediction'] == 1].groupby('source_ip').size()
        ip_total_counts = plot_df.groupby('source_ip').size()
        
        # Calculate anomaly rate per IP
        ip_anomaly_rate = (ip_anomaly_counts / ip_total_counts * 100).fillna(0)
        
        # Get top IPs by anomaly count
        top_ips = ip_anomaly_counts.nlargest(top_n)
        
        # Create figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        
        # Plot 1: Bar chart of anomaly counts
        axes[0].barh(range(len(top_ips)), top_ips.values, color='darkred', alpha=0.7, edgecolor='black')
        axes[0].set_yticks(range(len(top_ips)))
        axes[0].set_yticklabels(top_ips.index, fontsize=8)
        axes[0].set_xlabel('Number of Anomalies')
        axes[0].set_ylabel('Source IP Address')
        axes[0].set_title(f'Top {top_n} IP Addresses by Anomaly Count')
        axes[0].grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top_ips.values):
            axes[0].text(v, i, f' {v}', va='center', fontsize=9)
        
        # Plot 2: Anomaly rate
        top_ips_rate = ip_anomaly_rate.loc[top_ips.index]
        axes[1].barh(range(len(top_ips_rate)), top_ips_rate.values, color='darkorange', alpha=0.7, edgecolor='black')
        axes[1].set_yticks(range(len(top_ips_rate)))
        axes[1].set_yticklabels(top_ips_rate.index, fontsize=8)
        axes[1].set_xlabel('Anomaly Rate (%)')
        axes[1].set_ylabel('Source IP Address')
        axes[1].set_title(f'Top {top_n} IP Addresses by Anomaly Rate')
        axes[1].grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top_ips_rate.values):
            axes[1].text(v, i, f' {v:.1f}%', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, 'anomalies_by_ip.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_normal_vs_anomaly_ratio(self, predictions, model_name, save=True):
        """
        Plot pie chart showing normal vs anomaly ratio
        
        Args:
            predictions: Binary predictions
            model_name: Name of the model
            save: Whether to save the plot
        """
        # Count normal and anomaly
        counts = pd.Series(predictions).value_counts()
        labels = ['Normal', 'Anomaly']
        values = [counts.get(0, 0), counts.get(1, 0)]
        colors = ['#2ecc71', '#e74c3c']
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Pie chart
        wedges, texts, autotexts = axes[0].pie(
            values,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            explode=(0, 0.1),
            shadow=True,
            textprops={'fontsize': 12, 'weight': 'bold'}
        )
        axes[0].set_title(f'{model_name} - Normal vs Anomaly Ratio', fontsize=14, weight='bold')
        
        # Plot 2: Bar chart with counts
        bars = axes[1].bar(labels, values, color=colors, alpha=0.7, edgecolor='black', width=0.6)
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title(f'{model_name} - Detection Summary', fontsize=14, weight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{value}\n({value/sum(values)*100:.1f}%)',
                        ha='center', va='bottom', fontsize=11, weight='bold')
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'{model_name.lower().replace(" ", "_")}_ratio.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_feature_importance(self, df, predictions, feature_names, top_n=15, save=True):
        """
        Plot feature importance based on correlation with anomalies
        
        Args:
            df: DataFrame with features
            predictions: Binary predictions
            feature_names: List of feature names
            top_n: Number of top features to show
            save: Whether to save the plot
        """
        # Create feature DataFrame
        feature_df = pd.DataFrame(df, columns=feature_names)
        feature_df['is_anomaly'] = predictions
        
        # Calculate correlation with anomaly label
        correlations = feature_df.corr()['is_anomaly'].drop('is_anomaly')
        correlations = correlations.abs().sort_values(ascending=False)
        
        # Get top features
        top_features = correlations.head(top_n)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(top_features)), top_features.values, color='steelblue', alpha=0.7, edgecolor='black')
        plt.yticks(range(len(top_features)), top_features.index)
        plt.xlabel('Absolute Correlation with Anomaly Label', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Top {top_n} Most Important Features for Anomaly Detection', fontsize=14, weight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top_features.values):
            plt.text(v, i, f' {v:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, 'feature_importance.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
        plt.close()
    
    def create_comprehensive_report(self, df, predictions, scores, model_name, save=True):
        """
        Create a comprehensive visualization report
        
        Args:
            df: DataFrame with all data
            predictions: Binary predictions
            scores: Anomaly scores
            model_name: Name of the model
            save: Whether to save visualizations
        """
        print("\n" + "="*80)
        print(f"CREATING COMPREHENSIVE VISUALIZATION REPORT - {model_name}")
        print("="*80)
        
        # 1. Anomaly score distribution
        print("\n1. Generating anomaly score distribution...")
        self.plot_anomaly_scores_distribution(scores, predictions, model_name, save)
        
        # 2. Timeline analysis
        print("\n2. Generating timeline analysis...")
        self.plot_anomaly_timeline(df, predictions, model_name, save)
        
        # 3. Anomalies by user
        print("\n3. Generating anomalies by user...")
        self.plot_anomalies_by_user(df, predictions, save=save)
        
        # 4. Anomalies by IP
        print("\n4. Generating anomalies by IP...")
        self.plot_anomalies_by_ip(df, predictions, save=save)
        
        # 5. Normal vs Anomaly ratio
        print("\n5. Generating normal vs anomaly ratio...")
        self.plot_normal_vs_anomaly_ratio(predictions, model_name, save)
        
        print("\n" + "="*80)
        print("VISUALIZATION REPORT COMPLETE")
        print("="*80)
        print(f"All visualizations saved to: {self.output_dir}/")


def main():
    """Test visualization module"""
    print("Testing Anomaly Visualization Module")
    print("="*80)
    
    try:
        from preprocessing import LogPreprocessor
        from models import AnomalyDetector
        from sklearn.model_selection import train_test_split
        
        # Load and preprocess data
        df = pd.read_csv('logs.csv')
        preprocessor = LogPreprocessor()
        df_processed, X, feature_names = preprocessor.preprocess(df, fit=True)
        
        # Get ground truth
        y = df['is_anomaly'].values
        
        # Split data
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, df.index, test_size=0.3, random_state=42, stratify=y
        )
        
        # Train model
        detector = AnomalyDetector(contamination=0.1)
        detector.train_isolation_forest(X_train, X_test)
        
        # Get results
        results = detector.results['isolation_forest']
        test_predictions = results['test_predictions']
        test_scores = results['test_scores']
        
        # Get test set dataframe
        df_test = df.iloc[idx_test].reset_index(drop=True)
        
        # Create visualizations
        visualizer = AnomalyVisualizer(output_dir='outputs')
        visualizer.create_comprehensive_report(
            df_test, test_predictions, test_scores, 
            'Isolation Forest', save=True
        )
        
        print("\nVisualization test complete!")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
