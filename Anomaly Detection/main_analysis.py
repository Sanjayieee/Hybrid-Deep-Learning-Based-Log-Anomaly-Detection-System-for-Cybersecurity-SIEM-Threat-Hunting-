"""
Main Analysis Script for Log Anomaly Detection
Orchestrates the complete pipeline from data loading to visualization
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')

from preprocessing import LogPreprocessor
from models import AnomalyDetector
from visualization import AnomalyVisualizer


def print_header(text, char='='):
    """Print a formatted header"""
    print("\n" + char*80)
    print(text)
    print(char*80)


def save_anomaly_report(df, predictions, scores, model_name, output_dir='outputs'):
    """
    Save detected anomalies to CSV report
    
    Args:
        df: Original DataFrame
        predictions: Binary predictions
        scores: Anomaly scores
        model_name: Name of the model
        output_dir: Output directory
    """
    # Create output directory if needed
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create report DataFrame
    report_df = df.copy()
    report_df['anomaly_prediction'] = predictions
    report_df['anomaly_score'] = scores
    
    # Filter only anomalies
    anomalies_df = report_df[report_df['anomaly_prediction'] == 1].copy()
    
    # Sort by anomaly score (highest first)
    anomalies_df = anomalies_df.sort_values('anomaly_score', ascending=False)
    
    # Select relevant columns for report
    report_columns = ['timestamp', 'source_ip', 'user', 'response_time', 
                     'bytes_sent', 'login_attempts', 'status_code', 
                     'anomaly_score']
    
    report_df_final = anomalies_df[report_columns].copy()
    
    # Save to CSV
    filename = os.path.join(output_dir, f'{model_name.lower().replace(" ", "_")}_anomalies_report.csv')
    report_df_final.to_csv(filename, index=False)
    
    print(f"\n{'='*80}")
    print(f"ANOMALY REPORT SAVED")
    print(f"{'='*80}")
    print(f"Location: {filename}")
    print(f"Total anomalies detected: {len(report_df_final)}")
    print(f"Report includes: timestamp, source_ip, user, response_time, bytes_sent, login_attempts, status_code, anomaly_score")
    
    # Print top 10 anomalies
    print(f"\n{'='*80}")
    print(f"TOP 10 MOST ANOMALOUS LOGS")
    print(f"{'='*80}")
    print(report_df_final.head(10).to_string(index=False))
    
    return report_df_final


def print_summary_statistics(df, predictions, y_true=None):
    """
    Print summary statistics of the analysis
    
    Args:
        df: Original DataFrame
        predictions: Binary predictions
        y_true: True labels (optional)
    """
    print_header("ANALYSIS SUMMARY STATISTICS")
    
    print(f"\nDataset Information:")
    print(f"  - Total logs analyzed: {len(df)}")
    print(f"  - Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  - Unique users: {df['user'].nunique()}")
    print(f"  - Unique IPs: {df['source_ip'].nunique()}")
    
    print(f"\nDetection Results:")
    print(f"  - Normal logs: {(predictions == 0).sum()} ({(predictions == 0).mean():.2%})")
    print(f"  - Anomalous logs: {(predictions == 1).sum()} ({(predictions == 1).mean():.2%})")
    
    if y_true is not None:
        print(f"\nGround Truth Comparison:")
        print(f"  - Actual normal logs: {(y_true == 0).sum()} ({(y_true == 0).mean():.2%})")
        print(f"  - Actual anomalous logs: {(y_true == 1).sum()} ({(y_true == 1).mean():.2%})")
    
    # Anomalies by user
    anomaly_users = df[predictions == 1]['user'].value_counts().head(5)
    print(f"\nTop 5 Users with Most Anomalies:")
    for user, count in anomaly_users.items():
        print(f"  - {user}: {count} anomalies")
    
    # Anomalies by IP
    anomaly_ips = df[predictions == 1]['source_ip'].value_counts().head(5)
    print(f"\nTop 5 IPs with Most Anomalies:")
    for ip, count in anomaly_ips.items():
        print(f"  - {ip}: {count} anomalies")
    
    # Anomalies by status code
    anomaly_status = df[predictions == 1]['status_code'].value_counts().head(5)
    print(f"\nTop 5 Status Codes in Anomalies:")
    for status, count in anomaly_status.items():
        print(f"  - {status}: {count} occurrences")


def main():
    """Main analysis pipeline"""
    
    print_header("AI-POWERED LOG ANOMALY DETECTION", '=')
    print("SIEM / Threat Hunting System")
    print("Powered by Machine Learning")
    
    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    print_header("STEP 1: LOADING DATA")
    
    try:
        df = pd.read_csv('logs.csv')
        print(f"✓ Successfully loaded logs.csv")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {', '.join(df.columns)}")
        
        # Check if ground truth exists
        has_ground_truth = 'is_anomaly' in df.columns
        if has_ground_truth:
            print(f"  - Ground truth labels available: Yes")
            y_true = df['is_anomaly'].values
        else:
            print(f"  - Ground truth labels available: No")
            y_true = None
            
    except FileNotFoundError:
        print("✗ Error: logs.csv not found!")
        print("\nPlease generate the dataset first by running:")
        print("  python data_generator.py")
        return
    
    # ========================================================================
    # STEP 2: Preprocess Data
    # ========================================================================
    print_header("STEP 2: PREPROCESSING DATA")
    
    preprocessor = LogPreprocessor()
    df_processed, X, feature_names = preprocessor.preprocess(df, fit=True)
    
    print(f"\n✓ Preprocessing complete")
    print(f"  - Processed shape: {df_processed.shape}")
    print(f"  - Feature matrix shape: {X.shape}")
    print(f"  - Number of features: {len(feature_names)}")
    
    # ========================================================================
    # STEP 3: Split Data (if ground truth available)
    # ========================================================================
    if has_ground_truth:
        print_header("STEP 3: SPLITTING DATA")
        
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y_true, df.index, test_size=0.3, random_state=42, stratify=y_true
        )
        
        print(f"✓ Data split complete")
        print(f"  - Training set: {X_train.shape[0]} samples ({y_train.mean():.2%} anomalies)")
        print(f"  - Test set: {X_test.shape[0]} samples ({y_test.mean():.2%} anomalies)")
        
        # Use test set for analysis
        X_analysis = X_test
        df_analysis = df.iloc[idx_test].reset_index(drop=True)
        y_analysis = y_test
    else:
        print_header("STEP 3: PREPARING FOR ANALYSIS")
        print("No ground truth available - using full dataset for unsupervised learning")
        
        # Use full dataset
        X_train = X
        X_analysis = X
        df_analysis = df.copy()
        y_analysis = None
        X_test = None
    
    # ========================================================================
    # STEP 4: Train Models
    # ========================================================================
    print_header("STEP 4: TRAINING ANOMALY DETECTION MODELS")
    
    # Determine contamination based on data or use default
    if has_ground_truth and y_true is not None:
        contamination = y_true.mean()
        print(f"Using data-driven contamination rate: {contamination:.2%}")
    else:
        contamination = 0.1
        print(f"Using default contamination rate: {contamination:.2%}")
    
    detector = AnomalyDetector(contamination=contamination, random_state=42)
    results = detector.train_all_models(X_train, X_test)
    
    print(f"\n✓ All models trained successfully")
    print(f"  - Models trained: {len(detector.models)}")
    
    # ========================================================================
    # STEP 5: Evaluate Models (if ground truth available)
    # ========================================================================
    if has_ground_truth and X_test is not None:
        print_header("STEP 5: EVALUATING MODELS")
        
        evaluation_results = detector.evaluate_models(y_analysis, dataset='test')
        best_model_name, best_metrics = detector.get_best_model(evaluation_results)
        
        print(f"\n✓ Model evaluation complete")
        print(f"  - Best model: {best_model_name}")
        print(f"  - F1-Score: {best_metrics['f1_score']:.4f}")
        
        # Use best model for visualization
        selected_model = best_model_name
    else:
        print_header("STEP 5: SELECTING MODEL FOR ANALYSIS")
        print("Using Isolation Forest (default) for analysis")
        selected_model = 'isolation_forest'
    
    # ========================================================================
    # STEP 6: Generate Visualizations
    # ========================================================================
    print_header("STEP 6: GENERATING VISUALIZATIONS")
    
    # Get predictions and scores from selected model
    model_results = detector.results[selected_model]
    
    if X_test is not None:
        predictions = model_results['test_predictions']
        scores = model_results['test_scores']
    else:
        predictions = model_results['train_predictions']
        scores = model_results['train_scores']
    
    # Create visualizations
    visualizer = AnomalyVisualizer(output_dir='outputs')
    visualizer.create_comprehensive_report(
        df_analysis, predictions, scores, 
        model_results['model_name'], save=True
    )
    
    print(f"\n✓ Visualizations generated and saved")
    
    # ========================================================================
    # STEP 7: Save Anomaly Report
    # ========================================================================
    print_header("STEP 7: GENERATING ANOMALY REPORT")
    
    anomaly_report = save_anomaly_report(
        df_analysis, predictions, scores, 
        model_results['model_name'], output_dir='outputs'
    )
    
    # ========================================================================
    # STEP 8: Print Summary
    # ========================================================================
    print_header("STEP 8: ANALYSIS SUMMARY")
    
    print_summary_statistics(df_analysis, predictions, y_analysis)
    
    # ========================================================================
    # COMPLETION
    # ========================================================================
    print_header("ANALYSIS COMPLETE!", '=')
    
    print("\n📊 Results Summary:")
    print(f"  ✓ Data processed: {len(df_analysis)} logs")
    print(f"  ✓ Models trained: {len(detector.models)}")
    if has_ground_truth:
        print(f"  ✓ Best model: {selected_model}")
        print(f"  ✓ F1-Score: {best_metrics['f1_score']:.4f}")
    print(f"  ✓ Anomalies detected: {predictions.sum()}")
    print(f"  ✓ Visualizations saved: outputs/")
    print(f"  ✓ Anomaly report saved: outputs/")
    
    print("\n📁 Output Files:")
    output_files = [
        f"  - outputs/{model_results['model_name'].lower().replace(' ', '_')}_anomalies_report.csv",
        f"  - outputs/{model_results['model_name'].lower().replace(' ', '_')}_score_distribution.png",
        f"  - outputs/{model_results['model_name'].lower().replace(' ', '_')}_timeline.html",
        f"  - outputs/{model_results['model_name'].lower().replace(' ', '_')}_timeline.png",
        f"  - outputs/anomalies_by_user.png",
        f"  - outputs/anomalies_by_ip.png",
        f"  - outputs/{model_results['model_name'].lower().replace(' ', '_')}_ratio.png"
    ]
    for file in output_files:
        print(file)
    
    print("\n🚀 Next Steps:")
    print("  1. Review the anomaly report CSV for detailed findings")
    print("  2. Examine visualizations in the outputs/ directory")
    print("  3. Run the Streamlit dashboard: streamlit run dashboard.py")
    print("  4. Investigate flagged anomalies for potential security threats")
    
    print("\n" + "="*80)
    print("Thank you for using AI-Powered Log Anomaly Detection!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
