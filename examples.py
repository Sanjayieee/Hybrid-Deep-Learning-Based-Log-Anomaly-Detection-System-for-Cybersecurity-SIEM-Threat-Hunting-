"""
Example Usage Script
Demonstrates all features of the Log Anomaly Detection system
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def example_1_generate_data():
    """Example 1: Generate synthetic log data"""
    print_section("EXAMPLE 1: Generating Synthetic Log Data")
    
    from data_generator import LogDataGenerator
    
    # Create generator with custom parameters
    generator = LogDataGenerator(n_samples=5000, anomaly_ratio=0.15)
    
    # Generate data
    df = generator.generate()
    
    # Save to file
    df.to_csv('example_logs.csv', index=False)
    
    print(f"✓ Generated {len(df)} log entries")
    print(f"✓ Anomaly rate: {df['is_anomaly'].mean():.2%}")
    print(f"✓ Saved to: example_logs.csv")
    
    return df


def example_2_preprocess_data(df):
    """Example 2: Preprocess log data"""
    print_section("EXAMPLE 2: Preprocessing Log Data")
    
    from preprocessing import LogPreprocessor
    
    # Create preprocessor
    preprocessor = LogPreprocessor()
    
    # Process data
    df_processed, X, feature_names = preprocessor.preprocess(df, fit=True)
    
    print(f"✓ Processed {len(df_processed)} logs")
    print(f"✓ Extracted {len(feature_names)} features")
    print(f"✓ Feature matrix shape: {X.shape}")
    
    print("\nSample features:")
    for i, feature in enumerate(feature_names[:10], 1):
        print(f"  {i}. {feature}")
    if len(feature_names) > 10:
        print(f"  ... and {len(feature_names) - 10} more")
    
    return preprocessor, df_processed, X, feature_names


def example_3_train_models(X):
    """Example 3: Train anomaly detection models"""
    print_section("EXAMPLE 3: Training Anomaly Detection Models")
    
    from models import AnomalyDetector
    from sklearn.model_selection import train_test_split
    
    # Split data
    X_train, X_test = train_test_split(X, test_size=0.3, random_state=42)
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Create detector
    detector = AnomalyDetector(contamination=0.15, random_state=42)
    
    # Train all models
    results = detector.train_all_models(X_train, X_test)
    
    print(f"\n✓ Trained {len(detector.models)} models:")
    for model_name in detector.models.keys():
        print(f"  - {model_name}")
    
    return detector, X_test


def example_4_evaluate_models(detector, y_true, X_test):
    """Example 4: Evaluate model performance"""
    print_section("EXAMPLE 4: Evaluating Models")
    
    from sklearn.model_selection import train_test_split
    
    # Split ground truth
    _, y_test = train_test_split(y_true, test_size=0.3, random_state=42)
    
    # Evaluate all models
    evaluation_results = detector.evaluate_models(y_test, dataset='test')
    
    # Get best model
    best_model_name, best_metrics = detector.get_best_model(evaluation_results)
    
    print("\n✓ Evaluation complete")
    print(f"✓ Best model: {best_model_name}")
    print(f"✓ Best F1-Score: {best_metrics['f1_score']:.4f}")
    
    return best_model_name, evaluation_results


def example_5_visualize_results(df, detector, best_model_name, X_test):
    """Example 5: Create visualizations"""
    print_section("EXAMPLE 5: Creating Visualizations")
    
    from visualization import AnomalyVisualizer
    from sklearn.model_selection import train_test_split
    
    # Get test data
    _, df_test = train_test_split(df, test_size=0.3, random_state=42)
    df_test = df_test.reset_index(drop=True)
    
    # Get predictions and scores
    results = detector.results[best_model_name]
    predictions = results['test_predictions']
    scores = results['test_scores']
    
    # Create visualizer
    visualizer = AnomalyVisualizer(output_dir='example_outputs')
    
    # Generate all visualizations
    print("Generating visualizations...")
    visualizer.create_comprehensive_report(
        df_test, predictions, scores, 
        results['model_name'], save=True
    )
    
    print(f"\n✓ All visualizations saved to: example_outputs/")
    
    return df_test, predictions, scores


def example_6_generate_report(df_test, predictions, scores):
    """Example 6: Generate anomaly report"""
    print_section("EXAMPLE 6: Generating Anomaly Report")
    
    # Create report DataFrame
    report_df = df_test.copy()
    report_df['anomaly_prediction'] = predictions
    report_df['anomaly_score'] = scores
    
    # Filter anomalies
    anomalies = report_df[report_df['anomaly_prediction'] == 1].copy()
    anomalies = anomalies.sort_values('anomaly_score', ascending=False)
    
    # Save report
    output_dir = 'example_outputs'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    report_file = os.path.join(output_dir, 'example_anomaly_report.csv')
    anomalies.to_csv(report_file, index=False)
    
    print(f"✓ Detected {len(anomalies)} anomalies")
    print(f"✓ Report saved to: {report_file}")
    
    print("\nTop 5 Most Anomalous Logs:")
    print("-" * 80)
    top_5 = anomalies.head(5)[['timestamp', 'user', 'source_ip', 'status_code', 'anomaly_score']]
    print(top_5.to_string(index=False))
    
    return anomalies


def example_7_custom_analysis(df, predictions):
    """Example 7: Custom analysis of anomalies"""
    print_section("EXAMPLE 7: Custom Anomaly Analysis")
    
    result_df = df.copy()
    result_df['is_anomaly_detected'] = predictions
    
    # Analysis 1: Anomalies by hour
    result_df['hour'] = pd.to_datetime(result_df['timestamp']).dt.hour
    hourly_anomalies = result_df[result_df['is_anomaly_detected'] == 1].groupby('hour').size()
    
    print("Anomalies by Hour of Day:")
    print("-" * 40)
    for hour, count in hourly_anomalies.items():
        bar = '█' * int(count / hourly_anomalies.max() * 30)
        print(f"  {hour:2d}:00 | {bar} {count}")
    
    # Analysis 2: Most suspicious users
    print("\nTop 5 Most Suspicious Users:")
    print("-" * 40)
    suspicious_users = result_df[result_df['is_anomaly_detected'] == 1]['user'].value_counts().head(5)
    for rank, (user, count) in enumerate(suspicious_users.items(), 1):
        print(f"  {rank}. {user}: {count} anomalies")
    
    # Analysis 3: Most suspicious IPs
    print("\nTop 5 Most Suspicious IPs:")
    print("-" * 40)
    suspicious_ips = result_df[result_df['is_anomaly_detected'] == 1]['source_ip'].value_counts().head(5)
    for rank, (ip, count) in enumerate(suspicious_ips.items(), 1):
        print(f"  {rank}. {ip}: {count} anomalies")
    
    # Analysis 4: Status code distribution in anomalies
    print("\nStatus Code Distribution (Anomalies):")
    print("-" * 40)
    status_dist = result_df[result_df['is_anomaly_detected'] == 1]['status_code'].value_counts()
    for status, count in status_dist.items():
        percentage = count / len(result_df[result_df['is_anomaly_detected'] == 1]) * 100
        print(f"  {status}: {count} ({percentage:.1f}%)")


def example_8_compare_models():
    """Example 8: Compare different models"""
    print_section("EXAMPLE 8: Comparing Detection Models")
    
    from models import AnomalyDetector
    from sklearn.model_selection import train_test_split
    
    # Load data
    df = pd.read_csv('example_logs.csv')
    
    from preprocessing import LogPreprocessor
    preprocessor = LogPreprocessor()
    _, X, _ = preprocessor.preprocess(df, fit=True)
    y_true = df['is_anomaly'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_true, test_size=0.3, random_state=42, stratify=y_true
    )
    
    # Train with different contamination values
    contaminations = [0.05, 0.10, 0.15, 0.20]
    
    print("Comparing models with different contamination rates:\n")
    print(f"{'Contamination':<15} {'Detected':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 65)
    
    for cont in contaminations:
        detector = AnomalyDetector(contamination=cont, random_state=42)
        detector.train_isolation_forest(X_train, X_test)
        
        results = detector.results['isolation_forest']
        predictions = results['test_predictions']
        
        from sklearn.metrics import precision_recall_fscore_support
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average='binary', zero_division=0
        )
        
        detected = predictions.sum()
        print(f"{cont:<15.2%} {detected:<12} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")
    
    print("\n✓ Comparison complete")


def main():
    """Run all examples"""
    print("\n" + "="*80)
    print("  AI-POWERED LOG ANOMALY DETECTION - EXAMPLES")
    print("="*80)
    print("\nThis script demonstrates all features of the system.\n")
    
    try:
        # Example 1: Generate data
        df = example_1_generate_data()
        
        # Example 2: Preprocess
        preprocessor, df_processed, X, feature_names = example_2_preprocess_data(df)
        
        # Example 3: Train models
        detector, X_test = example_3_train_models(X)
        
        # Example 4: Evaluate
        y_true = df['is_anomaly'].values
        best_model_name, eval_results = example_4_evaluate_models(detector, y_true, X_test)
        
        # Example 5: Visualize
        df_test, predictions, scores = example_5_visualize_results(
            df, detector, best_model_name, X_test
        )
        
        # Example 6: Generate report
        anomalies = example_6_generate_report(df_test, predictions, scores)
        
        # Example 7: Custom analysis
        example_7_custom_analysis(df_test, predictions)
        
        # Example 8: Compare models
        example_8_compare_models()
        
        # Final summary
        print_section("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        
        print("Summary:")
        print(f"  ✓ Generated data: example_logs.csv")
        print(f"  ✓ Processed {len(df)} logs")
        print(f"  ✓ Trained {len(detector.models)} models")
        print(f"  ✓ Best model: {best_model_name}")
        print(f"  ✓ Detected {predictions.sum()} anomalies")
        print(f"  ✓ Created visualizations in: example_outputs/")
        print(f"  ✓ Generated report: example_outputs/example_anomaly_report.csv")
        
        print("\n" + "="*80)
        print("  You can now explore the outputs and run your own analyses!")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\nMake sure all dependencies are installed: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
