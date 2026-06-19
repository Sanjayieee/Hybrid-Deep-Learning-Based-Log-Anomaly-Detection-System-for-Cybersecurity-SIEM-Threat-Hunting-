"""
Configuration File for Log Anomaly Detection System
Centralized settings for easy customization
"""

# ============================================================================
# DATA GENERATION SETTINGS
# ============================================================================

DATA_GENERATION = {
    # Number of log entries to generate
    'n_samples': 10000,
    
    # Proportion of anomalies in the data (0.1 = 10%)
    'anomaly_ratio': 0.1,
    
    # Random seed for reproducibility
    'random_seed': 42,
    
    # Output file name
    'output_file': 'logs.csv',
}

# ============================================================================
# PREPROCESSING SETTINGS
# ============================================================================

PREPROCESSING = {
    # Missing value strategy: 'median', 'mean', 'mode', 'drop'
    'missing_value_strategy': 'median',
    
    # Outlier handling: 'clip', 'remove', 'none'
    'outlier_handling': 'clip',
    
    # Number of standard deviations for outlier detection
    'outlier_std_threshold': 3,
    
    # Scaling method: 'standard', 'minmax', 'robust'
    'scaling_method': 'standard',
}

# ============================================================================
# MODEL SETTINGS
# ============================================================================

MODEL = {
    # Expected proportion of anomalies (used by models)
    'contamination': 0.1,
    
    # Random seed for model training
    'random_seed': 42,
    
    # Train/test split ratio
    'test_size': 0.3,
    
    # Isolation Forest settings
    'isolation_forest': {
        'n_estimators': 100,
        'max_samples': 'auto',
        'max_features': 1.0,
        'bootstrap': False,
        'n_jobs': -1,
    },
    
    # One-Class SVM settings
    'one_class_svm': {
        'kernel': 'rbf',
        'gamma': 'auto',
    },
    
    # Autoencoder settings (requires PyOD)
    'autoencoder': {
        'hidden_activation': 'relu',
        'output_activation': 'sigmoid',
        'epochs': 50,
        'batch_size': 32,
        'dropout_rate': 0.2,
    },
}

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================

VISUALIZATION = {
    # Output directory for visualizations
    'output_dir': 'outputs',
    
    # Image format: 'png', 'jpg', 'svg', 'pdf'
    'image_format': 'png',
    
    # Image DPI (quality)
    'dpi': 300,
    
    # Figure size (width, height) in inches
    'figure_size': (12, 6),
    
    # Color scheme for plots
    'colors': {
        'normal': 'green',
        'anomaly': 'red',
        'primary': 'steelblue',
        'secondary': 'orange',
    },
    
    # Number of top items to show in rankings
    'top_n': 15,
    
    # Font size for plots
    'font_size': 10,
}

# ============================================================================
# DASHBOARD SETTINGS
# ============================================================================

DASHBOARD = {
    # Page title
    'page_title': 'Log Anomaly Detection Dashboard',
    
    # Page icon (emoji)
    'page_icon': '🔒',
    
    # Layout: 'centered', 'wide'
    'layout': 'wide',
    
    # Initial sidebar state: 'expanded', 'collapsed'
    'sidebar_state': 'expanded',
    
    # Default contamination slider value (%)
    'default_contamination': 10,
    
    # Default number of rows to display in anomaly table
    'default_display_rows': 10,
    
    # Server port (for streamlit)
    'server_port': 8501,
}

# ============================================================================
# REPORTING SETTINGS
# ============================================================================

REPORTING = {
    # Output directory for reports
    'output_dir': 'outputs',
    
    # Report file format: 'csv', 'excel', 'json'
    'report_format': 'csv',
    
    # Include all columns or only essential ones
    'include_all_columns': False,
    
    # Essential columns to include in report
    'essential_columns': [
        'timestamp',
        'source_ip',
        'user',
        'response_time',
        'bytes_sent',
        'login_attempts',
        'status_code',
        'anomaly_score',
    ],
    
    # Sort report by score (highest first)
    'sort_by_score': True,
    
    # Number of top anomalies to highlight in summary
    'top_anomalies': 10,
}

# ============================================================================
# LOGGING SETTINGS
# ============================================================================

LOGGING = {
    # Logging level: 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'
    'level': 'INFO',
    
    # Log to file
    'log_to_file': False,
    
    # Log file name
    'log_file': 'anomaly_detection.log',
    
    # Log format
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    
    # Date format
    'date_format': '%Y-%m-%d %H:%M:%S',
}

# ============================================================================
# ALERT SETTINGS (Optional - for future enhancements)
# ============================================================================

ALERTS = {
    # Enable alerts
    'enabled': False,
    
    # Alert threshold (anomaly score percentile)
    'threshold_percentile': 95,
    
    # Email settings
    'email': {
        'enabled': False,
        'smtp_server': 'smtp.gmail.com',
        'smtp_port': 587,
        'sender_email': 'your-email@example.com',
        'sender_password': 'your-password',
        'recipient_emails': ['security@example.com'],
    },
    
    # Slack settings
    'slack': {
        'enabled': False,
        'webhook_url': 'https://hooks.slack.com/services/YOUR/WEBHOOK/URL',
        'channel': '#security-alerts',
    },
}

# ============================================================================
# PERFORMANCE SETTINGS
# ============================================================================

PERFORMANCE = {
    # Use multiprocessing
    'use_multiprocessing': True,
    
    # Number of CPU cores to use (-1 = all available)
    'n_jobs': -1,
    
    # Batch size for processing large datasets
    'batch_size': 1000,
    
    # Maximum number of samples to use for training (None = all)
    'max_training_samples': None,
    
    # Cache preprocessed data
    'cache_preprocessed_data': True,
}

# ============================================================================
# FEATURE ENGINEERING SETTINGS
# ============================================================================

FEATURE_ENGINEERING = {
    # Extract temporal features
    'extract_temporal': True,
    
    # Extract IP-based features
    'extract_ip_features': True,
    
    # Extract activity-based features
    'extract_activity_features': True,
    
    # Create interaction features
    'create_interactions': False,
    
    # Polynomial features degree (1 = no polynomial features)
    'polynomial_degree': 1,
    
    # Feature selection method: 'none', 'variance', 'correlation', 'model_based'
    'feature_selection': 'none',
    
    # Variance threshold for feature selection (if applicable)
    'variance_threshold': 0.01,
}

# ============================================================================
# VALIDATION SETTINGS
# ============================================================================

VALIDATION = {
    # Cross-validation folds
    'cv_folds': 5,
    
    # Stratified cross-validation
    'stratify': True,
    
    # Evaluation metrics to compute
    'metrics': ['precision', 'recall', 'f1', 'roc_auc'],
    
    # Generate confusion matrix
    'generate_confusion_matrix': True,
    
    # Generate classification report
    'generate_classification_report': True,
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_config(section=None):
    """
    Get configuration settings
    
    Args:
        section: Specific section to retrieve (None = all)
        
    Returns:
        Configuration dictionary
    """
    if section is None:
        return {
            'data_generation': DATA_GENERATION,
            'preprocessing': PREPROCESSING,
            'model': MODEL,
            'visualization': VISUALIZATION,
            'dashboard': DASHBOARD,
            'reporting': REPORTING,
            'logging': LOGGING,
            'alerts': ALERTS,
            'performance': PERFORMANCE,
            'feature_engineering': FEATURE_ENGINEERING,
            'validation': VALIDATION,
        }
    
    sections = {
        'data_generation': DATA_GENERATION,
        'preprocessing': PREPROCESSING,
        'model': MODEL,
        'visualization': VISUALIZATION,
        'dashboard': DASHBOARD,
        'reporting': REPORTING,
        'logging': LOGGING,
        'alerts': ALERTS,
        'performance': PERFORMANCE,
        'feature_engineering': FEATURE_ENGINEERING,
        'validation': VALIDATION,
    }
    
    return sections.get(section.lower(), {})


def print_config():
    """Print all configuration settings"""
    print("\n" + "="*80)
    print("CONFIGURATION SETTINGS")
    print("="*80)
    
    config = get_config()
    for section_name, section_config in config.items():
        print(f"\n[{section_name.upper()}]")
        for key, value in section_config.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for sub_key, sub_value in value.items():
                    print(f"    {sub_key}: {sub_value}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    print_config()
