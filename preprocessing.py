"""
Data Preprocessing Module for Log Anomaly Detection
Handles data cleaning, normalization, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class LogPreprocessor:
    """Preprocess log data for anomaly detection"""
    
    def __init__(self):
        """Initialize preprocessor with scalers and encoders"""
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
    
    def clean_data(self, df):
        """
        Clean the dataset by handling missing values and duplicates
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("\n" + "="*80)
        print("DATA CLEANING")
        print("="*80)
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Display initial state
        print(f"Initial shape: {df_clean.shape}")
        print(f"Missing values before cleaning:")
        missing = df_clean.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found")
        
        # Handle missing values in numerical columns
        numerical_cols = ['response_time', 'bytes_sent', 'login_attempts']
        for col in numerical_cols:
            if df_clean[col].isnull().any():
                # Fill with median (robust to outliers)
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"  - Filled {col} missing values with median: {median_val:.2f}")
        
        # Handle missing values in categorical columns
        categorical_cols = ['source_ip', 'user', 'status_code']
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
                print(f"  - Filled {col} missing values with mode: {mode_val}")
        
        # Remove duplicates
        initial_len = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        duplicates_removed = initial_len - len(df_clean)
        if duplicates_removed > 0:
            print(f"\n  - Removed {duplicates_removed} duplicate entries")
        
        # Handle outliers in numerical columns (clip to 3 standard deviations)
        for col in numerical_cols:
            mean = df_clean[col].mean()
            std = df_clean[col].std()
            lower_bound = mean - 3 * std
            upper_bound = mean + 3 * std
            
            outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
            if outliers > 0:
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
                print(f"  - Clipped {outliers} outliers in {col}")
        
        print(f"\nFinal shape after cleaning: {df_clean.shape}")
        print(f"Missing values after cleaning: {df_clean.isnull().sum().sum()}")
        
        return df_clean
    
    def extract_features(self, df):
        """
        Extract additional features from the data
        
        Args:
            df: Input DataFrame with timestamp
            
        Returns:
            DataFrame with additional features
        """
        print("\n" + "="*80)
        print("FEATURE EXTRACTION")
        print("="*80)
        
        df_features = df.copy()
        
        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(df_features['timestamp']):
            df_features['timestamp'] = pd.to_datetime(df_features['timestamp'])
        
        # Extract temporal features
        df_features['hour'] = df_features['timestamp'].dt.hour
        df_features['day_of_week'] = df_features['timestamp'].dt.dayofweek
        df_features['day_of_month'] = df_features['timestamp'].dt.day
        df_features['is_weekend'] = (df_features['day_of_week'] >= 5).astype(int)
        df_features['is_night'] = ((df_features['hour'] >= 22) | (df_features['hour'] <= 6)).astype(int)
        
        print("Extracted temporal features:")
        print("  - hour: Hour of the day (0-23)")
        print("  - day_of_week: Day of week (0=Monday, 6=Sunday)")
        print("  - day_of_month: Day of the month (1-31)")
        print("  - is_weekend: Binary flag for weekend")
        print("  - is_night: Binary flag for night hours (22:00-06:00)")
        
        # Extract IP features
        df_features['ip_prefix'] = df_features['source_ip'].str.split('.').str[:3].str.join('.')
        df_features['ip_last_octet'] = df_features['source_ip'].str.split('.').str[-1].astype(int)
        
        print("\nExtracted IP features:")
        print("  - ip_prefix: First three octets of IP")
        print("  - ip_last_octet: Last octet of IP address")
        
        # User activity features
        user_counts = df_features.groupby('user').size()
        df_features['user_activity_count'] = df_features['user'].map(user_counts)
        
        ip_counts = df_features.groupby('source_ip').size()
        df_features['ip_activity_count'] = df_features['source_ip'].map(ip_counts)
        
        print("\nExtracted activity features:")
        print("  - user_activity_count: Number of logs per user")
        print("  - ip_activity_count: Number of logs per IP")
        
        # Status code grouping
        df_features['is_success'] = (df_features['status_code'] < 400).astype(int)
        df_features['is_client_error'] = ((df_features['status_code'] >= 400) & 
                                           (df_features['status_code'] < 500)).astype(int)
        df_features['is_server_error'] = (df_features['status_code'] >= 500).astype(int)
        
        print("\nExtracted status code features:")
        print("  - is_success: Status code < 400")
        print("  - is_client_error: Status code 400-499")
        print("  - is_server_error: Status code >= 500")
        
        # Response time categories
        df_features['response_time_category'] = pd.cut(
            df_features['response_time'],
            bins=[0, 100, 500, 1000, float('inf')],
            labels=['fast', 'normal', 'slow', 'very_slow']
        )
        
        # Bytes sent categories
        df_features['bytes_category'] = pd.cut(
            df_features['bytes_sent'],
            bins=[0, 1000, 10000, 100000, float('inf')],
            labels=['small', 'medium', 'large', 'very_large']
        )
        
        print("\nExtracted categorical features:")
        print("  - response_time_category: fast/normal/slow/very_slow")
        print("  - bytes_category: small/medium/large/very_large")
        
        print(f"\nTotal features after extraction: {df_features.shape[1]}")
        
        return df_features
    
    def encode_categorical_features(self, df, fit=True):
        """
        Encode categorical features for ML models
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the encoders (True) or use existing (False)
            
        Returns:
            DataFrame with encoded features
        """
        print("\n" + "="*80)
        print("ENCODING CATEGORICAL FEATURES")
        print("="*80)
        
        df_encoded = df.copy()
        
        # Categorical columns to encode
        categorical_cols = ['user', 'source_ip', 'ip_prefix', 
                           'response_time_category', 'bytes_category']
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                if fit:
                    # Create and fit new encoder
                    le = LabelEncoder()
                    df_encoded[f'{col}_encoded'] = le.fit_transform(df_encoded[col].astype(str))
                    self.label_encoders[col] = le
                    print(f"  - Encoded {col}: {len(le.classes_)} unique values")
                else:
                    # Use existing encoder
                    if col in self.label_encoders:
                        le = self.label_encoders[col]
                        # Handle unseen categories
                        df_encoded[f'{col}_encoded'] = df_encoded[col].astype(str).apply(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )
                    else:
                        print(f"  - Warning: No encoder found for {col}")
        
        return df_encoded
    
    def prepare_features(self, df, fit=True):
        """
        Prepare features for ML models
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler (True) or use existing (False)
            
        Returns:
            Scaled feature matrix (numpy array)
        """
        print("\n" + "="*80)
        print("PREPARING FEATURES FOR ML")
        print("="*80)
        
        # Select features for ML (exclude timestamp, original categorical, and ground truth)
        exclude_cols = ['timestamp', 'user', 'source_ip', 'ip_prefix', 
                       'response_time_category', 'bytes_category', 'is_anomaly']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Store feature names
        if fit:
            self.feature_names = feature_cols
        
        X = df[feature_cols].copy()
        
        print(f"Selected {len(feature_cols)} features for modeling:")
        for i, col in enumerate(feature_cols, 1):
            print(f"  {i}. {col}")
        
        # Scale features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            print(f"\nFitted StandardScaler on {X.shape[0]} samples")
        else:
            X_scaled = self.scaler.transform(X)
            print(f"\nTransformed {X.shape[0]} samples using existing scaler")
        
        print(f"Final feature matrix shape: {X_scaled.shape}")
        
        return X_scaled, self.feature_names
    
    def preprocess(self, df, fit=True):
        """
        Complete preprocessing pipeline
        
        Args:
            df: Input DataFrame
            fit: Whether to fit transformers (True for training, False for test)
            
        Returns:
            Tuple of (processed DataFrame, feature matrix, feature names)
        """
        print("\n" + "="*80)
        print("STARTING PREPROCESSING PIPELINE")
        print("="*80)
        print(f"Input data shape: {df.shape}")
        
        # Step 1: Clean data
        df_clean = self.clean_data(df)
        
        # Step 2: Extract features
        df_features = self.extract_features(df_clean)
        
        # Step 3: Encode categorical features
        df_encoded = self.encode_categorical_features(df_features, fit=fit)
        
        # Step 4: Prepare features for ML
        X_scaled, feature_names = self.prepare_features(df_encoded, fit=fit)
        
        print("\n" + "="*80)
        print("PREPROCESSING COMPLETE")
        print("="*80)
        print(f"Processed DataFrame shape: {df_encoded.shape}")
        print(f"Feature matrix shape: {X_scaled.shape}")
        print(f"Number of features: {len(feature_names)}")
        
        return df_encoded, X_scaled, feature_names


def main():
    """Test preprocessing pipeline"""
    print("Testing Log Preprocessing Module")
    print("="*80)
    
    # Load data
    try:
        df = pd.read_csv('logs.csv')
        print(f"\nLoaded data: {df.shape}")
    except FileNotFoundError:
        print("\nError: logs.csv not found. Please run data_generator.py first.")
        return
    
    # Initialize preprocessor
    preprocessor = LogPreprocessor()
    
    # Run preprocessing
    df_processed, X_scaled, feature_names = preprocessor.preprocess(df, fit=True)
    
    # Display results
    print("\n" + "="*80)
    print("PREPROCESSING RESULTS")
    print("="*80)
    print("\nFirst 5 rows of processed data:")
    print(df_processed.head())
    
    print("\n\nFirst 5 rows of scaled features:")
    print(pd.DataFrame(X_scaled[:5], columns=feature_names))
    
    print("\n\nFeature statistics:")
    print(pd.DataFrame(X_scaled, columns=feature_names).describe())


if __name__ == "__main__":
    main()
