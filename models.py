"""
Anomaly Detection Models Module
Implements multiple ML models for detecting anomalies in log data
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_fscore_support
import warnings
warnings.filterwarnings('ignore')

try:
    from pyod.models.auto_encoder import AutoEncoder
    PYOD_AVAILABLE = True
except ImportError:
    PYOD_AVAILABLE = False
    print("Warning: PyOD not available. Autoencoder will not be available.")


class AnomalyDetector:
    """Wrapper class for multiple anomaly detection models"""
    
    def __init__(self, contamination=0.1, random_state=42):
        """
        Initialize anomaly detector
        
        Args:
            contamination: Expected proportion of anomalies (default: 0.1 = 10%)
            random_state: Random seed for reproducibility
        """
        self.contamination = contamination
        self.random_state = random_state
        self.models = {}
        self.results = {}
    
    def train_isolation_forest(self, X_train, X_test=None):
        """
        Train Isolation Forest model
        
        Isolation Forest isolates anomalies by randomly selecting a feature
        and then randomly selecting a split value between the maximum and 
        minimum values of the selected feature.
        
        Args:
            X_train: Training data
            X_test: Test data (optional)
            
        Returns:
            Predictions and anomaly scores
        """
        print("\n" + "="*80)
        print("TRAINING ISOLATION FOREST")
        print("="*80)
        
        # Initialize model
        model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
            max_samples='auto',
            max_features=1.0,
            bootstrap=False,
            n_jobs=-1,
            verbose=0
        )
        
        print(f"Model parameters:")
        print(f"  - contamination: {self.contamination}")
        print(f"  - n_estimators: 100")
        print(f"  - random_state: {self.random_state}")
        
        # Train model
        print(f"\nTraining on {X_train.shape[0]} samples with {X_train.shape[1]} features...")
        model.fit(X_train)
        
        # Predict on training data
        train_predictions = model.predict(X_train)
        train_scores = model.score_samples(X_train)
        
        # Convert predictions: 1 (normal) -> 0, -1 (anomaly) -> 1
        train_predictions_binary = (train_predictions == -1).astype(int)
        
        print(f"Training complete!")
        print(f"  - Anomalies detected in training: {train_predictions_binary.sum()} ({train_predictions_binary.mean():.2%})")
        
        # Store model
        self.models['isolation_forest'] = model
        
        results = {
            'model_name': 'Isolation Forest',
            'train_predictions': train_predictions_binary,
            'train_scores': -train_scores,  # Negate for consistency (higher = more anomalous)
        }
        
        # Predict on test data if provided
        if X_test is not None:
            test_predictions = model.predict(X_test)
            test_scores = model.score_samples(X_test)
            test_predictions_binary = (test_predictions == -1).astype(int)
            
            results['test_predictions'] = test_predictions_binary
            results['test_scores'] = -test_scores
            
            print(f"  - Anomalies detected in test: {test_predictions_binary.sum()} ({test_predictions_binary.mean():.2%})")
        
        self.results['isolation_forest'] = results
        return results
    
    def train_one_class_svm(self, X_train, X_test=None):
        """
        Train One-Class SVM model
        
        One-Class SVM learns a decision boundary around the normal data.
        Points outside this boundary are considered anomalies.
        
        Args:
            X_train: Training data
            X_test: Test data (optional)
            
        Returns:
            Predictions and anomaly scores
        """
        print("\n" + "="*80)
        print("TRAINING ONE-CLASS SVM")
        print("="*80)
        
        # Initialize model
        model = OneClassSVM(
            kernel='rbf',
            gamma='auto',
            nu=self.contamination,  # nu is similar to contamination
            verbose=False
        )
        
        print(f"Model parameters:")
        print(f"  - kernel: rbf (Radial Basis Function)")
        print(f"  - nu (anomaly rate): {self.contamination}")
        print(f"  - gamma: auto")
        
        # Train model
        print(f"\nTraining on {X_train.shape[0]} samples with {X_train.shape[1]} features...")
        model.fit(X_train)
        
        # Predict on training data
        train_predictions = model.predict(X_train)
        train_scores = model.decision_function(X_train)
        
        # Convert predictions: 1 (normal) -> 0, -1 (anomaly) -> 1
        train_predictions_binary = (train_predictions == -1).astype(int)
        
        print(f"Training complete!")
        print(f"  - Anomalies detected in training: {train_predictions_binary.sum()} ({train_predictions_binary.mean():.2%})")
        
        # Store model
        self.models['one_class_svm'] = model
        
        results = {
            'model_name': 'One-Class SVM',
            'train_predictions': train_predictions_binary,
            'train_scores': -train_scores,  # Negate for consistency (higher = more anomalous)
        }
        
        # Predict on test data if provided
        if X_test is not None:
            test_predictions = model.predict(X_test)
            test_scores = model.decision_function(X_test)
            test_predictions_binary = (test_predictions == -1).astype(int)
            
            results['test_predictions'] = test_predictions_binary
            results['test_scores'] = -test_scores
            
            print(f"  - Anomalies detected in test: {test_predictions_binary.sum()} ({test_predictions_binary.mean():.2%})")
        
        self.results['one_class_svm'] = results
        return results
    
    def train_autoencoder(self, X_train, X_test=None):
        """
        Train Autoencoder model (requires PyOD)
        
        Autoencoder learns to reconstruct normal data. High reconstruction
        error indicates anomalies.
        
        Args:
            X_train: Training data
            X_test: Test data (optional)
            
        Returns:
            Predictions and anomaly scores
        """
        if not PYOD_AVAILABLE:
            print("\n" + "="*80)
            print("AUTOENCODER NOT AVAILABLE")
            print("="*80)
            print("PyOD library not installed. Install with: pip install pyod")
            return None
        
        print("\n" + "="*80)
        print("TRAINING AUTOENCODER")
        print("="*80)
        
        # Initialize model
        model = AutoEncoder(
            hidden_neurons=[X_train.shape[1] // 2, X_train.shape[1] // 4, X_train.shape[1] // 4, X_train.shape[1] // 2],
            contamination=self.contamination,
            epochs=50,
            batch_size=32,
            verbose=0,
            random_state=self.random_state
        )
        
        print(f"Model parameters:")
        print(f"  - hidden_layers: [input, {X_train.shape[1] // 2}, {X_train.shape[1] // 4}, {X_train.shape[1] // 4}, {X_train.shape[1] // 2}, output]")
        print(f"  - contamination: {self.contamination}")
        print(f"  - epochs: 50")
        print(f"  - batch_size: 32")
        
        # Train model
        print(f"\nTraining on {X_train.shape[0]} samples with {X_train.shape[1]} features...")
        model.fit(X_train)
        
        # Predict on training data
        train_predictions = model.predict(X_train)
        train_scores = model.decision_function(X_train)
        
        print(f"Training complete!")
        print(f"  - Anomalies detected in training: {train_predictions.sum()} ({train_predictions.mean():.2%})")
        
        # Store model
        self.models['autoencoder'] = model
        
        results = {
            'model_name': 'Autoencoder',
            'train_predictions': train_predictions,
            'train_scores': train_scores,
        }
        
        # Predict on test data if provided
        if X_test is not None:
            test_predictions = model.predict(X_test)
            test_scores = model.decision_function(X_test)
            
            results['test_predictions'] = test_predictions
            results['test_scores'] = test_scores
            
            print(f"  - Anomalies detected in test: {test_predictions.sum()} ({test_predictions.mean():.2%})")
        
        self.results['autoencoder'] = results
        return results
    
    def train_all_models(self, X_train, X_test=None):
        """
        Train all available models
        
        Args:
            X_train: Training data
            X_test: Test data (optional)
            
        Returns:
            Dictionary of all results
        """
        print("\n" + "="*80)
        print("TRAINING ALL ANOMALY DETECTION MODELS")
        print("="*80)
        print(f"Training data shape: {X_train.shape}")
        if X_test is not None:
            print(f"Test data shape: {X_test.shape}")
        print(f"Expected contamination: {self.contamination:.2%}")
        
        # Train Isolation Forest
        self.train_isolation_forest(X_train, X_test)
        
        # Train One-Class SVM
        self.train_one_class_svm(X_train, X_test)
        
        # Train Autoencoder (if available)
        if PYOD_AVAILABLE:
            self.train_autoencoder(X_train, X_test)
        
        print("\n" + "="*80)
        print("ALL MODELS TRAINED SUCCESSFULLY")
        print("="*80)
        print(f"Total models trained: {len(self.models)}")
        
        return self.results
    
    def evaluate_models(self, y_true, dataset='test'):
        """
        Evaluate all trained models against ground truth
        
        Args:
            y_true: True labels (0 = normal, 1 = anomaly)
            dataset: 'train' or 'test'
            
        Returns:
            Evaluation metrics for all models
        """
        print("\n" + "="*80)
        print(f"MODEL EVALUATION ({dataset.upper()} SET)")
        print("="*80)
        
        evaluation_results = {}
        
        for model_name, results in self.results.items():
            predictions_key = f'{dataset}_predictions'
            scores_key = f'{dataset}_scores'
            
            if predictions_key not in results:
                continue
            
            y_pred = results[predictions_key]
            scores = results[scores_key]
            
            print(f"\n{results['model_name']}:")
            print("-" * 40)
            
            # Calculate metrics
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average='binary', zero_division=0
            )
            
            # Calculate ROC AUC
            try:
                roc_auc = roc_auc_score(y_true, scores)
            except:
                roc_auc = None
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            if roc_auc is not None:
                print(f"  ROC AUC:   {roc_auc:.4f}")
            
            print(f"\n  Confusion Matrix:")
            print(f"    True Negatives:  {tn}")
            print(f"    False Positives: {fp}")
            print(f"    False Negatives: {fn}")
            print(f"    True Positives:  {tp}")
            
            # Detailed classification report
            print(f"\n  Classification Report:")
            report = classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly'])
            print("  " + report.replace('\n', '\n  '))
            
            # Store results
            evaluation_results[model_name] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'confusion_matrix': cm,
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn
            }
        
        return evaluation_results
    
    def get_best_model(self, evaluation_results):
        """
        Determine the best model based on F1-score
        
        Args:
            evaluation_results: Dictionary of evaluation metrics
            
        Returns:
            Name of the best model
        """
        best_model = max(evaluation_results.items(), 
                        key=lambda x: x[1]['f1_score'])
        
        print("\n" + "="*80)
        print("BEST MODEL")
        print("="*80)
        print(f"Model: {best_model[0]}")
        print(f"F1-Score: {best_model[1]['f1_score']:.4f}")
        print(f"Precision: {best_model[1]['precision']:.4f}")
        print(f"Recall: {best_model[1]['recall']:.4f}")
        
        return best_model[0], best_model[1]


def main():
    """Test anomaly detection models"""
    print("Testing Anomaly Detection Models")
    print("="*80)
    
    # Load preprocessed data
    try:
        from preprocessing import LogPreprocessor
        
        # Load raw data
        df = pd.read_csv('logs.csv')
        print(f"\nLoaded data: {df.shape}")
        
        # Preprocess
        preprocessor = LogPreprocessor()
        df_processed, X, feature_names = preprocessor.preprocess(df, fit=True)
        
        # Get ground truth labels
        y = df['is_anomaly'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"\nTrain set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Training set anomaly rate: {y_train.mean():.2%}")
        print(f"Test set anomaly rate: {y_test.mean():.2%}")
        
        # Train models
        detector = AnomalyDetector(contamination=0.1, random_state=42)
        results = detector.train_all_models(X_train, X_test)
        
        # Evaluate models
        evaluation_results = detector.evaluate_models(y_test, dataset='test')
        
        # Get best model
        best_model, best_metrics = detector.get_best_model(evaluation_results)
        
    except FileNotFoundError:
        print("\nError: logs.csv not found. Please run data_generator.py first.")
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
