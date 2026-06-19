"""
Test Script - Verify Installation and Functionality
Run this to ensure everything is working correctly
"""

import sys
import importlib

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80)


def test_imports():
    """Test if all required packages are installed"""
    print_header("TESTING PACKAGE IMPORTS")
    
    packages = [
        ('pandas', '2.1.0'),
        ('numpy', '1.26.0'),
        ('sklearn', '1.3.0'),
        ('matplotlib', '3.8.0'),
        ('plotly', '5.18.0'),
        ('seaborn', '0.13.0'),
        ('streamlit', '1.29.0'),
    ]
    
    optional_packages = [
        ('pyod', '1.1.0'),
        ('kaleido', '0.2.0'),
        ('scipy', '1.11.0'),
    ]
    
    print("\nRequired Packages:")
    print("-" * 80)
    
    all_passed = True
    for package_name, min_version in packages:
        try:
            if package_name == 'sklearn':
                package = importlib.import_module('sklearn')
            else:
                package = importlib.import_module(package_name)
            
            version = getattr(package, '__version__', 'unknown')
            print(f"  ✓ {package_name:<15} {version:<15} (required: {min_version}+)")
        except ImportError:
            print(f"  ✗ {package_name:<15} NOT INSTALLED (required: {min_version}+)")
            all_passed = False
    
    print("\nOptional Packages:")
    print("-" * 80)
    
    for package_name, min_version in optional_packages:
        try:
            package = importlib.import_module(package_name)
            version = getattr(package, '__version__', 'unknown')
            print(f"  ✓ {package_name:<15} {version:<15} (optional: {min_version}+)")
        except ImportError:
            print(f"  ℹ {package_name:<15} NOT INSTALLED (optional: {min_version}+)")
    
    return all_passed


def test_modules():
    """Test if all project modules can be imported"""
    print_header("TESTING PROJECT MODULES")
    
    modules = [
        'data_generator',
        'preprocessing',
        'models',
        'visualization',
        'main_analysis',
        'dashboard',
        'examples',
        'config',
    ]
    
    all_passed = True
    for module_name in modules:
        try:
            importlib.import_module(module_name)
            print(f"  ✓ {module_name}.py")
        except ImportError as e:
            print(f"  ✗ {module_name}.py - Error: {str(e)}")
            all_passed = False
        except Exception as e:
            print(f"  ⚠ {module_name}.py - Warning: {str(e)}")
    
    return all_passed


def test_data_generation():
    """Test data generation functionality"""
    print_header("TESTING DATA GENERATION")
    
    try:
        from data_generator import LogDataGenerator
        
        print("  Creating generator with 100 samples...")
        generator = LogDataGenerator(n_samples=100, anomaly_ratio=0.1)
        
        print("  Generating data...")
        df = generator.generate()
        
        print(f"  ✓ Generated {len(df)} log entries")
        print(f"  ✓ Columns: {', '.join(df.columns)}")
        print(f"  ✓ Anomaly rate: {df['is_anomaly'].mean():.2%}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        return False


def test_preprocessing():
    """Test preprocessing functionality"""
    print_header("TESTING PREPROCESSING")
    
    try:
        from data_generator import LogDataGenerator
        from preprocessing import LogPreprocessor
        
        # Generate small dataset
        generator = LogDataGenerator(n_samples=100, anomaly_ratio=0.1)
        df = generator.generate()
        
        print("  Creating preprocessor...")
        preprocessor = LogPreprocessor()
        
        print("  Preprocessing data...")
        df_processed, X, feature_names = preprocessor.preprocess(df, fit=True)
        
        print(f"  ✓ Processed {len(df_processed)} logs")
        print(f"  ✓ Generated {X.shape[1]} features")
        print(f"  ✓ Feature matrix shape: {X.shape}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_models():
    """Test model training functionality"""
    print_header("TESTING MODEL TRAINING")
    
    try:
        from data_generator import LogDataGenerator
        from preprocessing import LogPreprocessor
        from models import AnomalyDetector
        
        # Generate small dataset
        generator = LogDataGenerator(n_samples=200, anomaly_ratio=0.1)
        df = generator.generate()
        
        # Preprocess
        preprocessor = LogPreprocessor()
        _, X, _ = preprocessor.preprocess(df, fit=True)
        
        print("  Creating detector...")
        detector = AnomalyDetector(contamination=0.1, random_state=42)
        
        print("  Training Isolation Forest...")
        detector.train_isolation_forest(X)
        
        print("  Training One-Class SVM...")
        detector.train_one_class_svm(X)
        
        print(f"  ✓ Trained {len(detector.models)} models")
        print(f"  ✓ Models: {', '.join(detector.models.keys())}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_visualization():
    """Test visualization functionality"""
    print_header("TESTING VISUALIZATION")
    
    try:
        from visualization import AnomalyVisualizer
        import os
        
        print("  Creating visualizer...")
        visualizer = AnomalyVisualizer(output_dir='test_outputs')
        
        print("  Creating test directory...")
        if os.path.exists('test_outputs'):
            print("  ✓ Output directory exists")
        else:
            print("  ✗ Output directory not created")
            return False
        
        print("  ✓ Visualizer initialized successfully")
        
        # Cleanup
        import shutil
        if os.path.exists('test_outputs'):
            shutil.rmtree('test_outputs')
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        return False


def test_config():
    """Test configuration loading"""
    print_header("TESTING CONFIGURATION")
    
    try:
        from config import get_config, print_config
        
        print("  Loading configuration...")
        config = get_config()
        
        print(f"  ✓ Loaded {len(config)} configuration sections")
        
        sections = ['data_generation', 'model', 'visualization']
        for section in sections:
            section_config = get_config(section)
            print(f"  ✓ {section}: {len(section_config)} settings")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("  AI-POWERED LOG ANOMALY DETECTION - SYSTEM TEST")
    print("="*80)
    print("\nThis script will test all components of the system.")
    print("Please wait while the tests run...\n")
    
    tests = [
        ("Package Imports", test_imports),
        ("Project Modules", test_modules),
        ("Data Generation", test_data_generation),
        ("Preprocessing", test_preprocessing),
        ("Model Training", test_models),
        ("Visualization", test_visualization),
        ("Configuration", test_config),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n  ✗ Unexpected error in {test_name}: {str(e)}")
            results[test_name] = False
    
    # Print summary
    print_header("TEST SUMMARY")
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    print(f"\nTests Passed: {passed}/{total}\n")
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {status:<12} {test_name}")
    
    print("\n" + "="*80)
    
    if passed == total:
        print("  🎉 ALL TESTS PASSED! System is ready to use.")
        print("="*80)
        print("\nNext steps:")
        print("  1. Run: python data_generator.py")
        print("  2. Run: python main_analysis.py")
        print("  3. Run: streamlit run dashboard.py")
        print("\nFor detailed instructions, see QUICKSTART.md")
    else:
        print("  ⚠ SOME TESTS FAILED. Please check the errors above.")
        print("="*80)
        print("\nTroubleshooting:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Check Python version: python --version (3.8+ required)")
        print("  3. Check QUICKSTART.md for detailed instructions")
    
    print("\n")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
