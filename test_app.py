#!/usr/bin/env python3
"""
Test script to verify the Sleep Quality Predictor application
Tests all components and ensures everything works correctly
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class TestSleepQualityPredictor(unittest.TestCase):
    """Test cases for Sleep Quality Predictor components"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment"""
        print("🔧 Setting up test environment...")
        
        # Ensure required files exist
        required_files = [
            'sleep_quality_dataset.csv',
            'sleep_quality_model.pkl',
            'sleep_data_generator.py',
            'sleep_model.py',
            'sleep_gui.py'
        ]
        
        for file in required_files:
            if not os.path.exists(file):
                raise FileNotFoundError(f"Required file not found: {file}")
        
        print("✅ All required files found")
    
    def test_data_generator(self):
        """Test the data generator module"""
        print("\n📊 Testing data generator...")
        
        from sleep_data_generator import generate_sleep_dataset
        
        # Test dataset generation
        df = generate_sleep_dataset(100)
        
        # Check dataset properties
        self.assertEqual(len(df), 100, "Dataset should have 100 records")
        self.assertEqual(len(df.columns), 10, "Dataset should have 10 columns")
        
        # Check for required columns
        required_columns = [
            'sleep_duration', 'bedtime_hour', 'wakeup_hour', 'caffeine_intake',
            'exercise_duration', 'screen_time', 'stress_level', 'mood',
            'interruptions', 'sleep_quality'
        ]
        
        for col in required_columns:
            self.assertIn(col, df.columns, f"Missing column: {col}")
        
        # Check data ranges
        self.assertTrue(df['sleep_duration'].between(3, 12).all(), "Sleep duration should be between 3-12 hours")
        self.assertTrue(df['stress_level'].between(0, 10).all(), "Stress level should be between 0-10")
        self.assertTrue(df['sleep_quality'].between(0, 2).all(), "Sleep quality should be 0, 1, or 2")
        
        print("✅ Data generator tests passed")
    
    def test_sleep_model(self):
        """Test the sleep model functionality"""
        print("\n🤖 Testing sleep model...")
        
        from sleep_model import SleepQualityPredictor
        
        # Initialize predictor
        predictor = SleepQualityPredictor()
        
        # Test model loading
        predictor.load_model('sleep_quality_model.pkl')
        self.assertIsNotNone(predictor.best_model, "Model should be loaded")
        self.assertIsNotNone(predictor.feature_names, "Feature names should be loaded")
        
        # Test prediction
        test_input = {
            'sleep_duration': 7.5,
            'bedtime_hour': 23.0,
            'wakeup_hour': 7.0,
            'caffeine_intake': 1,
            'exercise_duration': 30,
            'screen_time': 30,
            'stress_level': 5,
            'mood': 1,
            'interruptions': 0
        }
        
        predicted_quality, probabilities = predictor.predict_sleep_quality(test_input)
        
        # Check prediction format
        self.assertIn(predicted_quality, ['Poor', 'Average', 'Good'], "Prediction should be valid quality")
        self.assertEqual(len(probabilities), 3, "Should have probabilities for all 3 categories")
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=2, msg="Probabilities should sum to 1")
        
        print("✅ Sleep model tests passed")
    
    def test_gui_components(self):
        """Test GUI components (without launching GUI)"""
        print("\n🖥️ Testing GUI components...")
        
        try:
            import tkinter as tk
            from tkinter import ttk
            from sleep_gui import SleepQualityGUI
            
            # Test that GUI can be imported
            self.assertTrue(True, "GUI components should be importable")
            
            # Test that styles can be created
            root = tk.Tk()
            root.withdraw()  # Hide the window
            
            style = ttk.Style()
            style.theme_use('clam')
            
            root.destroy()
            
            print("✅ GUI component tests passed")
            
        except ImportError as e:
            self.fail(f"GUI components import failed: {e}")
    
    def test_data_preprocessing(self):
        """Test data preprocessing functionality"""
        print("\n🔧 Testing data preprocessing...")
        
        from sleep_model import SleepQualityPredictor
        
        # Load test dataset
        df = pd.read_csv('sleep_quality_dataset.csv')
        
        # Initialize predictor and test preprocessing
        predictor = SleepQualityPredictor()
        X, y = predictor.preprocess_data(df)
        
        # Check preprocessing results
        self.assertEqual(len(X), len(df), "Preprocessed X should have same length as original")
        self.assertEqual(len(y), len(df), "Preprocessed y should have same length as original")
        
        # Check for engineered features
        expected_features = [
            'sleep_duration', 'bedtime_hour', 'wakeup_hour', 'caffeine_intake',
            'exercise_duration', 'screen_time', 'stress_level', 'mood', 'interruptions',
            'sleep_efficiency', 'bedtime_score', 'exercise_score', 
            'screen_time_penalty', 'caffeine_penalty'
        ]
        
        for feature in expected_features:
            self.assertIn(feature, X.columns, f"Missing engineered feature: {feature}")
        
        print("✅ Data preprocessing tests passed")
    
    def test_prediction_consistency(self):
        """Test prediction consistency and edge cases"""
        print("\n🎯 Testing prediction consistency...")
        
        from sleep_model import SleepQualityPredictor
        
        predictor = SleepQualityPredictor()
        predictor.load_model('sleep_quality_model.pkl')
        
        # Test edge cases
        edge_cases = [
            {
                'name': 'Minimum values',
                'data': {
                    'sleep_duration': 3.0,
                    'bedtime_hour': 18.0,
                    'wakeup_hour': 4.0,
                    'caffeine_intake': 0,
                    'exercise_duration': 0,
                    'screen_time': 0,
                    'stress_level': 0,
                    'mood': 0,
                    'interruptions': 0
                }
            },
            {
                'name': 'Maximum values',
                'data': {
                    'sleep_duration': 12.0,
                    'bedtime_hour': 3.0,
                    'wakeup_hour': 11.0,
                    'caffeine_intake': 3,
                    'exercise_duration': 180,
                    'screen_time': 240,
                    'stress_level': 10,
                    'mood': 3,
                    'interruptions': 1
                }
            }
        ]
        
        for case in edge_cases:
            predicted_quality, probabilities = predictor.predict_sleep_quality(case['data'])
            
            # Validate prediction
            self.assertIn(predicted_quality, ['Poor', 'Average', 'Good'], 
                         f"Invalid prediction for {case['name']}")
            self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=2,
                                   msg=f"Probabilities don't sum to 1 for {case['name']}")
        
        print("✅ Prediction consistency tests passed")
    
    def test_history_functionality(self):
        """Test history tracking functionality"""
        print("\n📝 Testing history functionality...")
        
        # Test history file creation
        test_history = [
            {
                'timestamp': datetime.now().isoformat(),
                'input_data': {'sleep_duration': 7.0},
                'predicted_quality': 'Average',
                'probabilities': {'Poor': 0.2, 'Average': 0.6, 'Good': 0.2}
            }
        ]
        
        # Save test history
        with open('test_history.json', 'w') as f:
            json.dump(test_history, f)
        
        # Load and verify
        with open('test_history.json', 'r') as f:
            loaded_history = json.load(f)
        
        self.assertEqual(len(loaded_history), 1, "History should have 1 entry")
        self.assertEqual(loaded_history[0]['predicted_quality'], 'Average', "Quality should match")
        
        # Clean up
        os.remove('test_history.json')
        
        print("✅ History functionality tests passed")

def run_integration_test():
    """Run integration test for the complete application"""
    print("\n🔗 Running Integration Test...")
    print("=" * 50)
    
    try:
        # Test complete workflow
        from sleep_model import SleepQualityPredictor
        from sleep_data_generator import generate_sleep_dataset
        
        # 1. Generate fresh dataset
        print("1. Generating test dataset...")
        df = generate_sleep_dataset(50)
        test_file = 'test_dataset.csv'
        df.to_csv(test_file, index=False)
        
        # 2. Train new model
        print("2. Training model...")
        predictor = SleepQualityPredictor()
        X, y = predictor.preprocess_data(df)
        model_scores = predictor.train_models(X, y)
        
        # 3. Test predictions
        print("3. Testing predictions...")
        test_inputs = [
            {
                'sleep_duration': 8.0,
                'bedtime_hour': 22.0,
                'wakeup_hour': 6.0,
                'caffeine_intake': 0,
                'exercise_duration': 60,
                'screen_time': 15,
                'stress_level': 2,
                'mood': 0,
                'interruptions': 0
            },
            {
                'sleep_duration': 5.0,
                'bedtime_hour': 2.0,
                'wakeup_hour': 7.0,
                'caffeine_intake': 3,
                'exercise_duration': 0,
                'screen_time': 120,
                'stress_level': 9,
                'mood': 3,
                'interruptions': 1
            }
        ]
        
        for i, test_input in enumerate(test_inputs, 1):
            predicted_quality, probabilities = predictor.predict_sleep_quality(test_input)
            print(f"   Test {i}: {predicted_quality} (Confidence: {max(probabilities.values()):.1%})")
        
        # 4. Save test model
        test_model_file = 'test_model.pkl'
        predictor.save_model(test_model_file)
        
        print("4. Integration test completed successfully!")
        
        # Clean up test files
        os.remove(test_file)
        os.remove(test_model_file)
        
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Sleep Quality Predictor - Test Suite")
    print("=" * 60)
    
    # Run unit tests
    print("🔬 Running Unit Tests...")
    print("=" * 40)
    
    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSleepQualityPredictor)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=0)
    result = runner.run(suite)
    
    # Check results
    if result.wasSuccessful():
        print("\n✅ All unit tests passed!")
    else:
        print(f"\n❌ {len(result.failures)} test(s) failed")
        print(f"❌ {len(result.errors)} error(s) occurred")
        return False
    
    # Run integration test
    integration_success = run_integration_test()
    
    if integration_success:
        print("\n🎉 All tests passed successfully!")
        print("=" * 60)
        print("🚀 The Sleep Quality Predictor is ready to use!")
        print("\n📋 To start the application:")
        print("   python main.py")
        print("\n💡 Or run the GUI directly:")
        print("   python sleep_gui.py")
        return True
    else:
        print("\n❌ Integration test failed")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
