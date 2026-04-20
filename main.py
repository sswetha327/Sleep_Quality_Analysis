#!/usr/bin/env python3
"""
Sleep Quality Predictor - Main Application
A comprehensive machine learning application for predicting and improving sleep quality.
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy', 
        'scikit-learn': 'sklearn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'joblib': 'joblib'
    }
    
    missing_packages = []
    
    for display_name, import_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(display_name)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Please install missing packages using:")
        print("   pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed!")
    return True

def setup_environment():
    """Setup the application environment"""
    print("🔧 Setting up Sleep Quality Predictor...")
    
    # Check if model exists, if not train it
    if not os.path.exists('sleep_quality_model.pkl'):
        print("📊 Training ML model (this may take a moment)...")
        try:
            from sleep_model import SleepQualityPredictor
            from sleep_data_generator import generate_sleep_dataset
            
            # Generate dataset
            df = generate_sleep_dataset(1000)
            df.to_csv('sleep_quality_dataset.csv', index=False)
            print("   ✓ Dataset generated")
            
            # Train model
            predictor = SleepQualityPredictor()
            X, y = predictor.preprocess_data(df)
            model_scores = predictor.train_models(X, y)
            predictor.save_model()
            print("   ✓ Model trained and saved")
            
        except Exception as e:
            print(f"   ❌ Error training model: {e}")
            return False
    else:
        print("   ✓ Model already exists")
    
    print("✅ Environment setup complete!")
    return True

def launch_gui():
    """Launch the GUI application"""
    try:
        print("🚀 Launching Sleep Quality Predictor GUI...")
        from sleep_gui_enhanced import ModernSleepQualityGUI
        import tkinter as tk
        
        root = tk.Tk()
        app = ModernSleepQualityGUI(root)
        
        print("✅ GUI launched successfully!")
        print("📝 Enter your sleep data and click 'Predict' to get started!")
        
        root.mainloop()
        
    except Exception as e:
        print(f"❌ Error launching GUI: {e}")
        return False
    
    return True

def show_menu():
    """Show the main menu"""
    print("\n" + "="*60)
    print("😴 SLEEP QUALITY PREDICTOR")
    print("="*60)
    print("A smart way to monitor and improve your sleep")
    print("="*60)
    print("\n📋 Features:")
    print("   • Predict sleep quality based on daily habits")
    print("   • Get personalized recommendations")
    print("   • Track your sleep quality trends")
    print("   • Visualize sleep patterns")
    print("\n🎯 ML Algorithms Used:")
    print("   • Random Forest")
    print("   • Logistic Regression")
    print("   • Decision Tree")
    print("   • Support Vector Machine (SVM)")
    print("\n⚡ Quick Start:")
    print("   1. Launch GUI Application")
    print("   2. Enter your sleep data")
    print("   3. Get predictions and recommendations")
    print("   4. Track your progress over time")
    print("="*60)

def main():
    """Main application entry point"""
    show_menu()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Setup environment
    if not setup_environment():
        sys.exit(1)
    
    # Launch GUI
    if not launch_gui():
        sys.exit(1)

if __name__ == "__main__":
    main()
