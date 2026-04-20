#!/usr/bin/env python3
"""
Quick launch script for Sleep Quality Predictor
This script provides a simple way to start the application
"""

import sys
import os
import subprocess

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        print("❌ Python 3.7 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    return True

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False

def launch_gui():
    """Launch the GUI application"""
    print(" launching Sleep Quality Predictor GUI...")
    try:
        # Import and launch the enhanced GUI
        from sleep_gui_enhanced import ModernSleepQualityGUI
        import tkinter as tk
        
        root = tk.Tk()
        app = ModernSleepQualityGUI(root)
        
        print(" GUI launched successfully!")
        print(" Enter your sleep data and click 'Predict' to get started!")
        print(" Close the window to exit the application")
        
        root.mainloop()
        
    except ImportError as e:
        print(f" Import error: {e}")
        print(" Try installing dependencies first: python run_app.py --install")
        return False
    except Exception as e:
        print(f" Error launching GUI: {e}")
        return False
    
    return True

def show_help():
    """Show help information"""
    print("""
🌙 Sleep Quality Predictor - Quick Launch Script

Usage:
    python run_app.py [options]

Options:
    --install     Install required dependencies
    --test        Run all tests
    --demo        Run demo with examples
    --help        Show this help message
    (no args)     Launch the GUI application

Examples:
    python run_app.py              # Launch GUI
    python run_app.py --install    # Install dependencies
    python run_app.py --test       # Run tests
    python run_app.py --demo       # Run demo

Features:
    🤖 ML-powered sleep quality predictions
    📊 Interactive GUI with visualizations
    💡 Personalized sleep recommendations
    📈 Track sleep quality trends over time
    🎯 Uses Random Forest, Logistic Regression, Decision Tree, and SVM

For more information, see README.md
""")

def run_tests():
    """Run all tests"""
    print("🧪 Running comprehensive tests...")
    try:
        subprocess.check_call([sys.executable, "test_app.py"])
        return True
    except subprocess.CalledProcessError:
        print("❌ Tests failed")
        return False

def run_demo():
    """Run the demo script"""
    print("🎬 Running demo...")
    try:
        subprocess.check_call([sys.executable, "demo_script.py"])
        return True
    except subprocess.CalledProcessError:
        print("❌ Demo failed")
        return False

def main():
    """Main entry point"""
    print("😴 Sleep Quality Predictor - Quick Launcher")
    print("=" * 50)
    
    # Parse command line arguments
    args = sys.argv[1:] if len(sys.argv) > 1 else []
    
    if "--help" in args or "-h" in args:
        show_help()
        return True
    
    if "--install" in args:
        if not check_python_version():
            return False
        return install_dependencies()
    
    if "--test" in args:
        return run_tests()
    
    if "--demo" in args:
        return run_demo()
    
    # Default behavior: launch GUI
    if not check_python_version():
        return False
    
    # Check if required files exist
    required_files = ['sleep_quality_model.pkl', 'sleep_gui.py']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ Required files missing:")
        for f in missing_files:
            print(f"   - {f}")
        print("\n💡 Try running 'python main.py' first to set up the application")
        return False
    
    return launch_gui()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
