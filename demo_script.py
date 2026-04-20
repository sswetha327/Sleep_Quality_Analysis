#!/usr/bin/env python3
"""
Demo script for Sleep Quality Predictor
Shows example usage and demonstrates the application capabilities
"""

import pandas as pd
import numpy as np
from sleep_model import SleepQualityPredictor
from sleep_data_generator import generate_sleep_dataset
import matplotlib.pyplot as plt
import seaborn as sns

def demo_model_performance():
    """Demonstrate model performance with various test cases"""
    print("🔬 Sleep Quality Predictor - Model Performance Demo")
    print("=" * 60)
    
    # Load the trained model
    predictor = SleepQualityPredictor()
    predictor.load_model('sleep_quality_model.pkl')
    
    # Test cases with different scenarios
    test_cases = [
        {
            'name': 'Perfect Sleep',
            'data': {
                'sleep_duration': 8.0,
                'bedtime_hour': 22.5,
                'wakeup_hour': 6.5,
                'caffeine_intake': 0,  # None
                'exercise_duration': 60,
                'screen_time': 15,
                'stress_level': 2,
                'mood': 0,  # Happy
                'interruptions': 0
            }
        },
        {
            'name': 'Poor Sleep - High Stress',
            'data': {
                'sleep_duration': 5.5,
                'bedtime_hour': 1.0,
                'wakeup_hour': 6.0,
                'caffeine_intake': 3,  # High
                'exercise_duration': 0,
                'screen_time': 120,
                'stress_level': 9,
                'mood': 3,  # Anxious
                'interruptions': 1
            }
        },
        {
            'name': 'Average Sleep - Mixed Habits',
            'data': {
                'sleep_duration': 7.0,
                'bedtime_hour': 23.5,
                'wakeup_hour': 7.0,
                'caffeine_intake': 1,  # Low
                'exercise_duration': 20,
                'screen_time': 45,
                'stress_level': 5,
                'mood': 1,  # Neutral
                'interruptions': 0
            }
        },
        {
            'name': 'Good Sleep - Moderate Exercise',
            'data': {
                'sleep_duration': 7.5,
                'bedtime_hour': 22.0,
                'wakeup_hour': 6.0,
                'caffeine_intake': 1,  # Low
                'exercise_duration': 45,
                'screen_time': 30,
                'stress_level': 3,
                'mood': 0,  # Happy
                'interruptions': 0
            }
        }
    ]
    
    print("\n📊 Test Case Results:")
    print("-" * 60)
    
    for test_case in test_cases:
        predicted_quality, probabilities = predictor.predict_sleep_quality(test_case['data'])
        
        print(f"\n🏷️  {test_case['name']}:")
        print(f"   Predicted Quality: {predicted_quality}")
        print(f"   Confidence Scores:")
        for quality, prob in probabilities.items():
            print(f"      {quality}: {prob:.1%}")
        
        # Show key factors
        data = test_case['data']
        print(f"   Key Factors:")
        print(f"      Sleep Duration: {data['sleep_duration']}h")
        print(f"      Bedtime: {int(data['bedtime_hour'])}:{int((data['bedtime_hour'] % 1) * 60):02d}")
        print(f"      Exercise: {data['exercise_duration']}min")
        print(f"      Screen Time: {data['screen_time']}min")
        print(f"      Stress Level: {data['stress_level']}/10")

def demo_feature_importance():
    """Show feature importance from the trained model"""
    print("\n\n🎯 Feature Importance Analysis")
    print("=" * 60)
    
    predictor = SleepQualityPredictor()
    predictor.load_model('sleep_quality_model.pkl')
    
    feature_importance = predictor.get_feature_importance()
    
    if feature_importance is not None:
        print("\n📈 Top 10 Most Important Factors for Sleep Quality:")
        print("-" * 60)
        
        for i, row in feature_importance.head(10).iterrows():
            importance_pct = row['importance'] * 100
            feature_name = row['feature'].replace('_', ' ').title()
            
            # Add emoji for better visualization
            emoji_map = {
                'Interruptions': '⏰',
                'Sleep Efficiency': '😴',
                'Stress Level': '😰',
                'Sleep Duration': '⏱️',
                'Screen Time': '📱',
                'Exercise Duration': '🏃',
                'Wakeup Hour': '☀️',
                'Mood': '😊',
                'Caffeine Intake': '☕',
                'Bedtime Score': '🌙'
            }
            
            emoji = emoji_map.get(row['feature'], '📊')
            print(f"{emoji} {feature_name:<20}: {importance_pct:.1f}%")

def demo_data_analysis():
    """Analyze the generated dataset"""
    print("\n\n📊 Dataset Analysis")
    print("=" * 60)
    
    # Load dataset
    df = pd.read_csv('sleep_quality_dataset.csv')
    
    print(f"\n📋 Dataset Overview:")
    print(f"   Total Records: {len(df):,}")
    print(f"   Features: {len(df.columns) - 1}")
    
    # Sleep quality distribution
    print(f"\n🎯 Sleep Quality Distribution:")
    quality_counts = df['sleep_quality'].value_counts().sort_index()
    quality_labels = {0: 'Poor', 1: 'Average', 2: 'Good'}
    
    for quality, count in quality_counts.items():
        percentage = (count / len(df)) * 100
        label = quality_labels[quality]
        emoji = {'Poor': '😴', 'Average': '😐', 'Good': '😊'}[label]
        print(f"   {emoji} {label:<8}: {count:,} ({percentage:.1f}%)")
    
    # Key statistics
    print(f"\n📈 Key Statistics:")
    print(f"   Average Sleep Duration: {df['sleep_duration'].mean():.1f} hours")
    print(f"   Average Exercise: {df['exercise_duration'].mean():.0f} minutes")
    print(f"   Average Screen Time: {df['screen_time'].mean():.0f} minutes")
    print(f"   Average Stress Level: {df['stress_level'].mean():.1f}/10")
    
    # Correlations
    print(f"\n🔗 Interesting Correlations:")
    
    # Sleep duration vs quality
    avg_duration_by_quality = df.groupby('sleep_quality')['sleep_duration'].mean()
    print(f"   • Average sleep duration:")
    for quality, duration in avg_duration_by_quality.items():
        label = quality_labels[quality]
        print(f"      - {label}: {duration:.1f} hours")
    
    # Exercise vs quality
    avg_exercise_by_quality = df.groupby('sleep_quality')['exercise_duration'].mean()
    print(f"   • Average exercise duration:")
    for quality, exercise in avg_exercise_by_quality.items():
        label = quality_labels[quality]
        print(f"      - {label}: {exercise:.0f} minutes")

def create_visualization_report():
    """Create a comprehensive visualization report"""
    print("\n\n📊 Generating Visualization Report...")
    print("=" * 60)
    
    # Load dataset
    df = pd.read_csv('sleep_quality_dataset.csv')
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Sleep Quality Analysis Report', fontsize=16, fontweight='bold')
    
    # Color palette
    colors = ['#e74c3c', '#f39c12', '#27ae60']  # Poor, Average, Good
    
    # 1. Sleep Quality Distribution
    quality_counts = df['sleep_quality'].value_counts().sort_index()
    quality_labels = ['Poor', 'Average', 'Good']
    axes[0, 0].pie(quality_counts.values, labels=quality_labels, colors=colors, autopct='%1.1f%%')
    axes[0, 0].set_title('Sleep Quality Distribution')
    
    # 2. Sleep Duration by Quality
    df['quality_label'] = df['sleep_quality'].map({0: 'Poor', 1: 'Average', 2: 'Good'})
    sns.boxplot(data=df, x='quality_label', y='sleep_duration', palette=colors, ax=axes[0, 1])
    axes[0, 1].set_title('Sleep Duration by Quality')
    axes[0, 1].set_ylabel('Hours')
    
    # 3. Exercise vs Sleep Quality
    exercise_by_quality = [df[df['sleep_quality'] == i]['exercise_duration'] for i in range(3)]
    axes[0, 2].hist(exercise_by_quality, bins=20, alpha=0.7, label=quality_labels, color=colors)
    axes[0, 2].set_title('Exercise Distribution by Quality')
    axes[0, 2].set_xlabel('Exercise Duration (minutes)')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].legend()
    
    # 4. Stress Level by Quality
    stress_by_quality = [df[df['sleep_quality'] == i]['stress_level'] for i in range(3)]
    axes[1, 0].hist(stress_by_quality, bins=10, alpha=0.7, label=quality_labels, color=colors)
    axes[1, 0].set_title('Stress Level Distribution by Quality')
    axes[1, 0].set_xlabel('Stress Level (0-10)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    
    # 5. Screen Time vs Sleep Quality
    screen_by_quality = [df[df['sleep_quality'] == i]['screen_time'] for i in range(3)]
    axes[1, 1].hist(screen_by_quality, bins=15, alpha=0.7, label=quality_labels, color=colors)
    axes[1, 1].set_title('Screen Time Distribution by Quality')
    axes[1, 1].set_xlabel('Screen Time Before Bed (minutes)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    
    # 6. Caffeine Intake Impact
    caffeine_labels = ['None', 'Low', 'Moderate', 'High']
    caffeine_quality = pd.crosstab(df['caffeine_intake'], df['sleep_quality'])
    caffeine_quality.index = caffeine_labels
    caffeine_quality.columns = quality_labels
    caffeine_quality.plot(kind='bar', ax=axes[1, 2], color=colors)
    axes[1, 2].set_title('Caffeine Intake vs Sleep Quality')
    axes[1, 2].set_xlabel('Caffeine Intake')
    axes[1, 2].set_ylabel('Count')
    axes[1, 2].legend(title='Sleep Quality')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('sleep_quality_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Visualization report saved as 'sleep_quality_analysis.png'")
    
    # Clean up
    df.drop('quality_label', axis=1, inplace=True)

def main():
    """Run the complete demo"""
    print("🚀 Starting Sleep Quality Predictor Demo")
    print("=" * 60)
    
    # Run all demo functions
    demo_model_performance()
    demo_feature_importance()
    demo_data_analysis()
    create_visualization_report()
    
    print("\n\n🎉 Demo Complete!")
    print("=" * 60)
    print("📁 Generated Files:")
    print("   • sleep_quality_dataset.csv - Training dataset")
    print("   • sleep_quality_model.pkl - Trained ML model")
    print("   • sleep_quality_analysis.png - Visualization report")
    print("\n🎯 Next Steps:")
    print("   1. Run 'python main.py' to launch the GUI application")
    print("   2. Enter your sleep data to get personalized predictions")
    print("   3. Track your sleep quality trends over time")
    print("\n💡 Tip: The GUI will automatically load the trained model and dataset!")

if __name__ == "__main__":
    main()
