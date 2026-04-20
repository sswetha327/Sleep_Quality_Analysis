import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sleep_dataset(n_samples=1000):
    """
    Generate a realistic sleep quality dataset for training
    """
    np.random.seed(42)
    
    data = []
    
    for i in range(n_samples):
        # Sleep Duration (hours) - normally distributed around 7 hours
        sleep_duration = np.clip(np.random.normal(7, 1.5), 3, 12)
        
        # Bedtime (hour in 24h format) - peak around 10pm-12am
        bedtime_hour = np.clip(np.random.normal(23, 2), 18, 3)
        if bedtime_hour < 0:
            bedtime_hour += 24
            
        # Wake-up time (hour in 24h format) - peak around 6am-8am
        wakeup_hour = np.clip(np.random.normal(7, 1.5), 4, 11)
        
        # Caffeine Intake (0=None, 1=Low, 2=Moderate, 3=High)
        caffeine_intake = np.random.choice([0, 1, 2, 3], p=[0.2, 0.3, 0.35, 0.15])
        
        # Exercise Duration (minutes)
        exercise_duration = np.clip(np.random.exponential(30), 0, 180)
        
        # Screen Time Before Bed (minutes)
        screen_time = np.clip(np.random.exponential(45), 0, 240)
        
        # Stress Level (0-10)
        stress_level = np.clip(np.random.normal(5, 2), 0, 10)
        
        # Mood Before Sleep (0=Happy, 1=Neutral, 2=Sad, 3=Anxious)
        mood = np.random.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1])
        
        # Sleep Interruptions (0=No, 1=Yes)
        interruptions = np.random.choice([0, 1], p=[0.6, 0.4])
        
        # Calculate sleep quality score based on factors
        quality_score = 50  # Base score
        
        # Positive factors
        if 6.5 <= sleep_duration <= 8.5:
            quality_score += 20
        elif 6 <= sleep_duration <= 9:
            quality_score += 10
            
        if 22 <= bedtime_hour <= 24 or 0 <= bedtime_hour <= 1:
            quality_score += 10
            
        if exercise_duration >= 30:
            quality_score += 10
        elif exercise_duration >= 15:
            quality_score += 5
            
        if mood == 0:  # Happy
            quality_score += 10
        elif mood == 1:  # Neutral
            quality_score += 5
            
        # Negative factors
        if caffeine_intake >= 2:
            quality_score -= 10
        elif caffeine_intake == 1:
            quality_score -= 5
            
        if screen_time > 60:
            quality_score -= 15
        elif screen_time > 30:
            quality_score -= 5
            
        if stress_level > 7:
            quality_score -= 15
        elif stress_level > 5:
            quality_score -= 8
            
        if interruptions == 1:
            quality_score -= 20
            
        # Determine sleep quality category
        if quality_score >= 70:
            sleep_quality = 2  # Good
        elif quality_score >= 45:
            sleep_quality = 1  # Average
        else:
            sleep_quality = 0  # Poor
            
        data.append({
            'sleep_duration': sleep_duration,
            'bedtime_hour': bedtime_hour,
            'wakeup_hour': wakeup_hour,
            'caffeine_intake': caffeine_intake,
            'exercise_duration': exercise_duration,
            'screen_time': screen_time,
            'stress_level': stress_level,
            'mood': mood,
            'interruptions': interruptions,
            'sleep_quality': sleep_quality
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    # Generate and save dataset
    df = generate_sleep_dataset(1000)
    df.to_csv('sleep_quality_dataset.csv', index=False)
    print("Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print("\nSleep Quality Distribution:")
    print(df['sleep_quality'].value_counts().sort_index())
    print("\n0 = Poor, 1 = Average, 2 = Good")
