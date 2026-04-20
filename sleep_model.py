import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class SleepQualityPredictor:
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True)
        }
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def preprocess_data(self, df):
        """
        Preprocess the data for training
        """
        # Feature engineering
        df['sleep_efficiency'] = df['sleep_duration'] / 8  # Normalize to 8 hours ideal
        df['bedtime_score'] = np.where(
            (df['bedtime_hour'] >= 22) & (df['bedtime_hour'] <= 24) | 
            (df['bedtime_hour'] >= 0) & (df['bedtime_hour'] <= 1), 1, 0
        )
        df['exercise_score'] = np.where(df['exercise_duration'] >= 30, 1, 0)
        df['screen_time_penalty'] = np.where(df['screen_time'] > 60, 1, 0)
        df['caffeine_penalty'] = np.where(df['caffeine_intake'] >= 2, 1, 0)
        
        # Select features for training
        feature_columns = [
            'sleep_duration', 'bedtime_hour', 'wakeup_hour', 'caffeine_intake',
            'exercise_duration', 'screen_time', 'stress_level', 'mood', 'interruptions',
            'sleep_efficiency', 'bedtime_score', 'exercise_score', 
            'screen_time_penalty', 'caffeine_penalty'
        ]
        
        X = df[feature_columns]
        y = df['sleep_quality']
        
        self.feature_names = feature_columns
        return X, y
    
    def train_models(self, X, y):
        """
        Train all models and select the best one
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        best_score = 0
        model_scores = {}
        
        print("Training models and evaluating performance...")
        print("-" * 50)
        
        for name, model in self.models.items():
            # Train model
            if name == 'SVM':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                score = accuracy_score(y_test, y_pred)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                score = accuracy_score(y_test, y_pred)
            
            model_scores[name] = score
            
            if score > best_score:
                best_score = score
                self.best_model = model
                self.best_model_name = name
                self.X_train = X_train
                self.X_test = X_test
                self.y_train = y_train
                self.y_test = y_test
            
            print(f"{name}: {score:.4f}")
        
        print("-" * 50)
        print(f"Best Model: {self.best_model_name} (Accuracy: {best_score:.4f})")
        
        return model_scores
    
    def get_feature_importance(self):
        """
        Get feature importance from the best model (if available)
        """
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            feature_imp = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            return feature_imp
        else:
            return None
    
    def predict_sleep_quality(self, input_data):
        """
        Predict sleep quality for new input data
        """
        # Convert input to DataFrame
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data.copy()
        
        # Apply same feature engineering
        input_df['sleep_efficiency'] = input_df['sleep_duration'] / 8
        input_df['bedtime_score'] = np.where(
            (input_df['bedtime_hour'] >= 22) & (input_df['bedtime_hour'] <= 24) | 
            (input_df['bedtime_hour'] >= 0) & (input_df['bedtime_hour'] <= 1), 1, 0
        )
        input_df['exercise_score'] = np.where(input_df['exercise_duration'] >= 30, 1, 0)
        input_df['screen_time_penalty'] = np.where(input_df['screen_time'] > 60, 1, 0)
        input_df['caffeine_penalty'] = np.where(input_df['caffeine_intake'] >= 2, 1, 0)
        
        # Select features in correct order
        input_features = input_df[self.feature_names]
        
        # Scale if using SVM
        if self.best_model_name == 'SVM':
            input_features_scaled = self.scaler.transform(input_features)
            prediction = self.best_model.predict(input_features_scaled)
            probabilities = self.best_model.predict_proba(input_features_scaled)
        else:
            prediction = self.best_model.predict(input_features)
            probabilities = self.best_model.predict_proba(input_features)
        
        # Convert prediction to readable format
        quality_map = {0: 'Poor', 1: 'Average', 2: 'Good'}
        predicted_quality = quality_map[prediction[0]]
        
        # Get probability distribution
        prob_dist = {
            'Poor': probabilities[0][0],
            'Average': probabilities[0][1],
            'Good': probabilities[0][2]
        }
        
        return predicted_quality, prob_dist
    
    def save_model(self, filename='sleep_quality_model.pkl'):
        """
        Save the trained model
        """
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filename)
        print(f"Model saved as {filename}")
    
    def load_model(self, filename='sleep_quality_model.pkl'):
        """
        Load a trained model
        """
        model_data = joblib.load(filename)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        print(f"Model loaded from {filename}")
        print(f"Model type: {self.best_model_name}")

if __name__ == "__main__":
    # Generate dataset
    from sleep_data_generator import generate_sleep_dataset
    df = generate_sleep_dataset(1000)
    
    # Initialize and train predictor
    predictor = SleepQualityPredictor()
    X, y = predictor.preprocess_data(df)
    model_scores = predictor.train_models(X, y)
    
    # Save the best model
    predictor.save_model()
    
    # Test with sample input
    sample_input = {
        'sleep_duration': 7.5,
        'bedtime_hour': 23,
        'wakeup_hour': 6.5,
        'caffeine_intake': 1,
        'exercise_duration': 45,
        'screen_time': 30,
        'stress_level': 3,
        'mood': 0,
        'interruptions': 0
    }
    
    predicted_quality, probabilities = predictor.predict_sleep_quality(sample_input)
    print(f"\nSample Prediction: {predicted_quality}")
    print(f"Probabilities: {probabilities}")
    
    # Show feature importance
    feature_importance = predictor.get_feature_importance()
    if feature_importance is not None:
        print("\nFeature Importance:")
        print(feature_importance.head(10))
