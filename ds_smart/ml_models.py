import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import warnings
warnings.filterwarnings('ignore')

class SmartCityPredictor:
    def __init__(self):
        self.models = {}
        
    def prepare_time_features(self, df, date_col):
        """Extract time-based features"""
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df['year'] = df[date_col].dt.year
        df['month'] = df[date_col].dt.month
        df['day'] = df[date_col].dt.day
        df['dayofweek'] = df[date_col].dt.dayofweek
        df['quarter'] = df[date_col].dt.quarter
        return df
    
    def train_aqi_predictor(self, env_data):
        """Train AQI prediction model"""
        df = self.prepare_time_features(env_data, 'date')
        
        # Features for AQI prediction
        features = ['temperature', 'humidity', 'month', 'dayofweek', 'quarter']
        X = df[features]
        y = df['aqi']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.models['aqi'] = {
            'model': model,
            'features': features,
            'mae': mae,
            'r2': r2
        }
        
        return model, mae, r2
    
    def train_traffic_predictor(self, traffic_data):
        """Train traffic congestion prediction model"""
        df = traffic_data.copy()
        df['datetime'] = pd.to_datetime(df['datetime'])
        df['hour'] = df['datetime'].dt.hour
        df['dayofweek'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month
        
        # Features for traffic prediction
        features = ['hour', 'dayofweek', 'month']
        X = df[features]
        y = df['congestion_level']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.models['traffic'] = {
            'model': model,
            'features': features,
            'mae': mae,
            'r2': r2
        }
        
        return model, mae, r2
    
    def train_energy_predictor(self, energy_data):
        """Train energy consumption prediction model"""
        df = self.prepare_time_features(energy_data, 'date')
        
        # Encode categorical variables
        df_encoded = pd.get_dummies(df, columns=['sector'])
        
        # Features for energy prediction
        feature_cols = [col for col in df_encoded.columns if col.startswith('sector_') or col in ['month', 'dayofweek', 'quarter']]
        df_encoded = df_encoded.dropna(subset=feature_cols + ['consumption_mwh'])
        X = df_encoded[feature_cols]
        y = df_encoded['consumption_mwh']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.models['energy'] = {
            'model': model,
            'features': feature_cols,
            'mae': mae,
            'r2': r2
        }
        
        return model, mae, r2
    
    def predict_future_aqi(self, temperature, humidity, month, dayofweek, quarter):
        """Predict AQI for given conditions"""
        if 'aqi' not in self.models:
            return None
        
        model = self.models['aqi']['model']
        features = np.array([[temperature, humidity, month, dayofweek, quarter]])
        prediction = model.predict(features)[0]
        return max(0, prediction)
    
    def predict_traffic_congestion(self, hour, dayofweek, month):
        """Predict traffic congestion for given time"""
        if 'traffic' not in self.models:
            return None
        
        model = self.models['traffic']['model']
        features = np.array([[hour, dayofweek, month]])
        prediction = model.predict(features)[0]
        return max(0, min(100, prediction))
    
    def get_model_performance(self):
        """Get performance metrics for all models"""
        performance = {}
        for model_name, model_info in self.models.items():
            performance[model_name] = {
                'MAE': round(model_info['mae'], 2),
                'R²': round(model_info['r2'], 3)
            }
        return performance
    
    def save_models(self, filepath='models/smart_city_models.pkl'):
        """Save trained models"""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.models, f)
    
    def load_models(self, filepath='models/smart_city_models.pkl'):
        """Load trained models"""
        try:
            with open(filepath, 'rb') as f:
                self.models = pickle.load(f)
            return True
        except FileNotFoundError:
            return False

def train_all_models():
    """Train all ML models and save them"""
    # Load data
    env_data = pd.read_csv('data/environment_data.csv')
    traffic_data = pd.read_csv('data/traffic_data.csv')
    energy_data = pd.read_csv('data/energy_data.csv')
    
    # Initialize predictor
    predictor = SmartCityPredictor()
    
    # Train models
    print("Training AQI prediction model...")
    predictor.train_aqi_predictor(env_data)
    
    print("Training traffic prediction model...")
    predictor.train_traffic_predictor(traffic_data)
    
    print("Training energy prediction model...")
    predictor.train_energy_predictor(energy_data)
    
    # Save models
    predictor.save_models()
    
    # Print performance
    performance = predictor.get_model_performance()
    print("\nModel Performance:")
    for model, metrics in performance.items():
        print(f"{model.upper()}: MAE={metrics['MAE']}, R²={metrics['R²']}")
    
    return predictor

if __name__ == "__main__":
    train_all_models()