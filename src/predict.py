import tensorflow as tf
import joblib
import numpy as np
import os
from pathlib import Path

def load_artifacts():
    """Load model and scaler with proper path resolution"""
    model_path = Path(__file__).parent.parent / 'models' / 'nwp_bias_correction.keras'
    scaler_path = Path(__file__).parent.parent / 'models' / 'scaler.pkl'
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found at {scaler_path}")
    
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_corrected_temp(nwp_temp, month, hour):
    """Predict corrected temperature for single input"""
    model, scaler = load_artifacts()
    X = np.array([[nwp_temp, month, hour]])
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)[0][0]

def predict_batch(df):
    """Predict corrected temperatures for a batch of inputs"""
    model, scaler = load_artifacts()
    X = df[['nwp_temp', 'month', 'hour']].values
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled).flatten()
    return predictions