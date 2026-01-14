# NWP Temperature Bias Correction System

A Streamlit application that demonstrates deep learning-based bias correction for Numerical Weather Prediction (NWP) temperature forecasts.

## Features

- Real-time temperature bias correction using trained neural network
- Interactive visualization of historical temperature patterns
- Monthly trends and diurnal cycle analysis
- Temperature fluctuation matrix

## How to Run Locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit app:
```bash
streamlit run app.py
```

## Deployment

This app is deployed on Streamlit Community Cloud at:
https://nwp-bias-correction-demo.streamlit.app

## Model Architecture

- Input: NWP temperature + temporal features (month, hour)
- Hidden layers: 64 → 32 → 16 neurons with ReLU activation
- Output: Corrected temperature
- Training data: 5 years of hourly temperatures
- Performance: MAE of 0.68°C on test set