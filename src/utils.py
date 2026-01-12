import pandas as pd
import numpy as np
import os

def load_sample_data():
    """Load sample data for visualization"""
    # Generate synthetic data similar to your notebook
    dates = pd.date_range('2015-01-01', '2020-12-31', freq='H')
    actual_temp = 15 + 10 * np.sin(2*np.pi*dates.dayofyear/365) + \
                  2 * np.sin(2*np.pi*dates.hour/24) + \
                  np.random.normal(scale=3, size=len(dates))
    
    nwp_temp = actual_temp + \
               1.5 * np.sin(2*np.pi*dates.month/12) + \
               0.5 * np.cos(2*np.pi*dates.hour/24) + \
               np.random.normal(scale=1.5, size=len(dates))
    
    df = pd.DataFrame({
        'datetime': dates,
        'actual_temp': actual_temp,
        'nwp_temp': nwp_temp,
        'month': dates.month,
        'hour': dates.hour
    })
    return df