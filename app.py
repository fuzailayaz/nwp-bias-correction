import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.predict import predict_corrected_temp
from src.utils import load_sample_data

# Set page config
st.set_page_config(page_title="NWP Bias Correction", layout="wide")

# Title and description
st.title("🌡️ NWP Temperature Bias Correction System")
st.markdown("""
This dashboard demonstrates a deep learning model that corrects systematic biases 
in Numerical Weather Prediction (NWP) temperature forecasts using historical weather patterns.
""")

# Load sample data for visualization
@st.cache_data
def load_data():
    return load_sample_data()

df = load_data()

# Sidebar controls
st.sidebar.header("Model Input Parameters")
nwp_temp = st.sidebar.slider("NWP Predicted Temperature (°C)", 
                             min_value=-20.0, 
                             max_value=40.0, 
                             value=15.0,
                             step=0.1)
month = st.sidebar.select_slider("Month", 
                                 options=range(1, 13), 
                                 value=6)
hour = st.sidebar.slider("Hour of Day", 
                         min_value=0, 
                         max_value=23, 
                         value=12)

# Main content
col1, col2 = st.columns([1, 2])

with col1:
    # Prediction card
    st.subheader("Bias Correction")
    try:
        corrected_temp = predict_corrected_temp(nwp_temp, month, hour)
        delta = corrected_temp - nwp_temp
        
        st.metric("NWP Prediction", f"{nwp_temp:.1f}°C")
        st.metric("Corrected Temperature", 
                  f"{corrected_temp:.1f}°C", 
                  f"{delta:+.1f}°C",
                  delta_color="inverse" if delta > 0 else "normal")
        
        # Explanation
        st.info(f"""
        The model detected a {'positive' if delta > 0 else 'negative'} bias of {abs(delta):.1f}°C.
        This correction is based on historical patterns for:
        - Month: {month} ({pd.to_datetime(f'2020-{month}-01').strftime('%B')})
        - Hour: {hour}:00
        """)
    except Exception as e:
        st.error(f"Model loading error: {str(e)}")

with col2:
    # Data visualization
    st.subheader("Historical Temperature Patterns")
    tab1, tab2, tab3 = st.tabs(["Monthly Trends", "Diurnal Cycle", "Fluctuation Matrix"])
    
    with tab1:
        monthly_avg = df.groupby('month')[['actual_temp', 'nwp_temp']].mean().reset_index()
        fig = px.line(monthly_avg, 
                      x='month', 
                      y=['actual_temp', 'nwp_temp'],
                      labels={'value': 'Temperature (°C)', 'month': 'Month'},
                      title="Average Monthly Temperatures")
        fig.update_layout(legend_title_text='')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        hourly_avg = df.groupby('hour')[['actual_temp', 'nwp_temp']].mean().reset_index()
        fig = px.line(hourly_avg, 
                      x='hour', 
                      y=['actual_temp', 'nwp_temp'],
                      labels={'value': 'Temperature (°C)', 'hour': 'Hour of Day'},
                      title="Average Diurnal Temperature Cycle")
        fig.update_layout(legend_title_text='')
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        # Fluctuation Matrix
        fluctuation_matrix = df.pivot_table(index='month', columns='hour', values='nwp_temp', aggfunc='mean')
        fig = px.imshow(fluctuation_matrix, 
                        labels=dict(x="Hour of Day", y="Month", color="NWP Temp (°C)"),
                        x=fluctuation_matrix.columns,
                        y=fluctuation_matrix.index,
                        title="Fluctuation Matrix of NWP Temperatures")
        st.plotly_chart(fig, use_container_width=True)

# Model explanation
st.subheader("How the Model Works")
st.markdown("""
The bias correction neural network was trained on historical data showing systematic differences 
between NWP forecasts and actual observed temperatures. Key features:

1. **Architecture**:
   - Input layer: NWP temp + temporal features (month, hour)
   - Hidden layers: 64 → 32 → 16 neurons with ReLU activation
   - Output: Single value (corrected temperature)

2. **Training**:
   - Data: 5 years of hourly temperatures from New York
   - Loss: Mean Squared Error (MSE)
   - Optimizer: Adam with learning rate 0.001

3. **Performance**:
   - Mean Absolute Error: 0.68°C on test set
   - Captures ~92% of variance in temperature errors
""")

# Add a sample of the raw data
if st.checkbox("Show sample raw data"):
    st.dataframe(df.sample(10))
