from keras.models import load_model
import numpy as np

# Load the trained model
model = load_model("/Users/muhammadfuzailayaz/Downloads/Sem-VIII/INT422/nwp_bias_correction/models/nwp_bias_correction.keras")

def predict_temperature(nwp_temp, month, hour):
    """
    Predict the corrected temperature based on NWP temperature, month, and hour.
    
    Parameters:
    - nwp_temp: The NWP predicted temperature.
    - month: The month of the prediction (1-12).
    - hour: The hour of the prediction (0-23).
    
    Returns:
    - corrected_temp: The corrected temperature.
    """
    input_data = np.array([[nwp_temp, month, hour]])
    
    corrected_temp = model.predict(input_data)
    
    return corrected_temp[0][0]

if __name__ == "__main__":
    
    nwp_temp = 15.0  # NWP predicted temperature
    month = 6        # June
    hour = 12        # Noon
    
    corrected_temp = predict_temperature(nwp_temp, month, hour)
    print(f"Corrected Temperature: {corrected_temp:.2f}°C")
