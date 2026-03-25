import streamlit as st
import pandas as pd
from linearegression import CustomLinearRegression

# 1. Set up the web page title and description
st.title("🚗 AI Car Price Predictor")
st.write("Welcome to the custom AI estimation tool. Adjust the features below to predict the selling price of a used car!")

# 2. Train the AI behind the scenes automatically
# The @st.cache_data tells the website to only train the AI once to keep the site super fast!
@st.cache_data
def train_model():
    # Load and clean the data exactly like we did in the notebook
    df = pd.read_csv('carData.csv')
    df.columns = df.columns.str.strip()
    df['Age'] = 2026 - df['Year']
    df['Transmission'] = df['Transmission'].str.strip()
    df['Transmission_Encoded'] = df['Transmission'].map({'Manual': 0, 'Automatic': 1})
    
    # Define inputs and target
    X = df[['Age', 'Kms_Driven', 'Transmission_Encoded']]
    y = df['Selling_Price']
    
    # Train YOUR custom AI brain
    model = CustomLinearRegression()
    model.fit(X, y)
    return model

my_ai = train_model()

# 3. Create the user interface (Sliders and Dropdowns)
st.subheader("Car Details")
age = st.slider("Age of the Car (Years)", min_value=0, max_value=25, value=6)
kms = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=100000, step=1000)
transmission = st.selectbox("Transmission Type", ["Manual", "Automatic"])

# 4. Convert UI text back into the numbers the AI understands
trans_encoded = 0 if transmission == "Manual" else 1

# 5. Make the prediction when the user clicks the magic button!
if st.button("Predict Price!", type="primary"):
    # Package the user's inputs into a mini-table
    user_car = pd.DataFrame([[age, kms, trans_encoded]], columns=['Age', 'Kms_Driven', 'Transmission_Encoded'])
    
    # Ask the AI for the answer
    predicted_price = my_ai.predict(user_car)
    
    # Show the result in a beautiful green success box
    st.success(f"💰 The AI estimates the selling price to be: **{predicted_price[0]:.2f}**")