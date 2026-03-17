#In this code, Model is being trained and saved for each stock and used for prediction, these models & scalers are used in the main.py code.

import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import pickle
import os
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, LSTM
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta

# Define the stock symbols and date range
stocks = ['AAPL', 'GOOGL', 'NVDA', 'AMZN', 'TSLA']
start_date = datetime.now() - timedelta(days=365 * 5)  # 5 years of data
end_date = datetime.now()

# Fetch stock data from Yahoo Finance
data = {}
for stock in stocks:
    stock_data = yf.download(stock, start=start_date, end=end_date)
    
    # Check if 'Adj Close' column exists, otherwise fallback to 'Close'
    if 'Adj Close' in stock_data.columns:
        data[stock] = stock_data['Adj Close']
    elif 'Close' in stock_data.columns:
        data[stock] = stock_data['Close']
    else:
        st.error(f"Data for {stock} is missing both 'Adj Close' and 'Close' columns.")
        continue

# Function to create and train the LSTM model and scaler
def train_model_and_scaler(stock_data):
    # Prepare the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(stock_data.values.reshape(-1, 1))
    
    # Create sequences for LSTM model
    def create_dataset(data, look_back=60):
        X, Y = [], []
        for i in range(len(data) - look_back):
            X.append(data[i:(i + look_back), 0])
            Y.append(data[i + look_back, 0])
        return np.array(X), np.array(Y)
    
    X, Y = create_dataset(scaled_data)
    X = X.reshape(X.shape[0], X.shape[1], 1)  # Reshape for LSTM
    
    # Create a simple LSTM model (small for CPU usage)
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=False, input_shape=(X.shape[1], 1)))
    model.add(Dense(units=1))  # Output layer

    model.compile(optimizer='adam', loss='mean_squared_error')

    # Train the model
    model.fit(X, Y, epochs=5, batch_size=32, verbose=1)  # Reduced epochs for quicker training

    return model, scaler

# Check if models and scalers exist, if not, train them
models = {}
scalers = {}

for stock in stocks:
    model_path = f'models/{stock}_model.h5'
    scaler_path = f'scalers/{stock}_scaler.pkl'
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.write(f"Training model for {stock}...")
        model, scaler = train_model_and_scaler(data[stock])
        
        # Save the model and scaler
        model.save(model_path)
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
    else:
        #st.write(f"Loading existing model for {stock}...")
        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    
    models[stock] = model
    scalers[stock] = scaler

# Define forecasting function
def forecast_prices(stock, days):
    look_back = 60
    last_data = data[stock].values[-look_back:]
    scaled_last_data = scalers[stock].transform(last_data.reshape(-1, 1))
    input_data = scaled_last_data.reshape((1, look_back, 1))

    predictions = []
    for _ in range(days):
        curr_pred = models[stock].predict(input_data)[0]
        predictions.append(curr_pred)
        input_data = np.append(input_data[:, 1:, :], [[curr_pred]], axis=1)

    predictions = scalers[stock].inverse_transform(np.array(predictions))
    return predictions.flatten()

# Streamlit UI
st.title("Stock Market Forecast Analysis")
st.sidebar.header("Forecasting Options")

# Dropdown for selecting forecast period
period = st.sidebar.selectbox("Select Forecast Period", ['1 day', '7 days', '15 days', '1 month', '3 months'])
forecast_days_map = {
    '1 day': 1,
    '7 days': 7,
    '15 days': 15,
    '1 month': 30,
    '3 months': 90
}
forecast_days = forecast_days_map[period]

if st.sidebar.button("Run Forecast"):
    highest_increase_stock = None
    highest_increase_percentage = -np.inf
    results = {}

    for stock in stocks:
        last_price = data[stock].iloc[-1]
        forecasted_prices = forecast_prices(stock, forecast_days)
        first_forecasted_price = forecasted_prices[0]

        # Calculate percentage increase and ensure it's a scalar (not a Series)
        percentage_increase = ((first_forecasted_price - last_price) / last_price) * 100

        # Ensure it's a scalar, not a Series
        if isinstance(percentage_increase, pd.Series):
            percentage_increase = percentage_increase.item()

        results[stock] = percentage_increase

        # Check if the current stock has the highest increase
        if percentage_increase > highest_increase_percentage:
            highest_increase_percentage = percentage_increase
            highest_increase_stock = stock

    st.write(f"### Stock with Highest Increase: {highest_increase_stock}")
    st.write(f"### Percentage Increase: {highest_increase_percentage:.2f}%")

    st.write("## Detailed Forecast")
    for stock, increase in results.items():
        st.write(f"{stock}: {increase:.2f}%")

    # Optionally, plot the forecast for the stock with the highest increase
    forecasted_prices = forecast_prices(highest_increase_stock, forecast_days)
    st.line_chart(forecasted_prices)