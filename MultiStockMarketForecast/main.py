import os
import streamlit as st
import yfinance as yf
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta

# Define the stock symbols and date range
stocks = ['AAPL', 'GOOGL', 'NVDA', 'AMZN', 'TSLA']
start_date = datetime.now() - timedelta(days=365 * 20)  # 20 years of data
end_date = datetime.now()

# Fetch stock data from Yahoo Finance
data = {}
for stock in stocks:
    stock_data = yf.download(stock, start=start_date, end=end_date)
    
    # Check if 'Adj Close' column exists, fallback to 'Close' if missing
    if 'Adj Close' in stock_data.columns:
        data[stock] = stock_data['Adj Close']
    elif 'Close' in stock_data.columns:
        data[stock] = stock_data['Close']
    else:
        st.error(f"Error: No valid price data found for {stock}.")
        continue  # Skip this stock and continue with the rest
    
    # Ensure the data is not empty
    if data[stock].empty:
        st.error(f"Error: No data found for {stock}.")
        continue  # Skip this stock and continue with the rest

# Load models and scalers
models = {}
scalers = {}
for stock in stocks:
    model_path = f'models/{stock}_model.h5'
    
    if not os.path.exists(model_path):
        st.error(f"Model file for {stock} not found: {model_path}")
        continue  # Skip this stock and proceed with the others
    
    models[stock] = load_model(model_path)
    with open(f'scalers/{stock}_scaler.pkl', 'rb') as f:
        scalers[stock] = pickle.load(f)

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
    highest_increase_percentage = 0
    results = {}

    for stock in stocks:
        if stock not in data:  # Skip stocks with no data
            continue
        last_price = data[stock].iloc[-1]
        forecasted_prices = forecast_prices(stock, forecast_days)
        first_forecasted_price = forecasted_prices[0]

        percentage_increase = ((first_forecasted_price - last_price) / last_price) * 100
        results[stock] = percentage_increase

        if percentage_increase > highest_increase_percentage:
            highest_increase_percentage = percentage_increase
            highest_increase_stock = stock

    if highest_increase_stock:
        st.write(f"### Stock with Highest Increase: {highest_increase_stock}")
        st.write(f"### Percentage Increase: {highest_increase_percentage:.2f}%")

        st.write("## Detailed Forecast")
        for stock, increase in results.items():
            st.write(f"{stock}: {increase:.2f}%")

        # Optionally, plot the forecast for the stock with the highest increase
        forecasted_prices = forecast_prices(highest_increase_stock, forecast_days)
        st.line_chart(forecasted_prices)
    else:
        st.error("No valid stocks with forecast data available.")