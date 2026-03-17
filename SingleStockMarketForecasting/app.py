import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
import os


# Load the saved LSTM model
model = load_model('lstm_stock_model.h5')

# Streamlit app layout
st.title("Stock Prediction and Forecasting Application")

# User input for selecting stock ticker and date range
st.sidebar.header("Stock Data Selection")
selected_stock = st.sidebar.text_input("Enter Stock Ticker (e.g., AAPL, MSFT):", "AAPL")
start_date = st.sidebar.date_input("Start Date:", pd.to_datetime("2013-01-01"))
end_date = st.sidebar.date_input("End Date:", pd.Timestamp.today())

# Fetch stock data using yfinance
try:
    stockdata_df = yf.download(selected_stock, start=start_date, end=end_date)
    if stockdata_df.empty:
        st.error("No data found for the selected stock and date range.")
    else:
        st.write(f"Displaying data for {selected_stock}")
        st.write(stockdata_df.head())

        # Plot actual stock prices
        st.subheader("Actual Stock Prices")
        actual_prices = stockdata_df['High']
        plt.figure(figsize=(10, 5))
        plt.plot(actual_prices, label='Actual Prices', color='blue')
        plt.title(f"Actual Stock Prices for {selected_stock}")
        plt.xlabel("Days")
        plt.ylabel("Stock Prices")
        plt.legend()
        st.pyplot(plt)

        # Prepare data for forecasting
        scaler = MinMaxScaler(feature_range=(0, 1))
        df_high = scaler.fit_transform(stockdata_df['High'].values.reshape(-1, 1))
        
        # Forecast the next 28 days
        st.header("Real-Time Forecasting")
        time_step = 100

        if len(df_high) >= time_step:
            temp_input = list(df_high[-time_step:].flatten())
            lst_output = []
            nextNumberOfDays = 28

            for i in range(nextNumberOfDays):
                x_input = np.array(temp_input[-time_step:]).reshape(1, time_step, 1)
                yhat = model.predict(x_input, verbose=0)
                temp_input.extend(yhat[0].tolist())
                lst_output.extend(yhat.tolist())

            forecast_result = scaler.inverse_transform(lst_output)
            st.write("Forecasted Values:")
            st.write(forecast_result.flatten())

            # Plot the forecast
            st.subheader("Forecast Plot")
            plt.figure(figsize=(10, 5))
            plt.plot(range(len(actual_prices), len(actual_prices) + len(forecast_result)), forecast_result, label='Forecast', color='red')
            plt.title(f"Forecasted Stock Prices for {selected_stock}")
            plt.xlabel("Days")
            plt.ylabel("Stock Prices")
            plt.legend()
            st.pyplot(plt)
        else:
            st.warning("Not enough data for forecasting. Please select a larger date range.")
except Exception as e:
    st.error(f"An error occurred: {e}")
