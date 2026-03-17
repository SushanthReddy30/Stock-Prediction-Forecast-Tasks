# STOCK PREDICTION & FORECASTING

This folder contains multiple notebooks related to stock market prediction and forecasting using different models and datasets. Below is a brief description of each file:

## Files Overview

### 1. `1_Stock_Market_Prediction.ipynb`
Basic implementation of stock price prediction using historical data.
Includes data visualization and a simple predictive model for trend analysis.

### 2. `2_Stock_Forecasting(ARIMA).ipynb`
Forecasting stock prices using the ARIMA statistical model.
Uses ACF and PACF plots to determine optimal parameters for forecasting.

### 3. `3_Stock_Forecasting(LSTM).ipynb`
Stock forecasting using a single-layer LSTM neural network.
Trained on closing prices to capture temporal patterns in the data.

### 4. `4_Multi_Stock_Forecast.ipynb`
Forecasting using data from 5 different individual stocks.
Applies the same forecasting pipeline across all 5 stocks using a looped approach.

### 5. `5_Multi_Stock_Forecast(main).ipynb`
Forecasting based on sequential data from NIFTY 50 & NIFTY NEXT 50 stocks.
Handles grouped time-series data and generates multi-stock predictions.

### 6. `6_Stock_Forecasting(Stacked_LSTM).ipynb`
Stacked LSTM model for improved long-term forecasting.
Enhances accuracy by using multiple LSTM layers stacked on top of each other.

### 7. `Multi Stock Market Forecast`
This Folder contains Multi Stock Forecast for 5 different individual stocks.
Separate Models and Scalers have been pre-trained and created.
Further, They are used for forecasting based on the given available Ticker. 
Refer the app.py and main.py files for more details.

### 8. `Single Stock Market Forecasting`
This Folder contains a Streamlit-based web application for predicting stock prices using a pre-trained LSTM model.
Users can input a stock ticker and time period of the stock data, visualize historical prices, and view a 28-day future forecast.

## Other Explored Models
- GRU (Gated Recurrent Unit)
- Bidirectional LSTM

## 🛠️ Instructions to Run
1. These files were developed and downloaded from Google Colab.
2. To avoid path or dependency issues, Open any `.ipynb` files using GoogleColab only.
3. Make sure the datasets are correctly downloaded from yfinance(if not provided in the code) before running the cells.

