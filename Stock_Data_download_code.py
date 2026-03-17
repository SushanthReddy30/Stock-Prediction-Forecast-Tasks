#Incase, if the stock data csv file is not working or not available, then run the below code to get the stock data from Yahoo finance and save it in a csv file.

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

def get_stock_data(tickers):
    """
    Fetch and process stock data for given tickers
    """
    # Calculate date range (10 years from today)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=3650)  # approximately 10 years
    
    all_data = []
    
    # Process one ticker at a time
    for ticker in tickers:
        try:
            print(f"Fetching data for {ticker}")
            stock = yf.Ticker(ticker)
            df = stock.history(start=start_date, end=end_date)
            df = df.reset_index()[['Date', 'Close']]
            df['Date'] = df['Date'].dt.date
            df['Ticker'] = ticker
            all_data.append(df)
            print(f"Successfully processed {ticker}") 
        except Exception as e:
            print(f"Error processing {ticker}: {str(e)}")
    
    # Combine all data
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Save to CSV
        output_file = 'new_stock_data.csv'
        combined_df.to_csv(output_file, index=False, date_format='%Y-%m-%d')
        print(f"\nData saved to {output_file}")
        print(f"Total records: {len(combined_df)}")
    else:
        print("No data was successfully fetched")

# List of available NIFTY50 & NIFTY Nxt50 stock tickers
tickers = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "BAJFINANCE.NS",
    "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "MARUTI.NS", "HCLTECH.NS",
    "ASIANPAINT.NS", "M&M.NS", "TATASTEEL.NS", "SUNPHARMA.NS", "WIPRO.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "POWERGRID.NS", "NTPC.NS", "JSWSTEEL.NS",
    "TECHM.NS", "TITAN.NS", "TATAMOTORS.NS", "BAJAJ-AUTO.NS", "ONGC.NS",
    "CIPLA.NS", "DIVISLAB.NS", "GRASIM.NS", "DRREDDY.NS", "ADANIPORTS.NS",
    "COALINDIA.NS", "HINDALCO.NS", "BRITANNIA.NS", "HEROMOTOCO.NS", "INDUSINDBK.NS",
    "TATACONSUM.NS", "BAJAJFINSV.NS", "SHREECEM.NS", "EICHERMOT.NS", "UPL.NS",
    "SBILIFE.NS", "HDFCLIFE.NS", "ADANIENT.NS", "BPCL.NS", "TATAPOWER.NS",
    "BEL.NS", "TRENT.NS", "LICI.NS", "HAL.NS", "ZOMATO.NS",
    "SIEMENS.NS", "DMART.NS", "VBL.NS", "DLF.NS", "PIDILITIND.NS",
    "GODREJCP.NS", "AMBUJACEM.NS", "ICICIGI.NS", "ADANIGREEN.NS", "SBICARD.NS",
    "BANKBARODA.NS", "PNB.NS", "TATACOMM.NS", "INDIGO.NS", "LODHA.NS",
    "JINDALSTEL.NS", "BOSCHLTD.NS", "BIOCON.NS", "MPHASIS.NS", "LUPIN.NS",
    "TATAELXSI.NS", "PAGEIND.NS", "GAIL.NS", "COLPAL.NS", "IGL.NS",
    "MARICO.NS", "BANDHANBNK.NS", "SAIL.NS", "NMDC.NS", "PFC.NS",
    "RECLTD.NS", "SHRIRAMFIN.NS", "TVSMOTOR.NS", "IDFCFIRSTB.NS", "ZYDUSLIFE.NS",
    "INDHOTEL.NS", "CANBK.NS", "ABB.NS", "HAVELLS.NS", "NAUKRI.NS",
    "BERGEPAINT.NS", "MUTHOOTFIN.NS", "AUROPHARMA.NS"
]

if __name__ == "__main__":
    get_stock_data(tickers)