# app.py

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import date

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

import plotly.graph_objects as go

# --- App Configuration ---
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

# --- Main App ---

st.title('📈 RNN Stock Price Predictor')

st.write("""
This app uses a Long Short-Term Memory (LSTM) Recurrent Neural Network to predict the closing price of a stock. 
Enter a stock ticker, select a date range, and see the model's prediction for the next day!
""")
st.warning('**Disclaimer:** This is an educational tool and should not be used for financial advice or real-world trading. Stock market prediction is inherently unpredictable.')


# --- Sidebar for User Inputs ---
st.sidebar.header('User Input')

# Stock Ticker Input
ticker_symbol = st.sidebar.text_input('Stock Ticker Symbol', 'AAPL').upper()

# Date Range Input
today = date.today()
start_date = st.sidebar.date_input('Start date', date(today.year - 5, today.month, today.day))
end_date = st.sidebar.date_input('End date', today)

# --- Data Loading and Caching ---
@st.cache_data
def load_data(ticker, start, end):
    """Fetches stock data from Yahoo Finance."""
    try:
        data = yf.download(ticker, start=start, end=end)
        if data.empty:
            return None
        data.reset_index(inplace=True)
        return data
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {e}")
        return None

# --- Model Building and Training ---
def create_and_train_model(data):
    """Preprocesses data and trains the LSTM model."""
    # 1. Preprocessing
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1, 1))

    # 2. Create training dataset
    # We will use the last 60 days of data to predict the 61st day
    sequence_length = 60
    X_train, y_train = [], []
    for i in range(sequence_length, len(scaled_data)):
        X_train.append(scaled_data[i-sequence_length:i, 0])
        y_train.append(scaled_data[i, 0])

    X_train, y_train = np.array(X_train), np.array(y_train)

    # Reshape the data for the LSTM model (samples, timesteps, features)
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

    # 3. Build the LSTM Model
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
        LSTM(units=50, return_sequences=False),
        Dense(units=25),
        Dense(units=1)
    ])

    # 4. Compile and Train
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, batch_size=32, epochs=25, verbose=0)
    
    return model, scaler, X_train, y_train

# --- Main Logic ---
if st.sidebar.button('Predict'):
    if not ticker_symbol:
        st.error("Please enter a valid stock ticker symbol.")
    else:
        # Load data
        with st.spinner(f'Loading historical data for {ticker_symbol}...'):
            stock_data = load_data(ticker_symbol, start_date, end_date)

        if stock_data is not None:
            st.subheader(f'Historical Data for {ticker_symbol}')
            
            # Plot raw data
            fig_raw = go.Figure()
            fig_raw.add_trace(go.Scatter(x=stock_data['Date'], y=stock_data['Close'], name='Close Price'))
            fig_raw.update_layout(title_text=f'Historical Closing Price for {ticker_symbol}',
                                  xaxis_rangeslider_visible=True)
            st.plotly_chart(fig_raw, use_container_width=True)

            # Train the model
            with st.spinner('Training the RNN model... This may take a moment.'):
                model, scaler, X_train, y_train = create_and_train_model(stock_data)

            # --- Generate Predictions on Historical Data ---
            predictions = model.predict(X_train)
            predictions = scaler.inverse_transform(predictions) # Un-scale the predictions

            # Prepare data for plotting
            train_df = stock_data.iloc[60:]
            train_df['Predictions'] = predictions

            st.subheader('Model Predictions on Historical Data')
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(x=train_df['Date'], y=train_df['Close'], name='Actual Price'))
            fig_pred.add_trace(go.Scatter(x=train_df['Date'], y=train_df['Predictions'], name='Predicted Price', opacity=0.7))
            fig_pred.update_layout(title_text='Actual vs. Predicted Stock Prices',
                                   xaxis_rangeslider_visible=True)
            st.plotly_chart(fig_pred, use_container_width=True)


            # --- Predict the Next Day ---
            with st.spinner('Predicting the next trading day...'):
                # Get the last 60 days of data from our original set
                last_60_days = stock_data['Close'][-60:].values
                last_60_days_scaled = scaler.transform(last_60_days.reshape(-1, 1))

                # Create a new data point for prediction
                X_pred = []
                X_pred.append(last_60_days_scaled)
                X_pred = np.array(X_pred)
                X_pred = np.reshape(X_pred, (X_pred.shape[0], X_pred.shape[1], 1))

                # Get the predicted scaled price
                pred_price_scaled = model.predict(X_pred)
                
                # Un-scale the price
                pred_price = scaler.inverse_transform(pred_price_scaled)

            st.subheader('Prediction for the Next Trading Day')
            st.success(f'The predicted closing price for {ticker_symbol} is: **${pred_price[0][0]:.2f}**')

        else:
            st.error(f"Could not retrieve data for the ticker '{ticker_symbol}'. Please check if the symbol is correct and exists on Yahoo Finance.")