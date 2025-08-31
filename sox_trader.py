import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
from datetime import datetime, timedelta
import warnings
import time
import random
warnings.filterwarnings('ignore')

# Import ensemble forecasting system
from forecasting.ensemble_manager import EnsembleManager

# Page configuration
st.set_page_config(
    page_title="SoX Trader - Weekly Trading Signals",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for SoX Trader branding
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .signal-buy {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
        margin: 0.5rem 0;
    }
    .signal-sell {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #f5c6cb;
        margin: 0.5rem 0;
    }
    .signal-hold {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
        margin: 0.5rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
INDICES = {
    "FTSE 100": "^FTSE",
    "NASDAQ Composite": "^IXIC",
    "CAC 40": "^FCHI",
    "DAX": "^GDAXI"
}

# Deployment configuration - set to False to always use fallback in production
ENABLE_DYNAMIC_MARKET_CAP = True

# Static fallback list in case API fails
FALLBACK_FTSE100_COMPANIES = {
    "AstraZeneca": "AZN.L",
    "HSBC Holdings": "HSBA.L",
    "Shell": "SHEL.L",
    "Unilever": "ULVR.L",
    "Rolls-Royce Group": "RR.L"
}

# FTSE 100 constituent tickers for dynamic top 5 selection
FTSE100_CONSTITUENTS = {
    "AstraZeneca": "AZN.L",
    "HSBC Holdings": "HSBA.L",
    "Shell": "SHEL.L",
    "Unilever": "ULVR.L",
    "Rolls-Royce Group": "RR.L",
    "British American Tobacco": "BATS.L",
    "Diageo": "DGE.L",
    "Vodafone": "VOD.L",
    "BP": "BP.L",
    "Lloyds Banking Group": "LLOY.L",
    "Barclays": "BARC.L",
    "Tesco": "TSCO.L",
    "BT Group": "BT-A.L",
    "Rio Tinto": "RIO.L",
    "Aviva": "AV.L",
    "Legal & General": "LGEN.L",
    "National Grid": "NG.L",
    "Sainsbury (J)": "SBRY.L",
    "Marks & Spencer": "MKS.L",
    "Centrica": "CNA.L",
    "Compass Group": "CPG.L",
    "GSK": "GSK.L",
    "Prudential": "PRU.L",
    "Standard Chartered": "STAN.L",
    "Kingfisher": "KGF.L",
    "Next": "NXT.L",
    "Persimmon": "PSN.L",
    "Taylor Wimpey": "TW.L",
    "Barratt Developments": "BDEV.L",
    "Berkeley Group": "BKG.L"
}

# Helper Functions
@st.cache_data(ttl=604800)  # Cache for 1 week (604800 seconds)
def get_top5_ftse100_companies():
    """Dynamically fetch top 5 FTSE 100 companies by market cap."""
    
    # Check if dynamic fetching is disabled
    if not ENABLE_DYNAMIC_MARKET_CAP:
        st.info("🔧 Dynamic market cap fetching is disabled. Using fallback list.")
        return {
            'companies': FALLBACK_FTSE100_COMPANIES,
            'market_caps': {},
            'updated_at': 'Disabled - using fallback'
        }
    
    try:
        company_data = []
        
        # Show update message only during initial load
        with st.spinner("🔄 Updating top 5 FTSE 100 companies based on current market cap..."):
            for i, (name, ticker) in enumerate(FTSE100_CONSTITUENTS.items()):
                try:
                    # Add random delay to avoid rate limiting (0.5-1.5 seconds)
                    time.sleep(random.uniform(0.5, 1.5))
                    
                    # Get company info including market cap with retry logic
                    company = yf.Ticker(ticker)
                    
                    # Try multiple attempts with exponential backoff
                    max_retries = 3
                    for attempt in range(max_retries):
                        try:
                            info = company.info
                            break
                        except Exception as retry_error:
                            if attempt == max_retries - 1:
                                raise retry_error
                            wait_time = (2 ** attempt) + random.uniform(0, 1)
                            time.sleep(wait_time)
                    
                    # Try multiple field names for market cap
                    market_cap = None
                    for field in ['marketCap', 'market_cap', 'MarketCap']:
                        if field in info and info[field] and info[field] > 0:
                            market_cap = info[field]
                            break
                    
                    # If no market cap found, try alternative calculation
                    if not market_cap and 'sharesOutstanding' in info and info['sharesOutstanding']:
                        try:
                            hist = company.history(period="1d", interval="1d")
                            if not hist.empty:
                                current_price = hist['Close'].iloc[-1]
                                market_cap = info['sharesOutstanding'] * current_price
                        except:
                            pass
                    
                    if market_cap and market_cap > 0:
                        company_data.append({
                            'name': name,
                            'ticker': ticker,
                            'market_cap': market_cap
                        })
                    
                except Exception as e:
                    print(f"Error fetching data for {ticker}: {e}")
                    continue
        
        # Sort by market cap and get top 5
        if company_data:
            company_data.sort(key=lambda x: x['market_cap'], reverse=True)
            top_5 = company_data[:5]
            
            top_5_dict = {company['name']: company['ticker'] for company in top_5}
            
            # Store the update time and data for display
            from datetime import datetime
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Create a data structure that includes both the companies and metadata
            result = {
                'companies': top_5_dict,
                'market_caps': {company['name']: company['market_cap'] for company in top_5},
                'updated_at': current_time
            }
            
            return result
        else:
            st.warning("⚠️ Could not fetch market cap data. Using fallback list.")
            st.info("💡 This may be due to network restrictions in the deployment environment. The fallback list contains major FTSE 100 companies.")
            return {
                'companies': FALLBACK_FTSE100_COMPANIES,
                'market_caps': {},
                'updated_at': 'Fallback data (deployment environment)'
            }
            
    except Exception as e:
        st.error(f"Error updating top 5 companies: {e}")
        st.info("Using fallback list of top 5 FTSE 100 companies.")
        st.info("💡 This may be due to network restrictions in the deployment environment. The fallback list contains major FTSE 100 companies.")
        return {
            'companies': FALLBACK_FTSE100_COMPANIES,
            'market_caps': {},
            'updated_at': 'Error - using fallback (deployment environment)'
        }

# Get dynamic top 5 companies
TOP_FTSE100_DATA = get_top5_ftse100_companies()
TOP_FTSE100_COMPANIES = TOP_FTSE100_DATA['companies']

ALL_TICKERS = {**INDICES, **TOP_FTSE100_COMPANIES}

# Initialize ensemble forecasting manager
def get_ensemble_manager():
    """Initialize and return the ensemble forecasting manager"""
    # Version 2.0 - includes risk metrics functionality  
    # Cache temporarily disabled to ensure latest version is used
    if 'ensemble_manager' not in st.session_state:
        st.session_state.ensemble_manager = EnsembleManager()
    return st.session_state.ensemble_manager
@st.cache_data(ttl=3600)
def get_data(ticker, period="1y"):
    """Fetches historical data for a given ticker with error handling."""
    try:
        data = yf.download(ticker, period=period, progress=False)
        if data.empty:
            st.warning(f"No data found for {ticker}. Please check the ticker symbol.")
            return pd.DataFrame()
        
        # Handle MultiIndex columns (when downloading single ticker)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
        
        return data
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=900)  # 15 minute cache for current prices
def get_current_price(ticker):
    """Gets current price data for a ticker."""
    try:
        ticker_obj = yf.Ticker(ticker)
        current_data = ticker_obj.history(period="1d", interval="5m")
        if not current_data.empty:
            # Handle MultiIndex columns if present
            if isinstance(current_data.columns, pd.MultiIndex):
                current_data.columns = current_data.columns.droplevel(1)
            return float(current_data['Close'].iloc[-1])
        return None
    except Exception as e:
        st.error(f"Error fetching current price for {ticker}: {e}")
        return None

def calculate_weekly_indicators(df):
    """Calculates weekly technical indicators optimized for 7-day trading cycles."""
    if df.empty:
        return df
    
    # Debug: Print column names
    print(f"DataFrame columns: {list(df.columns)}")
    
    # Ensure we have the required columns
    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")
        st.error(f"Available columns: {list(df.columns)}")
        return pd.DataFrame()
    
    # Resample to weekly data
    weekly_df = df.resample('W').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()
    
    # Weekly Moving Averages
    weekly_df['SMA_20'] = ta.trend.sma_indicator(weekly_df['Close'], window=20)
    weekly_df['SMA_50'] = ta.trend.sma_indicator(weekly_df['Close'], window=50)
    weekly_df['EMA_12'] = ta.trend.ema_indicator(weekly_df['Close'], window=12)
    weekly_df['EMA_26'] = ta.trend.ema_indicator(weekly_df['Close'], window=26)
    
    # Weekly RSI
    weekly_df['RSI'] = ta.momentum.rsi(weekly_df['Close'], window=14)
    
    # Weekly MACD
    weekly_df['MACD'] = ta.trend.macd(weekly_df['Close'])
    weekly_df['MACD_Signal'] = ta.trend.macd_signal(weekly_df['Close'])
    weekly_df['MACD_Hist'] = ta.trend.macd_diff(weekly_df['Close'])
    
    # Weekly Bollinger Bands
    weekly_df['BB_upper'] = ta.volatility.bollinger_hband(weekly_df['Close'])
    weekly_df['BB_middle'] = ta.volatility.bollinger_mavg(weekly_df['Close'])
    weekly_df['BB_lower'] = ta.volatility.bollinger_lband(weekly_df['Close'])
    
    # Weekly Average True Range (ATR) for volatility
    weekly_df['ATR'] = ta.volatility.average_true_range(
        weekly_df['High'], weekly_df['Low'], weekly_df['Close'], window=14
    )
    
    return weekly_df

def get_individual_signals(df, ensemble_manager):
    """Returns individual signal components for UI display."""
    if df.empty or len(df) < 50:
        return {
            'forecast': 'NEUTRAL',
            'ma': 'NEUTRAL', 
            'rsi': 'NEUTRAL',
            'macd': 'NEUTRAL',
            'bb': 'NEUTRAL'
        }
    
    last_row = df.iloc[-1]
    prev_row = df.iloc[-2]
    current_price = last_row['Close']
    
    # Get ensemble forecast for trend analysis
    forecast_price, upper_range, lower_range, confidence = calculate_ensemble_forecast(df, ensemble_manager)
    
    # Forecast trend signal
    forecast_signal = "NEUTRAL"
    if forecast_price is not None:
        price_change_percent = ((forecast_price - current_price) / current_price) * 100
        if price_change_percent > 1:
            forecast_signal = "BULLISH"
        elif price_change_percent < -0.5:
            forecast_signal = "BEARISH"
        else:
            forecast_signal = "NEUTRAL"
    
    # Moving Average Signals
    ma_signal = "NEUTRAL"
    if not pd.isna(last_row['SMA_20']) and not pd.isna(last_row['SMA_50']):
        if last_row['SMA_20'] > last_row['SMA_50']:
            ma_signal = "BULLISH"
        elif last_row['SMA_20'] < last_row['SMA_50']:
            ma_signal = "BEARISH"
    
    # RSI Signals
    rsi_signal = "NEUTRAL"
    if not pd.isna(last_row['RSI']):
        if last_row['RSI'] < 30:
            rsi_signal = "BULLISH"
        elif last_row['RSI'] > 70:
            rsi_signal = "BEARISH"
    
    # MACD Signals
    macd_signal = "NEUTRAL"
    if not pd.isna(last_row['MACD']) and not pd.isna(last_row['MACD_Signal']):
        if last_row['MACD'] > last_row['MACD_Signal']:
            macd_signal = "BULLISH"
        elif last_row['MACD'] < last_row['MACD_Signal']:
            macd_signal = "BEARISH"
    
    # Bollinger Bands Signals
    bb_signal = "NEUTRAL"
    if not pd.isna(last_row['BB_upper']) and not pd.isna(last_row['BB_lower']):
        if last_row['Close'] > last_row['BB_upper']:
            bb_signal = "BEARISH"
        elif last_row['Close'] < last_row['BB_lower']:
            bb_signal = "BULLISH"
    
    return {
        'forecast': forecast_signal,
        'ma': ma_signal,
        'rsi': rsi_signal,
        'macd': macd_signal,
        'bb': bb_signal
    }

def generate_weekly_signals(df, ensemble_manager):
    """Generates weekly trading signals with confidence scoring."""
    if df.empty or len(df) < 50:
        return "HOLD", "LOW", ["Not enough historical data for reliable weekly signals."]
    
    signals = []
    confidence_factors = []
    
    last_row = df.iloc[-1]
    prev_row = df.iloc[-2]
    current_price = last_row['Close']
    
    # Get ensemble forecast for trend analysis
    forecast_price, upper_range, lower_range, forecast_confidence = calculate_ensemble_forecast(df, ensemble_manager)
    
    # Forecast trend signal
    forecast_signal = "NEUTRAL"
    if forecast_price is not None:
        price_change_percent = ((forecast_price - current_price) / current_price) * 100
        
        # Debug info
        print(f"DEBUG - Current: {current_price:.2f}, Forecast: {forecast_price:.2f}, Change: {price_change_percent:.1f}%")
        
        if price_change_percent > 1:  # Forecast shows >1% increase
            forecast_signal = "BULLISH"
            signals.append(f"📈 Forecast Trend: +{price_change_percent:.1f}% expected gain")
            confidence_factors.append(0.9)
        elif price_change_percent < -0.5:  # Forecast shows >0.5% decrease
            forecast_signal = "BEARISH"
            signals.append(f"📉 Forecast Trend: {price_change_percent:.1f}% expected decline")
            confidence_factors.append(0.8)
        else:
            forecast_signal = "NEUTRAL"
            signals.append(f"📊 Forecast Trend: {price_change_percent:+.1f}% (neutral)")
            confidence_factors.append(0.3)
    else:
        signals.append("⚠️ Forecast unavailable - using indicators only")
        confidence_factors.append(0.1)
    
    # Moving Average Signals
    ma_signal = "NEUTRAL"
    if not pd.isna(last_row['SMA_20']) and not pd.isna(last_row['SMA_50']):
        if last_row['SMA_20'] > last_row['SMA_50']:
            ma_signal = "BULLISH"
            if prev_row['SMA_20'] <= prev_row['SMA_50']:
                signals.append("📈 Golden Cross: 20-week SMA crossed above 50-week SMA")
                confidence_factors.append(1)
        elif last_row['SMA_20'] < last_row['SMA_50']:
            ma_signal = "BEARISH"
            if prev_row['SMA_20'] >= prev_row['SMA_50']:
                signals.append("📉 Death Cross: 20-week SMA crossed below 50-week SMA")
                confidence_factors.append(1)
    
    # RSI Signals
    rsi_signal = "NEUTRAL"
    if not pd.isna(last_row['RSI']):
        if last_row['RSI'] < 30:
            rsi_signal = "BULLISH"
            signals.append(f"📊 RSI Oversold: {last_row['RSI']:.1f} (< 30)")
            confidence_factors.append(0.8)
        elif last_row['RSI'] > 70:
            rsi_signal = "BEARISH"
            signals.append(f"📊 RSI Overbought: {last_row['RSI']:.1f} (> 70)")
            confidence_factors.append(0.8)
    
    # MACD Signals
    macd_signal = "NEUTRAL"
    if not pd.isna(last_row['MACD']) and not pd.isna(last_row['MACD_Signal']):
        if last_row['MACD'] > last_row['MACD_Signal']:
            macd_signal = "BULLISH"
            if prev_row['MACD'] <= prev_row['MACD_Signal']:
                signals.append("➕ MACD Bullish Crossover")
                confidence_factors.append(0.9)
        elif last_row['MACD'] < last_row['MACD_Signal']:
            macd_signal = "BEARISH"
            if prev_row['MACD'] >= prev_row['MACD_Signal']:
                signals.append("➖ MACD Bearish Crossover")
                confidence_factors.append(0.9)
    
    # Price vs Bollinger Bands
    bb_signal = "NEUTRAL"
    if not pd.isna(last_row['BB_upper']) and not pd.isna(last_row['BB_lower']):
        if last_row['Close'] > last_row['BB_upper']:
            bb_signal = "BEARISH"
            signals.append("🔴 Price above Upper Bollinger Band (potential reversal)")
            confidence_factors.append(0.6)
        elif last_row['Close'] < last_row['BB_lower']:
            bb_signal = "BULLISH"
            signals.append("🟢 Price below Lower Bollinger Band (potential bounce)")
            confidence_factors.append(0.6)
    
    # Aggregate signals (including forecast trend)
    all_signals = [forecast_signal, ma_signal, rsi_signal, macd_signal, bb_signal]
    bullish_signals = all_signals.count("BULLISH")
    bearish_signals = all_signals.count("BEARISH")
    
    # Debug signal counts
    print(f"DEBUG - Forecast: {forecast_signal}, MA: {ma_signal}, RSI: {rsi_signal}, MACD: {macd_signal}, BB: {bb_signal}")
    print(f"DEBUG - Bullish: {bullish_signals}, Bearish: {bearish_signals}")
    
    # Additional check: if forecast shows ANY decline, be more conservative
    forecast_decline = forecast_price is not None and forecast_price < current_price
    
    # Determine final signal with forecast trend weighted heavily
    if forecast_signal == "BULLISH" and bullish_signals >= bearish_signals:
        final_signal = "BUY"
        print(f"DEBUG - Final signal: BUY (forecast bullish + indicators support)")
    elif forecast_signal == "BEARISH":
        final_signal = "SELL"
        print(f"DEBUG - Final signal: SELL (forecast bearish)")
    elif forecast_decline and bullish_signals > bearish_signals:
        # Even small forecast decline should make us cautious about BUY
        final_signal = "HOLD"
        signals.append("⚠️ Conservative approach: Forecast shows price decline - HOLD recommended despite bullish indicators")
        print(f"DEBUG - Final signal: HOLD (forecast decline overrides bullish indicators)")
    elif forecast_signal == "BULLISH" and bearish_signals > bullish_signals:
        # Forecast is bullish but indicators are bearish - be cautious
        final_signal = "HOLD"
        signals.append("⚠️ Mixed signals: Forecast bullish but indicators bearish - HOLD recommended")
        print(f"DEBUG - Final signal: HOLD (forecast bullish but indicators bearish)")
    elif bullish_signals > bearish_signals:
        final_signal = "BUY"
        print(f"DEBUG - Final signal: BUY (indicators only - no forecast conflict)")
    elif bearish_signals > bullish_signals:
        final_signal = "SELL"
        print(f"DEBUG - Final signal: SELL (indicators only - no forecast)")
    else:
        final_signal = "HOLD"
        print(f"DEBUG - Final signal: HOLD (neutral)")
    
    # Calculate confidence
    if confidence_factors:
        avg_confidence = np.mean(confidence_factors)
        signal_strength = abs(bullish_signals - bearish_signals) / 4
        final_confidence = (avg_confidence + signal_strength) / 2
        
        if final_confidence > 0.7:
            confidence = "HIGH"
        elif final_confidence > 0.4:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
    else:
        confidence = "LOW"
    
    if not signals:
        signals.append("No strong signals detected this week.")
    
    return final_signal, confidence, signals

def calculate_ensemble_forecast(df, ensemble_manager):
    """Calculate ensemble forecast using multiple methods."""
    if df.empty or len(df) < 20:
        return None, None, None, None
    
    try:
        # Train ensemble methods if needed
        ensemble_manager.fit_all_methods(df)
        
        # Generate ensemble forecast
        forecast_result = ensemble_manager.generate_ensemble_forecast(df, days_ahead=7)
        
        ensemble_data = forecast_result['ensemble']
        if len(ensemble_data['predictions']) > 0:
            # Return the 1-week ahead forecast (index 6 for 7 days)
            forecast_idx = min(6, len(ensemble_data['predictions']) - 1)
            forecast_price = ensemble_data['predictions'][forecast_idx]
            upper_range = ensemble_data['upper_bound'][forecast_idx]
            lower_range = ensemble_data['lower_bound'][forecast_idx]
            confidence = ensemble_data['confidence']
            
            return forecast_price, upper_range, lower_range, confidence
        
    except Exception as e:
        print(f"Ensemble forecast failed: {e}")
        # Fallback to simple linear regression
        return calculate_linear_fallback_forecast(df)
    
    return None, None, None, None

def calculate_linear_fallback_forecast(df):
    """Fallback linear regression forecast (original method)."""
    if df.empty or len(df) < 20:
        return None, None, None, None
    
    # Use last 20 weeks for trend calculation
    recent_data = df.tail(20)
    
    # Calculate trend using linear regression
    x = np.arange(len(recent_data))
    y = recent_data['Close'].values
    
    # Simple linear regression
    slope, intercept = np.polyfit(x, y, 1)
    
    # Project 1 week ahead (next point)
    forecast_price = slope * len(recent_data) + intercept
    
    # Calculate volatility-based range
    volatility = recent_data['Close'].std()
    upper_range = forecast_price + (volatility * 1.5)
    lower_range = forecast_price - (volatility * 1.5)
    
    return forecast_price, upper_range, lower_range, 0.6  # Default confidence

# Streamlit UI
st.markdown('<div class="main-header">SoX Trader</div>', unsafe_allow_html=True)
st.markdown('<div style="text-align: center; font-size: 1.2rem; color: #666; margin-bottom: 2rem;">Weekly Trading Signal System</div>', unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("📊 Navigation")
page_selection = st.sidebar.radio("Select Page", ["Market Overview", "Weekly Analysis", "Education"])

if page_selection == "Market Overview":
    st.header("🌍 Market Overview")
    st.write("Current status of major indices and top FTSE 100 companies")
    
    # Add refresh button for top 5 companies
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write("*Top 5 companies update weekly automatically*")
    with col2:
        if st.button("🔄 Refresh Top 5"):
            st.cache_data.clear()
            st.rerun()
    
    # Display Indices
    st.subheader("Global Indices")
    index_cols = st.columns(len(INDICES))
    
    for i, (name, ticker) in enumerate(INDICES.items()):
        with index_cols[i]:
            current_price = get_current_price(ticker)
            if current_price:
                # Get yesterday's close for comparison
                hist_data = get_data(ticker, period="2d")
                if not hist_data.empty and len(hist_data) > 1:
                    yesterday_close = float(hist_data['Close'].iloc[-2])
                    change = float(current_price - yesterday_close)
                    change_percent = float((change / yesterday_close) * 100)
                    
                    st.metric(
                        label=name,
                        value=f"{current_price:,.2f}",
                        delta=f"{change:,.2f} ({change_percent:+.2f}%)"
                    )
                else:
                    st.metric(label=name, value=f"{current_price:,.2f}", delta="N/A")
            else:
                st.metric(label=name, value="N/A", delta="N/A")
    
    st.subheader("Top 5 FTSE 100 Companies")
    
    # Show update information
    col1, col2 = st.columns([2, 1])
    with col1:
        st.caption(f"📅 Last updated: {TOP_FTSE100_DATA['updated_at']}")
    with col2:
        st.caption("🔄 Auto-updates weekly")
    
    # Display current top 5 with market cap
    if TOP_FTSE100_DATA['market_caps']:
        st.write("**Current ranking by market capitalization:**")
        for i, (name, ticker) in enumerate(TOP_FTSE100_COMPANIES.items(), 1):
            market_cap = TOP_FTSE100_DATA['market_caps'].get(name, 0)
            market_cap_billions = market_cap / 1e9
            st.write(f"{i}. {name} ({ticker}) - £{market_cap_billions:.1f}B market cap")
        st.markdown("---")
    
    ftse_cols = st.columns(len(TOP_FTSE100_COMPANIES))
    
    for i, (name, ticker) in enumerate(TOP_FTSE100_COMPANIES.items()):
        with ftse_cols[i]:
            current_price = get_current_price(ticker)
            if current_price:
                # Get yesterday's close for comparison
                hist_data = get_data(ticker, period="2d")
                if not hist_data.empty and len(hist_data) > 1:
                    yesterday_close = float(hist_data['Close'].iloc[-2])
                    change = float(current_price - yesterday_close)
                    change_percent = float((change / yesterday_close) * 100)
                    
                    st.metric(
                        label=name,
                        value=f"{current_price:,.2f}",
                        delta=f"{change:,.2f} ({change_percent:+.2f}%)"
                    )
                else:
                    st.metric(label=name, value=f"{current_price:,.2f}", delta="N/A")
            else:
                st.metric(label=name, value="N/A", delta="N/A")
    
    st.info("💡 Market data is provided by Yahoo Finance and may be delayed. Data updates every 15 minutes.")

elif page_selection == "Weekly Analysis":
    st.header("📈 Weekly Trading Analysis")
    
    # Ticker selection
    selected_name = st.selectbox(
        "Select Financial Instrument:",
        list(ALL_TICKERS.keys()),
        index=0
    )
    selected_ticker = ALL_TICKERS[selected_name]
    
    # Time period selection
    period = st.radio(
        "Analysis Period:",
        ("6mo", "1y", "2y", "5y"),
        index=1,
        horizontal=True
    )
    
    # Fetch and analyze data
    df = get_data(selected_ticker, period=period)
    
    if not df.empty:
        # Get ensemble manager
        ensemble_manager = get_ensemble_manager()
        
        weekly_df = calculate_weekly_indicators(df)
        signal, confidence, signal_details = generate_weekly_signals(weekly_df, ensemble_manager)
        
        # Display weekly signal
        st.subheader(f"📊 Weekly Signal for {selected_name}")
        
        signal_class = f"signal-{signal.lower()}"
        confidence_class = f"confidence-{confidence.lower()}"
        
        signal_html = f"""
        <div class="{signal_class}">
            <h3>Signal: {signal}</h3>
            <p>Confidence: <span class="{confidence_class}">{confidence}</span></p>
        </div>
        """
        st.markdown(signal_html, unsafe_allow_html=True)
        
        # Ensemble 7-day forecast
        forecast, upper_range, lower_range, forecast_confidence = calculate_ensemble_forecast(weekly_df, ensemble_manager)
        
        if forecast:
            st.subheader("🔮 7-Day Ensemble Forecast")
            # Use the most recent weekly close price for consistency
            current_price = float(weekly_df['Close'].iloc[-1])
            forecast_change = ((forecast - current_price) / current_price) * 100
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Current Price", f"{current_price:.2f}")
            with col2:
                st.metric("Forecast Price", f"{forecast:.2f}", f"{forecast_change:+.2f}%")
            with col3:
                st.metric("Range", f"{lower_range:.2f} - {upper_range:.2f}")
            with col4:
                confidence_pct = forecast_confidence * 100
                st.metric("Confidence", f"{confidence_pct:.0f}%")
        
        # Individual Signal Components
        st.subheader("📊 Signal Components Breakdown")
        
        # Create columns for the signal breakdown
        col1, col2, col3, col4, col5 = st.columns(5)
        
        # Extract individual signals from ensemble analysis
        individual_signals = get_individual_signals(weekly_df, ensemble_manager)
        
        with col1:
            st.markdown("**📈 Forecast**")
            forecast_signal = individual_signals.get('forecast', 'NEUTRAL')
            forecast_color = "🟢" if forecast_signal == "BULLISH" else "🔴" if forecast_signal == "BEARISH" else "🟡"
            st.markdown(f"{forecast_color} {forecast_signal}")
            
        with col2:
            st.markdown("**📊 Moving Average**")
            ma_signal = individual_signals.get('ma', 'NEUTRAL')
            ma_color = "🟢" if ma_signal == "BULLISH" else "🔴" if ma_signal == "BEARISH" else "🟡"
            st.markdown(f"{ma_color} {ma_signal}")
            
        with col3:
            st.markdown("**⚡ RSI**")
            rsi_signal = individual_signals.get('rsi', 'NEUTRAL')
            rsi_color = "🟢" if rsi_signal == "BULLISH" else "🔴" if rsi_signal == "BEARISH" else "🟡"
            st.markdown(f"{rsi_color} {rsi_signal}")
            
        with col4:
            st.markdown("**🔄 MACD**")
            macd_signal = individual_signals.get('macd', 'NEUTRAL')
            macd_color = "🟢" if macd_signal == "BULLISH" else "🔴" if macd_signal == "BEARISH" else "🟡"
            st.markdown(f"{macd_color} {macd_signal}")
            
        with col5:
            st.markdown("**🎯 Bollinger Bands**")
            bb_signal = individual_signals.get('bb', 'NEUTRAL')
            bb_color = "🟢" if bb_signal == "BULLISH" else "🔴" if bb_signal == "BEARISH" else "🟡"
            st.markdown(f"{bb_color} {bb_signal}")
        
        # Summary counts
        st.markdown("---")
        bullish_count = list(individual_signals.values()).count("BULLISH")
        bearish_count = list(individual_signals.values()).count("BEARISH")
        neutral_count = list(individual_signals.values()).count("NEUTRAL")
        
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        with summary_col1:
            st.metric("🟢 Bullish Signals", bullish_count)
        with summary_col2:
            st.metric("🔴 Bearish Signals", bearish_count)
        with summary_col3:
            st.metric("🟡 Neutral Signals", neutral_count)
        
        # Signal details
        st.subheader("📋 Detailed Signal Analysis")
        for detail in signal_details:
            st.write(f"• {detail}")
        
        # Ensemble Forecast Breakdown
        st.subheader("🎯 Ensemble Forecast Methods")
        
        try:
            # Get detailed ensemble results
            forecast_result = ensemble_manager.generate_ensemble_forecast(weekly_df, days_ahead=7)
            individual_forecasts = forecast_result['individual']
            method_weights = forecast_result['weights']
            
            if individual_forecasts:
                # Create tabs for different methods
                method_tabs = st.tabs(["📊 Overview", "📈 Linear", "🧠 LSTM", "🤖 GRU", "📉 ARIMA-GARCH", "⚡ XGBoost", "🎲 Markov", "🔮 Bayesian", "⚠️ Risk Metrics"])
                
                with method_tabs[0]:  # Overview tab
                    st.write("**Method Status and Weights:**")
                    
                    status_cols = st.columns(len(individual_forecasts))
                    for idx, (method_name, forecast_data) in enumerate(individual_forecasts.items()):
                        with status_cols[idx]:
                            status_color = "🟢" if forecast_data['success'] else "🔴"
                            weight_pct = method_weights.get(method_name, 0) * 100
                            confidence_pct = forecast_data['confidence'] * 100
                            
                            st.metric(
                                label=f"{status_color} {method_name.title()}",
                                value=f"{confidence_pct:.0f}% confidence",
                                delta=f"{weight_pct:.1f}% weight"
                            )
                
                # Individual method tabs
                method_names = ['linear', 'lstm', 'gru', 'arima_garch', 'xgboost', 'markov', 'bayesian']
                method_titles = ['Linear Regression', 'LSTM Neural Network', 'GRU Neural Network', 'ARIMA-GARCH', 'XGBoost', 'Markov Chain', 'Bayesian Model']
                
                for tab_idx, (method_name, method_title) in enumerate(zip(method_names, method_titles), 1):
                    if method_name in individual_forecasts and tab_idx < len(method_tabs):
                        with method_tabs[tab_idx]:
                            forecast_data = individual_forecasts[method_name]
                            
                            if forecast_data['success'] and len(forecast_data['predictions']) > 0:
                                st.write(f"**{method_title} Forecast:**")
                                
                                # Show 7-day predictions
                                pred_df = pd.DataFrame({
                                    'Day': [f"Day {i+1}" for i in range(len(forecast_data['predictions']))],
                                    'Prediction': forecast_data['predictions'],
                                    'Lower Bound': forecast_data['lower_bound'],
                                    'Upper Bound': forecast_data['upper_bound']
                                })
                                
                                st.dataframe(pred_df, use_container_width=True)
                                
                                # Method-specific info
                                method_info = forecast_data.get('info', {})
                                if method_info:
                                    with st.expander(f"{method_title} Details"):
                                        st.json(method_info)
                            else:
                                st.warning(f"{method_title} forecast not available")
                
                # Risk Metrics Tab (last tab)
                with method_tabs[-1]:  # Risk Metrics tab
                    st.write("**Risk Management & Volatility Analysis:**")
                    
                    try:
                        risk_metrics = ensemble_manager.get_risk_metrics(weekly_df)
                        
                        if risk_metrics:
                            # VaR Metrics
                            if 'var_1d' in risk_metrics:
                                var_pct = risk_metrics['var_1d'] * 100
                                st.metric("1-Day VaR (5%)", f"{var_pct:.2f}%", 
                                         help=f"Calculated using {risk_metrics.get('var_source', 'Unknown')} method")
                            
                            if 'ensemble_var_7d' in risk_metrics:
                                var_7d_pct = risk_metrics['ensemble_var_7d']
                                st.metric("7-Day Ensemble VaR (5%)", f"{var_7d_pct:.2f}%", 
                                         help="Based on ensemble forecast distribution")
                            
                            # Volatility Analysis
                            if 'historical_volatility' in risk_metrics:
                                vol_data = risk_metrics['historical_volatility']
                                vol_col1, vol_col2, vol_col3 = st.columns(3)
                                
                                with vol_col1:
                                    st.metric("Daily Vol", f"{vol_data['daily']:.2f}%")
                                with vol_col2:
                                    st.metric("Weekly Vol", f"{vol_data['weekly']:.2f}%")
                                with vol_col3:
                                    st.metric("Monthly Vol", f"{vol_data['monthly']:.2f}%")
                            
                            # Volatility Forecast
                            if 'volatility_forecast' in risk_metrics:
                                vol_forecast = risk_metrics['volatility_forecast']
                                st.subheader("📈 7-Day Volatility Forecast")
                                
                                vol_df = pd.DataFrame({
                                    'Day': [f"Day {i+1}" for i in range(len(vol_forecast))],
                                    'Volatility (%)': vol_forecast
                                })
                                st.line_chart(vol_df.set_index('Day'))
                            
                            # XGBoost Feature Importance (if available)
                            if 'xgboost' in individual_forecasts and individual_forecasts['xgboost']['success']:
                                xgb_info = individual_forecasts['xgboost'].get('info', {})
                                if 'top_features' in xgb_info:
                                    st.subheader("🔍 XGBoost Feature Importance")
                                    features = xgb_info['top_features']
                                    if features:
                                        feature_df = pd.DataFrame(
                                            list(features.items()), 
                                            columns=['Feature', 'Importance']
                                        )
                                        st.bar_chart(feature_df.set_index('Feature'))
                        
                        else:
                            st.info("Risk metrics not available yet. Ensure methods are trained.")
                    
                    except Exception as risk_e:
                        st.warning(f"Could not calculate risk metrics: {risk_e}")
        
        except Exception as e:
            st.warning(f"Could not display ensemble breakdown: {e}")
        
        # Weekly chart
        st.subheader(f"📊 Weekly Chart - {selected_name}")
        
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            row_heights=[0.6, 0.2, 0.2]
        )
        
        # Price chart with indicators
        fig.add_trace(
            go.Scatter(
                x=weekly_df.index,
                y=weekly_df['Close'],
                mode='lines+markers',
                name='Weekly Close',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Moving averages
        if 'SMA_20' in weekly_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=weekly_df.index,
                    y=weekly_df['SMA_20'],
                    mode='lines',
                    name='SMA 20',
                    line=dict(color='orange', width=1)
                ),
                row=1, col=1
            )
        
        if 'SMA_50' in weekly_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=weekly_df.index,
                    y=weekly_df['SMA_50'],
                    mode='lines',
                    name='SMA 50',
                    line=dict(color='red', width=1)
                ),
                row=1, col=1
            )
        
        # RSI
        fig.add_trace(
            go.Scatter(
                x=weekly_df.index,
                y=weekly_df['RSI'],
                mode='lines',
                name='RSI',
                line=dict(color='purple', width=1)
            ),
            row=2, col=1
        )
        
        # MACD
        fig.add_trace(
            go.Scatter(
                x=weekly_df.index,
                y=weekly_df['MACD'],
                mode='lines',
                name='MACD',
                line=dict(color='green', width=1)
            ),
            row=3, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=weekly_df.index,
                y=weekly_df['MACD_Signal'],
                mode='lines',
                name='MACD Signal',
                line=dict(color='red', width=1, dash='dash')
            ),
            row=3, col=1
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"Weekly Technical Analysis - {selected_name}",
            showlegend=True
        )
        
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="RSI", row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.error("Unable to fetch data for the selected instrument.")

elif page_selection == "Education":
    st.header("🎓 Financial Forecasting & Trading Education")
    
    st.markdown("""
    Welcome to the comprehensive learning center for financial forecasting, risk management, and trading concepts. 
    This guide will help you understand the sophisticated methods used in SoX Trader and key trading terminology.
    """)
    
    # Navigation tabs for education content
    education_tab = st.tabs([
        "🔬 Forecasting Methods", 
        "⚠️ Risk Management", 
        "📊 Trading Terminology", 
        "🎯 Best Practices"
    ])
    
    with education_tab[0]:
        st.subheader("🔬 Forecasting Methods Explained")
        
        # Linear Regression
        with st.expander("📈 Linear Regression - The Foundation"):
            st.markdown("""
            **What it is:** The simplest forecasting method that finds the best straight line through historical prices.
            
            **How it works:** Assumes price follows a linear trend over time and projects this trend forward.
            
            **Best for:**
            - Clear, stable trends
            - Quick baseline analysis
            - Markets with consistent direction
            
            **Strengths:** Fast, interpretable, good for trending markets
            **Limitations:** Cannot capture complex patterns or volatility changes
            
            **When to trust:** High confidence when RSI shows momentum and moving averages align
            """)
        
        # LSTM Neural Networks  
        with st.expander("🧠 LSTM Neural Networks - Deep Pattern Recognition"):
            st.markdown("""
            **What it is:** Long Short-Term Memory networks that can learn complex patterns from historical data.
            
            **How it works:** Uses "memory cells" to remember important information across long sequences of price data.
            
            **Best for:**
            - Complex, non-linear patterns
            - Markets with long-term dependencies
            - Volatile instruments with hidden patterns
            
            **Strengths:** Excellent pattern recognition, handles complex relationships
            **Limitations:** Requires lots of data (70+ points), can overfit, slow training
            
            **When to trust:** Most reliable in trending markets with sufficient historical data
            """)
        
        # GRU Networks
        with st.expander("⚡ GRU Networks - Efficient Deep Learning"):
            st.markdown("""
            **What it is:** Gated Recurrent Units - a streamlined version of LSTM with 33% fewer parameters.
            
            **How it works:** Uses simplified "gates" to control information flow, making it faster than LSTM.
            
            **Best for:**
            - Pattern recognition with faster training
            - Resource-constrained environments
            - When LSTM overfits
            
            **Strengths:** Faster than LSTM, less prone to overfitting, good performance
            **Limitations:** Still requires substantial data, black-box predictions
            
            **When to trust:** Often performs as well as LSTM with better speed/accuracy balance
            """)
        
        # ARIMA-GARCH
        with st.expander("📊 ARIMA-GARCH - Professional Statistical Modeling"):
            st.markdown("""
            **What it is:** Combines ARIMA (returns forecasting) with GARCH (volatility modeling) - the gold standard in finance.
            
            **How it works:** 
            - ARIMA models the price returns
            - GARCH models the changing volatility (risk)
            - Combined model provides realistic confidence intervals
            
            **Best for:**
            - Professional risk management
            - VaR calculations
            - Volatile markets with changing risk
            
            **Strengths:** Realistic confidence intervals, handles volatility clustering, regulatory compliance
            **Limitations:** Assumes statistical patterns continue, complex to tune
            
            **When to trust:** Excellent for risk management and when volatility patterns are stable
            """)
        
        # XGBoost
        with st.expander("🌳 XGBoost - Interpretable Machine Learning"):
            st.markdown("""
            **What it is:** Extreme Gradient Boosting that combines many simple decision trees to make predictions.
            
            **How it works:** Creates 80+ financial features (RSI, MACD, momentum) and finds which combinations predict price movements.
            
            **Best for:**
            - Feature-rich analysis
            - Understanding what drives predictions
            - Non-linear relationships
            
            **Strengths:** Shows feature importance, fast predictions, handles missing data
            **Limitations:** Needs 100+ data points, can overfit without proper tuning
            
            **When to trust:** High confidence when feature importance aligns with market conditions
            """)
        
        # Markov Chains
        with st.expander("🔗 Markov Chains - State-Based Predictions"):
            st.markdown("""
            **What it is:** Models market as transitioning between different "states" (Strong Down, Down, Neutral, Up, Strong Up).
            
            **How it works:** Calculates probability of moving from current state to future states based on historical transitions.
            
            **Best for:**
            - Range-bound markets
            - Regime detection
            - Probability-based decisions
            
            **Strengths:** Intuitive state interpretation, good for sideways markets
            **Limitations:** Assumes state transitions are stationary, struggles with new regimes
            
            **When to trust:** Most reliable in established trading ranges or when detecting regime changes
            """)
        
        # Bayesian Models
        with st.expander("🔮 Bayesian Models - Full Uncertainty Quantification"):
            st.markdown("""
            **What it is:** Probabilistic models that provide full uncertainty distributions, not just point predictions.
            
            **How it works:** Combines prior knowledge with data to generate credible intervals representing true uncertainty.
            
            **Best for:**
            - Risk-conscious trading
            - Stress testing
            - When uncertainty matters most
            
            **Strengths:** True uncertainty quantification, incorporates prior knowledge, robust to outliers
            **Limitations:** Very slow (60s+), requires expertise to interpret
            
            **When to trust:** Excellent for risk management and when you need worst-case scenarios
            """)
    
    with education_tab[1]:
        st.subheader("⚠️ Risk Management Concepts")
        
        with st.expander("📉 Value at Risk (VaR) - Maximum Expected Loss"):
            st.markdown("""
            **What it is:** VaR answers: "What's the maximum I could lose in X days with Y% confidence?"
            
            **Example:** 1-day VaR of £1,000 at 95% confidence means:
            - 95% of the time, you'll lose less than £1,000
            - 5% of the time, you could lose more than £1,000
            
            **Why it's important:**
            - Position sizing: Don't risk more than you can afford
            - Portfolio management: Understand total exposure
            - Regulatory compliance: Banks must calculate VaR daily
            
            **SoX Trader Implementation:**
            - Uses ARIMA-GARCH for realistic VaR calculations
            - Accounts for volatility clustering (risk changes over time)
            - Provides both 1-day and 7-day VaR estimates
            
            **Limitations:** VaR doesn't tell you about losses beyond the threshold
            """)
        
        with st.expander("📊 Expected Shortfall - Tail Risk Analysis"):
            st.markdown("""
            **What it is:** Expected Shortfall (ES) measures the average loss when VaR is exceeded.
            
            **Why it matters:** VaR says "you might lose £1,000" but ES says "when things go really bad, you'll lose £1,500 on average"
            
            **Professional use:** ES gives a more complete picture of extreme risks than VaR alone.
            """)
        
        with st.expander("📈 Volatility Forecasting - Predicting Risk Changes"):
            st.markdown("""
            **What it is:** Forecasting how much price movements will vary in the future.
            
            **Why it's crucial:**
            - **Position Sizing:** Higher volatility = smaller position sizes
            - **Stop Loss Placement:** Volatile markets need wider stops
            - **Option Pricing:** Volatility is key input for option values
            
            **GARCH Modeling:** Our ARIMA-GARCH system forecasts volatility by recognizing that:
            - High volatility tends to cluster (volatile periods follow volatile periods)
            - Low volatility periods tend to persist
            - Volatility is predictable even when prices aren't
            
            **Practical Application:** If GARCH predicts rising volatility, reduce position sizes before volatility spikes.
            """)
        
        with st.expander("🎯 Confidence Intervals vs Credible Intervals"):
            st.markdown("""
            **Confidence Intervals (ARIMA-GARCH):**
            - Statistical statement about procedure reliability
            - "95% confidence" means the method captures true value 95% of the time
            - Frequentist interpretation
            
            **Credible Intervals (Bayesian):**
            - Direct probability statement about the parameter
            - "95% credible" means true value lies in interval with 95% probability
            - More intuitive interpretation
            
            **Which to use:**
            - Confidence intervals: Regulatory compliance, standard practice
            - Credible intervals: Risk management, decision making under uncertainty
            """)
    
    with education_tab[2]:
        st.subheader("📊 Essential Trading Terminology")
        
        with st.expander("💱 PIPs - The Smallest Price Movement"):
            st.markdown("""
            **What PIPs are:** "Percentage in Point" or "Price Interest Point" - the smallest price movement in forex markets.
            
            **Standard Definition:**
            - For most currency pairs: 0.0001 (4th decimal place)
            - For JPY pairs: 0.01 (2nd decimal place)
            - Example: EUR/USD moving from 1.1234 to 1.1235 = 1 PIP movement
            
            **Why PIPs matter:**
            - **Standardized measurement:** Universal way to measure forex price movements
            - **Spread calculation:** Bid-ask spreads quoted in PIPs
            - **Position sizing:** Risk management often calculated in PIPs
            - **Profit/Loss:** P&L measured in PIPs then converted to currency
            
            **Stock Market Equivalent:** 
            - Stocks use "ticks" (minimum price increments)
            - UK stocks typically trade in pence
            - US stocks in cents ($0.01)
            
            **Practical Example:**
            - You buy EUR/USD at 1.1234
            - Price moves to 1.1244 (10 PIPs higher)
            - On a £10,000 position, this equals roughly £10 profit
            """)
        
        with st.expander("🎯 Ensemble Methods - Wisdom of Crowds"):
            st.markdown("""
            **What it is:** Combining predictions from multiple different models to get better overall results.
            
            **Core Principle:** "A group of diverse, independent models makes better predictions than any single model"
            
            **Why it works:**
            - **Error Reduction:** Individual model errors often cancel out
            - **Robustness:** Less likely to fail when market conditions change
            - **Complementary Strengths:** Linear catches trends, neural networks catch patterns, GARCH catches volatility
            
            **SoX Trader Implementation:**
            - Up to 7 different forecasting methods
            - Dynamic weighting based on recent performance
            - Confidence scoring reflects agreement between methods
            
            **Real-world analogy:** Like getting medical opinions from multiple specialists instead of just one doctor
            """)
        
        with st.expander("📊 Technical Indicators Deep Dive"):
            st.markdown("""
            **RSI (Relative Strength Index):**
            - Measures momentum on 0-100 scale
            - Above 70: Potentially overbought (sell signal)
            - Below 30: Potentially oversold (buy signal)
            - Divergence with price often signals reversals
            
            **MACD (Moving Average Convergence Divergence):**
            - Shows relationship between two moving averages
            - MACD line crossing signal line = momentum shift
            - Histogram shows strength of momentum
            - Zero line crossover indicates trend change
            
            **Bollinger Bands:**
            - Price volatility indicator using standard deviations
            - Price touching upper band = potentially overbought
            - Price touching lower band = potentially oversold
            - Band width shows volatility (wider = more volatile)
            
            **Moving Averages:**
            - Simple trend following indicators
            - Price above MA = uptrend, below = downtrend
            - MA crossovers signal trend changes
            - Different timeframes for different perspectives
            """)
        
        with st.expander("🎭 Market Regimes and States"):
            st.markdown("""
            **Bull Markets:**
            - Sustained upward price movement
            - High confidence, growing economy
            - "Buy the dip" mentality prevails
            - Most forecasting methods work well
            
            **Bear Markets:**
            - Sustained downward movement
            - Fear dominates, economic concerns
            - High volatility, sharp reversals
            - Risk management crucial
            
            **Sideways/Range-bound Markets:**
            - Price oscillates between support/resistance
            - Low trending momentum
            - Markov chains often excel here
            - Mean reversion strategies work better
            
            **Why regime recognition matters:**
            - Different methods work better in different regimes
            - Risk characteristics change dramatically
            - Position sizing should adapt to regime
            - Ensemble weighting can shift based on regime
            """)
    
    with education_tab[3]:
        st.subheader("🎯 Best Practices & Guidelines")
        
        with st.expander("🎪 Interpreting Ensemble Predictions"):
            st.markdown("""
            **Confidence Levels Guide:**
            - **90%+ Confidence:** Very high agreement - strong signal
            - **70-90% Confidence:** Good consensus - reliable signal  
            - **50-70% Confidence:** Mixed signals - proceed with caution
            - **<50% Confidence:** High uncertainty - consider waiting
            
            **Method Agreement Matrix:**
            - 6-7 methods agree: Very strong signal
            - 4-5 methods agree: Strong signal
            - 3 methods agree: Moderate signal
            - ≤2 methods agree: Weak signal
            
            **When to trust different methods:**
            - **Trending markets:** Neural networks (LSTM/GRU) excel
            - **Volatile markets:** ARIMA-GARCH for risk management
            - **Range-bound:** Markov chains for state transitions
            - **Uncertain conditions:** Bayesian for full uncertainty
            """)
        
        with st.expander("💰 Position Sizing & Risk Management"):
            st.markdown("""
            **The 1% Rule:** Never risk more than 1-2% of your account on a single trade
            
            **Using VaR for Position Sizing:**
            1. Decide your maximum acceptable loss (e.g., £100)
            2. Check the 1-day VaR from ARIMA-GARCH
            3. If VaR = 2%, position size = £100 ÷ 0.02 = £5,000 maximum
            
            **Confidence-based Sizing:**
            - High confidence (90%+): Consider larger positions (still within risk limits)
            - Medium confidence (70-90%): Standard position sizes
            - Low confidence (<70%): Smaller positions or no position
            
            **Stop Loss Guidelines:**
            - Use volatility forecasts to set appropriate stop distances
            - Higher predicted volatility = wider stops needed
            - Consider 2x daily volatility as minimum stop distance
            """)
        
        with st.expander("⚠️ When Models Fail - Warning Signs"):
            st.markdown("""
            **Structural Market Changes:**
            - Major news events (earnings, economic announcements)
            - Regulatory changes affecting the instrument
            - Market regime shifts (bull to bear, or vice versa)
            - Black swan events (COVID, financial crises)
            
            **Data Quality Issues:**
            - Insufficient historical data for neural networks
            - Recent gaps or errors in price data
            - Corporate actions (splits, dividends) affecting history
            
            **Model-Specific Failures:**
            - **Linear Regression:** Fails in highly volatile or sideways markets
            - **Neural Networks:** Overfit with insufficient data, fail on regime changes
            - **ARIMA-GARCH:** Struggles with structural breaks in volatility
            - **Markov Chains:** Poor performance when new states emerge
            
            **Warning Signals:**
            - Very low ensemble confidence consistently
            - Large disagreement between methods
            - Predictions consistently wrong in same direction
            - Unusual market conditions not seen in training data
            """)
        
        with st.expander("📚 Continuous Learning & Adaptation"):
            st.markdown("""
            **Keep Learning:**
            - Track your prediction accuracy over time
            - Note which methods work best in different market conditions
            - Learn from both successful and failed predictions
            - Stay updated on market news that might affect model performance
            
            **Model Maintenance:**
            - Retrain models when new data becomes available
            - Consider longer historical periods for neural networks
            - Monitor model drift - performance degrading over time
            - Adapt ensemble weights based on changing market conditions
            
            **Risk Management Evolution:**
            - Regularly review and update risk limits
            - Adjust position sizes based on portfolio performance
            - Consider correlations between different positions
            - Always maintain emergency exit strategies
            """)
    
    # Final warning section
    st.markdown("---")
    st.error("""
    ⚠️ **CRITICAL REMINDER**: All forecasting methods have limitations and can fail. This education is for learning purposes only.
    
    - **No Guarantees:** Past performance doesn't predict future results
    - **Risk Management:** Always use stop losses and position sizing
    - **Professional Advice:** Consider consulting qualified financial advisors
    - **Educational Purpose:** Use this as a learning tool, not sole decision-making basis
    
    **Remember:** The best traders combine multiple information sources, manage risk carefully, and never risk more than they can afford to lose.
    """)

# Sidebar disclaimer
st.sidebar.markdown("---")
st.sidebar.header("⚠️ Important Disclaimer")
st.sidebar.warning("""
**RISK WARNING**: Trading involves substantial risk of loss. 

SoX Trader provides **educational analysis only** and is NOT financial advice. 
All trading decisions are your responsibility.

- Past performance does not guarantee future results
- Always use proper risk management
- Consider consulting a financial advisor
- Never risk more than you can afford to lose

**Data Source**: Yahoo Finance (may be delayed)
""")

st.sidebar.markdown("---")
st.sidebar.caption("SoX Trader v1.0 - Weekly Trading Signals")