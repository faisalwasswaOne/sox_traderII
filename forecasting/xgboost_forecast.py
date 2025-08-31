import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, List
import warnings
warnings.filterwarnings('ignore')

from .base_forecast import BaseForecast

try:
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

class XGBoostForecast(BaseForecast):
    """XGBoost-based forecasting method with financial feature engineering"""
    
    def __init__(self):
        super().__init__("XGBoost")
        self.model = None
        self.scaler = None
        self.feature_names = []
        self.feature_importance = {}
        self.lookback_window = 30  # Days to look back for feature creation
        
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost and scikit-learn are required for XGBoost forecasting")
    
    def _engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create financial features from price data"""
        df = data.copy()
        
        # Ensure we have OHLCV data (use Close if others not available)
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df.columns:
                df[col] = df['Close']  # Use Close as fallback
        
        features_df = pd.DataFrame(index=df.index)
        
        # Price-based features
        features_df['close'] = df['Close']
        features_df['high'] = df['High']
        features_df['low'] = df['Low']
        features_df['open'] = df['Open']
        features_df['volume'] = df['Volume']
        
        # Returns
        features_df['return_1d'] = df['Close'].pct_change(1)
        features_df['return_3d'] = df['Close'].pct_change(3)
        features_df['return_5d'] = df['Close'].pct_change(5)
        features_df['return_10d'] = df['Close'].pct_change(10)
        
        # Log returns (more stable)
        features_df['log_return_1d'] = np.log(df['Close'] / df['Close'].shift(1))
        features_df['log_return_5d'] = np.log(df['Close'] / df['Close'].shift(5))
        
        # Moving averages
        for window in [5, 10, 20, 50]:
            features_df[f'sma_{window}'] = df['Close'].rolling(window=window).mean()
            features_df[f'sma_ratio_{window}'] = df['Close'] / features_df[f'sma_{window}']
            
        # Exponential moving averages
        for span in [12, 26]:
            features_df[f'ema_{span}'] = df['Close'].ewm(span=span).mean()
            features_df[f'ema_ratio_{span}'] = df['Close'] / features_df[f'ema_{span}']
        
        # Volatility features
        for window in [5, 10, 20]:
            features_df[f'volatility_{window}'] = df['Close'].rolling(window=window).std()
            features_df[f'volatility_ratio_{window}'] = features_df['volatility_5'] / features_df[f'volatility_{window}'] if f'volatility_{window}' != 'volatility_5' else 1
        
        # Price position within recent range
        for window in [10, 20]:
            rolling_max = df['High'].rolling(window=window).max()
            rolling_min = df['Low'].rolling(window=window).min()
            features_df[f'price_position_{window}'] = (df['Close'] - rolling_min) / (rolling_max - rolling_min + 1e-8)
        
        # Volume features
        features_df['volume_sma_10'] = df['Volume'].rolling(window=10).mean()
        features_df['volume_ratio'] = df['Volume'] / (features_df['volume_sma_10'] + 1e-8)
        
        # Technical indicators
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-8)
        features_df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = df['Close'].ewm(span=12).mean()
        ema_26 = df['Close'].ewm(span=26).mean()
        features_df['macd'] = ema_12 - ema_26
        features_df['macd_signal'] = features_df['macd'].ewm(span=9).mean()
        features_df['macd_histogram'] = features_df['macd'] - features_df['macd_signal']
        
        # Bollinger Bands
        sma_20 = df['Close'].rolling(window=20).mean()
        std_20 = df['Close'].rolling(window=20).std()
        features_df['bb_upper'] = sma_20 + (2 * std_20)
        features_df['bb_lower'] = sma_20 - (2 * std_20)
        features_df['bb_position'] = (df['Close'] - features_df['bb_lower']) / (features_df['bb_upper'] - features_df['bb_lower'] + 1e-8)
        
        # Lag features (previous values)
        for lag in [1, 2, 3, 5, 10]:
            features_df[f'close_lag_{lag}'] = df['Close'].shift(lag)
            features_df[f'return_lag_{lag}'] = features_df['return_1d'].shift(lag)
        
        # Time-based features (if datetime index available)
        if isinstance(df.index, pd.DatetimeIndex):
            features_df['day_of_week'] = df.index.dayofweek
            features_df['month'] = df.index.month
            features_df['quarter'] = df.index.quarter
        else:
            # Create simple time features
            features_df['time_index'] = np.arange(len(df))
            features_df['time_trend'] = features_df['time_index'] / len(df)
        
        # Statistical features
        for window in [5, 10, 20]:
            rolling_close = df['Close'].rolling(window=window)
            features_df[f'skew_{window}'] = rolling_close.skew()
            features_df[f'kurt_{window}'] = rolling_close.kurt()
        
        # Momentum features
        for window in [5, 10, 20]:
            features_df[f'momentum_{window}'] = df['Close'] / df['Close'].shift(window) - 1
        
        return features_df
    
    def _create_target_and_features(self, data: pd.DataFrame, days_ahead: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
        """Create feature matrix and target variable"""
        features_df = self._engineer_features(data)
        
        # Create target (future returns)
        target = features_df['close'].shift(-days_ahead).pct_change(periods=days_ahead)
        
        # Remove rows with NaN values
        valid_indices = ~(features_df.isna().any(axis=1) | target.isna())
        
        X = features_df[valid_indices].select_dtypes(include=[np.number])
        y = target[valid_indices]
        
        return X, y
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the XGBoost model"""
        if data.empty or len(data) < 100:
            raise ValueError("Insufficient data for XGBoost forecasting. Need at least 100 data points")
        
        try:
            # Create features and target
            X, y = self._create_target_and_features(data, days_ahead=1)
            
            if len(X) < 50:
                raise ValueError("Insufficient valid samples after feature engineering")
            
            # Scale features for better performance
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
            
            # Store feature names
            self.feature_names = list(X.columns)
            
            # Split into train/validation sets
            split_idx = int(0.8 * len(X_scaled))
            X_train, X_val = X_scaled.iloc[:split_idx], X_scaled.iloc[split_idx:]
            y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
            
            # XGBoost parameters optimized for financial time series
            params = {
                'objective': 'reg:squarederror',
                'eval_metric': 'rmse',
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'random_state': 42,
                'n_jobs': -1
            }
            
            # Create DMatrix objects
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dval = xgb.DMatrix(X_val, label=y_val)
            
            # Train model with early stopping
            self.model = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=200,
                evals=[(dtrain, 'train'), (dval, 'val')],
                early_stopping_rounds=20,
                verbose_eval=False
            )
            
            # Store feature importance
            self.feature_importance = self.model.get_score(importance_type='gain')
            
            self.is_trained = True
            self.last_training_data_size = len(data)
            
        except Exception as e:
            print(f"XGBoost training failed: {e}")
            self.is_trained = False
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate XGBoost forecasts"""
        if not self.is_trained:
            try:
                self.fit(data)
            except Exception:
                return np.array([]), np.array([]), np.array([])
        
        if not self.is_trained or data.empty:
            return np.array([]), np.array([]), np.array([])
        
        try:
            forecasts = []
            current_data = data.copy()
            
            for day in range(days_ahead):
                # Engineer features for current data
                features_df = self._engineer_features(current_data)
                
                # Select only numeric features and ensure we have all required features
                numeric_features = features_df.select_dtypes(include=[np.number])
                
                # Create X with all required features
                X = pd.DataFrame(index=features_df.tail(1).index)
                
                # Add each feature, filling missing ones with 0
                for feature in self.feature_names:
                    if feature in numeric_features.columns:
                        X[feature] = numeric_features[feature].iloc[-1]
                    else:
                        X[feature] = 0.0
                
                # Ensure we have exactly the features we need in the right order
                X = X[self.feature_names]
                
                # Scale features
                if self.scaler is not None:
                    X_scaled = self.scaler.transform(X)
                    # Convert back to DataFrame to preserve column names
                    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
                else:
                    X_scaled = X
                
                # Make prediction (returns predicted return)
                # Pass DataFrame to preserve feature names
                dtest = xgb.DMatrix(X_scaled, feature_names=self.feature_names)
                predicted_return = self.model.predict(dtest)[0]
                
                # Convert return to price
                current_price = float(current_data['Close'].iloc[-1])
                forecast_price = current_price * (1 + predicted_return)
                forecasts.append(forecast_price)
                
                # Update data for next prediction (simulate the forecasted price)
                new_row = current_data.iloc[[-1]].copy()
                new_row.index = [current_data.index[-1] + pd.Timedelta(days=1)]
                new_row['Close'] = forecast_price
                new_row['High'] = forecast_price * 1.02  # Simulate high
                new_row['Low'] = forecast_price * 0.98   # Simulate low
                new_row['Open'] = current_price          # Open is previous close
                
                current_data = pd.concat([current_data, new_row])
            
            forecasts = np.array(forecasts)
            
            # Calculate confidence intervals based on model uncertainty and recent volatility
            recent_volatility = data['Close'].tail(20).std()
            
            # XGBoost uncertainty estimation (simplified)
            # Use feature importance as a proxy for model confidence
            avg_importance = np.mean(list(self.feature_importance.values())) if self.feature_importance else 0.1
            uncertainty_factor = max(0.5, min(2.0, 1.0 / (avg_importance + 0.1)))
            
            uncertainty_multiplier = np.sqrt(np.arange(1, days_ahead + 1)) * uncertainty_factor
            upper_bound = forecasts + (recent_volatility * 0.8 * uncertainty_multiplier)
            lower_bound = forecasts - (recent_volatility * 0.8 * uncertainty_multiplier)
            
            return forecasts, lower_bound, upper_bound
            
        except Exception as e:
            print(f"XGBoost prediction failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def get_feature_importance(self, top_n: int = 10) -> Dict[str, float]:
        """Get top N most important features"""
        if not self.feature_importance:
            return {}
        
        # Sort by importance and get top N
        sorted_features = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_features[:top_n])
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for XGBoost"""
        if not self.is_trained:
            return 0.4
        
        base_confidence = super().get_confidence_score()
        
        # XGBoost is robust and handles structured data well
        xgb_confidence = 0.75
        
        # Adjust based on feature importance diversity
        if self.feature_importance:
            importances = list(self.feature_importance.values())
            importance_std = np.std(importances)
            # Higher diversity in feature importance indicates better model
            xgb_confidence += min(0.1, importance_std / 100)
        
        return (base_confidence + xgb_confidence) / 2
    
    def get_info(self) -> dict:
        """Get XGBoost-specific information"""
        info = super().get_info()
        info.update({
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names[:10],  # Show first 10
            'top_features': self.get_feature_importance(5),
            'model_type': 'Gradient Boosted Trees',
            'lookback_window': self.lookback_window,
            'advantages': [
                'Excellent for structured/tabular data',
                'Feature importance interpretation',
                'Handles non-linear relationships',
                'Fast prediction after training'
            ]
        })
        return info