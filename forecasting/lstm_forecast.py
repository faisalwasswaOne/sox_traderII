import pandas as pd
import numpy as np
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

from .base_forecast import BaseForecast

try:
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False

class LSTMForecast(BaseForecast):
    """LSTM-based forecasting method"""
    
    def __init__(self):
        super().__init__("LSTM Neural Network")
        self.model = None
        self.scaler = None
        self.sequence_length = 60
        self.is_training = False
        
        if not LSTM_AVAILABLE:
            raise ImportError("TensorFlow and scikit-learn are required for LSTM forecasting")
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the LSTM model"""
        if data.empty or len(data) < self.sequence_length + 10:
            raise ValueError(f"Insufficient data for LSTM forecasting. Need at least {self.sequence_length + 10} data points")
        
        self.is_training = True
        
        try:
            # Prepare data for LSTM
            close_prices = data['Close'].values.reshape(-1, 1)
            
            # Scale the data
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = self.scaler.fit_transform(close_prices)
            
            # Create training sequences
            X_train, y_train = self._create_sequences(scaled_data)
            
            if len(X_train) < 10:
                raise ValueError("Insufficient sequences for training")
            
            # Build the LSTM model
            self.model = Sequential([
                LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
                LSTM(units=50, return_sequences=False),
                Dense(units=25),
                Dense(units=1)
            ])
            
            # Compile and train with reduced verbosity
            self.model.compile(optimizer='adam', loss='mean_squared_error')
            self.model.fit(X_train, y_train, batch_size=32, epochs=25, verbose=0)
            
            self.is_trained = True
            self.last_training_data_size = len(data)
            
        except Exception as e:
            print(f"LSTM training failed: {e}")
            self.is_trained = False
        finally:
            self.is_training = False
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training"""
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i, 0])
            y.append(data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        return X, y
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate LSTM forecasts"""
        if not self.is_trained:
            try:
                self.fit(data)
            except Exception:
                # Return empty arrays if training fails
                return np.array([]), np.array([]), np.array([])
        
        if data.empty or len(data) < self.sequence_length:
            return np.array([]), np.array([]), np.array([])
        
        try:
            # Get the last sequence_length days
            last_sequence = data['Close'].tail(self.sequence_length).values.reshape(-1, 1)
            scaled_sequence = self.scaler.transform(last_sequence)
            
            # Generate multi-step predictions
            current_sequence = scaled_sequence.copy()
            predictions = []
            
            for _ in range(days_ahead):
                # Prepare input for prediction
                X_pred = current_sequence[-self.sequence_length:].reshape(1, self.sequence_length, 1)
                
                # Make prediction
                next_pred_scaled = self.model.predict(X_pred, verbose=0)[0, 0]
                predictions.append(next_pred_scaled)
                
                # Update sequence with prediction for next iteration
                current_sequence = np.append(current_sequence, [[next_pred_scaled]], axis=0)
            
            # Convert predictions back to original scale
            predictions_scaled = np.array(predictions).reshape(-1, 1)
            forecasts = self.scaler.inverse_transform(predictions_scaled).flatten()
            
            # Calculate confidence intervals based on recent volatility
            recent_volatility = data['Close'].tail(20).std()
            uncertainty_multiplier = np.sqrt(np.arange(1, days_ahead + 1))
            
            upper_bound = forecasts + (recent_volatility * 1.2 * uncertainty_multiplier)
            lower_bound = forecasts - (recent_volatility * 1.2 * uncertainty_multiplier)
            
            return forecasts, lower_bound, upper_bound
            
        except Exception as e:
            print(f"LSTM prediction failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def needs_retraining(self, data: pd.DataFrame, retrain_threshold: float = 0.1) -> bool:
        """LSTM needs retraining more frequently due to its complexity"""
        if not self.is_trained or self.is_training:
            return not self.is_training  # Don't retrain if already training
        
        current_size = len(data)
        if self.last_training_data_size == 0:
            return True
        
        # Lower threshold for LSTM retraining (10% vs 20% for other methods)
        size_increase = (current_size - self.last_training_data_size) / self.last_training_data_size
        return size_increase > retrain_threshold
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for LSTM"""
        if not self.is_trained or self.is_training:
            return 0.2
        
        base_confidence = super().get_confidence_score()
        
        # LSTM is sophisticated but can be unstable
        # Higher base confidence but dependent on performance
        lstm_confidence = 0.75 if self.is_trained else 0.2
        
        return (base_confidence + lstm_confidence) / 2
    
    def get_info(self) -> dict:
        """Get LSTM-specific information"""
        info = super().get_info()
        info.update({
            'sequence_length': self.sequence_length,
            'is_training': self.is_training,
            'model_available': self.model is not None
        })
        return info