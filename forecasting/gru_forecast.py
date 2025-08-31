import pandas as pd
import numpy as np
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

from .base_forecast import BaseForecast

try:
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, GRU, Dropout
    GRU_AVAILABLE = True
except ImportError:
    GRU_AVAILABLE = False

class GRUForecast(BaseForecast):
    """GRU-based forecasting method"""
    
    def __init__(self):
        super().__init__("GRU Neural Network")
        self.model = None
        self.scaler = None
        self.sequence_length = 60
        self.is_training = False
        
        if not GRU_AVAILABLE:
            raise ImportError("TensorFlow and scikit-learn are required for GRU forecasting")
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the GRU model"""
        if data.empty or len(data) < self.sequence_length + 10:
            raise ValueError(f"Insufficient data for GRU forecasting. Need at least {self.sequence_length + 10} data points")
        
        self.is_training = True
        
        try:
            # Prepare data for GRU
            close_prices = data['Close'].values.reshape(-1, 1)
            
            # Scale the data
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = self.scaler.fit_transform(close_prices)
            
            # Create training sequences
            X_train, y_train = self._create_sequences(scaled_data)
            
            if len(X_train) < 10:
                raise ValueError("Insufficient sequences for training")
            
            # Build the GRU model (simpler than LSTM)
            self.model = Sequential([
                GRU(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
                Dropout(0.2),
                GRU(units=50, return_sequences=False),
                Dropout(0.2),
                Dense(units=25),
                Dense(units=1)
            ])
            
            # Compile and train with reduced verbosity
            self.model.compile(optimizer='adam', loss='mean_squared_error')
            self.model.fit(X_train, y_train, batch_size=32, epochs=20, verbose=0)  # Fewer epochs for faster training
            
            self.is_trained = True
            self.last_training_data_size = len(data)
            
        except Exception as e:
            print(f"GRU training failed: {e}")
            self.is_trained = False
        finally:
            self.is_training = False
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for GRU training"""
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i, 0])
            y.append(data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        return X, y
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate GRU forecasts"""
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
            
            # GRU tends to be more stable than LSTM, so slightly tighter intervals
            upper_bound = forecasts + (recent_volatility * 1.0 * uncertainty_multiplier)
            lower_bound = forecasts - (recent_volatility * 1.0 * uncertainty_multiplier)
            
            return forecasts, lower_bound, upper_bound
            
        except Exception as e:
            print(f"GRU prediction failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def needs_retraining(self, data: pd.DataFrame, retrain_threshold: float = 0.15) -> bool:
        """GRU retraining threshold (between LSTM and simpler methods)"""
        if not self.is_trained or self.is_training:
            return not self.is_training  # Don't retrain if already training
        
        current_size = len(data)
        if self.last_training_data_size == 0:
            return True
        
        # Moderate threshold for GRU retraining (15% vs 10% for LSTM, 20% for others)
        size_increase = (current_size - self.last_training_data_size) / self.last_training_data_size
        return size_increase > retrain_threshold
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for GRU"""
        if not self.is_trained or self.is_training:
            return 0.25
        
        base_confidence = super().get_confidence_score()
        
        # GRU is sophisticated and often more stable than LSTM
        gru_confidence = 0.8 if self.is_trained else 0.25
        
        return (base_confidence + gru_confidence) / 2
    
    def get_model_complexity(self) -> dict:
        """Get GRU model complexity metrics"""
        if not self.is_trained or self.model is None:
            return {}
        
        try:
            total_params = self.model.count_params()
            trainable_params = sum([np.prod(v.get_shape()) for v in self.model.trainable_weights])
            
            return {
                'total_parameters': int(total_params),
                'trainable_parameters': int(trainable_params),
                'model_size_mb': total_params * 4 / (1024 * 1024),  # Approximate size in MB
                'layers': len(self.model.layers),
                'architecture': 'GRU-based RNN'
            }
        except Exception:
            return {}
    
    def get_info(self) -> dict:
        """Get GRU-specific information"""
        info = super().get_info()
        info.update({
            'sequence_length': self.sequence_length,
            'is_training': self.is_training,
            'model_available': self.model is not None,
            'model_complexity': self.get_model_complexity(),
            'advantages': [
                'Simpler than LSTM (33% fewer parameters)',
                'Faster training and inference',
                'Less prone to overfitting',
                'Good performance on sequential data'
            ]
        })
        return info