from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any

class BaseForecast(ABC):
    """Base class for all forecasting methods"""
    
    def __init__(self, name: str):
        self.name = name
        self.is_trained = False
        self.last_training_data_size = 0
        self.performance_metrics = {}
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> None:
        """Train the forecasting model on historical data"""
        pass
    
    @abstractmethod
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate forecast predictions
        
        Returns:
            Tuple of (forecast_prices, lower_bound, upper_bound)
        """
        pass
    
    def needs_retraining(self, data: pd.DataFrame, retrain_threshold: float = 0.2) -> bool:
        """Check if model needs retraining based on new data"""
        current_size = len(data)
        if not self.is_trained:
            return True
        
        # Retrain if data has grown by more than threshold percentage
        size_increase = (current_size - self.last_training_data_size) / self.last_training_data_size
        return size_increase > retrain_threshold
    
    def get_confidence_score(self) -> float:
        """Get confidence score for this method (0-1)"""
        if not self.performance_metrics:
            return 0.5  # Default neutral confidence
        
        # Simple implementation - can be overridden by subclasses
        accuracy = self.performance_metrics.get('accuracy', 0.5)
        return max(0.0, min(1.0, accuracy))
    
    def update_performance(self, actual_values: np.ndarray, predicted_values: np.ndarray) -> None:
        """Update performance metrics based on actual vs predicted values"""
        if len(actual_values) == 0 or len(predicted_values) == 0:
            return
        
        # Calculate basic metrics
        mape = np.mean(np.abs((actual_values - predicted_values) / actual_values)) * 100
        rmse = np.sqrt(np.mean((actual_values - predicted_values) ** 2))
        mae = np.mean(np.abs(actual_values - predicted_values))
        
        # Direction accuracy (did we predict the right direction?)
        actual_direction = np.diff(actual_values) > 0
        predicted_direction = np.diff(predicted_values) > 0
        direction_accuracy = np.mean(actual_direction == predicted_direction)
        
        self.performance_metrics = {
            'mape': mape,
            'rmse': rmse,
            'mae': mae,
            'direction_accuracy': direction_accuracy,
            'accuracy': max(0, 1 - mape / 100)  # Convert MAPE to accuracy score
        }
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about this forecasting method"""
        return {
            'name': self.name,
            'is_trained': self.is_trained,
            'confidence': self.get_confidence_score(),
            'performance_metrics': self.performance_metrics
        }