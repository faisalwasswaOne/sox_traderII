import pandas as pd
import numpy as np
from typing import Tuple
from .base_forecast import BaseForecast

class LinearForecast(BaseForecast):
    """Linear regression-based forecasting method"""
    
    def __init__(self):
        super().__init__("Linear Regression")
        self.slope = None
        self.intercept = None
        self.volatility = None
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the linear regression model"""
        if data.empty or len(data) < 20:
            raise ValueError("Insufficient data for linear regression forecasting")
        
        # Use last 20 weeks for trend calculation (similar to existing logic)
        recent_data = data.tail(20)
        
        # Calculate trend using linear regression
        x = np.arange(len(recent_data))
        y = recent_data['Close'].values
        
        # Simple linear regression
        self.slope, self.intercept = np.polyfit(x, y, 1)
        
        # Calculate volatility for confidence intervals
        self.volatility = recent_data['Close'].std()
        
        self.is_trained = True
        self.last_training_data_size = len(data)
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate linear regression forecasts"""
        if not self.is_trained:
            self.fit(data)
        
        if data.empty:
            return np.array([]), np.array([]), np.array([])
        
        recent_data = data.tail(20)
        current_x = len(recent_data) - 1
        
        # Generate forecasts for each day ahead
        forecasts = []
        for i in range(1, days_ahead + 1):
            forecast_x = current_x + i
            forecast_price = self.slope * forecast_x + self.intercept
            forecasts.append(forecast_price)
        
        forecasts = np.array(forecasts)
        
        # Calculate confidence intervals based on volatility
        confidence_multiplier = np.sqrt(np.arange(1, days_ahead + 1))  # Uncertainty increases with time
        upper_bound = forecasts + (self.volatility * 1.5 * confidence_multiplier)
        lower_bound = forecasts - (self.volatility * 1.5 * confidence_multiplier)
        
        return forecasts, lower_bound, upper_bound
    
    def get_trend_strength(self) -> float:
        """Get the strength of the current trend"""
        if not self.is_trained:
            return 0.0
        
        # Normalize slope relative to typical price levels
        return abs(self.slope) / max(abs(self.intercept), 1.0)
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for linear regression"""
        base_confidence = super().get_confidence_score()
        
        if not self.is_trained:
            return 0.3
        
        # Linear regression is fast and reliable for trend detection
        # but less sophisticated than other methods
        trend_strength = self.get_trend_strength()
        confidence = 0.6 + (trend_strength * 0.3)  # Base 60% + trend strength boost
        
        # Combine with performance metrics if available
        return (base_confidence + confidence) / 2