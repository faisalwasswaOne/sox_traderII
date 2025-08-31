import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from .base_forecast import BaseForecast
from .linear_forecast import LinearForecast
from .lstm_forecast import LSTMForecast
from .gru_forecast import GRUForecast
from .arima_forecast import ARIMAForecast  # Now ARIMA-GARCH
from .xgboost_forecast import XGBoostForecast
from .markov_forecast import MarkovForecast
from .bayesian_forecast import BayesianForecast

class EnsembleManager:
    """Manages multiple forecasting methods and combines their predictions"""
    
    def __init__(self, enable_lstm: bool = True, enable_gru: bool = True, 
                 enable_arima_garch: bool = True, enable_xgboost: bool = True,
                 enable_markov: bool = True, enable_bayesian: bool = False):
        """
        Initialize ensemble manager with advanced forecasting methods
        
        Args:
            enable_bayesian: Set to False by default due to computational intensity
        """
        self.methods = {}
        self.method_weights = {}
        self.ensemble_performance = {}
        
        # Always include linear regression (fast and reliable baseline)
        self.methods['linear'] = LinearForecast()
        
        # Neural network methods
        if enable_lstm:
            try:
                self.methods['lstm'] = LSTMForecast()
            except ImportError:
                print("LSTM forecasting not available - missing TensorFlow")
        
        if enable_gru:
            try:
                self.methods['gru'] = GRUForecast()
            except ImportError:
                print("GRU forecasting not available - missing TensorFlow")
        
        # Statistical methods
        if enable_arima_garch:
            try:
                self.methods['arima_garch'] = ARIMAForecast()  # Now ARIMA-GARCH
            except ImportError:
                print("ARIMA-GARCH forecasting not available - missing statsmodels/arch")
        
        # Machine learning methods
        if enable_xgboost:
            try:
                self.methods['xgboost'] = XGBoostForecast()
            except ImportError:
                print("XGBoost forecasting not available - missing xgboost")
        
        # Probabilistic methods
        if enable_markov:
            self.methods['markov'] = MarkovForecast()
        
        if enable_bayesian:
            try:
                self.methods['bayesian'] = BayesianForecast()
            except ImportError:
                print("Bayesian forecasting not available - missing pymc")
        
        # Initialize equal weights
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        """Initialize equal weights for all methods"""
        n_methods = len(self.methods)
        if n_methods > 0:
            equal_weight = 1.0 / n_methods
            self.method_weights = {name: equal_weight for name in self.methods.keys()}
    
    def fit_all_methods(self, data: pd.DataFrame, force_retrain: bool = False) -> Dict[str, bool]:
        """Fit all forecasting methods on the data"""
        training_results = {}
        
        for name, method in self.methods.items():
            try:
                # Check if retraining is needed
                if force_retrain or method.needs_retraining(data):
                    print(f"Training {name} forecasting method...")
                    method.fit(data)
                    training_results[name] = method.is_trained
                else:
                    training_results[name] = method.is_trained
                    print(f"{name} method already trained and up to date")
                    
            except Exception as e:
                print(f"Failed to train {name} method: {e}")
                training_results[name] = False
        
        return training_results
    
    def get_individual_forecasts(self, data: pd.DataFrame, days_ahead: int = 7) -> Dict[str, Dict]:
        """Get forecasts from all individual methods"""
        forecasts = {}
        
        for name, method in self.methods.items():
            try:
                predictions, lower, upper = method.predict(data, days_ahead)
                
                forecasts[name] = {
                    'predictions': predictions,
                    'lower_bound': lower,
                    'upper_bound': upper,
                    'confidence': method.get_confidence_score(),
                    'info': method.get_info(),
                    'success': len(predictions) > 0
                }
                
            except Exception as e:
                print(f"Failed to generate {name} forecast: {e}")
                forecasts[name] = {
                    'predictions': np.array([]),
                    'lower_bound': np.array([]),
                    'upper_bound': np.array([]),
                    'confidence': 0.0,
                    'info': method.get_info(),
                    'success': False
                }
        
        return forecasts
    
    def _update_weights_by_confidence(self, individual_forecasts: Dict[str, Dict]) -> None:
        """Update method weights based on confidence scores"""
        total_confidence = 0
        confidence_scores = {}
        
        # Get confidence scores from successful methods
        for name, forecast in individual_forecasts.items():
            if forecast['success']:
                confidence = forecast['confidence']
                confidence_scores[name] = confidence
                total_confidence += confidence
        
        # Update weights based on confidence (higher confidence = higher weight)
        if total_confidence > 0:
            for name in confidence_scores:
                self.method_weights[name] = confidence_scores[name] / total_confidence
        else:
            # Fallback to equal weights
            self._initialize_weights()
    
    def _weighted_ensemble_forecast(self, individual_forecasts: Dict[str, Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Combine forecasts using weighted averaging"""
        successful_forecasts = {name: forecast for name, forecast in individual_forecasts.items() 
                              if forecast['success']}
        
        if not successful_forecasts:
            return np.array([]), np.array([]), np.array([])
        
        # Get the forecast length from the first successful method
        forecast_length = len(list(successful_forecasts.values())[0]['predictions'])
        if forecast_length == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Initialize ensemble arrays
        ensemble_predictions = np.zeros(forecast_length)
        ensemble_lower = np.zeros(forecast_length)
        ensemble_upper = np.zeros(forecast_length)
        total_weight = 0
        
        # Weighted combination
        for name, forecast in successful_forecasts.items():
            weight = self.method_weights.get(name, 0)
            if weight > 0 and len(forecast['predictions']) == forecast_length:
                ensemble_predictions += weight * forecast['predictions']
                ensemble_lower += weight * forecast['lower_bound']
                ensemble_upper += weight * forecast['upper_bound']
                total_weight += weight
        
        # Normalize if weights don't sum to 1
        if total_weight > 0:
            ensemble_predictions /= total_weight
            ensemble_lower /= total_weight
            ensemble_upper /= total_weight
        
        return ensemble_predictions, ensemble_lower, ensemble_upper
    
    def _voting_ensemble_forecast(self, individual_forecasts: Dict[str, Dict]) -> str:
        """Determine ensemble direction using voting"""
        successful_forecasts = {name: forecast for name, forecast in individual_forecasts.items() 
                              if forecast['success']}
        
        if not successful_forecasts:
            return "NEUTRAL"
        
        # Calculate direction for each method (based on first day prediction vs current price)
        directions = []
        current_price = None
        
        for name, forecast in successful_forecasts.items():
            predictions = forecast['predictions']
            if len(predictions) > 0:
                # We need current price to determine direction
                # For now, use neutral if we can't determine
                if current_price is not None:
                    if predictions[0] > current_price * 1.01:  # >1% increase
                        directions.append("BULLISH")
                    elif predictions[0] < current_price * 0.99:  # >1% decrease
                        directions.append("BEARISH")
                    else:
                        directions.append("NEUTRAL")
        
        if not directions:
            return "NEUTRAL"
        
        # Count votes
        bullish_votes = directions.count("BULLISH")
        bearish_votes = directions.count("BEARISH")
        neutral_votes = directions.count("NEUTRAL")
        
        # Majority voting
        if bullish_votes > bearish_votes and bullish_votes > neutral_votes:
            return "BULLISH"
        elif bearish_votes > bullish_votes and bearish_votes > neutral_votes:
            return "BEARISH"
        else:
            return "NEUTRAL"
    
    def generate_ensemble_forecast(self, data: pd.DataFrame, days_ahead: int = 7, 
                                 update_weights: bool = True) -> Dict[str, Any]:
        """Generate comprehensive ensemble forecast"""
        if data.empty:
            return self._empty_forecast_result()
        
        # Get individual forecasts
        individual_forecasts = self.get_individual_forecasts(data, days_ahead)
        
        # Update weights based on confidence if requested
        if update_weights:
            self._update_weights_by_confidence(individual_forecasts)
        
        # Generate weighted ensemble forecast
        ensemble_pred, ensemble_lower, ensemble_upper = self._weighted_ensemble_forecast(individual_forecasts)
        
        # Calculate ensemble confidence
        ensemble_confidence = self._calculate_ensemble_confidence(individual_forecasts)
        
        # Generate voting-based direction
        ensemble_direction = self._voting_ensemble_forecast(individual_forecasts)
        
        # Count successful methods
        successful_count = sum(1 for f in individual_forecasts.values() if f['success'])
        
        return {
            'ensemble': {
                'predictions': ensemble_pred,
                'lower_bound': ensemble_lower,
                'upper_bound': ensemble_upper,
                'confidence': ensemble_confidence,
                'direction': ensemble_direction,
                'successful_methods': successful_count,
                'total_methods': len(self.methods)
            },
            'individual': individual_forecasts,
            'weights': self.method_weights.copy(),
            'current_price': float(data['Close'].iloc[-1]) if not data.empty else 0.0
        }
    
    def _calculate_ensemble_confidence(self, individual_forecasts: Dict[str, Dict]) -> float:
        """Calculate overall ensemble confidence"""
        successful_forecasts = {name: forecast for name, forecast in individual_forecasts.items() 
                              if forecast['success']}
        
        if not successful_forecasts:
            return 0.0
        
        # Weighted average of individual confidences
        total_confidence = 0
        total_weight = 0
        
        for name, forecast in successful_forecasts.items():
            weight = self.method_weights.get(name, 0)
            confidence = forecast['confidence']
            
            total_confidence += weight * confidence
            total_weight += weight
        
        if total_weight > 0:
            base_confidence = total_confidence / total_weight
        else:
            base_confidence = 0.5
        
        # Bonus for method agreement (more methods agreeing = higher confidence)
        agreement_bonus = (len(successful_forecasts) - 1) * 0.1
        final_confidence = min(1.0, base_confidence + agreement_bonus)
        
        return final_confidence
    
    def _empty_forecast_result(self) -> Dict[str, Any]:
        """Return empty forecast result structure"""
        return {
            'ensemble': {
                'predictions': np.array([]),
                'lower_bound': np.array([]),
                'upper_bound': np.array([]),
                'confidence': 0.0,
                'direction': "NEUTRAL",
                'successful_methods': 0,
                'total_methods': len(self.methods)
            },
            'individual': {},
            'weights': self.method_weights.copy(),
            'current_price': 0.0
        }
    
    def get_method_status(self) -> Dict[str, Dict]:
        """Get status of all forecasting methods"""
        status = {}
        for name, method in self.methods.items():
            status[name] = {
                'is_trained': method.is_trained,
                'confidence': method.get_confidence_score(),
                'weight': self.method_weights.get(name, 0),
                'info': method.get_info()
            }
        return status
    
    def retrain_method(self, method_name: str, data: pd.DataFrame) -> bool:
        """Retrain a specific method"""
        if method_name not in self.methods:
            return False
        
        try:
            self.methods[method_name].fit(data)
            return self.methods[method_name].is_trained
        except Exception as e:
            print(f"Failed to retrain {method_name}: {e}")
            return False
    
    def set_custom_weights(self, weights: Dict[str, float]) -> None:
        """Set custom weights for methods"""
        # Normalize weights to sum to 1
        total_weight = sum(weights.values())
        if total_weight > 0:
            self.method_weights = {name: weight/total_weight for name, weight in weights.items()
                                 if name in self.methods}
        else:
            self._initialize_weights()
    
    def get_risk_metrics(self, data: pd.DataFrame, confidence_level: float = 0.05) -> Dict[str, Any]:
        """Calculate risk metrics using available methods"""
        risk_metrics = {}
        
        # VaR from ARIMA-GARCH if available
        if 'arima_garch' in self.methods and hasattr(self.methods['arima_garch'], 'calculate_var'):
            try:
                var_1d = self.methods['arima_garch'].calculate_var(confidence_level, 1)
                if not np.isnan(var_1d):
                    risk_metrics['var_1d'] = var_1d
                    risk_metrics['var_source'] = 'ARIMA-GARCH'
            except Exception:
                pass
        
        # Volatility forecast from ARIMA-GARCH
        if 'arima_garch' in self.methods and hasattr(self.methods['arima_garch'], 'get_volatility_forecast'):
            try:
                vol_forecast = self.methods['arima_garch'].get_volatility_forecast(7)
                if len(vol_forecast) > 0:
                    risk_metrics['volatility_forecast'] = vol_forecast.tolist()
            except Exception:
                pass
        
        # Portfolio simulation using ensemble forecasts
        try:
            ensemble_result = self.generate_ensemble_forecast(data, days_ahead=7)
            if ensemble_result['ensemble']['successful_methods'] > 0:
                forecasts = ensemble_result['ensemble']['predictions']
                if len(forecasts) > 0:
                    current_price = float(data['Close'].iloc[-1])
                    returns = (forecasts / current_price - 1) * 100
                    
                    # Simple VaR based on forecast distribution
                    var_forecast = np.percentile(returns, confidence_level * 100)
                    risk_metrics['ensemble_var_7d'] = var_forecast
        except Exception:
            pass
        
        # Historical volatility
        try:
            returns = data['Close'].pct_change().dropna() * 100
            if len(returns) > 20:
                risk_metrics['historical_volatility'] = {
                    'daily': returns.tail(20).std(),
                    'weekly': returns.tail(100).std() * np.sqrt(5),
                    'monthly': returns.tail(250).std() * np.sqrt(21) if len(returns) > 250 else returns.std() * np.sqrt(21)
                }
        except Exception:
            pass
        
        return risk_metrics
    
    def get_method_complexity_tiers(self) -> Dict[str, List[str]]:
        """Categorize methods by computational complexity"""
        return {
            'fast': [name for name in ['linear', 'xgboost'] if name in self.methods],
            'medium': [name for name in ['arima_garch', 'gru', 'markov'] if name in self.methods],
            'slow': [name for name in ['lstm', 'bayesian'] if name in self.methods]
        }
    
    def enable_method(self, method_name: str) -> bool:
        """Dynamically enable a method"""
        if method_name in self.methods:
            return True
        
        try:
            if method_name == 'bayesian':
                self.methods['bayesian'] = BayesianForecast()
            elif method_name == 'xgboost':
                self.methods['xgboost'] = XGBoostForecast()
            elif method_name == 'gru':
                self.methods['gru'] = GRUForecast()
            # Add other methods as needed
            
            self._initialize_weights()
            return True
        except ImportError:
            return False
    
    def disable_method(self, method_name: str) -> bool:
        """Dynamically disable a method"""
        if method_name in self.methods and method_name != 'linear':  # Don't allow disabling baseline
            del self.methods[method_name]
            if method_name in self.method_weights:
                del self.method_weights[method_name]
            self._initialize_weights()
            return True
        return False