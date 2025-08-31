import pandas as pd
import numpy as np
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from .base_forecast import BaseForecast

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from arch import arch_model
    from arch.univariate import ConstantMean, GARCH, Normal
    ARIMA_GARCH_AVAILABLE = True
except ImportError:
    ARIMA_GARCH_AVAILABLE = False

class ARIMAForecast(BaseForecast):
    """ARIMA-GARCH hybrid forecasting method"""
    
    def __init__(self):
        super().__init__("ARIMA-GARCH")
        self.arima_model = None
        self.arima_model_fit = None
        self.garch_model = None
        self.garch_model_fit = None
        self.arima_order = (1, 1, 1)  # Default ARIMA order (p, d, q)
        self.garch_order = (1, 1)     # Default GARCH order (p, q)
        self.differencing_applied = 0
        
        if not ARIMA_GARCH_AVAILABLE:
            raise ImportError("statsmodels and arch are required for ARIMA-GARCH forecasting")
    
    def _check_stationarity(self, data: pd.Series) -> Tuple[bool, int]:
        """Check if data is stationary and determine differencing needed"""
        max_diff = 2
        current_data = data.copy()
        
        for d in range(max_diff + 1):
            # Perform Augmented Dickey-Fuller test
            try:
                result = adfuller(current_data.dropna())
                adf_statistic = result[0]
                p_value = result[1]
                
                # If p-value < 0.05, data is stationary
                if p_value < 0.05:
                    return True, d
                    
                # Apply one more level of differencing
                if d < max_diff:
                    current_data = current_data.diff().dropna()
                    
            except Exception:
                # If test fails, assume we need basic differencing
                return False, 1
        
        return False, max_diff
    
    def _auto_arima_order(self, data: pd.Series) -> Tuple[int, int, int]:
        """Automatically determine optimal ARIMA order"""
        # Check stationarity and determine d
        is_stationary, d = self._check_stationarity(data)
        
        # Simple grid search for p and q (computationally efficient)
        best_aic = np.inf
        best_order = (1, d, 1)
        
        # Test combinations of p and q
        for p in range(0, 3):  # AR terms
            for q in range(0, 3):  # MA terms
                try:
                    model = ARIMA(data, order=(p, d, q))
                    fitted_model = model.fit()
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, d, q)
                        
                except Exception:
                    continue
        
        return best_order
    
    def _auto_garch_order(self, residuals: pd.Series) -> Tuple[int, int]:
        """Automatically determine optimal GARCH order"""
        best_aic = np.inf
        best_order = (1, 1)
        
        # Test GARCH combinations (keep simple for efficiency)
        for p in range(1, 3):  # ARCH terms
            for q in range(1, 3):  # GARCH terms
                try:
                    # Create GARCH model
                    garch_model = arch_model(residuals, vol='GARCH', p=p, q=q)
                    fitted_model = garch_model.fit(disp='off')
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, q)
                        
                except Exception:
                    continue
        
        return best_order
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the ARIMA-GARCH model"""
        if data.empty or len(data) < 50:
            raise ValueError("Insufficient data for ARIMA-GARCH forecasting. Need at least 50 data points")
        
        try:
            # Prepare the time series data (convert to returns for better modeling)
            prices = data['Close'].astype(float)
            prices = prices.replace([np.inf, -np.inf], np.nan).dropna()
            
            if len(prices) < 30:
                raise ValueError("Insufficient clean data for ARIMA-GARCH")
            
            # Calculate returns (more appropriate for GARCH modeling)
            returns = prices.pct_change().dropna() * 100  # Convert to percentage
            
            if len(returns) < 20:
                raise ValueError("Insufficient return data")
            
            # Step 1: Fit ARIMA model to returns
            self.arima_order = self._auto_arima_order(returns)
            self.arima_model = ARIMA(returns, order=self.arima_order)
            self.arima_model_fit = self.arima_model.fit()
            
            # Step 2: Extract standardized residuals from ARIMA
            residuals = self.arima_model_fit.resid
            
            if len(residuals) < 10:
                raise ValueError("Insufficient residuals for GARCH modeling")
            
            # Step 3: Fit GARCH model to residuals
            self.garch_order = self._auto_garch_order(residuals)
            
            # Create GARCH model with the residuals
            self.garch_model = arch_model(residuals, vol='GARCH', 
                                        p=self.garch_order[0], q=self.garch_order[1])
            self.garch_model_fit = self.garch_model.fit(disp='off')
            
            self.is_trained = True
            self.last_training_data_size = len(data)
            
        except Exception as e:
            print(f"ARIMA-GARCH training failed: {e}")
            # Fallback to simple ARIMA(1,1,1) + GARCH(1,1)
            try:
                returns = prices.pct_change().dropna() * 100
                self.arima_order = (1, 0, 1)  # No differencing for returns
                self.garch_order = (1, 1)
                
                self.arima_model = ARIMA(returns, order=self.arima_order)
                self.arima_model_fit = self.arima_model.fit()
                
                residuals = self.arima_model_fit.resid
                self.garch_model = arch_model(residuals, vol='GARCH', p=1, q=1)
                self.garch_model_fit = self.garch_model.fit(disp='off')
                
                self.is_trained = True
            except Exception:
                self.is_trained = False
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate ARIMA-GARCH forecasts"""
        if not self.is_trained:
            try:
                self.fit(data)
            except Exception:
                return np.array([]), np.array([]), np.array([])
        
        if not self.is_trained or data.empty:
            return np.array([]), np.array([]), np.array([])
        
        try:
            # Get current price for converting returns to prices
            current_price = float(data['Close'].iloc[-1])
            
            # Step 1: Forecast returns using ARIMA
            arima_forecast = self.arima_model_fit.forecast(steps=days_ahead)
            if hasattr(arima_forecast, 'values'):
                return_forecasts = arima_forecast.values
            else:
                return_forecasts = np.array(arima_forecast)
            
            # Step 2: Forecast volatility using GARCH
            garch_forecast = self.garch_model_fit.forecast(horizon=days_ahead)
            volatility_forecasts = np.sqrt(garch_forecast.variance.values[-1])  # Get volatility
            
            # Step 3: Convert returns to price forecasts
            price_forecasts = []
            lower_bounds = []
            upper_bounds = []
            
            current_price_temp = current_price
            
            for i in range(days_ahead):
                # Expected return for this period
                expected_return = return_forecasts[i] / 100  # Convert back from percentage
                
                # Expected volatility for this period
                expected_vol = volatility_forecasts[i] / 100  # Convert back from percentage
                
                # Forecast price using geometric return
                forecast_price = current_price_temp * (1 + expected_return)
                
                # Calculate confidence intervals using volatility
                # Using log-normal distribution assumptions
                log_price = np.log(current_price_temp)
                log_forecast = log_price + expected_return
                
                # 95% confidence interval using volatility
                z_score = 1.96  # For 95% confidence
                log_upper = log_forecast + z_score * expected_vol
                log_lower = log_forecast - z_score * expected_vol
                
                upper_bound = np.exp(log_upper)
                lower_bound = np.exp(log_lower)
                
                price_forecasts.append(forecast_price)
                lower_bounds.append(lower_bound)
                upper_bounds.append(upper_bound)
                
                # Update current price for next iteration
                current_price_temp = forecast_price
            
            # Convert to numpy arrays
            forecasts = np.array(price_forecasts)
            lower_bound = np.array(lower_bounds)
            upper_bound = np.array(upper_bounds)
            
            # Ensure positive prices
            forecasts = np.maximum(forecasts, 0.01)
            lower_bound = np.maximum(lower_bound, 0.01)
            upper_bound = np.maximum(upper_bound, forecasts * 0.1)  # Ensure bounds make sense
            
            return forecasts, lower_bound, upper_bound
            
        except Exception as e:
            print(f"ARIMA-GARCH prediction failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def get_model_diagnostics(self) -> dict:
        """Get ARIMA-GARCH model diagnostics"""
        if not self.is_trained:
            return {}
        
        try:
            diagnostics = {}
            
            # ARIMA diagnostics
            if self.arima_model_fit is not None:
                diagnostics['arima'] = {
                    'aic': self.arima_model_fit.aic,
                    'bic': self.arima_model_fit.bic,
                    'order': self.arima_order,
                    'log_likelihood': self.arima_model_fit.llf
                }
                
                # Ljung-Box test for ARIMA residuals
                try:
                    ljung_box = acorr_ljungbox(self.arima_model_fit.resid, lags=10, return_df=True)
                    diagnostics['arima']['ljung_box_p_value'] = ljung_box['lb_pvalue'].iloc[-1]
                except Exception:
                    pass
            
            # GARCH diagnostics
            if self.garch_model_fit is not None:
                diagnostics['garch'] = {
                    'aic': self.garch_model_fit.aic,
                    'bic': self.garch_model_fit.bic,
                    'order': self.garch_order,
                    'log_likelihood': self.garch_model_fit.loglikelihood
                }
                
                # ARCH-LM test for remaining heteroskedasticity
                try:
                    from statsmodels.stats.diagnostic import het_arch
                    arch_test = het_arch(self.garch_model_fit.std_resid, nlags=5)
                    diagnostics['garch']['arch_lm_p_value'] = arch_test[1]  # p-value
                except Exception:
                    pass
            
            return diagnostics
            
        except Exception:
            return {}
    
    def get_volatility_forecast(self, days_ahead: int = 7) -> np.ndarray:
        """Get volatility forecast from GARCH model"""
        if not self.is_trained or self.garch_model_fit is None:
            return np.array([])
        
        try:
            garch_forecast = self.garch_model_fit.forecast(horizon=days_ahead)
            return np.sqrt(garch_forecast.variance.values[-1])
        except Exception:
            return np.array([])
    
    def calculate_var(self, confidence_level: float = 0.05, days_ahead: int = 1) -> float:
        """Calculate Value at Risk using ARIMA-GARCH model"""
        if not self.is_trained:
            return np.nan
        
        try:
            # Get 1-day forecast
            return_forecast = self.arima_model_fit.forecast(steps=days_ahead)[0] / 100
            volatility_forecast = self.get_volatility_forecast(days_ahead)[0] / 100
            
            # Calculate VaR using normal distribution assumption
            from scipy.stats import norm
            z_score = norm.ppf(confidence_level)
            var = -(return_forecast + z_score * volatility_forecast)
            
            return var
            
        except Exception:
            return np.nan
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for ARIMA-GARCH"""
        if not self.is_trained:
            return 0.3
        
        base_confidence = super().get_confidence_score()
        
        # ARIMA-GARCH is sophisticated for financial time series
        arima_garch_confidence = 0.8
        
        # Adjust based on model diagnostics
        diagnostics = self.get_model_diagnostics()
        
        # ARIMA model quality
        if 'arima' in diagnostics and 'ljung_box_p_value' in diagnostics['arima']:
            ljung_p = diagnostics['arima']['ljung_box_p_value']
            if ljung_p > 0.05:
                arima_garch_confidence += 0.05
            else:
                arima_garch_confidence -= 0.1
        
        # GARCH model quality (ARCH-LM test)
        if 'garch' in diagnostics and 'arch_lm_p_value' in diagnostics['garch']:
            arch_p = diagnostics['garch']['arch_lm_p_value']
            if arch_p > 0.05:  # No remaining ARCH effects
                arima_garch_confidence += 0.05
            else:
                arima_garch_confidence -= 0.05
        
        return (base_confidence + arima_garch_confidence) / 2
    
    def get_info(self) -> dict:
        """Get ARIMA-GARCH specific information"""
        info = super().get_info()
        info.update({
            'arima_order': self.arima_order,
            'garch_order': self.garch_order,
            'model_diagnostics': self.get_model_diagnostics(),
            'has_volatility_forecasting': True,
            'supports_var_calculation': True
        })
        return info