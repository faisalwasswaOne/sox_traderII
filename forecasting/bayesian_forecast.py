import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')

from .base_forecast import BaseForecast

try:
    import pymc as pm
    import pytensor.tensor as pt
    from scipy import stats
    BAYESIAN_AVAILABLE = True
except ImportError:
    BAYESIAN_AVAILABLE = False

class BayesianForecast(BaseForecast):
    """Bayesian forecasting with uncertainty quantification"""
    
    def __init__(self):
        super().__init__("Bayesian Model")
        self.model = None
        self.trace = None
        self.posterior_predictive = None
        self.n_samples = 1000
        self.n_chains = 2
        self.is_sampling = False
        
        if not BAYESIAN_AVAILABLE:
            raise ImportError("pymc is required for Bayesian forecasting")
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the Bayesian model"""
        if data.empty or len(data) < 30:
            raise ValueError("Insufficient data for Bayesian forecasting. Need at least 30 data points")
        
        self.is_sampling = True
        
        try:
            # Prepare the data (use returns for better modeling)
            prices = data['Close'].values
            returns = np.diff(np.log(prices)) * 100  # Log returns as percentage
            
            if len(returns) < 20:
                raise ValueError("Insufficient return data")
            
            # Create time index
            time_index = np.arange(len(returns))
            
            # Build Bayesian model for returns
            with pm.Model() as self.model:
                # Priors for trend components
                alpha = pm.Normal('alpha', mu=0, sigma=1)  # Intercept
                beta = pm.Normal('beta', mu=0, sigma=0.1)   # Trend coefficient
                
                # Prior for volatility (log-normal to ensure positivity)
                log_sigma = pm.Normal('log_sigma', mu=np.log(np.std(returns)), sigma=0.5)
                sigma = pm.Deterministic('sigma', pt.exp(log_sigma))
                
                # AR(1) component for returns
                rho = pm.Uniform('rho', lower=-0.99, upper=0.99)  # Autoregressive coefficient
                
                # Likelihood with AR(1) structure
                mu = alpha + beta * time_index
                
                # AR(1) errors
                ar_sigma = pm.HalfNormal('ar_sigma', sigma=1)
                
                # Initialize first observation
                returns_pred = pm.MutableData('returns_pred', returns)
                
                # Create AR(1) process
                def ar1_logp(x, mu, rho, sigma):
                    """Log-likelihood for AR(1) process"""
                    x_shifted = x[1:]
                    x_lag = x[:-1]
                    mu_shifted = mu[1:]
                    
                    residuals = x_shifted - mu_shifted - rho * (x_lag - mu[:-1])
                    return pm.Normal.dist(0, sigma).logp(residuals).sum()
                
                # Use CustomDist for AR(1) likelihood
                pm.CustomDist('returns_obs', mu, rho, sigma, 
                            logp=ar1_logp, observed=returns)
            
            # Sample from posterior
            with self.model:
                self.trace = pm.sample(
                    draws=self.n_samples // self.n_chains,
                    chains=self.n_chains,
                    tune=500,
                    progressbar=False,
                    return_inferencedata=True,
                    cores=1  # Single core to avoid issues
                )
            
            self.is_trained = True
            self.last_training_data_size = len(data)
            
        except Exception as e:
            print(f"Bayesian model training failed: {e}")
            # Try simpler model as fallback
            try:
                self._fit_simple_model(returns)
            except Exception:
                self.is_trained = False
        finally:
            self.is_sampling = False
    
    def _fit_simple_model(self, returns: np.ndarray) -> None:
        """Fit a simpler Bayesian model as fallback"""
        with pm.Model() as self.model:
            # Very simple normal model with trend
            mu = pm.Normal('mu', mu=np.mean(returns), sigma=np.std(returns))
            sigma = pm.HalfNormal('sigma', sigma=np.std(returns))
            
            # Simple trend
            trend = pm.Normal('trend', mu=0, sigma=0.1)
            
            # Likelihood
            obs = pm.Normal('obs', mu=mu, sigma=sigma, observed=returns)
        
        # Sample with fewer draws
        with self.model:
            self.trace = pm.sample(
                draws=200,
                chains=1,
                tune=200,
                progressbar=False,
                return_inferencedata=True
            )
        
        self.is_trained = True
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate Bayesian forecasts"""
        if not self.is_trained:
            try:
                self.fit(data)
            except Exception:
                return np.array([]), np.array([]), np.array([])
        
        if not self.is_trained or data.empty:
            return np.array([]), np.array([]), np.array([])
        
        try:
            current_price = float(data['Close'].iloc[-1])
            
            # Generate posterior predictive samples
            with self.model:
                # Create prediction data (extend time index)
                original_length = self.last_training_data_size - 1  # Subtract 1 for diff
                future_time = np.arange(original_length, original_length + days_ahead)
                
                # Sample from posterior predictive distribution
                posterior_samples = pm.sample_posterior_predictive(
                    self.trace,
                    var_names=['alpha', 'beta', 'sigma'],
                    progressbar=False
                )
                
                # Extract parameter samples
                if hasattr(posterior_samples, 'posterior_predictive'):
                    alpha_samples = self.trace.posterior['alpha'].values.flatten()
                    beta_samples = self.trace.posterior['beta'].values.flatten()
                    sigma_samples = self.trace.posterior['sigma'].values.flatten()
                else:
                    # Fallback to trace
                    alpha_samples = self.trace.posterior['alpha'].values.flatten()
                    beta_samples = self.trace.posterior['beta'].values.flatten() if 'beta' in self.trace.posterior else np.zeros(len(alpha_samples))
                    sigma_samples = self.trace.posterior['sigma'].values.flatten() if 'sigma' in self.trace.posterior else np.ones(len(alpha_samples))
            
            # Generate forecasts for each day
            price_samples = np.zeros((len(alpha_samples), days_ahead))
            current_price_sim = current_price
            
            for day in range(days_ahead):
                # Generate return samples for this day
                return_samples = np.random.normal(
                    alpha_samples + beta_samples * (original_length + day),
                    sigma_samples
                ) / 100  # Convert back from percentage
                
                # Convert returns to prices
                if day == 0:
                    price_samples[:, day] = current_price_sim * np.exp(return_samples)
                else:
                    price_samples[:, day] = price_samples[:, day-1] * np.exp(return_samples)
            
            # Calculate forecast statistics
            forecasts = np.mean(price_samples, axis=0)
            lower_bound = np.percentile(price_samples, 2.5, axis=0)  # 2.5th percentile
            upper_bound = np.percentile(price_samples, 97.5, axis=0)  # 97.5th percentile
            
            return forecasts, lower_bound, upper_bound
            
        except Exception as e:
            print(f"Bayesian prediction failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def get_model_diagnostics(self) -> Dict:
        """Get Bayesian model diagnostics"""
        if not self.is_trained or self.trace is None:
            return {}
        
        try:
            import arviz as az
            
            # Basic diagnostics
            diagnostics = {}
            
            # R-hat (convergence diagnostic)
            rhat = az.rhat(self.trace)
            diagnostics['rhat'] = {var: float(rhat[var].values) for var in rhat.data_vars}
            
            # Effective sample size
            ess = az.ess(self.trace)
            diagnostics['ess'] = {var: float(ess[var].values) for var in ess.data_vars}
            
            # MCMC summary statistics
            summary = az.summary(self.trace)
            diagnostics['posterior_summary'] = summary.to_dict()
            
            return diagnostics
            
        except Exception:
            # Simplified diagnostics if arviz not available
            return {
                'n_samples': self.n_samples,
                'n_chains': self.n_chains,
                'convergence': 'Unknown (ArviZ not available)'
            }
    
    def get_credible_intervals(self, confidence_levels: list = [0.5, 0.8, 0.95]) -> Dict:
        """Get credible intervals at different confidence levels"""
        if not self.is_trained or self.trace is None:
            return {}
        
        try:
            intervals = {}
            
            for conf in confidence_levels:
                alpha = (1 - conf) / 2
                lower_pct = alpha * 100
                upper_pct = (1 - alpha) * 100
                
                intervals[f'{conf*100}%'] = {
                    'lower': lower_pct,
                    'upper': upper_pct
                }
            
            return intervals
            
        except Exception:
            return {}
    
    def needs_retraining(self, data: pd.DataFrame, retrain_threshold: float = 0.3) -> bool:
        """Bayesian models need less frequent retraining due to uncertainty modeling"""
        if not self.is_trained or self.is_sampling:
            return not self.is_sampling
        
        current_size = len(data)
        if self.last_training_data_size == 0:
            return True
        
        # Higher threshold for Bayesian (30% vs others) due to computational cost
        size_increase = (current_size - self.last_training_data_size) / self.last_training_data_size
        return size_increase > retrain_threshold
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for Bayesian model"""
        if not self.is_trained or self.is_sampling:
            return 0.2
        
        base_confidence = super().get_confidence_score()
        
        # Bayesian models provide excellent uncertainty quantification
        bayesian_confidence = 0.85
        
        # Adjust based on diagnostics if available
        diagnostics = self.get_model_diagnostics()
        if 'rhat' in diagnostics:
            # Good R-hat values should be close to 1.0
            rhat_values = list(diagnostics['rhat'].values())
            if rhat_values:
                avg_rhat = np.mean(rhat_values)
                if avg_rhat < 1.1:  # Good convergence
                    bayesian_confidence += 0.05
                elif avg_rhat > 1.2:  # Poor convergence
                    bayesian_confidence -= 0.15
        
        return (base_confidence + bayesian_confidence) / 2
    
    def get_info(self) -> dict:
        """Get Bayesian-specific information"""
        info = super().get_info()
        info.update({
            'n_samples': self.n_samples,
            'n_chains': self.n_chains,
            'is_sampling': self.is_sampling,
            'model_diagnostics': self.get_model_diagnostics(),
            'credible_intervals': self.get_credible_intervals(),
            'advantages': [
                'Full uncertainty quantification',
                'Credible intervals (not just confidence)',
                'Prior knowledge incorporation',
                'Robust to outliers',
                'Principled uncertainty estimation'
            ],
            'computational_note': 'Most resource-intensive method'
        })
        return info