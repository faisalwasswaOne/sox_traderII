import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from .base_forecast import BaseForecast

class MarkovForecast(BaseForecast):
    """Markov Chain-based forecasting method"""
    
    def __init__(self, n_states: int = 5):
        super().__init__("Markov Chain")
        self.n_states = n_states
        self.states = None
        self.transition_matrix = None
        self.state_centers = None
        self.current_state = None
        
        # Define state names for interpretability
        self.state_names = {
            0: "Strong Down",
            1: "Down", 
            2: "Neutral",
            3: "Up",
            4: "Strong Up"
        } if n_states == 5 else {i: f"State_{i}" for i in range(n_states)}
    
    def _calculate_returns(self, prices: pd.Series) -> pd.Series:
        """Calculate percentage returns"""
        return prices.pct_change().dropna()
    
    def _discretize_returns(self, returns: pd.Series) -> np.ndarray:
        """Convert continuous returns to discrete states"""
        # Use percentiles to create equal-frequency bins
        percentiles = np.linspace(0, 100, self.n_states + 1)
        thresholds = np.percentile(returns, percentiles)
        
        # Discretize returns into states
        states = np.digitize(returns, thresholds) - 1
        states = np.clip(states, 0, self.n_states - 1)
        
        # Store state centers for later price reconstruction
        self.state_centers = []
        for i in range(self.n_states):
            state_mask = (states == i)
            if np.any(state_mask):
                self.state_centers.append(np.mean(returns[state_mask]))
            else:
                # If no observations in this state, use the threshold midpoint
                lower = thresholds[i] if i < len(thresholds) else thresholds[-1]
                upper = thresholds[i+1] if i+1 < len(thresholds) else thresholds[-1]
                self.state_centers.append((lower + upper) / 2)
        
        self.state_centers = np.array(self.state_centers)
        return states
    
    def _build_transition_matrix(self, states: np.ndarray) -> np.ndarray:
        """Build the transition probability matrix"""
        # Initialize transition count matrix
        transition_counts = np.zeros((self.n_states, self.n_states))
        
        # Count transitions
        for i in range(len(states) - 1):
            current_state = states[i]
            next_state = states[i + 1]
            transition_counts[current_state, next_state] += 1
        
        # Convert counts to probabilities
        transition_matrix = np.zeros_like(transition_counts)
        for i in range(self.n_states):
            row_sum = np.sum(transition_counts[i, :])
            if row_sum > 0:
                transition_matrix[i, :] = transition_counts[i, :] / row_sum
            else:
                # If no transitions from this state, assume uniform distribution
                transition_matrix[i, :] = 1.0 / self.n_states
        
        return transition_matrix
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train the Markov Chain model"""
        if data.empty or len(data) < 20:
            raise ValueError("Insufficient data for Markov Chain forecasting. Need at least 20 data points")
        
        try:
            # Calculate returns
            prices = data['Close'].astype(float)
            returns = self._calculate_returns(prices)
            
            if len(returns) < 10:
                raise ValueError("Insufficient return data")
            
            # Discretize returns into states
            self.states = self._discretize_returns(returns)
            
            # Build transition matrix
            self.transition_matrix = self._build_transition_matrix(self.states)
            
            # Set current state based on most recent return
            if len(self.states) > 0:
                self.current_state = self.states[-1]
            else:
                self.current_state = self.n_states // 2  # Neutral state
            
            self.is_trained = True
            self.last_training_data_size = len(data)
            
        except Exception as e:
            print(f"Markov Chain training failed: {e}")
            self.is_trained = False
    
    def _simulate_price_path(self, initial_price: float, n_steps: int, n_simulations: int = 1000) -> np.ndarray:
        """Simulate multiple price paths using Monte Carlo"""
        if not self.is_trained:
            return np.array([])
        
        all_final_prices = []
        
        for _ in range(n_simulations):
            current_price = initial_price
            current_state = self.current_state
            
            # Simulate one path
            for _ in range(n_steps):
                # Get next state probabilities
                next_state_probs = self.transition_matrix[current_state, :]
                
                # Sample next state
                next_state = np.random.choice(self.n_states, p=next_state_probs)
                
                # Apply return corresponding to this state
                return_value = self.state_centers[next_state]
                current_price = current_price * (1 + return_value)
                
                # Update current state
                current_state = next_state
            
            all_final_prices.append(current_price)
        
        return np.array(all_final_prices)
    
    def predict(self, data: pd.DataFrame, days_ahead: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate Markov Chain forecasts using Monte Carlo simulation"""
        if not self.is_trained:
            try:
                self.fit(data)
            except Exception:
                return np.array([]), np.array([]), np.array([])
        
        if not self.is_trained or data.empty:
            return np.array([]), np.array([]), np.array([])
        
        try:
            initial_price = float(data['Close'].iloc[-1])
            n_simulations = 1000
            
            forecasts = []
            lower_bounds = []
            upper_bounds = []
            
            # Generate forecasts for each day ahead
            for day in range(1, days_ahead + 1):
                # Simulate price paths
                simulated_prices = self._simulate_price_path(initial_price, day, n_simulations)
                
                if len(simulated_prices) == 0:
                    forecasts.append(initial_price)
                    lower_bounds.append(initial_price * 0.95)
                    upper_bounds.append(initial_price * 1.05)
                    continue
                
                # Calculate statistics
                mean_price = np.mean(simulated_prices)
                std_price = np.std(simulated_prices)
                
                # Use percentiles for confidence intervals
                lower_bound = np.percentile(simulated_prices, 10)  # 10th percentile
                upper_bound = np.percentile(simulated_prices, 90)  # 90th percentile
                
                forecasts.append(mean_price)
                lower_bounds.append(lower_bound)
                upper_bounds.append(upper_bound)
            
            return np.array(forecasts), np.array(lower_bounds), np.array(upper_bounds)
            
        except Exception as e:
            print(f"Markov Chain prediction failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def get_transition_probabilities(self) -> Dict:
        """Get transition probabilities in a readable format"""
        if not self.is_trained:
            return {}
        
        result = {}
        for i in range(self.n_states):
            state_name = self.state_names.get(i, f"State_{i}")
            result[state_name] = {}
            
            for j in range(self.n_states):
                next_state_name = self.state_names.get(j, f"State_{j}")
                result[state_name][next_state_name] = float(self.transition_matrix[i, j])
        
        return result
    
    def get_current_state_info(self) -> Dict:
        """Get information about the current state"""
        if not self.is_trained:
            return {}
        
        current_state_name = self.state_names.get(self.current_state, f"State_{self.current_state}")
        
        # Get most likely next states
        next_probs = self.transition_matrix[self.current_state, :]
        top_next_states = np.argsort(next_probs)[::-1][:3]  # Top 3 most likely
        
        next_states_info = []
        for state_idx in top_next_states:
            state_name = self.state_names.get(state_idx, f"State_{state_idx}")
            probability = float(next_probs[state_idx])
            next_states_info.append({
                'state': state_name,
                'probability': probability
            })
        
        return {
            'current_state': current_state_name,
            'current_state_return': float(self.state_centers[self.current_state]),
            'most_likely_next_states': next_states_info
        }
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score for Markov Chain"""
        if not self.is_trained:
            return 0.4
        
        base_confidence = super().get_confidence_score()
        
        # Markov chains are good for capturing state-dependent patterns
        markov_confidence = 0.65
        
        # Adjust based on transition matrix certainty
        if self.transition_matrix is not None:
            # Higher certainty if transitions are more deterministic
            max_probs = np.max(self.transition_matrix, axis=1)
            avg_certainty = np.mean(max_probs)
            markov_confidence += (avg_certainty - 0.5) * 0.2
        
        return (base_confidence + markov_confidence) / 2
    
    def get_info(self) -> dict:
        """Get Markov Chain-specific information"""
        info = super().get_info()
        info.update({
            'n_states': self.n_states,
            'current_state_info': self.get_current_state_info(),
            'state_centers': self.state_centers.tolist() if self.state_centers is not None else []
        })
        return info