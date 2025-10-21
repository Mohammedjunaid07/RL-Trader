import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple

class TradingEnvironment:
    """
    Custom trading environment for reinforcement learning.
    
    Actions: 0 = SELL, 1 = HOLD, 2 = BUY
    State: [price_change, sentiment_score, current_position, portfolio_value_normalized]
    """
    
    def __init__(self, stock_data: pd.DataFrame, sentiment_scores: Optional[np.ndarray] = None, 
                 initial_balance: float = 10000.0, risk_tolerance: float = 0.5,
                 transaction_cost: float = 0.001):
        
        self.stock_data = stock_data.copy()
        self.sentiment_scores = sentiment_scores if sentiment_scores is not None else np.zeros(len(stock_data))
        self.initial_balance = initial_balance
        self.risk_tolerance = risk_tolerance
        self.transaction_cost = transaction_cost
        
        # Ensure sentiment scores match stock data length
        if len(self.sentiment_scores) != len(self.stock_data):
            if len(self.sentiment_scores) < len(self.stock_data):
                padding = np.zeros(len(self.stock_data) - len(self.sentiment_scores))
                self.sentiment_scores = np.concatenate([self.sentiment_scores, padding])
            else:
                self.sentiment_scores = self.sentiment_scores[:len(self.stock_data)]
        
        # Calculate price changes
        self.price_changes = self.stock_data['Close'].pct_change().fillna(0).values
        self.prices = self.stock_data['Close'].values
        
        # Environment parameters
        self.max_steps = len(self.stock_data) - 1
        self.current_step = 0
        
        # Portfolio state
        self.balance = initial_balance
        self.shares_owned = 0
        self.portfolio_value = initial_balance
        self.max_portfolio_value = initial_balance
        
        # Action space: 3 discrete actions
        self.n_actions = 3
        
        # Observation space: 8 features (enhanced)
        self.n_features = 8
        
        self.reset()
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state"""
        if seed is not None:
            np.random.seed(seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_owned = 0
        self.portfolio_value = self.initial_balance
        self.max_portfolio_value = self.initial_balance
        self.avg_buy_price = 0.0
        
        return self._get_observation(), self._get_info()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment"""
        if self.current_step >= self.max_steps:
            return self._get_observation(), 0.0, True, False, self._get_info()
        
        # Get current price
        current_price = self.prices[self.current_step]
        
        # Execute action
        reward = self._execute_action(action, current_price)
        
        # Move to next step
        self.current_step += 1
        
        # Update portfolio value
        if self.current_step < len(self.prices):
            next_price = self.prices[self.current_step]
            self.portfolio_value = self.balance + (self.shares_owned * next_price)
            self.max_portfolio_value = max(self.max_portfolio_value, self.portfolio_value)
        
        # Check if episode is done
        done = self.current_step >= self.max_steps
        
        # Check for truncation (portfolio value too low)
        truncated = self.portfolio_value < self.initial_balance * 0.1
        
        return self._get_observation(), reward, done, truncated, self._get_info()
    
    def _execute_action(self, action: int, current_price: float) -> float:
        """Execute the trading action and return reward"""
        reward = 0.0
        previous_portfolio_value = self.portfolio_value
        
        if action == 0:  # SELL
            if self.shares_owned > 0:
                # Calculate profit/loss from selling
                shares_to_sell = self.shares_owned
                sale_amount = shares_to_sell * current_price * (1 - self.transaction_cost)
                self.balance += sale_amount
                
                # Calculate reward based on profit/loss
                if hasattr(self, 'avg_buy_price') and self.avg_buy_price > 0:
                    profit_per_share = current_price - self.avg_buy_price
                    profit_reward = (profit_per_share / self.avg_buy_price) * shares_to_sell
                    reward = profit_reward * 0.1  # Scale down for stability
                else:
                    reward = 0.01  # Small reward for successful transaction
                
                self.shares_owned = 0
                self.avg_buy_price = 0
        
        elif action == 2:  # BUY
            if self.balance > current_price:
                max_shares = int(self.balance / current_price)
                if max_shares > 0:
                    cost = max_shares * current_price * (1 + self.transaction_cost)
                    if cost <= self.balance:
                        self.balance -= cost
                        
                        # Update average buy price
                        if self.shares_owned > 0:
                            total_cost = (self.shares_owned * self.avg_buy_price) + cost
                            self.avg_buy_price = total_cost / (self.shares_owned + max_shares)
                        else:
                            self.avg_buy_price = current_price * (1 + self.transaction_cost)
                        
                        self.shares_owned += max_shares
                        reward = 0.01  # Small reward for successful transaction
        
        # Add momentum-based reward
        if self.current_step > 0:
            price_change = (current_price - self.prices[self.current_step - 1]) / self.prices[self.current_step - 1]
            
            # Reward for correct directional trades
            if action == 2 and price_change > 0.01:  # BUY when price is rising
                reward += 0.05
            elif action == 0 and price_change < -0.01:  # SELL when price is falling
                reward += 0.05
            elif action == 1:  # HOLD
                # Small penalty for holding to encourage trading
                reward -= 0.001
        
        # Portfolio value change reward
        current_portfolio_value = self.balance + (self.shares_owned * current_price)
        portfolio_change = (current_portfolio_value - previous_portfolio_value) / previous_portfolio_value
        reward += portfolio_change * 0.1  # Scale portfolio change
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation state with enhanced features"""
        if self.current_step >= len(self.price_changes):
            price_change = 0.0
        else:
            price_change = self.price_changes[self.current_step]
        
        if self.current_step >= len(self.sentiment_scores):
            sentiment = 0.0
        else:
            sentiment = self.sentiment_scores[self.current_step]
        
        # Normalize position
        if self.shares_owned == 0:
            position = -1.0
        else:
            max_possible_shares = self.initial_balance / self.prices[0] if self.prices[0] > 0 else 1
            position = min(self.shares_owned / max_possible_shares, 1.0)
        
        # Normalize portfolio value
        portfolio_value_norm = self.portfolio_value / self.initial_balance
        
        # Calculate additional technical features
        current_price = self.prices[min(self.current_step, len(self.prices) - 1)]
        
        # 1. Price momentum (5-day average)
        if self.current_step >= 5:
            recent_prices = self.prices[max(0, self.current_step-5):self.current_step+1]
            price_momentum = (current_price - recent_prices[0]) / recent_prices[0]
        else:
            price_momentum = 0.0
        
        # 2. Volatility (recent price changes)
        if self.current_step >= 3:
            recent_changes = self.price_changes[max(0, self.current_step-3):self.current_step+1]
            volatility = np.std(recent_changes) if len(recent_changes) > 1 else 0.0
        else:
            volatility = 0.0
        
        # 3. Relative position to recent high/low
        if self.current_step >= 10:
            recent_prices = self.prices[max(0, self.current_step-10):self.current_step+1]
            recent_high = np.max(recent_prices)
            recent_low = np.min(recent_prices)
            if recent_high != recent_low:
                price_position = (current_price - recent_low) / (recent_high - recent_low)
            else:
                price_position = 0.5
        else:
            price_position = 0.5
        
        # 4. Profit/Loss ratio if holding shares
        if self.shares_owned > 0 and hasattr(self, 'avg_buy_price') and self.avg_buy_price > 0:
            profit_ratio = (current_price - self.avg_buy_price) / self.avg_buy_price
        else:
            profit_ratio = 0.0
        
        observation = np.array([
            np.clip(price_change, -1.0, 1.0),           # Current price change
            np.clip(sentiment, -1.0, 1.0),             # News sentiment
            np.clip(position, -1.0, 1.0),              # Current position
            np.clip(portfolio_value_norm, 0.0, 10.0),  # Portfolio value
            np.clip(price_momentum, -1.0, 1.0),        # Price momentum
            np.clip(volatility, 0.0, 1.0),             # Volatility
            np.clip(price_position, 0.0, 1.0),         # Price position in range
            np.clip(profit_ratio, -1.0, 1.0)           # Profit/loss ratio
        ], dtype=np.float32)
        
        return observation
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the current state"""
        return {
            'balance': self.balance,
            'shares_owned': self.shares_owned,
            'portfolio_value': self.portfolio_value,
            'current_step': self.current_step,
            'current_price': self.prices[min(self.current_step, len(self.prices) - 1)]
        }
    
    def get_portfolio_return(self) -> float:
        """Calculate total portfolio return"""
        return (self.portfolio_value - self.initial_balance) / self.initial_balance
    
    def render(self, mode: str = 'human'):
        """Render the environment (optional)"""
        info = self._get_info()
        print(f"Step: {info['current_step']}, "
              f"Price: ${info['current_price']:.2f}, "
              f"Balance: ${info['balance']:.2f}, "
              f"Shares: {info['shares_owned']}, "
              f"Portfolio: ${info['portfolio_value']:.2f}")
