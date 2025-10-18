import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

def calculate_portfolio_metrics(portfolio_values: List[float], initial_value: float = 10000.0) -> Dict[str, Any]:
    """
    Calculate comprehensive portfolio performance metrics
    
    Args:
        portfolio_values: List of portfolio values over time
        initial_value: Initial portfolio value
        
    Returns:
        Dictionary containing various performance metrics
    """
    try:
        if not portfolio_values or len(portfolio_values) == 0:
            return _empty_metrics()
        
        portfolio_array = np.array(portfolio_values)
        
        # Basic metrics
        final_value = portfolio_array[-1]
        total_return = (final_value - initial_value) / initial_value
        
        # Calculate daily returns
        returns = np.diff(portfolio_array) / portfolio_array[:-1]
        returns = returns[~np.isnan(returns)]  # Remove NaN values
        
        if len(returns) == 0:
            return _basic_metrics(total_return)
        
        # Return statistics
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        # Sharpe ratio (assuming risk-free rate of 2% annually)
        risk_free_rate = 0.02 / 252  # Daily risk-free rate
        excess_returns = returns - risk_free_rate
        sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0
        
        # Maximum drawdown
        peak = np.maximum.accumulate(portfolio_array)
        drawdown = (portfolio_array - peak) / peak
        max_drawdown = np.min(drawdown)
        
        # Win rate
        positive_returns = returns > 0
        win_rate = np.mean(positive_returns) if len(positive_returns) > 0 else 0
        
        # Volatility (annualized)
        volatility = std_return * np.sqrt(252)
        
        # Cumulative returns
        cumulative_returns = (portfolio_array / initial_value) - 1
        
        # Drawdown series
        drawdowns = drawdown
        
        # Additional metrics
        max_gain = np.max(returns) if len(returns) > 0 else 0
        max_loss = np.min(returns) if len(returns) > 0 else 0
        
        # Calmar ratio (Annual return / Max drawdown)
        annualized_return = total_return * (252 / len(portfolio_values)) if len(portfolio_values) > 0 else 0
        calmar_ratio = abs(annualized_return / max_drawdown) if max_drawdown != 0 else 0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'max_gain': max_gain,
            'max_loss': max_loss,
            'mean_return': mean_return,
            'std_return': std_return,
            'final_value': final_value,
            'cumulative_returns': cumulative_returns,
            'drawdowns': drawdowns,
            'returns': returns
        }
        
    except Exception as e:
        print(f"Error calculating portfolio metrics: {str(e)}")
        return _empty_metrics()

def _empty_metrics() -> Dict[str, Any]:
    """Return empty metrics dictionary"""
    return {
        'total_return': 0.0,
        'annualized_return': 0.0,
        'volatility': 0.0,
        'sharpe_ratio': 0.0,
        'calmar_ratio': 0.0,
        'max_drawdown': 0.0,
        'win_rate': 0.0,
        'max_gain': 0.0,
        'max_loss': 0.0,
        'mean_return': 0.0,
        'std_return': 0.0,
        'final_value': 10000.0,
        'cumulative_returns': np.array([0]),
        'drawdowns': np.array([0]),
        'returns': np.array([0])
    }

def _basic_metrics(total_return: float) -> Dict[str, Any]:
    """Return basic metrics when detailed calculation fails"""
    return {
        'total_return': total_return,
        'annualized_return': total_return,
        'volatility': 0.0,
        'sharpe_ratio': 0.0,
        'calmar_ratio': 0.0,
        'max_drawdown': 0.0,
        'win_rate': 0.0,
        'max_gain': 0.0,
        'max_loss': 0.0,
        'mean_return': 0.0,
        'std_return': 0.0,
        'final_value': 10000.0 * (1 + total_return),
        'cumulative_returns': np.array([0, total_return]),
        'drawdowns': np.array([0, 0]),
        'returns': np.array([total_return])
    }

def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate technical indicators for stock data
    
    Args:
        data: DataFrame with OHLCV data
        
    Returns:
        DataFrame with additional technical indicators
    """
    try:
        df = data.copy()
        
        # Simple Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # Exponential Moving Averages
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # RSI
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Price momentum
        df['Price_Change_1d'] = df['Close'].pct_change()
        df['Price_Change_5d'] = df['Close'].pct_change(5)
        df['Price_Change_20d'] = df['Close'].pct_change(20)
        
        # Volatility
        df['Volatility_20d'] = df['Price_Change_1d'].rolling(window=20).std() * np.sqrt(252)
        
        return df
        
    except Exception as e:
        print(f"Error calculating technical indicators: {str(e)}")
        return data

def normalize_data(data: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize data using different methods
    
    Args:
        data: Input data array
        method: Normalization method ('minmax', 'zscore', 'robust')
        
    Returns:
        Normalized data array
    """
    try:
        if len(data) == 0:
            return data
        
        data = np.array(data)
        
        if method == 'minmax':
            # Min-Max normalization
            min_val = np.min(data)
            max_val = np.max(data)
            if max_val - min_val == 0:
                return np.zeros_like(data)
            return (data - min_val) / (max_val - min_val)
        
        elif method == 'zscore':
            # Z-score normalization
            mean_val = np.mean(data)
            std_val = np.std(data)
            if std_val == 0:
                return np.zeros_like(data)
            return (data - mean_val) / std_val
        
        elif method == 'robust':
            # Robust normalization using median and IQR
            median_val = np.median(data)
            q75 = np.percentile(data, 75)
            q25 = np.percentile(data, 25)
            iqr = q75 - q25
            if iqr == 0:
                return np.zeros_like(data)
            return (data - median_val) / iqr
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
            
    except Exception as e:
        print(f"Error normalizing data: {str(e)}")
        return data

def calculate_correlation_matrix(data: Dict[str, pd.DataFrame], column: str = 'Close') -> pd.DataFrame:
    """
    Calculate correlation matrix for multiple stocks
    
    Args:
        data: Dictionary mapping stock symbols to their data
        column: Column to use for correlation calculation
        
    Returns:
        Correlation matrix as DataFrame
    """
    try:
        if not data:
            return pd.DataFrame()
        
        # Extract price series for each stock
        price_data = {}
        for symbol, df in data.items():
            if column in df.columns:
                price_data[symbol] = df[column]
        
        if not price_data:
            return pd.DataFrame()
        
        # Combine into single DataFrame
        combined_df = pd.DataFrame(price_data)
        
        # Calculate correlation matrix
        correlation_matrix = combined_df.corr()
        
        return correlation_matrix
        
    except Exception as e:
        print(f"Error calculating correlation matrix: {str(e)}")
        return pd.DataFrame()

def detect_market_regime(data: pd.DataFrame, lookback_period: int = 60) -> str:
    """
    Detect current market regime based on price action
    
    Args:
        data: Stock data DataFrame
        lookback_period: Number of days to look back
        
    Returns:
        Market regime string ('bullish', 'bearish', 'sideways')
    """
    try:
        if len(data) < lookback_period:
            return 'unknown'
        
        recent_data = data.tail(lookback_period)
        
        # Calculate trend
        start_price = recent_data['Close'].iloc[0]
        end_price = recent_data['Close'].iloc[-1]
        trend = (end_price - start_price) / start_price
        
        # Calculate volatility
        returns = recent_data['Close'].pct_change().dropna()
        volatility = returns.std()
        
        # Define thresholds
        trend_threshold = 0.05  # 5%
        volatility_threshold = 0.02  # 2% daily std
        
        # Determine regime
        if trend > trend_threshold and volatility < volatility_threshold:
            return 'bullish'
        elif trend < -trend_threshold and volatility < volatility_threshold:
            return 'bearish'
        elif volatility > volatility_threshold:
            return 'volatile'
        else:
            return 'sideways'
            
    except Exception as e:
        print(f"Error detecting market regime: {str(e)}")
        return 'unknown'

def format_currency(value: float) -> str:
    """
    Format a value as currency
    
    Args:
        value: Numeric value
        
    Returns:
        Formatted currency string
    """
    try:
        if abs(value) >= 1e9:
            return f"${value/1e9:.2f}B"
        elif abs(value) >= 1e6:
            return f"${value/1e6:.2f}M"
        elif abs(value) >= 1e3:
            return f"${value/1e3:.2f}K"
        else:
            return f"${value:.2f}"
    except:
        return "$0.00"

def format_percentage(value: float) -> str:
    """
    Format a value as percentage
    
    Args:
        value: Numeric value (as decimal)
        
    Returns:
        Formatted percentage string
    """
    try:
        return f"{value*100:.2f}%"
    except:
        return "0.00%"

def calculate_risk_metrics(returns: np.ndarray, confidence_level: float = 0.05) -> Dict[str, float]:
    """
    Calculate risk metrics including VaR and CVaR
    
    Args:
        returns: Array of returns
        confidence_level: Confidence level for VaR calculation
        
    Returns:
        Dictionary with risk metrics
    """
    try:
        if len(returns) == 0:
            return {'var': 0.0, 'cvar': 0.0, 'skewness': 0.0, 'kurtosis': 0.0}
        
        returns = np.array(returns)
        returns = returns[~np.isnan(returns)]  # Remove NaN values
        
        if len(returns) == 0:
            return {'var': 0.0, 'cvar': 0.0, 'skewness': 0.0, 'kurtosis': 0.0}
        
        # Value at Risk (VaR)
        var = np.percentile(returns, confidence_level * 100)
        
        # Conditional Value at Risk (CVaR)
        cvar = np.mean(returns[returns <= var]) if np.any(returns <= var) else var
        
        # Skewness
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        if std_return > 0:
            skewness = np.mean(((returns - mean_return) / std_return) ** 3)
        else:
            skewness = 0.0
        
        # Kurtosis
        if std_return > 0:
            kurtosis = np.mean(((returns - mean_return) / std_return) ** 4) - 3
        else:
            kurtosis = 0.0
        
        return {
            'var': var,
            'cvar': cvar,
            'skewness': skewness,
            'kurtosis': kurtosis
        }
        
    except Exception as e:
        print(f"Error calculating risk metrics: {str(e)}")
        return {'var': 0.0, 'cvar': 0.0, 'skewness': 0.0, 'kurtosis': 0.0}
