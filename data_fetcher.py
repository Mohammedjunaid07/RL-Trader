import yfinance as yf
import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
import warnings
warnings.filterwarnings('ignore')

class DataFetcher:
    """
    Handles fetching stock market data and news data
    """
    
    def __init__(self):
        # Get API keys from environment variables
        self.news_api_key = os.getenv("NEWS_API_KEY", None)
        self.alpha_vantage_key = os.getenv("ALPHA_VANTAGE_API_KEY", None)
    
    def get_stock_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """
        Fetch stock data using yfinance
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            
            if data.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            # Clean the data
            data = data.dropna()
            
            # Ensure we have the required columns
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            return data
            
        except Exception as e:
            raise Exception(f"Error fetching stock data for {symbol}: {str(e)}")
    
    def get_stock_info(self, symbol: str) -> Dict[str, Any]:
        """
        Get stock information and fundamentals
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with stock info
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return info
            
        except Exception as e:
            print(f"Warning: Could not fetch stock info for {symbol}: {str(e)}")
            return {}
    
    def get_news_data(self, symbol: str, days_back: int = 7) -> Optional[Dict[str, Any]]:
        """
        Fetch recent news data for a stock symbol
        
        Args:
            symbol: Stock symbol
            days_back: Number of days to look back for news
            
        Returns:
            Dictionary with news data or None if failed
        """
        try:
            # Try multiple news sources
            news_data = None
            
            # Method 1: Try NewsAPI if API key is available
            if self.news_api_key:
                news_data = self._fetch_newsapi_data(symbol, days_back)
            
            # Method 2: Try yfinance news (fallback)
            if news_data is None:
                news_data = self._fetch_yfinance_news(symbol)
            
            # Method 3: Generate sample headlines for demo purposes
            if news_data is None:
                news_data = self._generate_sample_news(symbol)
            
            return news_data
            
        except Exception as e:
            print(f"Warning: Could not fetch news data for {symbol}: {str(e)}")
            return None
    
    def _fetch_newsapi_data(self, symbol: str, days_back: int) -> Optional[Dict[str, Any]]:
        """Fetch news from NewsAPI"""
        try:
            # Get company name for better search
            ticker = yf.Ticker(symbol)
            company_name = ticker.info.get('longName', symbol)
            
            # Calculate date range
            to_date = datetime.now()
            from_date = to_date - timedelta(days=days_back)
            
            # NewsAPI endpoint
            url = "https://newsapi.org/v2/everything"
            params = {
                'q': f"{symbol} OR {company_name}",
                'from': from_date.strftime('%Y-%m-%d'),
                'to': to_date.strftime('%Y-%m-%d'),
                'sortBy': 'publishedAt',
                'language': 'en',
                'apiKey': self.news_api_key
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data['status'] != 'ok':
                return None
            
            articles = data.get('articles', [])
            if not articles:
                return None
            
            # Extract relevant information
            headlines = [article['title'] for article in articles[:20]]  # Limit to 20 articles
            descriptions = [article.get('description', '') for article in articles[:20]]
            published_dates = [article['publishedAt'] for article in articles[:20]]
            
            return {
                'headlines': headlines,
                'descriptions': descriptions,
                'published_dates': published_dates,
                'source': 'NewsAPI'
            }
            
        except Exception as e:
            print(f"NewsAPI fetch failed: {str(e)}")
            return None
    
    def _fetch_yfinance_news(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Fetch news using yfinance"""
        try:
            ticker = yf.Ticker(symbol)
            news = ticker.news
            
            if not news:
                return None
            
            headlines = []
            descriptions = []
            published_dates = []
            
            for article in news[:10]:  # Limit to 10 articles
                headlines.append(article.get('title', ''))
                descriptions.append(article.get('summary', ''))
                
                # Convert timestamp to datetime string
                timestamp = article.get('providerPublishTime', 0)
                if timestamp:
                    date_str = datetime.fromtimestamp(timestamp).isoformat()
                    published_dates.append(date_str)
                else:
                    published_dates.append(datetime.now().isoformat())
            
            return {
                'headlines': headlines,
                'descriptions': descriptions,
                'published_dates': published_dates,
                'source': 'yfinance'
            }
            
        except Exception as e:
            print(f"yfinance news fetch failed: {str(e)}")
            return None
    
    def _generate_sample_news(self, symbol: str) -> Dict[str, Any]:
        """Generate sample news headlines for demonstration"""
        try:
            # Get basic stock info
            ticker = yf.Ticker(symbol)
            info = ticker.info
            company_name = info.get('longName', symbol)
            
            # Sample headlines templates
            headline_templates = [
                f"{company_name} Reports Strong Quarterly Results",
                f"Analysts Upgrade {symbol} Stock Rating",
                f"{company_name} Announces New Product Launch",
                f"Market Volatility Affects {symbol} Trading",
                f"{company_name} CEO Comments on Industry Trends",
                f"{symbol} Stock Shows Resilience in Current Market",
                f"Institutional Investors Increase {symbol} Holdings",
                f"{company_name} Expands Operations in Key Markets"
            ]
            
            # Generate random selection of headlines
            np.random.seed(42)  # For reproducibility
            selected_headlines = np.random.choice(headline_templates, size=min(5, len(headline_templates)), replace=False)
            
            # Generate corresponding descriptions
            descriptions = [
                f"Recent developments regarding {company_name} and its market position.",
                f"Analysis of {symbol} stock performance and future outlook.",
                f"Market commentary on {company_name} business strategy.",
                f"Industry experts weigh in on {symbol} investment potential.",
                f"Latest updates from {company_name} management team."
            ]
            
            # Generate recent dates
            dates = []
            for i in range(len(selected_headlines)):
                date = datetime.now() - timedelta(days=i)
                dates.append(date.isoformat())
            
            return {
                'headlines': selected_headlines.tolist(),
                'descriptions': descriptions[:len(selected_headlines)],
                'published_dates': dates,
                'source': 'sample_data'
            }
            
        except Exception as e:
            print(f"Sample news generation failed: {str(e)}")
            return None
    
    def get_market_data(self, symbols: List[str], period: str = "1y") -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple stocks
        
        Args:
            symbols: List of stock symbols
            period: Time period
            
        Returns:
            Dictionary mapping symbols to their data
        """
        market_data = {}
        
        for symbol in symbols:
            try:
                data = self.get_stock_data(symbol, period)
                market_data[symbol] = data
            except Exception as e:
                print(f"Failed to fetch data for {symbol}: {str(e)}")
                continue
        
        return market_data
    
    def get_sp500_list(self) -> List[str]:
        """
        Get list of S&P 500 symbols
        
        Returns:
            List of S&P 500 stock symbols
        """
        try:
            # Read S&P 500 list from Wikipedia
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            tables = pd.read_html(url)
            sp500_table = tables[0]
            symbols = sp500_table['Symbol'].tolist()
            
            # Clean symbols (remove dots and special characters)
            cleaned_symbols = []
            for symbol in symbols:
                cleaned_symbol = symbol.replace('.', '-')  # yfinance uses dash instead of dot
                cleaned_symbols.append(cleaned_symbol)
            
            return cleaned_symbols
            
        except Exception as e:
            print(f"Could not fetch S&P 500 list: {str(e)}")
            # Return a default list of popular stocks
            return ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'ORCL', 'CRM']
    
    def get_nifty50_list(self) -> List[str]:
        """
        Get list of NIFTY 50 stocks
        
        Returns:
            List of NIFTY 50 stock symbols with .NS suffix for Yahoo Finance
        """
        try:
            # NIFTY 50 stocks (as of 2024)
            nifty50_stocks = [
                "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "HINDUNILVR.NS",
                "ICICIBANK.NS", "KOTAKBANK.NS", "HDFC.NS", "ITC.NS", "SBIN.NS",
                "BHARTIARTL.NS", "ASIANPAINT.NS", "AXISBANK.NS", "MARUTI.NS", "LT.NS",
                "SUNPHARMA.NS", "NESTLEIND.NS", "ULTRACEMCO.NS", "WIPRO.NS", "ONGC.NS",
                "POWERGRID.NS", "NTPC.NS", "TITAN.NS", "COALINDIA.NS", "JSWSTEEL.NS",
                "TECHM.NS", "TATAMOTORS.NS", "BAJFINANCE.NS", "DRREDDY.NS", "HCLTECH.NS",
                "INDUSINDBK.NS", "GRASIM.NS", "BAJAJFINSV.NS", "EICHERMOT.NS", "APOLLOHOSP.NS",
                "TATASTEEL.NS", "BRITANNIA.NS", "CIPLA.NS", "HEROMOTOCO.NS", "DIVISLAB.NS",
                "ADANIPORTS.NS", "ADANIENT.NS", "UPL.NS", "BPCL.NS", "HINDALCO.NS",
                "TATACONSUM.NS", "SBILIFE.NS", "HDFCLIFE.NS", "BAJAJHLDNG.NS", "M&M.NS"
            ]
            return nifty50_stocks
            
        except Exception as e:
            print(f"Could not fetch NIFTY 50 list: {str(e)}")
            # Return a default list of major Indian stocks
            return [
                "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "HINDUNILVR.NS",
                "ICICIBANK.NS", "KOTAKBANK.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS"
            ]
    
    def get_indian_indices(self) -> Dict[str, List[str]]:
        """
        Get various Indian stock indices
        
        Returns:
            Dictionary with index names and their constituent stocks
        """
        try:
            indices = {
                "NIFTY 50": self.get_nifty50_list(),
                "NIFTY BANK": [
                    "HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS",
                    "INDUSINDBK.NS", "FEDERALBNK.NS", "BANDHANBNK.NS", "IDFCFIRSTB.NS", "PNB.NS"
                ],
                "NIFTY IT": [
                    "TCS.NS", "INFY.NS", "WIPRO.NS", "TECHM.NS", "HCLTECH.NS",
                    "LTTS.NS", "MINDTREE.NS", "MPHASIS.NS", "PERSISTENT.NS", "COFORGE.NS"
                ],
                "NIFTY AUTO": [
                    "MARUTI.NS", "TATAMOTORS.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "M&M.NS",
                    "BAJAJ-AUTO.NS", "ASHOKLEY.NS", "TVSMOTOR.NS", "BOSCHLTD.NS", "EXIDEIND.NS"
                ],
                "NIFTY Pharma": [
                    "SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "BIOCON.NS",
                    "AUROPHARMA.NS", "LUPIN.NS", "CADILAHC.NS", "GLENMARK.NS", "TORNTPHARM.NS"
                ]
            }
            return indices
            
        except Exception as e:
            print(f"Could not fetch Indian indices: {str(e)}")
            return {"NIFTY 50": self.get_nifty50_list()}
    
    def get_all_indian_stocks(self) -> List[str]:
        """
        Get comprehensive list of major Indian stocks
        
        Returns:
            List of major Indian stock symbols
        """
        try:
            indices = self.get_indian_indices()
            all_stocks = []
            
            # Combine all stocks from different indices
            for index_name, stocks in indices.items():
                all_stocks.extend(stocks)
            
            # Remove duplicates while preserving order
            seen = set()
            unique_stocks = []
            for stock in all_stocks:
                if stock not in seen:
                    seen.add(stock)
                    unique_stocks.append(stock)
            
            return unique_stocks
            
        except Exception as e:
            print(f"Could not fetch all Indian stocks: {str(e)}")
            return self.get_nifty50_list()

    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if a stock symbol exists and has data
        
        Args:
            symbol: Stock symbol to validate
            
        Returns:
            True if symbol is valid, False otherwise
        """
        try:
            ticker = yf.Ticker(symbol)
            # Try to get recent data
            data = ticker.history(period="5d")
            return not data.empty
            
        except Exception:
            return False
