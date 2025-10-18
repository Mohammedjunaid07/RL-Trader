import numpy as np
import pandas as pd
from textblob import TextBlob
from typing import List, Dict, Any, Optional
import re
import warnings
warnings.filterwarnings('ignore')

class SentimentAnalyzer:
    """
    Sentiment analysis for news headlines and text using TextBlob
    """
    
    def __init__(self):
        self.positive_keywords = [
            'gain', 'gains', 'profit', 'profits', 'growth', 'increase', 'surge', 'rally',
            'bullish', 'positive', 'optimistic', 'strong', 'robust', 'solid', 'outperform',
            'upgrade', 'beat', 'exceed', 'breakthrough', 'success', 'expansion', 'innovation',
            'revenue', 'earnings', 'dividend', 'buyback', 'acquisition', 'merger'
        ]
        
        self.negative_keywords = [
            'loss', 'losses', 'decline', 'decrease', 'fall', 'drop', 'crash', 'plunge',
            'bearish', 'negative', 'pessimistic', 'weak', 'poor', 'disappointing', 'underperform',
            'downgrade', 'miss', 'below', 'concern', 'worry', 'risk', 'threat', 'crisis',
            'layoff', 'bankruptcy', 'lawsuit', 'investigation', 'fraud', 'scandal'
        ]
        
        self.market_keywords = [
            'stock', 'shares', 'market', 'trading', 'investor', 'investment', 'portfolio',
            'analyst', 'forecast', 'target', 'price', 'valuation', 'financials', 'quarterly'
        ]
    
    def analyze_sentiment(self, news_data: Dict[str, Any]) -> Optional[np.ndarray]:
        """
        Analyze sentiment of news headlines and descriptions
        
        Args:
            news_data: Dictionary containing news headlines and descriptions
            
        Returns:
            Array of sentiment scores (-1 to 1) or None if analysis fails
        """
        try:
            if not news_data or 'headlines' not in news_data:
                return None
            
            headlines = news_data['headlines']
            descriptions = news_data.get('descriptions', [])
            
            if not headlines:
                return None
            
            sentiment_scores = []
            
            for i, headline in enumerate(headlines):
                if not headline or not isinstance(headline, str):
                    sentiment_scores.append(0.0)
                    continue
                
                # Get description if available
                description = ""
                if i < len(descriptions) and descriptions[i]:
                    description = descriptions[i]
                
                # Combine headline and description
                text = headline
                if description:
                    text = f"{headline}. {description}"
                
                # Calculate sentiment score
                score = self._calculate_sentiment_score(text)
                sentiment_scores.append(score)
            
            return np.array(sentiment_scores)
            
        except Exception as e:
            print(f"Error in sentiment analysis: {str(e)}")
            return None
    
    def _calculate_sentiment_score(self, text: str) -> float:
        """
        Calculate sentiment score for a single text
        
        Args:
            text: Text to analyze
            
        Returns:
            Sentiment score between -1 and 1
        """
        try:
            # Clean and preprocess text
            text = self._preprocess_text(text)
            
            if not text:
                return 0.0
            
            # Use TextBlob for basic sentiment analysis
            blob = TextBlob(text)
            textblob_score = blob.sentiment.polarity
            
            # Apply keyword-based sentiment analysis
            keyword_score = self._keyword_sentiment_score(text)
            
            # Combine scores with weights
            combined_score = 0.7 * textblob_score + 0.3 * keyword_score
            
            # Ensure score is within bounds
            combined_score = max(-1.0, min(1.0, combined_score))
            
            return combined_score
            
        except Exception as e:
            print(f"Error calculating sentiment score: {str(e)}")
            return 0.0
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text for sentiment analysis
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\-\.\,\!\?]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _keyword_sentiment_score(self, text: str) -> float:
        """
        Calculate sentiment score based on predefined keywords
        
        Args:
            text: Preprocessed text
            
        Returns:
            Keyword-based sentiment score
        """
        positive_count = 0
        negative_count = 0
        
        words = text.split()
        
        for word in words:
            if word in self.positive_keywords:
                positive_count += 1
            elif word in self.negative_keywords:
                negative_count += 1
        
        # Calculate score based on keyword counts
        total_keywords = positive_count + negative_count
        
        if total_keywords == 0:
            return 0.0
        
        # Weight positive and negative keywords
        score = (positive_count - negative_count) / max(total_keywords, 1)
        
        # Apply scaling factor based on presence of market-related keywords
        market_relevance = sum(1 for word in words if word in self.market_keywords)
        if market_relevance > 0:
            # Boost sentiment if market-related
            score *= 1.2
        
        return max(-1.0, min(1.0, score))
    
    def get_sentiment_summary(self, news_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get summary statistics of sentiment analysis
        
        Args:
            news_data: Dictionary containing news data
            
        Returns:
            Dictionary with sentiment summary
        """
        try:
            sentiment_scores = self.analyze_sentiment(news_data)
            
            if sentiment_scores is None or len(sentiment_scores) == 0:
                return {
                    'average_sentiment': 0.0,
                    'sentiment_std': 0.0,
                    'positive_ratio': 0.0,
                    'negative_ratio': 0.0,
                    'neutral_ratio': 1.0,
                    'total_articles': 0
                }
            
            # Calculate statistics
            avg_sentiment = np.mean(sentiment_scores)
            sentiment_std = np.std(sentiment_scores)
            
            # Count sentiment categories
            positive_count = np.sum(sentiment_scores > 0.1)
            negative_count = np.sum(sentiment_scores < -0.1)
            neutral_count = len(sentiment_scores) - positive_count - negative_count
            
            total_articles = len(sentiment_scores)
            
            return {
                'average_sentiment': float(avg_sentiment),
                'sentiment_std': float(sentiment_std),
                'positive_ratio': positive_count / total_articles,
                'negative_ratio': negative_count / total_articles,
                'neutral_ratio': neutral_count / total_articles,
                'total_articles': total_articles,
                'sentiment_scores': sentiment_scores.tolist()
            }
            
        except Exception as e:
            print(f"Error generating sentiment summary: {str(e)}")
            return {
                'average_sentiment': 0.0,
                'sentiment_std': 0.0,
                'positive_ratio': 0.0,
                'negative_ratio': 0.0,
                'neutral_ratio': 1.0,
                'total_articles': 0
            }
    
    def classify_sentiment(self, score: float) -> str:
        """
        Classify sentiment score into categories
        
        Args:
            score: Sentiment score between -1 and 1
            
        Returns:
            Sentiment category string
        """
        if score > 0.1:
            return "Positive"
        elif score < -0.1:
            return "Negative"
        else:
            return "Neutral"
    
    def get_sentiment_trend(self, news_data: Dict[str, Any], window_size: int = 3) -> Optional[np.ndarray]:
        """
        Calculate sentiment trend over time
        
        Args:
            news_data: Dictionary containing news data with dates
            window_size: Size of moving average window
            
        Returns:
            Array of sentiment trend values or None
        """
        try:
            sentiment_scores = self.analyze_sentiment(news_data)
            
            if sentiment_scores is None or len(sentiment_scores) < window_size:
                return None
            
            # Sort by date if available
            if 'published_dates' in news_data:
                dates = news_data['published_dates']
                if len(dates) == len(sentiment_scores):
                    # Create DataFrame for easier sorting
                    df = pd.DataFrame({
                        'date': pd.to_datetime(dates),
                        'sentiment': sentiment_scores
                    })
                    df = df.sort_values('date')
                    sentiment_scores = df['sentiment'].values
            
            # Calculate moving average
            trend = []
            for i in range(len(sentiment_scores) - window_size + 1):
                window_avg = np.mean(sentiment_scores[i:i + window_size])
                trend.append(window_avg)
            
            return np.array(trend)
            
        except Exception as e:
            print(f"Error calculating sentiment trend: {str(e)}")
            return None
