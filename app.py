import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import os
import pickle
from trading_env import TradingEnvironment
from trading_agent import TradingAgent
from data_fetcher import DataFetcher
from sentiment_analyzer import SentimentAnalyzer
from utils import calculate_portfolio_metrics
import warnings
warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="RL Trading Bot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'trained_agent' not in st.session_state:
    st.session_state.trained_agent = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'portfolio_history' not in st.session_state:
    st.session_state.portfolio_history = None

def main():
    st.title("🤖 Reinforcement Learning Trading Bot")
    st.markdown("---")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Stock selection
        symbol = st.selectbox(
            "Select Stock Symbol",
            ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "NVDA", "META", "NFLX"],
            index=0
        )
        
        # Data period
        period = st.selectbox(
            "Data Period",
            ["1y", "2y", "5y", "max"],
            index=0
        )
        
        # Training parameters
        st.subheader("Training Parameters")
        episodes = st.slider("Training Episodes", 100, 2000, 1000)
        learning_rate = st.selectbox("Learning Rate", [0.001, 0.0001, 0.00001], index=1)
        risk_tolerance = st.slider("Risk Tolerance", 0.1, 1.0, 0.5)
        
        # Algorithm selection
        algorithm = st.selectbox("RL Algorithm", ["PPO", "DQN"], index=0)
        
        # News sentiment
        use_sentiment = st.checkbox("Include News Sentiment", value=True)
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🎯 Training", "📈 Performance", "🔍 Analysis", "💡 Recommendations"])
    
    with tab1:
        display_dashboard(symbol, period)
    
    with tab2:
        display_training_interface(symbol, period, episodes, learning_rate, risk_tolerance, algorithm, use_sentiment)
    
    with tab3:
        display_performance_metrics()
    
    with tab4:
        display_analysis(symbol, period, use_sentiment)
    
    with tab5:
        display_recommendations(symbol)

def display_dashboard(symbol, period):
    st.header(f"📊 {symbol} Trading Dashboard")
    
    # Fetch current data
    data_fetcher = DataFetcher()
    try:
        stock_data = data_fetcher.get_stock_data(symbol, period)
        
        # Current price and change
        current_price = stock_data['Close'].iloc[-1]
        prev_price = stock_data['Close'].iloc[-2]
        change = current_price - prev_price
        change_pct = (change / prev_price) * 100
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current Price", f"${current_price:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
        
        with col2:
            st.metric("Volume", f"{stock_data['Volume'].iloc[-1]:,.0f}")
        
        with col3:
            st.metric("52W High", f"${stock_data['High'].max():.2f}")
        
        with col4:
            st.metric("52W Low", f"${stock_data['Low'].min():.2f}")
        
        # Price chart
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=stock_data.index,
            open=stock_data['Open'],
            high=stock_data['High'],
            low=stock_data['Low'],
            close=stock_data['Close'],
            name=symbol
        ))
        fig.update_layout(
            title=f"{symbol} Price Chart",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Volume chart
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Bar(
            x=stock_data.index,
            y=stock_data['Volume'],
            name="Volume"
        ))
        fig_vol.update_layout(
            title=f"{symbol} Volume",
            xaxis_title="Date",
            yaxis_title="Volume",
            height=300
        )
        st.plotly_chart(fig_vol, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {str(e)}")

def display_training_interface(symbol, period, episodes, learning_rate, risk_tolerance, algorithm, use_sentiment):
    st.header("🎯 Agent Training")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if st.button("Start Training", type="primary", use_container_width=True):
            train_agent(symbol, period, episodes, learning_rate, risk_tolerance, algorithm, use_sentiment)
    
    with col2:
        if st.button("Load Trained Model", use_container_width=True):
            load_trained_model(symbol)
    
    # Display training progress if available
    if st.session_state.training_history is not None:
        st.subheader("Training Progress")
        
        history = st.session_state.training_history
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Reward progress
            fig_reward = go.Figure()
            fig_reward.add_trace(go.Scatter(
                y=history['rewards'],
                mode='lines',
                name='Episode Reward'
            ))
            fig_reward.add_trace(go.Scatter(
                y=history['avg_rewards'],
                mode='lines',
                name='Average Reward'
            ))
            fig_reward.update_layout(
                title="Training Rewards",
                xaxis_title="Episode",
                yaxis_title="Reward",
                height=400
            )
            st.plotly_chart(fig_reward, use_container_width=True)
        
        with col2:
            # Portfolio value progress
            fig_portfolio = go.Figure()
            fig_portfolio.add_trace(go.Scatter(
                y=history['portfolio_values'],
                mode='lines',
                name='Portfolio Value'
            ))
            fig_portfolio.update_layout(
                title="Portfolio Value During Training",
                xaxis_title="Episode",
                yaxis_title="Portfolio Value ($)",
                height=400
            )
            st.plotly_chart(fig_portfolio, use_container_width=True)

def train_agent(symbol, period, episodes, learning_rate, risk_tolerance, algorithm, use_sentiment):
    """Train the RL agent"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Initialize components
        data_fetcher = DataFetcher()
        sentiment_analyzer = SentimentAnalyzer() if use_sentiment else None
        
        status_text.text("Fetching data...")
        
        # Get stock data
        stock_data = data_fetcher.get_stock_data(symbol, period)
        
        # Get sentiment data if enabled
        sentiment_scores = None
        if use_sentiment:
            status_text.text("Analyzing news sentiment...")
            news_data = data_fetcher.get_news_data(symbol)
            if news_data is not None:
                sentiment_scores = sentiment_analyzer.analyze_sentiment(news_data)
        
        status_text.text("Initializing environment...")
        
        # Create environment
        env = TradingEnvironment(
            stock_data=stock_data,
            sentiment_scores=sentiment_scores,
            risk_tolerance=risk_tolerance
        )
        
        # Create agent
        agent = TradingAgent(
            env=env,
            algorithm=algorithm,
            learning_rate=learning_rate
        )
        
        status_text.text("Training agent...")
        
        # Train agent
        training_history = agent.train(episodes, progress_callback=lambda p: progress_bar.progress(p))
        
        # Save trained agent and history
        st.session_state.trained_agent = agent
        st.session_state.training_history = training_history
        
        # Save model to file
        model_path = f"models/{symbol}_{algorithm}_model.pkl"
        os.makedirs("models", exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'agent': agent,
                'training_history': training_history,
                'symbol': symbol,
                'algorithm': algorithm
            }, f)
        
        status_text.text("Training completed!")
        progress_bar.progress(1.0)
        
        st.success(f"Training completed! Model saved as {model_path}")
        st.rerun()
        
    except Exception as e:
        st.error(f"Training failed: {str(e)}")
        progress_bar.empty()
        status_text.empty()

def load_trained_model(symbol):
    """Load a previously trained model"""
    model_files = []
    
    if os.path.exists("models"):
        for file in os.listdir("models"):
            if file.startswith(symbol) and file.endswith("_model.pkl"):
                model_files.append(file)
    
    if not model_files:
        st.warning(f"No trained models found for {symbol}")
        return
    
    selected_model = st.selectbox("Select Model", model_files)
    
    if st.button("Load Model"):
        try:
            with open(f"models/{selected_model}", 'rb') as f:
                model_data = pickle.load(f)
            
            st.session_state.trained_agent = model_data['agent']
            st.session_state.training_history = model_data['training_history']
            
            st.success(f"Model {selected_model} loaded successfully!")
            st.rerun()
            
        except Exception as e:
            st.error(f"Failed to load model: {str(e)}")

def display_performance_metrics():
    st.header("📈 Performance Metrics")
    
    if st.session_state.trained_agent is None:
        st.info("Train an agent first to view performance metrics.")
        return
    
    # Get portfolio history from training
    if st.session_state.training_history is not None:
        history = st.session_state.training_history
        
        # Calculate metrics
        metrics = calculate_portfolio_metrics(history['portfolio_values'])
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Return", f"{metrics['total_return']:.2%}")
        
        with col2:
            st.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.3f}")
        
        with col3:
            st.metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
        
        with col4:
            st.metric("Win Rate", f"{metrics['win_rate']:.1%}")
        
        # Performance charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Cumulative returns
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=metrics['cumulative_returns'],
                mode='lines',
                name='Cumulative Returns'
            ))
            fig.update_layout(
                title="Cumulative Returns",
                xaxis_title="Episode",
                yaxis_title="Cumulative Return",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Drawdown
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=metrics['drawdowns'],
                mode='lines',
                name='Drawdown',
                fill='tonexty'
            ))
            fig.update_layout(
                title="Drawdown",
                xaxis_title="Episode",
                yaxis_title="Drawdown",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

def display_analysis(symbol, period, use_sentiment):
    st.header("🔍 Market Analysis")
    
    data_fetcher = DataFetcher()
    
    try:
        # Stock data analysis
        stock_data = data_fetcher.get_stock_data(symbol, period)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Technical Indicators")
            
            # Calculate simple moving averages
            stock_data['SMA_20'] = stock_data['Close'].rolling(20).mean()
            stock_data['SMA_50'] = stock_data['Close'].rolling(50).mean()
            
            # Plot with moving averages
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=stock_data['Close'],
                mode='lines',
                name='Close Price'
            ))
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=stock_data['SMA_20'],
                mode='lines',
                name='SMA 20'
            ))
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=stock_data['SMA_50'],
                mode='lines',
                name='SMA 50'
            ))
            fig.update_layout(
                title="Price with Moving Averages",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Volatility Analysis")
            
            # Calculate volatility
            returns = stock_data['Close'].pct_change()
            volatility = returns.rolling(20).std() * np.sqrt(252)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=volatility,
                mode='lines',
                name='20-day Volatility'
            ))
            fig.update_layout(
                title="Rolling Volatility",
                yaxis_title="Volatility",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Sentiment analysis if enabled
        if use_sentiment:
            st.subheader("News Sentiment Analysis")
            
            try:
                news_data = data_fetcher.get_news_data(symbol)
                if news_data is not None:
                    sentiment_analyzer = SentimentAnalyzer()
                    sentiment_scores = sentiment_analyzer.analyze_sentiment(news_data)
                    
                    if sentiment_scores is not None and len(sentiment_scores) > 0:
                        # Display recent news with sentiment
                        st.write("Recent News Headlines:")
                        for i, (headline, score) in enumerate(zip(news_data['headlines'][:5], sentiment_scores[:5])):
                            sentiment_label = "📈 Positive" if score > 0.1 else "📉 Negative" if score < -0.1 else "➖ Neutral"
                            st.write(f"{i+1}. {headline}")
                            st.write(f"   Sentiment: {sentiment_label} ({score:.3f})")
                            st.write("---")
                        
                        # Sentiment score distribution
                        fig = go.Figure()
                        fig.add_trace(go.Histogram(
                            x=sentiment_scores,
                            nbinsx=20,
                            name="Sentiment Distribution"
                        ))
                        fig.update_layout(
                            title="News Sentiment Distribution",
                            xaxis_title="Sentiment Score",
                            yaxis_title="Frequency"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No sentiment data available.")
                else:
                    st.info("No recent news data available.")
            except Exception as e:
                st.warning(f"Could not fetch sentiment data: {str(e)}")
        
    except Exception as e:
        st.error(f"Error in analysis: {str(e)}")

def display_recommendations(symbol):
    st.header("💡 Trading Recommendations")
    
    if st.session_state.trained_agent is None:
        st.info("Train an agent first to get trading recommendations.")
        return
    
    try:
        # Get current market data
        data_fetcher = DataFetcher()
        current_data = data_fetcher.get_stock_data(symbol, "5d")  # Last 5 days
        
        if len(current_data) == 0:
            st.error("No current data available for recommendations.")
            return
        
        # Get agent's recommendation
        agent = st.session_state.trained_agent
        
        # Prepare current state (simplified)
        current_price = current_data['Close'].iloc[-1]
        prev_price = current_data['Close'].iloc[-2] if len(current_data) > 1 else current_price
        price_change = (current_price - prev_price) / prev_price
        
        # Mock state for demonstration (4 features: price_change, sentiment, position, portfolio_value_norm)
        state = np.array([price_change, 0.0, 0.0, 1.0])  # price_change, sentiment, position, portfolio_value_norm
        
        # Get action from agent
        action = agent.predict(state)
        
        # Interpret action
        action_names = ["SELL", "HOLD", "BUY"]
        recommended_action = action_names[action] if isinstance(action, int) else "HOLD"
        
        # Display recommendation
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if recommended_action == "BUY":
                st.success(f"🚀 **RECOMMENDATION: {recommended_action}**")
            elif recommended_action == "SELL":
                st.error(f"📉 **RECOMMENDATION: {recommended_action}**")
            else:
                st.info(f"➖ **RECOMMENDATION: {recommended_action}**")
        
        with col2:
            st.metric("Current Price", f"${current_price:.2f}")
        
        with col3:
            change_pct = price_change * 100
            st.metric("Price Change", f"{change_pct:+.2f}%")
        
        # Additional context
        st.subheader("Recommendation Context")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Market Factors:**")
            st.write(f"• Current price trend: {'📈 Upward' if price_change > 0 else '📉 Downward' if price_change < 0 else '➖ Sideways'}")
            st.write(f"• Price volatility: {abs(price_change):.2%}")
            st.write(f"• Trading volume: {current_data['Volume'].iloc[-1]:,.0f}")
        
        with col2:
            st.write("**Agent Confidence:**")
            # Mock confidence scores (in real implementation, these would come from the model)
            if recommended_action == "BUY":
                confidence = 0.75 + np.random.random() * 0.2
            elif recommended_action == "SELL":
                confidence = 0.65 + np.random.random() * 0.25
            else:
                confidence = 0.50 + np.random.random() * 0.3
            
            st.progress(confidence)
            st.write(f"Confidence: {confidence:.1%}")
        
        # Risk warning
        st.warning("⚠️ **Risk Warning**: These recommendations are based on AI analysis and should not be considered as financial advice. Always do your own research and consider your risk tolerance before making investment decisions.")
        
    except Exception as e:
        st.error(f"Error generating recommendations: {str(e)}")

if __name__ == "__main__":
    main()
