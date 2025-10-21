import numpy as np
import pickle
from typing import Any, Dict, List, Optional, Callable
import warnings
warnings.filterwarnings('ignore')

class DQNAgent:
    """
    Deep Q-Network agent using simple neural network implementation
    """
    
    def __init__(self, state_size: int, action_size: int, learning_rate: float = 0.0001):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        
        # Q-learning parameters
        self.gamma = 0.99  # Discount factor (higher for long-term rewards)
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.05  # Higher minimum exploration
        self.epsilon_decay = 0.999  # Slower decay for more exploration
        
        # Neural network weights (enhanced 3-layer network)
        self.hidden_size = 128
        self.hidden_size2 = 64
        self.initialize_weights()
        
        # Experience replay
        self.memory = []
        self.memory_size = 5000  # Larger memory for better learning
        self.batch_size = 64  # Larger batch size
    
    def initialize_weights(self):
        """Initialize neural network weights"""
        # Layer 1
        self.W1 = np.random.randn(self.state_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        
        # Layer 2
        self.W2 = np.random.randn(self.hidden_size, self.hidden_size2) * 0.01
        self.b2 = np.zeros((1, self.hidden_size2))
        
        # Layer 3
        self.W3 = np.random.randn(self.hidden_size2, self.hidden_size2) * 0.01
        self.b3 = np.zeros((1, self.hidden_size2))
        
        # Output layer
        self.W4 = np.random.randn(self.hidden_size2, self.action_size) * 0.01
        self.b4 = np.zeros((1, self.action_size))
    
    def relu(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def forward(self, state):
        """Forward pass through the network"""
        # Reshape state if needed
        if len(state.shape) == 1:
            state = state.reshape(1, -1)
        
        # Layer 1
        z1 = np.dot(state, self.W1) + self.b1
        a1 = self.relu(z1)
        
        # Layer 2
        z2 = np.dot(a1, self.W2) + self.b2
        a2 = self.relu(z2)
        
        # Layer 3
        z3 = np.dot(a2, self.W3) + self.b3
        a3 = self.relu(z3)
        
        # Output layer
        q_values = np.dot(a3, self.W4) + self.b4
        
        return q_values, (state, a1, a2, a3)
    
    def predict(self, state, deterministic=True):
        """Predict action from state"""
        q_values, _ = self.forward(state)
        
        if deterministic or np.random.random() > self.epsilon:
            return np.argmax(q_values[0])
        else:
            return np.random.randint(self.action_size)
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
    
    def replay(self):
        """Train on batch from memory"""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample random batch
        indices = np.random.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in indices]
        
        total_loss = 0.0
        
        for state, action, reward, next_state, done in batch:
            # Current Q-value
            q_values, (s, a1, a2, a3) = self.forward(state)
            target = q_values.copy()
            
            if done:
                target[0][action] = reward
            else:
                next_q_values, _ = self.forward(next_state)
                target[0][action] = reward + self.gamma * np.max(next_q_values[0])
            
            # Compute loss
            loss = np.mean((target - q_values) ** 2)
            total_loss += loss
            
            # Backward pass (simple gradient descent)
            # Output layer gradient
            dq = 2 * (q_values - target) / self.batch_size
            
            # Update output layer
            dW4 = np.dot(a3.T, dq)
            db4 = np.sum(dq, axis=0, keepdims=True)
            
            # Hidden layer 3 gradient
            da3 = np.dot(dq, self.W4.T)
            da3[a3 <= 0] = 0  # ReLU derivative
            
            dW3 = np.dot(a2.T, da3)
            db3 = np.sum(da3, axis=0, keepdims=True)
            
            # Hidden layer 2 gradient
            da2 = np.dot(da3, self.W3.T)
            da2[a2 <= 0] = 0  # ReLU derivative
            
            dW2 = np.dot(a1.T, da2)
            db2 = np.sum(da2, axis=0, keepdims=True)
            
            # Hidden layer 1 gradient
            da1 = np.dot(da2, self.W2.T)
            da1[a1 <= 0] = 0  # ReLU derivative
            
            dW1 = np.dot(s.T, da1)
            db1 = np.sum(da1, axis=0, keepdims=True)
            
            # Update weights
            self.W4 -= self.learning_rate * dW4
            self.b4 -= self.learning_rate * db4
            self.W3 -= self.learning_rate * dW3
            self.b3 -= self.learning_rate * db3
            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return total_loss / self.batch_size


class TradingAgent:
    """
    Reinforcement Learning Trading Agent
    """
    
    def __init__(self, env, algorithm: str = "DQN", learning_rate: float = 0.0001, 
                 verbose: int = 0):
        self.env = env
        self.algorithm = algorithm
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.training_history = None
        
        # Initialize agent
        self.agent = DQNAgent(
            state_size=env.n_features,
            action_size=env.n_actions,
            learning_rate=learning_rate
        )
    
    def train(self, episodes: int, progress_callback: Optional[Callable] = None) -> Dict[str, List]:
        """Train the agent"""
        episode_rewards = []
        episode_portfolio_values = []
        avg_rewards = []
        
        for episode in range(episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Choose action
                action = self.agent.predict(state, deterministic=False)
                
                # Take step
                next_state, reward, done, truncated, info = self.env.step(action)
                done = done or truncated
                
                # Enhanced reward calculation
                portfolio_reward = (info['portfolio_value'] - self.env.initial_balance) / self.env.initial_balance
                
                # Add trading frequency bonus to encourage more trading
                trading_bonus = 0.001 if action != 1 else 0  # Small bonus for trading vs holding
                
                # Add risk-adjusted reward
                risk_adjustment = 1.0 + (self.env.risk_tolerance * 0.1)
                
                total_reward = (reward + portfolio_reward + trading_bonus) * risk_adjustment
                
                # Store experience
                self.agent.remember(state, action, total_reward, next_state, done)
                
                # Train on batch
                if len(self.agent.memory) > self.agent.batch_size:
                    self.agent.replay()
                
                state = next_state
                episode_reward += total_reward
            
            # Record episode results
            episode_rewards.append(episode_reward)
            episode_portfolio_values.append(info['portfolio_value'])
            
            # Calculate moving average
            window_size = min(100, len(episode_rewards))
            avg_reward = np.mean(episode_rewards[-window_size:])
            avg_rewards.append(avg_reward)
            
            # Update progress
            if progress_callback:
                progress = (episode + 1) / episodes
                progress_callback(progress)
            
            # Print progress
            if self.verbose > 0 and (episode + 1) % 100 == 0:
                print(f"Episode {episode + 1}/{episodes}, "
                      f"Reward: {episode_reward:.2f}, "
                      f"Avg Reward: {avg_reward:.2f}, "
                      f"Portfolio: ${info['portfolio_value']:.2f}, "
                      f"Epsilon: {self.agent.epsilon:.3f}")
        
        # Store training history
        self.training_history = {
            'rewards': episode_rewards,
            'avg_rewards': avg_rewards,
            'portfolio_values': episode_portfolio_values,
            'episodes': episodes,
            'algorithm': self.algorithm
        }
        
        return self.training_history
    
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """Make a prediction using the trained model"""
        return self.agent.predict(observation, deterministic=deterministic)
    
    def evaluate(self, test_env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the trained agent"""
        episode_rewards = []
        episode_returns = []
        
        for _ in range(n_episodes):
            obs, _ = test_env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = self.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = test_env.step(action)
                done = done or truncated
                episode_reward += reward
            
            episode_rewards.append(episode_reward)
            episode_returns.append(test_env.get_portfolio_return())
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_return': np.mean(episode_returns),
            'std_return': np.std(episode_returns)
        }
    
    def save(self, filepath: str):
        """Save the trained model"""
        save_data = {
            'agent': self.agent,
            'algorithm': self.algorithm,
            'learning_rate': self.learning_rate,
            'training_history': self.training_history
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
    
    def load(self, filepath: str):
        """Load a trained model"""
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        self.agent = save_data['agent']
        self.algorithm = save_data['algorithm']
        self.learning_rate = save_data['learning_rate']
        self.training_history = save_data.get('training_history')
    
    def get_action_distribution(self, observation: np.ndarray) -> np.ndarray:
        """Get action probabilities for given observation"""
        q_values, _ = self.agent.forward(observation)
        
        # Convert Q-values to probabilities using softmax
        exp_q = np.exp(q_values[0] - np.max(q_values[0]))
        return exp_q / np.sum(exp_q)
