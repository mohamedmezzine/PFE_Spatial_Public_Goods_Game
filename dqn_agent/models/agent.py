"""
Agent class implementing Deep Q-Networks (DQN) for the public good game.
Enhanced with better architecture, Double DQN, and improved learning.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
from utils.memory import PrioritizedExperienceMemory
from utils.config import (
    CONTRIBUTION_LEVELS, LEARNING_RATE, DISCOUNT_FACTOR,
    EPSILON_START, EPSILON_END, EPSILON_DECAY, MEMORY_CAPACITY,
    BATCH_SIZE, TARGET_UPDATE_FREQ, HIDDEN_SIZE, USE_GPU
)


class DQN(nn.Module):
    """Enhanced Deep Q-Network architecture with residual connections"""

    def __init__(self, state_size, action_size, hidden_size=128):
        super(DQN, self).__init__()

        # Improved network architecture
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.bn1 = nn.LayerNorm(hidden_size)

        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.LayerNorm(hidden_size)

        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn3 = nn.LayerNorm(hidden_size // 2)

        # Dueling DQN architecture
        self.value_stream = nn.Linear(hidden_size // 2, 1)
        self.advantage_stream = nn.Linear(hidden_size // 2, action_size)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights with cooperation bias"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    # Slight bias toward cooperation in advantage stream
                    if m == self.advantage_stream:
                        m.bias.data.fill_(0.01)
                    else:
                        m.bias.data.zero_()

    def forward(self, x):
        """Forward pass with dueling architecture"""
        # Ensure input is properly shaped
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # Forward pass with residual connections
        x1 = F.relu(self.bn1(self.fc1(x)))
        x1 = self.dropout(x1)

        x2 = F.relu(self.bn2(self.fc2(x1)))
        x2 = self.dropout(x2) + x1  # Residual connection

        x3 = F.relu(self.bn3(self.fc3(x2)))

        # Dueling streams
        value = self.value_stream(x3)
        advantage = self.advantage_stream(x3)

        # Combine value and advantage (Wang et al., 2016)
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))

        return q_values


class Agent:
    """
    Enhanced agent that learns using Deep Q-Networks with improvements.
    """

    def __init__(self, agent_id, x, y, device='cpu'):
        """
        Initialize an agent with enhanced DQN.

        Args:
            agent_id (int): Unique identifier for the agent
            x (int): X-coordinate in the grid
            y (int): Y-coordinate in the grid
            device (str): Device to run the network on ('cpu' or 'cuda')
        """
        self.id = agent_id
        self.x = x
        self.y = y
        self.device = torch.device(
            'cuda' if USE_GPU and torch.cuda.is_available() else 'cpu'
        )

        # Initialize learning state
        self._init_learning_state()

    def _init_learning_state(self):
        """Initialize/reset all learning-related variables."""
        # State representation: [neighbor_avg, own_payoff, payoff_trend]
        self.state_size = 3
        self.action_size = CONTRIBUTION_LEVELS

        # Deep Q-Networks with improved architecture
        self.q_network = DQN(self.state_size, self.action_size, HIDDEN_SIZE).to(self.device)
        self.target_network = DQN(self.state_size, self.action_size, HIDDEN_SIZE).to(self.device)

        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # Set to eval mode

        # Optimizer with gradient clipping
        self.optimizer = optim.AdamW(
            self.q_network.parameters(),
            lr=LEARNING_RATE,
            weight_decay=1e-5
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1000,
            gamma=0.95
        )

        # Exploration parameters
        self.epsilon = EPSILON_START
        self.epsilon_decay_steps = 0

        # Contribution tracking
        self.contribution = 0.0
        self.previous_contribution = 0.0

        # Enhanced memory with prioritization
        self.memory = PrioritizedExperienceMemory(MEMORY_CAPACITY)

        # Payoff tracking
        self.payoff = 0.0
        self.total_payoff = 0.0

        # Enhanced history tracking
        self.history_window = 5
        self.contribution_history = deque([0.0] * self.history_window, maxlen=self.history_window)
        self.payoff_history = deque([0.0] * self.history_window, maxlen=self.history_window)
        self.neighbor_history = deque([0.0] * self.history_window, maxlen=self.history_window)

        # Training tracking
        self.update_counter = 0
        self.target_update_frequency = TARGET_UPDATE_FREQ
        self.loss_history = deque(maxlen=100)

    def reset_for_new_episode(self):
        """Reset all learning variables for a new episode."""
        self._init_learning_state()

    def get_state_tensor(self, neighbors_contribution):
        """
        Create state representation with 3 features.

        Args:
            neighbors_contribution (float): Average contribution of neighbors

        Returns:
            torch.Tensor: State tensor
        """
        # Store neighbor contribution in history
        self.neighbor_history.append(neighbors_contribution)

        # Feature 1: Average neighbor contribution
        avg_neighbor_contrib = neighbors_contribution

        # Feature 2: Own current payoff (normalized)
        own_payoff = self.payoff / 10.0  # Normalize to reasonable range

        # Feature 3: Payoff trend
        if len(self.payoff_history) >= 2:
            recent_payoffs = list(self.payoff_history)[-2:]
            # Calculate trend: positive (1), negative (-1), or neutral (0)
            if recent_payoffs[-1] > recent_payoffs[0]:
                payoff_trend = 1.0
            elif recent_payoffs[-1] < recent_payoffs[0]:
                payoff_trend = -1.0
            else:
                payoff_trend = 0.0
        else:
            payoff_trend = 0.0

        # Create state vector with 3 features
        state = np.array([
            avg_neighbor_contrib,
            own_payoff,
            payoff_trend
        ], dtype=np.float32)

        return torch.from_numpy(state).to(self.device)

    def choose_action(self, state):
        """
        Enhanced action selection with adaptive exploration.

        Args:
            state (float): Current state (average neighbor contribution)

        Returns:
            float: Chosen contribution level
        """
        state_tensor = self.get_state_tensor(state)
        contribution_levels = np.linspace(0, 1, self.action_size)

        # Adaptive exploration based on learning progress
        adaptive_epsilon = self._get_adaptive_epsilon(state)

        if np.random.random() < adaptive_epsilon:
            # Smart exploration with multiple strategies
            strategy = np.random.choice(['neighbor_based', 'gradient_based', 'random'],
                                      p=[0.5, 0.3, 0.2])

            if strategy == 'neighbor_based':
                # Explore around neighbor's contribution
                if state > 0.2:
                    # Gaussian exploration around neighbor contribution
                    target = np.clip(state + np.random.normal(0, 0.1), 0, 1)
                    distances = np.abs(contribution_levels - target)
                    weights = np.exp(-distances * 10)  # Sharp peak around target
                    weights = weights / weights.sum()
                    return np.random.choice(contribution_levels, p=weights)
                else:
                    return np.random.choice(contribution_levels)

            elif strategy == 'gradient_based':
                # Explore based on recent performance gradient
                if len(self.payoff_history) >= 2:
                    payoff_gradient = self.payoff_history[-1] - self.payoff_history[-2]
                    if payoff_gradient > 0:
                        # Increase contribution slightly
                        target = min(1.0, self.previous_contribution + 0.1)
                    else:
                        # Decrease contribution slightly
                        target = max(0.0, self.previous_contribution - 0.1)

                    # Sample around target
                    distances = np.abs(contribution_levels - target)
                    weights = np.exp(-distances * 5)
                    weights = weights / weights.sum()
                    return np.random.choice(contribution_levels, p=weights)
                else:
                    return np.random.choice(contribution_levels)
            else:
                # Pure random exploration
                return np.random.choice(contribution_levels)
        else:
            # Exploit with temperature-based action selection
            with torch.no_grad():
                q_values = self.q_network(state_tensor)

                # Temperature-based softmax for stochastic policy
                temperature = 0.1  # Lower = more deterministic

                # Add small cooperation bonus
                cooperation_bonus = torch.tensor(
                    [0.001 * i for i in range(self.action_size)],
                    device=self.device
                )

                # Apply temperature and bonus
                adjusted_q = (q_values + cooperation_bonus) / temperature
                probabilities = F.softmax(adjusted_q, dim=-1)

                # Sample action from probability distribution
                if state_tensor.dim() == 1:
                    action_index = torch.multinomial(probabilities, 1).item()
                else:
                    action_index = torch.multinomial(probabilities[0], 1).item()

                return contribution_levels[action_index]

    def _get_adaptive_epsilon(self, state):
        """Calculate adaptive epsilon based on state and learning progress."""
        base_epsilon = self.epsilon

        # Reduce exploration when neighbors cooperate highly
        if state > 0.7:
            base_epsilon *= 0.5

        # Increase exploration if stuck in low cooperation
        if state < 0.2 and self.previous_contribution < 0.2:
            base_epsilon = min(base_epsilon * 1.5, 0.3)

        return base_epsilon

    def update_q_network(self, batch_size=BATCH_SIZE):
        """
        Enhanced Q-network update with Double DQN and prioritized replay.

        Args:
            batch_size (int): Size of the batch to sample from memory
        """
        if len(self.memory) < batch_size:
            return

        # Sample batch with priorities
        batch, indices, weights = self.memory.sample(batch_size)
        if batch is None:
            return

        states, actions, rewards, next_states = batch

        # Convert to tensors
        state_batch = torch.FloatTensor(
            [self.get_state_tensor(s).cpu().numpy() for s in states]
        ).to(self.device)
        next_state_batch = torch.FloatTensor(
            [self.get_state_tensor(s).cpu().numpy() for s in next_states]
        ).to(self.device)
        action_batch = torch.LongTensor(
            [int(a * (self.action_size - 1)) for a in actions]
        ).to(self.device)
        reward_batch = torch.FloatTensor(rewards).to(self.device)
        weight_batch = torch.FloatTensor(weights).to(self.device)

        # Current Q-values
        current_q_values = self.q_network(state_batch).gather(1, action_batch.unsqueeze(1))

        # Double DQN: action selection and evaluation separation
        with torch.no_grad():
            # Select best actions using current network
            next_actions = self.q_network(next_state_batch).argmax(1)
            # Evaluate those actions using target network
            next_q_values = self.target_network(next_state_batch).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze()

            # Compute target values
            target_q_values = reward_batch + DISCOUNT_FACTOR * next_q_values

        # Compute TD errors for priority updates
        td_errors = (target_q_values.unsqueeze(1) - current_q_values).abs().detach()

        # Update priorities in memory
        self.memory.update_priorities(indices, td_errors.cpu().numpy().flatten())

        # Compute weighted Huber loss
        loss = F.smooth_l1_loss(current_q_values, target_q_values.unsqueeze(1), reduction='none')
        weighted_loss = (loss * weight_batch.unsqueeze(1)).mean()

        # Optimize
        self.optimizer.zero_grad()
        weighted_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)

        self.optimizer.step()
        self.scheduler.step()

        # Track loss
        self.loss_history.append(weighted_loss.item())

        # Soft update of target network
        self._soft_update_target_network(tau=0.001)

        # Hard update periodically
        self.update_counter += 1
        if self.update_counter % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def _soft_update_target_network(self, tau=0.001):
        """Soft update of target network parameters."""
        for target_param, param in zip(self.target_network.parameters(),
                                     self.q_network.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def decay_epsilon(self):
        """Enhanced epsilon decay with minimum exploration."""
        self.epsilon_decay_steps += 1

        # Use exponential decay with warmup
        if self.epsilon_decay_steps > 100:  # Warmup period
            self.epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
                          np.exp(-EPSILON_DECAY * (self.epsilon_decay_steps - 100))

        # Ensure minimum exploration
        self.epsilon = max(EPSILON_END, self.epsilon)

    def store_experience(self, state, action, reward, next_state):
        """
        Store experience with initial priority.

        Args:
            state (float): Current state
            action (float): Action taken
            reward (float): Reward received
            next_state (float): Next state
        """
        # Calculate initial priority based on reward magnitude
        priority = abs(reward) + 1e-6

        self.memory.add_experience(state, action, reward, next_state, priority)

        # Update histories
        self.contribution_history.append(action)
        self.payoff_history.append(reward)

    def update_q_value(self, state, action, reward, next_state):
        """
        Compatibility method for tabular Q-learning interface.
        """
        # Trigger batch learning periodically
        if len(self.memory) >= BATCH_SIZE and self.update_counter % 4 == 0:
            self.update_q_network(batch_size=BATCH_SIZE)

    def learn_from_experiences(self, batch_size=BATCH_SIZE):
        """
        Learn from a batch of experiences using experience replay.

        Args:
            batch_size (int): Number of experiences to sample from memory
        """
        self.update_q_network(batch_size)

    def set_contribution(self, contribution):
        """
        Set the current contribution level.

        Args:
            contribution (float): Contribution level [0, 1]
        """
        self.previous_contribution = self.contribution
        self.contribution = contribution

    def get_contribution(self):
        """
        Get the current contribution level.

        Returns:
            float: Current contribution level
        """
        return self.contribution

    def set_payoff(self, payoff):
        """
        Set the current payoff.

        Args:
            payoff (float): Payoff from the current round
        """
        self.payoff = payoff
        self.total_payoff += payoff

    def get_payoff(self):
        """
        Get the current payoff.

        Returns:
            float: Current payoff
        """
        return self.payoff

    def get_state_key(self, neighbors_contribution):
        """
        Compatibility method - DQN uses continuous states.
        """
        # For compatibility with visualization/analysis code
        payoff_trend = 0
        if len(self.payoff_history) >= 2:
            if self.payoff_history[-1] > self.payoff_history[-2]:
                payoff_trend = 1
            elif self.payoff_history[-1] < self.payoff_history[-2]:
                payoff_trend = -1

        return (round(neighbors_contribution * 10) / 10,
                round(self.payoff / 10) * 10 / 10,  # Own payoff
                payoff_trend)

    def save_model(self, filepath):
        """
        Save the DQN model and training state.

        Args:
            filepath (str): Path to save the model
        """
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'epsilon': self.epsilon,
            'epsilon_decay_steps': self.epsilon_decay_steps,
            'update_counter': self.update_counter,
            'loss_history': list(self.loss_history),
            'total_payoff': self.total_payoff
        }, filepath)

    def load_model(self, filepath):
        """
        Load a saved DQN model and training state.

        Args:
            filepath (str): Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.epsilon_decay_steps = checkpoint['epsilon_decay_steps']
        self.update_counter = checkpoint['update_counter']
        self.loss_history = deque(checkpoint.get('loss_history', []), maxlen=100)
        self.total_payoff = checkpoint.get('total_payoff', 0.0)

    def save_experience_memory(self, filename):
        """
        Save the agent's experience memory to a file.

        Args:
            filename (str): File to save experiences to
        """
        self.memory.save_to_file(filename)

    def load_experience_memory(self, filename):
        """
        Load the agent's experience memory from a file.

        Args:
            filename (str): File to load experiences from
        """
        self.memory.load_from_file(filename)