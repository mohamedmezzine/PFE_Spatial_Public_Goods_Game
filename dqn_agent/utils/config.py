"""
Enhanced configuration parameters for the public good game simulation with DQN.
"""

import os
import torch

# Simulation parameters
GRID_SIZE = 10  # Grid size for spatial structure
NUM_EPISODES = 10  # Number of independent episodes
STEPS_PER_EPISODE = 2000  # Steps per episode for convergence

# Game parameters
MULTIPLIER = 3.0  # Public good multiplier 'r' (r < n for social dilemma)
CONTRIBUTION_LEVELS = 11  # Discretized action space [0.0, 0.1, ..., 1.0]

# Note: With von Neumann neighborhood, group size n = 5 (agent + 4 neighbors)
# For social dilemma: 1 < r < n (so 1 < r < 5)
# r = 3.0 creates a proper dilemma where cooperation is socially optimal but individually costly

# Deep Q-Learning parameters
LEARNING_RATE = 0.0005  # Higher learning rate for faster adaptation
DISCOUNT_FACTOR = 0.95  # Future reward discount
EPSILON_START = 0.9  # Initial exploration rate
EPSILON_END = 0.1  # Higher minimum exploration to maintain diversity
EPSILON_DECAY = 0.0003  # Slower decay for more exploration

# Memory and training parameters
MEMORY_CAPACITY = 10000  # Experience replay buffer size
BATCH_SIZE = 32  # Mini-batch size for training
TARGET_UPDATE_FREQ = 100  # More frequent target network updates
HIDDEN_SIZE = 128  # Hidden layer size in neural network

# Hardware and performance
USE_GPU = torch.cuda.is_available()  # Auto-detect GPU availability
DEVICE = torch.device('cuda' if USE_GPU else 'cpu')
NUM_WORKERS = 0  # Number of parallel workers (0 for main thread)

# Analysis and visualization parameters
SAVE_FREQUENCY = 100  # Save visualizations every N steps
DETAILED_LOGGING = True  # Enable detailed logging
SAVE_MODELS = True  # Save trained models
MODEL_SAVE_FREQ = 5  # Save model every N episodes
CHECKPOINT_DIR = 'checkpoints'  # Directory for model checkpoints
OUTPUT_DIR = 'output'  # Directory for visualizations

# Advanced features
USE_PRIORITIZED_REPLAY = True  # Use prioritized experience replay
USE_DOUBLE_DQN = True  # Use Double DQN for stability
USE_DUELING_DQN = True  # Use Dueling architecture

# Prioritized replay parameters
PRIORITY_ALPHA = 0.6  # Prioritization exponent (0 = uniform)