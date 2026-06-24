"""
Configuration parameters for the public good game simulation with Fermi rule.
"""

# Simulation parameters
GRID_SIZE = 10  # Grid size for spatial structure
NUM_EPISODES = 15 # Number of independent episodes to run
STEPS_PER_EPISODE = 1300  # Steps per episode for evolution

# Game parameters
MULTIPLIER = 5.0  # Default multiplier 'r' in the payoff function πi = r*G/n - Ci
CONTRIBUTION_LEVELS = 11  # Number of discretized contribution levels (0.0, 0.1, 0.2, ..., 1.0)

# Fermi rule parameters
BETA = 1.0  # Default selection intensity parameter
# beta controls how deterministic the strategy adoption is:
# - Low beta (< 1): More random, agents may adopt worse strategies
# - High beta (> 10): More deterministic, agents likely adopt better strategies

# Analysis parameters
SAVE_FREQUENCY = 100  # Save visualizations every N steps within episodes
DETAILED_LOGGING = True  # Enable detailed logging for analysis

# Initial conditions
INITIAL_CONTRIBUTION_MODE = 'random'  # Options: 'random', 'uniform', 'half_half'
INITIAL_CONTRIBUTION_VALUE = 0.5  # Used if mode is 'uniform'

# Convergence parameters
CONVERGENCE_THRESHOLD = 0.01  # Std dev threshold for convergence detection
CONVERGENCE_WINDOW = 100  # Steps to check for convergence