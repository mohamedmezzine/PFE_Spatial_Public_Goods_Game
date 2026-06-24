"""
Agent class implementing Fermi rule for the public good game.
"""

import numpy as np
from utils.config import CONTRIBUTION_LEVELS


class Agent:
    """
    Agent that uses Fermi rule to update strategies in the public good game.
    """

    def __init__(self, agent_id, x, y):
        """
        Initialize an agent with a strategy (contribution level).

        Args:
            agent_id (int): Unique identifier for the agent
            x (int): X-coordinate in the grid
            y (int): Y-coordinate in the grid
        """
        self.id = agent_id
        self.x = x
        self.y = y

        # Initialize strategy-related variables
        self._init_strategy()

    def _init_strategy(self):
        """Initialize/reset strategy-related variables."""
        # Current contribution level (strategy)
        # Initialize with random contribution level
        contribution_levels = np.linspace(0, 1, CONTRIBUTION_LEVELS)
        self.contribution = np.random.choice(contribution_levels)

        # Previous contribution for tracking changes
        self.previous_contribution = self.contribution

        # Track payoffs
        self.payoff = 0.0
        self.total_payoff = 0.0

        # Track history for analysis
        self.contribution_history = []
        self.payoff_history = []

        # Fermi rule parameters (will be set by tester)
        self.beta = 1.0  # Selection intensity

    def reset_for_new_episode(self):
        """Reset all variables for a new episode (fresh start)."""
        self._init_strategy()

    def update_strategy_fermi(self, neighbors_info, environment):
        """
        Update strategy using Fermi rule by comparing with neighbors.

        Args:
            neighbors_info (list): List of (neighbor_coords, neighbor_agent) tuples
            environment: The environment object
        """
        # If no neighbors, keep current strategy
        if not neighbors_info:
            return

        # Randomly select one neighbor to compare with
        neighbor_coords, neighbor = neighbors_info[np.random.randint(len(neighbors_info))]

        # Get payoffs
        my_payoff = self.payoff
        neighbor_payoff = neighbor.payoff

        # Calculate Fermi probability
        # P(i←j) = 1 / (1 + exp[-β(πj - πi)])
        payoff_diff = neighbor_payoff - my_payoff
        fermi_prob = 1.0 / (1.0 + np.exp(-self.beta * payoff_diff))

        # Update strategy with Fermi probability
        if np.random.random() < fermi_prob:
            # Adopt neighbor's strategy
            self.previous_contribution = self.contribution
            self.contribution = neighbor.contribution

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
        self.payoff_history.append(payoff)

    def get_payoff(self):
        """
        Get the current payoff.

        Returns:
            float: Current payoff
        """
        return self.payoff

    def update_history(self):
        """Update contribution history."""
        self.contribution_history.append(self.contribution)

    def set_beta(self, beta):
        """
        Set the selection intensity parameter.

        Args:
            beta (float): Selection intensity parameter
        """
        self.beta = beta

    def get_strategy_info(self):
        """
        Get information about the agent's strategy.

        Returns:
            dict: Strategy information
        """
        return {
            'contribution': self.contribution,
            'payoff': self.payoff,
            'beta': self.beta,
            'history_length': len(self.contribution_history),
            'avg_contribution': np.mean(self.contribution_history) if self.contribution_history else 0
        }