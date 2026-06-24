"""
Environment class for setting up the grid with von Neumann neighborhood.
"""

import numpy as np
from models.agent import Agent


class Environment:
    """
    Grid environment with von Neumann neighborhood for the public good game.
    """

    def __init__(self, grid_size):
        """
        Initialize the environment with a grid of agents.

        Args:
            grid_size (int): Size of the grid (grid_size x grid_size)
        """
        self.grid_size = grid_size
        self.agents = {}  # Dictionary of agents keyed by (x, y) coordinates
        self.contribution_grid = np.zeros((grid_size, grid_size))
        self.payoff_grid = np.zeros((grid_size, grid_size))

        # Initialize agents in a grid
        agent_id = 0
        for x in range(grid_size):
            for y in range(grid_size):
                self.agents[(x, y)] = Agent(agent_id, x, y)
                agent_id += 1

    def get_von_neumann_neighbors(self, x, y):
        """
        Get the von Neumann neighborhood (up, down, left, right) for an agent.

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            list: List of neighbor coordinates (x, y)
        """
        neighbors = []

        # Directions: up, right, down, left
        directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]

        for dx, dy in directions:
            nx, ny = (x + dx) % self.grid_size, (y + dy) % self.grid_size  # Wrap around
            neighbors.append((nx, ny))

        return neighbors

    def get_average_neighbor_contribution(self, x, y):
        """
        Calculate the average contribution of neighbors.

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            float: Average contribution of neighbors
        """
        neighbors = self.get_von_neumann_neighbors(x, y)

        total_contribution = 0.0
        for nx, ny in neighbors:
            total_contribution += self.agents[(nx, ny)].get_contribution()

        return total_contribution / len(neighbors)

    def get_group_members(self, x, y):
        """
        Get all members of a group (agent and its neighbors).

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            list: List of group member coordinates (x, y)
        """
        # The group includes the agent itself and its neighbors
        group = [(x, y)]
        group.extend(self.get_von_neumann_neighbors(x, y))
        return group

    def get_group_contribution_sum(self, x, y):
        """
        Calculate the sum of contributions in a group.

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            float: Sum of contributions in the group
        """
        group = self.get_group_members(x, y)

        total_contribution = 0.0
        for gx, gy in group:
            total_contribution += self.agents[(gx, gy)].get_contribution()

        return total_contribution

    def update_contribution_grid(self):
        """Update the contribution grid based on agent contributions."""
        for (x, y), agent in self.agents.items():
            self.contribution_grid[x, y] = agent.get_contribution()

    def update_payoff_grid(self):
        """Update the payoff grid based on agent payoffs."""
        for (x, y), agent in self.agents.items():
            self.payoff_grid[x, y] = agent.get_payoff()

    def get_all_agents(self):
        """
        Get all agents in the environment.

        Returns:
            dict: Dictionary of all agents
        """
        return self.agents

    def get_agent_at(self, x, y):
        """
        Get the agent at the specified coordinates.

        Args:
            x (int): X-coordinate
            y (int): Y-coordinate

        Returns:
            Agent: Agent at the specified coordinates
        """
        return self.agents.get((x, y))

    def get_contribution_grid(self):
        """
        Get the grid of agent contributions.

        Returns:
            numpy.ndarray: 2D grid of contribution levels
        """
        return self.contribution_grid

    def get_payoff_grid(self):
        """
        Get the grid of agent payoffs.

        Returns:
            numpy.ndarray: 2D grid of payoffs
        """
        return self.payoff_grid

    def get_average_contribution(self):
        """
        Calculate the average contribution across all agents.

        Returns:
            float: Average contribution
        """
        return np.mean(self.contribution_grid)

    def reset_payoffs(self):
        """Reset all agent payoffs to zero."""
        self.payoff_grid = np.zeros((self.grid_size, self.grid_size))
        for agent in self.agents.values():
            agent.set_payoff(0.0)
