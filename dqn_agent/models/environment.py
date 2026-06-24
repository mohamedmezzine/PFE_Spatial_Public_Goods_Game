"""
Enhanced environment class with improved neighborhood management and metrics.
"""

import numpy as np
from models.agent import Agent
from typing import List, Tuple, Dict, Optional


class Environment:
    """
    Enhanced grid environment with von Neumann neighborhood and advanced metrics.
    """

    def __init__(self, grid_size: int, use_gpu: bool = True):
        """
        Initialize the environment with a grid of agents.

        Args:
            grid_size (int): Size of the grid (grid_size x grid_size)
            use_gpu (bool): Whether to use GPU for agents
        """
        self.grid_size = grid_size
        self.agents: Dict[Tuple[int, int], Agent] = {}
        self.contribution_grid = np.zeros((grid_size, grid_size))
        self.payoff_grid = np.zeros((grid_size, grid_size))

        # Additional tracking
        self.contribution_history = []
        self.payoff_history = []
        self.cooperation_clusters = []

        # Device selection
        self.device = 'cuda' if use_gpu else 'cpu'

        # Initialize agents in a grid
        self._initialize_agents()

        # Precompute neighborhoods for efficiency
        self._precompute_neighborhoods()

    def _initialize_agents(self):
        """Initialize agents with unique IDs and positions."""
        agent_id = 0
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                self.agents[(x, y)] = Agent(agent_id, x, y, device=self.device)
                agent_id += 1

    def _precompute_neighborhoods(self):
        """Precompute neighborhoods for all positions for efficiency."""
        self.neighborhoods = {}
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                self.neighborhoods[(x, y)] = self._compute_von_neumann_neighbors(x, y)

    def _compute_von_neumann_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        """
        Compute the von Neumann neighborhood for a position.

        Args:
            x (int): X-coordinate
            y (int): Y-coordinate

        Returns:
            list: List of neighbor coordinates
        """
        neighbors = []
        # Directions: up, right, down, left
        directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]

        for dx, dy in directions:
            # Toroidal boundary conditions (wrap around)
            nx = (x + dx) % self.grid_size
            ny = (y + dy) % self.grid_size
            neighbors.append((nx, ny))

        return neighbors

    def get_von_neumann_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        """
        Get the von Neumann neighborhood from precomputed values.

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            list: List of neighbor coordinates
        """
        return self.neighborhoods[(x, y)]

    def get_extended_neighborhood(self, x: int, y: int, radius: int = 2) -> List[Tuple[int, int]]:
        """
        Get extended neighborhood (for analysis purposes).

        Args:
            x (int): X-coordinate
            y (int): Y-coordinate
            radius (int): Neighborhood radius

        Returns:
            list: List of neighbor coordinates within radius
        """
        neighbors = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if abs(dx) + abs(dy) <= radius and (dx != 0 or dy != 0):
                    nx = (x + dx) % self.grid_size
                    ny = (y + dy) % self.grid_size
                    neighbors.append((nx, ny))
        return neighbors

    def get_average_neighbor_contribution(self, x: int, y: int) -> float:
        """
        Calculate the average contribution of neighbors.

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            float: Average contribution of neighbors
        """
        neighbors = self.get_von_neumann_neighbors(x, y)

        contributions = [self.agents[n].get_contribution() for n in neighbors]
        return np.mean(contributions)

    def get_neighbor_statistics(self, x: int, y: int) -> Dict[str, float]:
        """
        Get detailed statistics about neighbors.

        Args:
            x (int): X-coordinate
            y (int): Y-coordinate

        Returns:
            dict: Statistics including mean, std, min, max
        """
        neighbors = self.get_von_neumann_neighbors(x, y)
        contributions = [self.agents[n].get_contribution() for n in neighbors]

        return {
            'mean': np.mean(contributions),
            'std': np.std(contributions),
            'min': np.min(contributions),
            'max': np.max(contributions),
            'range': np.max(contributions) - np.min(contributions)
        }

    def get_group_members(self, x: int, y: int) -> List[Tuple[int, int]]:
        """
        Get all members of a group (agent and its neighbors).

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            list: List of group member coordinates
        """
        group = [(x, y)]
        group.extend(self.get_von_neumann_neighbors(x, y))
        return group

    def get_group_contribution_sum(self, x: int, y: int) -> float:
        """
        Calculate the sum of contributions in a group.

        Args:
            x (int): X-coordinate of the agent
            y (int): Y-coordinate of the agent

        Returns:
            float: Sum of contributions in the group
        """
        group = self.get_group_members(x, y)
        return sum(self.agents[pos].get_contribution() for pos in group)

    def update_contribution_grid(self):
        """Update the contribution grid and calculate metrics."""
        for (x, y), agent in self.agents.items():
            self.contribution_grid[x, y] = agent.get_contribution()

        # Track history
        self.contribution_history.append(self.contribution_grid.copy())

        # Identify cooperation clusters
        self._identify_cooperation_clusters()

    def update_payoff_grid(self):
        """Update the payoff grid and calculate metrics."""
        for (x, y), agent in self.agents.items():
            self.payoff_grid[x, y] = agent.get_payoff()

        # Track history
        self.payoff_history.append(self.payoff_grid.copy())

    def _identify_cooperation_clusters(self, threshold: float = 0.5):
        """
        Identify clusters of cooperating agents.

        Args:
            threshold (float): Contribution threshold for cooperation
        """
        visited = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        clusters = []

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if not visited[x, y] and self.contribution_grid[x, y] >= threshold:
                    # Start BFS for cluster
                    cluster = self._bfs_cluster(x, y, visited, threshold)
                    if len(cluster) > 1:  # Only count clusters of size > 1
                        clusters.append(cluster)

        self.cooperation_clusters = clusters

    def _bfs_cluster(self, start_x: int, start_y: int, visited: np.ndarray,
                     threshold: float) -> List[Tuple[int, int]]:
        """
        Breadth-first search to find cooperation cluster.

        Args:
            start_x (int): Starting X-coordinate
            start_y (int): Starting Y-coordinate
            visited (np.ndarray): Visited array
            threshold (float): Cooperation threshold

        Returns:
            list: List of positions in the cluster
        """
        from collections import deque

        queue = deque([(start_x, start_y)])
        cluster = []
        visited[start_x, start_y] = True

        while queue:
            x, y = queue.popleft()
            cluster.append((x, y))

            # Check neighbors
            for nx, ny in self.get_von_neumann_neighbors(x, y):
                if (not visited[nx, ny] and
                    self.contribution_grid[nx, ny] >= threshold):
                    visited[nx, ny] = True
                    queue.append((nx, ny))

        return cluster

    def get_spatial_metrics(self) -> Dict[str, float]:
        """
        Calculate spatial metrics for the environment.

        Returns:
            dict: Various spatial metrics
        """
        contributions = self.contribution_grid.flatten()

        # Spatial autocorrelation (simplified Moran's I)
        spatial_corr = self._calculate_spatial_autocorrelation()

        # Clustering coefficient
        clustering_coef = len(self.cooperation_clusters) / (self.grid_size ** 2)

        # Average cluster size
        avg_cluster_size = (np.mean([len(c) for c in self.cooperation_clusters])
                           if self.cooperation_clusters else 0)

        return {
            'spatial_autocorrelation': spatial_corr,
            'clustering_coefficient': clustering_coef,
            'average_cluster_size': avg_cluster_size,
            'contribution_variance': np.var(contributions),
            'contribution_gini': self._calculate_gini_coefficient(contributions)
        }

    def _calculate_spatial_autocorrelation(self) -> float:
        """
        Calculate simplified Moran's I for spatial autocorrelation.

        Returns:
            float: Spatial autocorrelation measure
        """
        mean_contrib = np.mean(self.contribution_grid)

        numerator = 0
        denominator = 0
        weight_sum = 0

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                zi = self.contribution_grid[x, y] - mean_contrib
                denominator += zi ** 2

                for nx, ny in self.get_von_neumann_neighbors(x, y):
                    zj = self.contribution_grid[nx, ny] - mean_contrib
                    numerator += zi * zj
                    weight_sum += 1

        if denominator == 0 or weight_sum == 0:
            return 0

        n = self.grid_size ** 2
        return (n / weight_sum) * (numerator / denominator)

    def _calculate_gini_coefficient(self, values: np.ndarray) -> float:
        """
        Calculate Gini coefficient for inequality measurement.

        Args:
            values (np.ndarray): Array of values

        Returns:
            float: Gini coefficient (0 = perfect equality, 1 = perfect inequality)
        """
        if len(values) == 0 or np.sum(values) == 0:
            return 0

        sorted_values = np.sort(values)
        n = len(values)
        index = np.arange(1, n + 1)

        return (2 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n

    def get_all_agents(self) -> Dict[Tuple[int, int], Agent]:
        """
        Get all agents in the environment.

        Returns:
            dict: Dictionary of all agents
        """
        return self.agents

    def get_agent_at(self, x: int, y: int) -> Optional[Agent]:
        """
        Get the agent at the specified coordinates.

        Args:
            x (int): X-coordinate
            y (int): Y-coordinate

        Returns:
            Agent: Agent at the specified coordinates or None
        """
        return self.agents.get((x, y))

    def get_contribution_grid(self) -> np.ndarray:
        """
        Get the grid of agent contributions.

        Returns:
            numpy.ndarray: 2D grid of contribution levels
        """
        return self.contribution_grid

    def get_payoff_grid(self) -> np.ndarray:
        """
        Get the grid of agent payoffs.

        Returns:
            numpy.ndarray: 2D grid of payoffs
        """
        return self.payoff_grid

    def get_average_contribution(self) -> float:
        """
        Calculate the average contribution across all agents.

        Returns:
            float: Average contribution
        """
        return np.mean(self.contribution_grid)

    def get_contribution_std(self) -> float:
        """
        Calculate the standard deviation of contributions.

        Returns:
            float: Standard deviation of contributions
        """
        return np.std(self.contribution_grid)

    def reset_payoffs(self):
        """Reset all agent payoffs to zero."""
        self.payoff_grid = np.zeros((self.grid_size, self.grid_size))
        for agent in self.agents.values():
            agent.set_payoff(0.0)

    def reset_all_agents(self):
        """Reset all agents for a new episode."""
        for agent in self.agents.values():
            agent.reset_for_new_episode()

        # Clear history
        self.contribution_history.clear()
        self.payoff_history.clear()
        self.cooperation_clusters.clear()

        # Reset grids
        self.contribution_grid = np.zeros((self.grid_size, self.grid_size))
        self.payoff_grid = np.zeros((self.grid_size, self.grid_size))

    def get_state_summary(self) -> Dict[str, float]:
        """
        Get a summary of the current environment state.

        Returns:
            dict: Summary statistics
        """
        return {
            'average_contribution': self.get_average_contribution(),
            'contribution_std': self.get_contribution_std(),
            'average_payoff': np.mean(self.payoff_grid),
            'payoff_std': np.std(self.payoff_grid),
            'num_cooperators': np.sum(self.contribution_grid > 0.5),
            'num_defectors': np.sum(self.contribution_grid <= 0.5),
            **self.get_spatial_metrics()
        }