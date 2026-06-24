"""
Enhanced public good game mechanics with additional features and analysis.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from utils.config import MULTIPLIER


class PublicGoodGame:
    """
    Enhanced implementation of the continuous public good game with advanced features.
    """

    def __init__(self, environment, multiplier: Optional[float] = None):
        """
        Initialize the public good game.

        Args:
            environment (Environment): The environment with agents
            multiplier (float, optional): Game multiplier (defaults to config value)
        """
        self.environment = environment
        self.multiplier = multiplier if multiplier is not None else MULTIPLIER

        # Game statistics tracking
        self.round_count = 0
        self.total_contributions_history = []
        self.total_payoffs_history = []
        self.efficiency_history = []

        # Advanced metrics
        self.free_rider_count_history = []
        self.cooperation_level_history = []

    def calculate_payoffs(self):
        """
        Calculate payoffs for all agents with enhanced metrics.

        Payoff formula: πi = r*G/n - Ci
        where:
            r = multiplier
            G = sum of all contributions in the group
            n = number of agents in the group
            Ci = contribution of agent i
        """
        total_contributions = 0
        total_payoffs = 0
        free_riders = 0
        cooperators = 0

        # Store individual payoff calculations for analysis
        payoff_details = {}

        # Debug: Check a sample calculation
        debug_sample = None

        for (x, y), agent in self.environment.get_all_agents().items():
            # Get the group (agent + neighbors)
            group = self.environment.get_group_members(x, y)
            group_size = len(group)

            # Calculate the sum of contributions in the group
            group_contribution_sum = self.environment.get_group_contribution_sum(x, y)

            # Get agent's contribution
            agent_contribution = agent.get_contribution()

            # Calculate payoff with explicit formula
            public_good_share = (self.multiplier * group_contribution_sum) / group_size
            payoff = public_good_share - agent_contribution

            # Debug first agent
            if debug_sample is None:
                debug_sample = {
                    'pos': (x, y),
                    'contribution': agent_contribution,
                    'group_sum': group_contribution_sum,
                    'group_size': group_size,
                    'multiplier': self.multiplier,
                    'public_good_share': public_good_share,
                    'payoff': payoff
                }

            # Store detailed information
            payoff_details[(x, y)] = {
                'contribution': agent_contribution,
                'group_sum': group_contribution_sum,
                'public_good_share': public_good_share,
                'payoff': payoff,
                'net_benefit': public_good_share - agent_contribution
            }

            # Set the payoff for the agent
            agent.set_payoff(payoff)

            # Update statistics
            total_contributions += agent_contribution
            total_payoffs += payoff

            # Classify agents
            if agent_contribution < 0.1:  # Free rider threshold
                free_riders += 1
            elif agent_contribution > 0.5:  # Cooperator threshold
                cooperators += 1

        # Print debug info for first few rounds
        if self.round_count < 5:
            print(f"\n  Debug Round {self.round_count}: Sample agent at {debug_sample['pos']}")
            print(f"    Contribution: {debug_sample['contribution']:.3f}")
            print(f"    Group sum: {debug_sample['group_sum']:.3f}")
            print(f"    Group size: {debug_sample['group_size']}")
            print(f"    Multiplier: {debug_sample['multiplier']}")
            print(f"    Public good share: {debug_sample['public_good_share']:.3f}")
            print(f"    Payoff: {debug_sample['payoff']:.3f}")

        # Update environment payoff grid
        self.environment.update_payoff_grid()

        # Calculate efficiency (actual contributions vs social optimum)
        num_agents = len(self.environment.get_all_agents())
        social_optimum = num_agents * 1.0  # Everyone contributes fully
        efficiency = total_contributions / social_optimum if social_optimum > 0 else 0

        # Store metrics
        self.total_contributions_history.append(total_contributions)
        self.total_payoffs_history.append(total_payoffs)
        self.efficiency_history.append(efficiency)
        self.free_rider_count_history.append(free_riders)
        self.cooperation_level_history.append(cooperators / num_agents)

        return payoff_details

    def play_round(self) -> Dict[str, float]:
        """
        Play a round of the public good game and return metrics.

        Returns:
            dict: Round metrics including efficiency, cooperation level, etc.
        """
        # Reset payoffs from previous round
        self.environment.reset_payoffs()

        # Calculate new payoffs
        payoff_details = self.calculate_payoffs()

        # Increment round counter
        self.round_count += 1

        # Calculate round metrics
        metrics = self.get_round_metrics()

        return metrics

    def get_round_metrics(self) -> Dict[str, float]:
        """
        Get comprehensive metrics for the current round.

        Returns:
            dict: Dictionary of round metrics
        """
        num_agents = len(self.environment.get_all_agents())

        # Basic metrics
        avg_contribution = self.environment.get_average_contribution()
        avg_payoff = np.mean(self.environment.get_payoff_grid())

        # Efficiency metrics
        current_efficiency = self.efficiency_history[-1] if self.efficiency_history else 0

        # Inequality metrics
        contributions = self.environment.get_contribution_grid().flatten()
        payoffs = self.environment.get_payoff_grid().flatten()

        contribution_gini = self._calculate_gini(contributions)
        payoff_gini = self._calculate_gini(payoffs)

        # Cooperation metrics
        cooperation_level = self.cooperation_level_history[-1] if self.cooperation_level_history else 0
        free_rider_ratio = self.free_rider_count_history[-1] / num_agents if self.free_rider_count_history else 0

        return {
            'round': self.round_count,
            'average_contribution': avg_contribution,
            'average_payoff': avg_payoff,
            'total_welfare': self.total_payoffs_history[-1] if self.total_payoffs_history else 0,
            'efficiency': current_efficiency,
            'contribution_gini': contribution_gini,
            'payoff_gini': payoff_gini,
            'cooperation_level': cooperation_level,
            'free_rider_ratio': free_rider_ratio,
            'contribution_std': np.std(contributions),
            'payoff_std': np.std(payoffs)
        }

    def _calculate_gini(self, values: np.ndarray) -> float:
        """
        Calculate Gini coefficient for inequality measurement.

        Args:
            values: Array of values

        Returns:
            float: Gini coefficient (0 = equality, 1 = inequality)
        """
        if len(values) == 0 or np.sum(values) == 0:
            return 0

        sorted_values = np.sort(values)
        n = len(values)
        index = np.arange(1, n + 1)

        return (2 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n

    def get_rewards(self) -> Dict[Tuple[int, int], float]:
        """
        Get rewards (payoffs) for all agents.

        Returns:
            dict: Dictionary of rewards keyed by agent coordinates
        """
        rewards = {}
        for (x, y), agent in self.environment.get_all_agents().items():
            rewards[(x, y)] = agent.get_payoff()

        return rewards

    def get_group_analysis(self, x: int, y: int) -> Dict[str, float]:
        """
        Analyze a specific group's performance.

        Args:
            x (int): X-coordinate of central agent
            y (int): Y-coordinate of central agent

        Returns:
            dict: Group performance metrics
        """
        group = self.environment.get_group_members(x, y)

        contributions = [self.environment.get_agent_at(*pos).get_contribution()
                        for pos in group]
        payoffs = [self.environment.get_agent_at(*pos).get_payoff()
                  for pos in group]

        group_sum = sum(contributions)
        group_size = len(group)

        # Theoretical optimal contribution for the group
        optimal_contribution = 1.0 if self.multiplier > 1 else 0.0

        return {
            'group_size': group_size,
            'total_contribution': group_sum,
            'average_contribution': np.mean(contributions),
            'contribution_variance': np.var(contributions),
            'total_payoff': sum(payoffs),
            'average_payoff': np.mean(payoffs),
            'payoff_variance': np.var(payoffs),
            'efficiency': group_sum / (group_size * optimal_contribution) if optimal_contribution > 0 else 0,
            'free_riders': sum(1 for c in contributions if c < 0.1),
            'cooperators': sum(1 for c in contributions if c > 0.5)
        }

    def analyze_strategy_distribution(self) -> Dict[str, int]:
        """
        Analyze the distribution of strategies across all agents.

        Returns:
            dict: Count of agents using each strategy level
        """
        strategy_counts = {f'level_{i/10:.1f}': 0 for i in range(11)}

        for agent in self.environment.get_all_agents().values():
            contribution = agent.get_contribution()
            level = round(contribution * 10) / 10
            strategy_counts[f'level_{level:.1f}'] += 1

        return strategy_counts

    def get_welfare_metrics(self) -> Dict[str, float]:
        """
        Calculate social welfare metrics.

        Returns:
            dict: Welfare-related metrics
        """
        contributions = self.environment.get_contribution_grid().flatten()
        payoffs = self.environment.get_payoff_grid().flatten()

        # Pareto efficiency check
        # In public goods game, Pareto optimal is when all contribute if r > n
        theoretical_optimal_contribution = 1.0 if self.multiplier > 5 else 0.0
        actual_avg_contribution = np.mean(contributions)

        # Social welfare (total payoffs)
        social_welfare = np.sum(payoffs)

        # Theoretical maximum welfare
        n_agents = len(contributions)
        if self.multiplier > 5:  # Should all contribute
            max_welfare = n_agents * (self.multiplier - 1)
        else:  # Should all defect
            max_welfare = 0

        welfare_efficiency = social_welfare / max_welfare if max_welfare > 0 else 1.0

        return {
            'social_welfare': social_welfare,
            'theoretical_max_welfare': max_welfare,
            'welfare_efficiency': welfare_efficiency,
            'pareto_distance': abs(actual_avg_contribution - theoretical_optimal_contribution),
            'nash_equilibrium_distance': actual_avg_contribution,  # Nash is all defect
            'cooperation_surplus': social_welfare - 0  # Surplus over all-defect
        }

    def reset_game_statistics(self):
        """Reset all game statistics for a new episode."""
        self.round_count = 0
        self.total_contributions_history.clear()
        self.total_payoffs_history.clear()
        self.efficiency_history.clear()
        self.free_rider_count_history.clear()
        self.cooperation_level_history.clear()

    def get_summary_statistics(self) -> Dict[str, float]:
        """
        Get summary statistics for the entire game history.

        Returns:
            dict: Summary statistics
        """
        if not self.efficiency_history:
            return {}

        return {
            'rounds_played': self.round_count,
            'avg_efficiency': np.mean(self.efficiency_history),
            'efficiency_trend': np.polyfit(range(len(self.efficiency_history)),
                                         self.efficiency_history, 1)[0] if len(self.efficiency_history) > 1 else 0,
            'avg_cooperation_level': np.mean(self.cooperation_level_history),
            'cooperation_stability': 1 - np.std(self.cooperation_level_history) if self.cooperation_level_history else 0,
            'total_welfare_generated': sum(self.total_payoffs_history),
            'welfare_per_round': np.mean(self.total_payoffs_history) if self.total_payoffs_history else 0
        }