"""
Updated public good game mechanics where each agent receives 5 payoffs:
1. From their own group (as center)
2. From each of their 4 neighbors' groups (as member)
"""

import numpy as np
from utils.config import MULTIPLIER


class PublicGoodGame:
    """
    Implements the mechanics of a continuous public good game.
    Each agent participates in 5 groups and receives 5 payoffs.
    """

    def __init__(self, environment):
        """
        Initialize a public good game.

        Args:
            environment (Environment): The environment with agents
        """
        self.environment = environment
        self.multiplier = MULTIPLIER

    def calculate_payoffs(self):
        """
        Calculate payoffs for all agents.
        Each agent receives 5 payoffs:
        - 1 from their own group (as focal player)
        - 4 from neighboring groups (as member)

        Total payoff = sum of all 5 group payoffs
        """
        # Store detailed payoffs for each agent
        detailed_payoffs = {}

        for (x, y), agent in self.environment.get_all_agents().items():
            # Initialize list to store 5 payoffs
            agent_payoffs = []

            # 1. Payoff from own group (agent is the center)
            own_group = self.environment.get_group_members(x, y)
            own_group_sum = sum(self.environment.agents[(gx, gy)].get_contribution()
                               for gx, gy in own_group)
            own_group_payoff = self.multiplier * own_group_sum / len(own_group) - agent.get_contribution()
            agent_payoffs.append(('own_group', own_group_payoff))

            # 2. Payoffs from neighbors' groups (agent is a member)
            neighbors = self.environment.get_von_neumann_neighbors(x, y)

            for nx, ny in neighbors:
                # Get the neighbor's group
                neighbor_group = self.environment.get_group_members(nx, ny)
                neighbor_group_sum = sum(self.environment.agents[(gx, gy)].get_contribution()
                                       for gx, gy in neighbor_group)

                # Calculate payoff from this neighbor's group
                neighbor_group_payoff = self.multiplier * neighbor_group_sum / len(neighbor_group) - agent.get_contribution()
                agent_payoffs.append((f'neighbor_{nx}_{ny}_group', neighbor_group_payoff))

            # Total payoff is the sum of all 5 payoffs
            total_payoff = sum(payoff for _, payoff in agent_payoffs)

            # Store detailed payoffs for analysis
            detailed_payoffs[(x, y)] = {
                'individual_payoffs': agent_payoffs,
                'total_payoff': total_payoff
            }

            # Set the agent's payoff
            agent.set_payoff(total_payoff)

        # Update the payoff grid in the environment
        self.environment.update_payoff_grid()

        return detailed_payoffs

    def calculate_average_payoff_per_group(self):
        """
        Calculate the average payoff per group participation.
        This divides total payoff by 5 to get average contribution of each group.
        """
        total_payoffs = 0
        num_agents = 0

        for (x, y), agent in self.environment.get_all_agents().items():
            total_payoffs += agent.get_payoff()
            num_agents += 1

        if num_agents > 0:
            average_total = total_payoffs / num_agents
            average_per_group = average_total / 5  # Each agent participates in 5 groups
            return average_total, average_per_group
        return 0, 0

    def play_round(self):
        """
        Play a round of the public good game.
        """
        # Reset payoffs from previous round
        self.environment.reset_payoffs()

        # Calculate new payoffs (5 per agent)
        detailed_payoffs = self.calculate_payoffs()

        return detailed_payoffs

    def get_rewards(self):
        """
        Get rewards for all agents based on their payoffs.

        Returns:
            dict: Dictionary of rewards keyed by agent coordinates
        """
        rewards = {}
        for (x, y), agent in self.environment.get_all_agents().items():
            rewards[(x, y)] = agent.get_payoff()

        return rewards

    def analyze_group_contributions(self):
        """
        Analyze how much each agent contributes to and benefits from different groups.

        Returns:
            dict: Analysis of contributions and benefits per agent
        """
        analysis = {}

        for (x, y), agent in self.environment.get_all_agents().items():
            agent_contribution = agent.get_contribution()

            # Track benefits from each group type
            own_group_benefit = 0
            neighbor_groups_benefit = 0

            # Calculate benefit from own group
            own_group = self.environment.get_group_members(x, y)
            own_group_sum = sum(self.environment.agents[(gx, gy)].get_contribution()
                               for gx, gy in own_group)
            own_group_benefit = self.multiplier * own_group_sum / len(own_group)

            # Calculate benefits from neighbor groups
            neighbors = self.environment.get_von_neumann_neighbors(x, y)
            for nx, ny in neighbors:
                neighbor_group = self.environment.get_group_members(nx, ny)
                neighbor_group_sum = sum(self.environment.agents[(gx, gy)].get_contribution()
                                       for gx, gy in neighbor_group)
                neighbor_groups_benefit += self.multiplier * neighbor_group_sum / len(neighbor_group)

            analysis[(x, y)] = {
                'contribution': agent_contribution,
                'total_contribution_cost': agent_contribution * 5,  # Pays in 5 groups
                'own_group_benefit': own_group_benefit,
                'neighbor_groups_benefit': neighbor_groups_benefit,
                'total_benefit': own_group_benefit + neighbor_groups_benefit,
                'net_payoff': (own_group_benefit + neighbor_groups_benefit) - (agent_contribution * 5)
            }

        return analysis
