"""
Comprehensive parameter testing framework for the public good game with Fermi rule.
Tests different parameter values systematically and saves results to CSV files.
"""

import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
from itertools import product
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import GRID_SIZE, NUM_EPISODES, STEPS_PER_EPISODE
from models.environment import Environment
from models.game import PublicGoodGame
from models.agent import Agent


class ParameterConfig:
    """Configuration class for parameter testing."""

    def __init__(self):
        # Define parameter ranges to test
        self.parameter_ranges = {
            'multiplier': [4,5,6],  # r values
            'beta': [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],  # Selection intensity values
        }

        # Default values (baseline)
        self.default_params = {
            'multiplier': 5.0,
            'beta': 1.0,
            'grid_size': GRID_SIZE,
            'num_episodes': NUM_EPISODES,
            'steps_per_episode': STEPS_PER_EPISODE
        }

    def get_test_configs(self, test_param):
        """
        Generate list of configurations for testing a specific parameter.

        Args:
            test_param (str): Parameter name to test

        Returns:
            list: List of parameter configurations
        """
        if test_param not in self.parameter_ranges:
            raise ValueError(f"Unknown parameter: {test_param}")

        configs = []
        for value in self.parameter_ranges[test_param]:
            config = self.default_params.copy()
            config[test_param] = value
            config['test_param'] = test_param
            config['test_value'] = value
            configs.append(config)

        return configs

    def get_all_combinations(self, params_to_test):
        """
        Generate all combinations for multiple parameters.

        Args:
            params_to_test (list): List of parameter names to test

        Returns:
            list: List of all parameter combinations
        """
        values_lists = [self.parameter_ranges[param] for param in params_to_test]
        combinations = list(product(*values_lists))

        configs = []
        for combo in combinations:
            config = self.default_params.copy()
            for i, param in enumerate(params_to_test):
                config[param] = combo[i]
            config['test_params'] = params_to_test
            config['test_values'] = combo
            configs.append(config)

        return configs


class ParameterTester:
    """Main class for running parameter tests with Fermi rule."""

    def __init__(self, base_output_dir='parameter_tests_fermi'):
        self.base_output_dir = base_output_dir
        self.param_config = ParameterConfig()
        self.setup_directories()

    def setup_directories(self):
        """Create directory structure for tests."""
        if not os.path.exists(self.base_output_dir):
            os.makedirs(self.base_output_dir)

    def run_single_parameter_test(self, test_param):
        """
        Run tests for a single parameter with multiple values.

        Args:
            test_param (str): Parameter name to test
        """
        print(f"\n{'=' * 60}")
        print(f"TESTING PARAMETER: {test_param.upper()}")
        print(f"{'=' * 60}")

        # Create directory for this parameter
        param_dir = os.path.join(self.base_output_dir, f"{test_param}_test")
        if not os.path.exists(param_dir):
            os.makedirs(param_dir)

        # Get configurations to test
        configs = self.param_config.get_test_configs(test_param)

        # Store results for analysis
        all_results = []

        for i, config in enumerate(configs):
            print(f"\nTesting {test_param} = {config['test_value']} ({i + 1}/{len(configs)})")

            # Run simulation with this configuration
            results = self._run_simulation_with_config(config)

            # Save individual results to CSV
            self._save_results_to_csv(results, config, param_dir)

            # Store for summary
            all_results.append({
                'config': config,
                'results': results
            })

        # Create summary analysis
        self._create_parameter_summary(all_results, test_param, param_dir)

        print(f"\n{test_param.upper()} testing completed. Results saved in: {param_dir}")

    def run_multiple_parameter_test(self, params_to_test):
        """
        Run tests for multiple parameters simultaneously.

        Args:
            params_to_test (list): List of parameter names to test
        """
        print(f"\n{'=' * 60}")
        print(f"TESTING MULTIPLE PARAMETERS: {', '.join(params_to_test).upper()}")
        print(f"{'=' * 60}")

        # Create directory for this combination
        param_dir = os.path.join(self.base_output_dir, f"{'_'.join(params_to_test)}_combination_test")
        if not os.path.exists(param_dir):
            os.makedirs(param_dir)

        # Get all combinations
        configs = self.param_config.get_all_combinations(params_to_test)

        print(f"Total combinations to test: {len(configs)}")

        all_results = []

        for i, config in enumerate(configs):
            combo_str = ', '.join([f"{param}={config[param]}" for param in params_to_test])
            print(f"\nTesting combination {i + 1}/{len(configs)}: {combo_str}")

            # Run simulation
            results = self._run_simulation_with_config(config)

            # Save results
            self._save_results_to_csv(results, config, param_dir)

            all_results.append({
                'config': config,
                'results': results
            })

        # Create combination analysis
        self._create_combination_summary(all_results, params_to_test, param_dir)

        print(f"\nMultiple parameter testing completed. Results saved in: {param_dir}")

    def _run_simulation_with_config(self, config):
        """
        Run a single simulation with the given configuration.

        Args:
            config (dict): Configuration parameters

        Returns:
            dict: Simulation results
        """
        # Store results for all episodes
        episode_data = []
        episode_contributions = []
        episode_payoffs = []

        for episode in range(config['num_episodes']):
            if episode % 5 == 0:  # Progress update every 5 episodes
                print(f"  Episode {episode + 1}/{config['num_episodes']}")

            # Create fresh environment and agents
            environment = Environment(config['grid_size'])
            game = PublicGoodGame(environment)

            # Set the multiplier for this test
            game.multiplier = config['multiplier']

            # Configure agents with Fermi rule parameters
            for agent in environment.get_all_agents().values():
                agent.reset_for_new_episode()
                agent.set_beta(config['beta'])

            # Run episode
            episode_contrib, episode_payoff, step_data = self._run_episode_fermi(
                environment, game, config
            )

            episode_contributions.append(episode_contrib)
            episode_payoffs.append(episode_payoff)
            episode_data.append(step_data)

        return {
            'episode_contributions': episode_contributions,
            'episode_payoffs': episode_payoffs,
            'episode_data': episode_data,
            'config': config
        }

    def _run_episode_fermi(self, environment, game, config):
        """Run a single episode with Fermi rule dynamics."""
        step_contributions = []
        step_payoffs = []
        step_data = []

        for step in range(config['steps_per_episode']):
            # Phase 1: Play game and calculate payoffs
            environment.update_contribution_grid()
            game.play_round()

            # Phase 2: Strategy updates using Fermi rule
            # Create a copy of current strategies to ensure synchronous update
            new_contributions = {}

            for (x, y), agent in environment.get_all_agents().items():
                # Get neighbors
                neighbors = environment.get_von_neumann_neighbors(x, y)
                neighbors_info = [(n_coords, environment.get_agent_at(*n_coords))
                                 for n_coords in neighbors]

                # Store current contribution before update
                new_contributions[(x, y)] = agent.get_contribution()

                # Update strategy using Fermi rule
                agent.update_strategy_fermi(neighbors_info, environment)

            # Phase 3: Update histories
            for agent in environment.get_all_agents().values():
                agent.update_history()

            # Calculate statistics
            all_contributions = [agent.get_contribution() for agent in environment.get_all_agents().values()]
            all_payoffs = [agent.get_payoff() for agent in environment.get_all_agents().values()]

            step_avg_contrib = np.mean(all_contributions)
            step_avg_payoff = np.mean(all_payoffs)

            step_contributions.append(step_avg_contrib)
            step_payoffs.append(step_avg_payoff)
            step_data.append({
                'step': step,
                'avg_contribution': step_avg_contrib,
                'avg_payoff': step_avg_payoff,
                'std_contribution': np.std(all_contributions),
                'std_payoff': np.std(all_payoffs),
                'min_contribution': np.min(all_contributions),
                'max_contribution': np.max(all_contributions)
            })

        episode_avg_contrib = np.mean(step_contributions)
        episode_avg_payoff = np.mean(step_payoffs)

        return episode_avg_contrib, episode_avg_payoff, step_data

    def _save_results_to_csv(self, results, config, output_dir):
        """Save simulation results to CSV file."""
        # Create filename based on configuration
        if 'test_param' in config:
            filename = f"{config['test_param']}_{config['test_value']}.csv"
        else:
            param_str = '_'.join([f"{param}{config[param]}" for param in config['test_params']])
            filename = f"combo_{param_str}.csv"

        filepath = os.path.join(output_dir, filename)

        # Prepare data for CSV
        csv_data = []

        # Average across all episodes for each step
        steps_per_episode = len(results['episode_data'][0])

        for step in range(steps_per_episode):
            step_contributions = []
            step_payoffs = []
            step_std_contributions = []
            step_std_payoffs = []
            step_min_contributions = []
            step_max_contributions = []

            for episode_data in results['episode_data']:
                if step < len(episode_data):
                    step_contributions.append(episode_data[step]['avg_contribution'])
                    step_payoffs.append(episode_data[step]['avg_payoff'])
                    step_std_contributions.append(episode_data[step]['std_contribution'])
                    step_std_payoffs.append(episode_data[step]['std_payoff'])
                    step_min_contributions.append(episode_data[step]['min_contribution'])
                    step_max_contributions.append(episode_data[step]['max_contribution'])

            csv_data.append({
                'step': step,
                'avg_contribution_across_episodes': np.mean(step_contributions),
                'std_contribution_across_episodes': np.std(step_contributions),
                'avg_payoff_across_episodes': np.mean(step_payoffs),
                'std_payoff_across_episodes': np.std(step_payoffs),
                'avg_within_episode_contribution_std': np.mean(step_std_contributions),
                'avg_within_episode_payoff_std': np.mean(step_std_payoffs),
                'min_contribution_across_episodes': np.min(step_min_contributions),
                'max_contribution_across_episodes': np.max(step_max_contributions),
                **{f"episode_{i + 1}_contribution": step_contributions[i] for i in range(len(step_contributions))},
                **{f"episode_{i + 1}_payoff": step_payoffs[i] for i in range(len(step_payoffs))}
            })

        # Convert to DataFrame and save
        df = pd.DataFrame(csv_data)
        df.to_csv(filepath, index=False)

        # Also save configuration
        config_file = filepath.replace('.csv', '_config.json')
        with open(config_file, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            json_config = {}
            for key, value in config.items():
                if isinstance(value, np.integer):
                    json_config[key] = int(value)
                elif isinstance(value, np.floating):
                    json_config[key] = float(value)
                else:
                    json_config[key] = value
            json.dump(json_config, f, indent=2)

        print(f"    Results saved: {filename}")

    def _create_parameter_summary(self, all_results, test_param, output_dir):
        """Create summary analysis for parameter testing."""
        summary_data = []

        for result in all_results:
            config = result['config']
            results = result['results']

            # Calculate final values (average of last 10% of steps)
            final_steps = int(0.1 * len(results['episode_data'][0]))
            final_contribution = np.mean([
                np.mean([ep_data[-(i+1)]['avg_contribution']
                        for ep_data in results['episode_data']])
                for i in range(final_steps)
            ])
            final_payoff = np.mean([
                np.mean([ep_data[-(i+1)]['avg_payoff']
                        for ep_data in results['episode_data']])
                for i in range(final_steps)
            ])

            # Check for convergence
            convergence_threshold = 0.01
            converged = np.std([ep_data[-1]['avg_contribution']
                               for ep_data in results['episode_data']]) < convergence_threshold

            summary_data.append({
                f'{test_param}_value': config['test_value'],
                'final_avg_contribution': final_contribution,
                'final_avg_payoff': final_payoff,
                'episode_contribution_mean': np.mean(results['episode_contributions']),
                'episode_contribution_std': np.std(results['episode_contributions']),
                'episode_payoff_mean': np.mean(results['episode_payoffs']),
                'episode_payoff_std': np.std(results['episode_payoffs']),
                'converged': converged,
                'convergence_std': np.std([ep_data[-1]['avg_contribution']
                                          for ep_data in results['episode_data']])
            })

        # Save summary
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(output_dir, f"{test_param}_summary.csv")
        summary_df.to_csv(summary_file, index=False)

        print(f"    Summary saved: {test_param}_summary.csv")

    def _create_combination_summary(self, all_results, params_to_test, output_dir):
        """Create summary for combination testing."""
        summary_data = []

        for result in all_results:
            config = result['config']
            results = result['results']

            row_data = {}
            for param in params_to_test:
                row_data[f'{param}_value'] = config[param]

            # Calculate final values
            final_steps = int(0.1 * len(results['episode_data'][0]))
            final_contribution = np.mean([
                np.mean([ep_data[-(i+1)]['avg_contribution']
                        for ep_data in results['episode_data']])
                for i in range(final_steps)
            ])
            final_payoff = np.mean([
                np.mean([ep_data[-(i+1)]['avg_payoff']
                        for ep_data in results['episode_data']])
                for i in range(final_steps)
            ])

            row_data.update({
                'final_avg_contribution': final_contribution,
                'final_avg_payoff': final_payoff,
                'episode_contribution_mean': np.mean(results['episode_contributions']),
                'episode_contribution_std': np.std(results['episode_contributions']),
                'episode_payoff_mean': np.mean(results['episode_payoffs']),
                'episode_payoff_std': np.std(results['episode_payoffs']),
            })

            summary_data.append(row_data)

        # Save summary
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(output_dir, f"{'_'.join(params_to_test)}_combination_summary.csv")
        summary_df.to_csv(summary_file, index=False)

        print(f"    Combination summary saved: {'_'.join(params_to_test)}_combination_summary.csv")


# Usage example
def run_parameter_tests():
    """Main function to run parameter tests."""
    tester = ParameterTester()

    # Test individual parameters
    tester.run_single_parameter_test('multiplier')
    tester.run_single_parameter_test('beta')

    # Test combinations (uncomment as needed)
    # tester.run_multiple_parameter_test(['multiplier', 'beta'])


if __name__ == "__main__":
    run_parameter_tests()