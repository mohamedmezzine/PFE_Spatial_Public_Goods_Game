"""
Enhanced main simulation script with improved learning dynamics.
"""

import numpy as np
import matplotlib.pyplot as plt
from utils.config import (
    NUM_EPISODES, STEPS_PER_EPISODE, GRID_SIZE, MULTIPLIER,
    BATCH_SIZE, SAVE_FREQUENCY, USE_GPU
)
from utils.visualization import (
    setup_output_dir, plot_episode_contributions, plot_episode_payoffs,
    plot_episode_comparison, plot_variance_analysis, save_episode_statistics,
    plot_step_comparison_detailed, plot_episode_evolution_animation_data
)
from models.agent import Agent
from models.game import PublicGoodGame
from models.environment import Environment
import torch
import random


class Simulation:
    """Enhanced simulation class with improved learning dynamics."""

    def __init__(self):
        """Initialize the simulation."""
        self.output_dir = setup_output_dir()
        self.episode_contributions = []
        self.episode_payoffs = []
        self.episode_data = []
        self.all_step_data = {}

        # Set random seeds for reproducibility
        self.set_random_seeds(42)

        # Track learning progress
        self.cooperation_emergence_step = {}
        self.defection_emergence_step = {}

    def set_random_seeds(self, seed):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    def run_simulation(self):
        """Run the complete simulation with improved dynamics."""
        print(f"Starting simulation with {NUM_EPISODES} episodes, {STEPS_PER_EPISODE} steps each")
        print(f"Grid size: {GRID_SIZE}x{GRID_SIZE}")
        print(f"Game multiplier: {MULTIPLIER}")
        print(f"Using device: {'GPU' if USE_GPU and torch.cuda.is_available() else 'CPU'}")

        for episode in range(NUM_EPISODES):
            print(f"\n{'='*60}")
            print(f"Starting Episode {episode + 1}/{NUM_EPISODES}")
            print(f"{'='*60}")

            # Create fresh environment for each episode
            environment = Environment(GRID_SIZE, use_gpu=USE_GPU)
            game = PublicGoodGame(environment)

            # Run episode with improved learning
            episode_contrib, episode_payoff, step_data = self._run_episode_improved(
                environment, game, episode + 1
            )

            # Store results
            self.episode_contributions.append(episode_contrib)
            self.episode_payoffs.append(episode_payoff)
            self.episode_data.append(step_data)

            # Print episode summary
            print(f"\nEpisode {episode + 1} Summary:")
            print(f"  Average Contribution: {episode_contrib:.4f}")
            print(f"  Average Payoff: {episode_payoff:.4f}")
            print(f"  Final Efficiency: {game.efficiency_history[-1]:.4f}" if game.efficiency_history else "")

            # Save model periodically
            if (episode + 1) % 5 == 0:
                self._save_models(environment, episode + 1)

        # Generate comprehensive analysis
        self._generate_analysis()

    def _run_episode_improved(self, environment, game, episode_num):
        """Run a single episode with improved learning dynamics."""
        step_contributions = []
        step_payoffs = []
        step_data = []

        # Seed some initial cooperation
        if episode_num == 1:
            # Make corner agents start with cooperation
            corner_positions = [(0, 0), (0, GRID_SIZE-1),
                              (GRID_SIZE-1, 0), (GRID_SIZE-1, GRID_SIZE-1)]
            for x, y in corner_positions:
                agent = environment.get_agent_at(x, y)
                if agent:
                    agent.epsilon = 0.1  # Low exploration
                    agent.contribution = 0.9  # Start cooperating

        # Learning phases - different strategies at different times
        exploration_phase = STEPS_PER_EPISODE // 4
        exploitation_phase = STEPS_PER_EPISODE // 2

        for step in range(STEPS_PER_EPISODE):
            # Store states before actions
            agent_states = {}
            agent_actions = {}

            # Phase 1: All agents observe and choose actions
            for (x, y), agent in environment.get_all_agents().items():
                # Get current state
                neighbors_avg = environment.get_average_neighbor_contribution(x, y)
                agent_states[(x, y)] = neighbors_avg

                # Warmup period with high exploration
                if step < 200:
                    # Force exploration in early steps
                    agent.epsilon = 0.95
                elif step < exploration_phase:
                    # High exploration early
                    agent.epsilon = max(0.5, agent.epsilon)
                elif step < exploitation_phase:
                    # Moderate exploration
                    agent.epsilon = max(0.2, agent.epsilon)
                # else: normal epsilon decay

                # Choose action
                action = agent.choose_action(neighbors_avg)
                agent_actions[(x, y)] = action

            # Phase 2: Execute all actions simultaneously
            for (x, y), agent in environment.get_all_agents().items():
                agent.set_contribution(agent_actions[(x, y)])

            # Update environment
            environment.update_contribution_grid()

            # Phase 3: Calculate payoffs
            round_metrics = game.play_round()

            # Phase 4: Learning with shaped rewards
            for (x, y), agent in environment.get_all_agents().items():
                # Get state transition
                old_state = agent_states[(x, y)]
                new_state = environment.get_average_neighbor_contribution(x, y)
                action = agent_actions[(x, y)]

                # Get base reward (payoff)
                base_reward = agent.get_payoff()

                # Debug: verify payoff is set correctly
                if step < 2 and (x, y) == (0, 0):
                    print(f"      Agent (0,0) base payoff: {base_reward:.3f}")

                # Add reward shaping to encourage cooperation
                shaped_reward = self._shape_reward(
                    base_reward, action, old_state, new_state,
                    environment, x, y, step
                )

                # Store experience
                agent.store_experience(old_state, action, shaped_reward, new_state)

                # Update Q-values
                agent.update_q_value(old_state, action, shaped_reward, new_state)

                # Batch learning - more frequent
                if step > BATCH_SIZE and (step % 2 == 0 or step < 500):
                    agent.learn_from_experiences(batch_size=BATCH_SIZE)

                # Decay epsilon
                agent.decay_epsilon()

            # Collect statistics
            all_contributions = []
            all_payoffs = []

            for (x, y), agent in environment.get_all_agents().items():
                all_contributions.append(agent.get_contribution())
                all_payoffs.append(agent.get_payoff())

            step_avg_contrib = np.mean(all_contributions)
            step_avg_payoff = np.mean(all_payoffs)

            # Verify payoff calculation (debug)
            if step < 5 or (step + 1) % 1000 == 0:
                # Show distribution of contributions and payoffs
                print(f"\n    Step {step}: Statistics")
                print(f"      Contributions - Mean: {step_avg_contrib:.3f}, "
                      f"Std: {np.std(all_contributions):.3f}, "
                      f"Min: {np.min(all_contributions):.3f}, "
                      f"Max: {np.max(all_contributions):.3f}")
                print(f"      Payoffs - Mean: {step_avg_payoff:.3f}, "
                      f"Std: {np.std(all_payoffs):.3f}, "
                      f"Min: {np.min(all_payoffs):.3f}, "
                      f"Max: {np.max(all_payoffs):.3f}")

                # Check individual agents
                sample_positions = [(0, 0), (GRID_SIZE//2, GRID_SIZE//2)]
                for pos in sample_positions:
                    agent = environment.get_agent_at(*pos)
                    if agent:
                        print(f"      Agent at {pos}: Contribution={agent.get_contribution():.3f}, "
                              f"Payoff={agent.get_payoff():.3f}")

            step_contributions.append(step_avg_contrib)
            step_payoffs.append(step_avg_payoff)

            # Store detailed step data
            step_data.append({
                'step': step,
                'contributions': all_contributions.copy(),
                'payoffs': all_payoffs.copy(),
                'avg_contribution': step_avg_contrib,
                'avg_payoff': step_avg_payoff,
                'metrics': round_metrics
            })

            # Update cross-episode data
            if step not in self.all_step_data:
                self.all_step_data[step] = {
                    'contributions': [],
                    'payoffs': [],
                    'episodes': []
                }

            self.all_step_data[step]['contributions'].append(step_avg_contrib)
            self.all_step_data[step]['payoffs'].append(step_avg_payoff)
            self.all_step_data[step]['episodes'].append(episode_num)

            # Detect cooperation/defection emergence
            if step_avg_contrib > 0.7 and episode_num not in self.cooperation_emergence_step:
                self.cooperation_emergence_step[episode_num] = step
                print(f"  🎯 Cooperation emerged at step {step}!")
            elif step_avg_contrib < 0.3 and episode_num not in self.defection_emergence_step:
                self.defection_emergence_step[episode_num] = step
                print(f"  ⚠️  Defection emerged at step {step}")

            # Progress updates
            if (step + 1) % 100 == 0:
                efficiency = round_metrics.get('efficiency', 0)
                print(f"  Step {step + 1}/{STEPS_PER_EPISODE} - "
                      f"Contrib: {step_avg_contrib:.3f}, "
                      f"Payoff: {step_avg_payoff:.3f}, "
                      f"Efficiency: {efficiency:.3f}")

                # Save visualizations periodically
                if (step + 1) % SAVE_FREQUENCY == 0:
                    self._save_step_visualization(environment, episode_num, step + 1)

        # Episode summary
        episode_avg_contrib = np.mean(step_contributions)
        episode_avg_payoff = np.mean(step_payoffs)

        return episode_avg_contrib, episode_avg_payoff, step_data

    def _shape_reward(self, base_reward, action, old_state, new_state,
                      environment, x, y, step):
        """
        Shape rewards to encourage cooperation.

        Args:
            base_reward: Original payoff
            action: Contribution level chosen
            old_state: Previous neighbor average
            new_state: New neighbor average
            environment: Game environment
            x, y: Agent position
            step: Current step

        Returns:
            float: Shaped reward
        """
        shaped_reward = base_reward

        # 1. Strong cooperation bonus - reward high contributions
        if action > 0.8:
            cooperation_bonus = 0.5 * action  # Significant bonus
            shaped_reward += cooperation_bonus
        elif action > 0.6:
            cooperation_bonus = 0.2 * action
            shaped_reward += cooperation_bonus

        # 2. Reciprocity bonus - strongly reward matching cooperative neighbors
        if abs(action - old_state) < 0.1 and old_state > 0.7:
            reciprocity_bonus = 0.3  # Strong bonus for reciprocating cooperation
            shaped_reward += reciprocity_bonus

        # 3. Leadership bonus - strongly reward initiating cooperation
        if action > 0.8 and old_state < 0.5:
            leadership_bonus = 0.5  # Big bonus for leading
            shaped_reward += leadership_bonus

        # 4. Punishment for free-riding when neighbors cooperate
        if action < 0.2 and old_state > 0.7:
            free_riding_penalty = -0.3
            shaped_reward += free_riding_penalty

        # 5. Early cooperation incentive (stronger)
        if step < 1000 and action > 0.7:
            early_bonus = 0.2 * (1 - step / 1000)
            shaped_reward += early_bonus

        return shaped_reward

    def _save_step_visualization(self, environment, episode, step):
        """Save visualization of current step."""
        # Only save for first few episodes to avoid too many files
        if episode <= 3:
            from utils.visualization import plot_grid_contributions
            plot_grid_contributions(
                environment.get_contribution_grid(),
                episode, step, self.output_dir
            )

    def _save_models(self, environment, episode):
        """Save agent models periodically."""
        if not torch.cuda.is_available() and USE_GPU:
            return  # Skip if GPU requested but not available

        import os
        model_dir = os.path.join(self.output_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)

        # Save a few representative agents
        positions = [(0, 0), (GRID_SIZE//2, GRID_SIZE//2), (GRID_SIZE-1, GRID_SIZE-1)]
        for x, y in positions:
            agent = environment.get_agent_at(x, y)
            if agent:
                filepath = os.path.join(model_dir, f'agent_{x}_{y}_episode_{episode}.pt')
                agent.save_model(filepath)

    def _generate_analysis(self):
        """Generate all analysis plots and statistics."""
        print("\n" + "="*60)
        print("Generating analysis and visualizations...")
        print("="*60)

        # Plot episode-level results
        plot_episode_contributions(self.episode_contributions, self.output_dir)
        plot_episode_payoffs(self.episode_payoffs, self.output_dir)

        # Plot comparisons
        plot_episode_comparison(
            self.episode_contributions,
            self.episode_payoffs,
            self.output_dir
        )

        # Plot variance analysis
        plot_variance_analysis(
            self.episode_contributions,
            self.episode_payoffs,
            self.output_dir
        )

        # Detailed step comparison
        plot_step_comparison_detailed(self.all_step_data, self.output_dir)
        plot_episode_evolution_animation_data(self.all_step_data, self.output_dir)

        # Save statistics
        save_episode_statistics(
            self.episode_contributions,
            self.episode_payoffs,
            self.output_dir
        )

        # Print summary
        self._print_summary_statistics()

        print(f"\n✅ All visualizations saved to '{self.output_dir}' directory")

    def _print_summary_statistics(self):
        """Print comprehensive summary statistics."""
        print("\n" + "="*60)
        print("SIMULATION SUMMARY STATISTICS")
        print("="*60)

        # Basic statistics
        contrib_mean = np.mean(self.episode_contributions)
        contrib_std = np.std(self.episode_contributions)
        payoff_mean = np.mean(self.episode_payoffs)
        payoff_std = np.std(self.episode_payoffs)

        print(f"\nCONTRIBUTIONS:")
        print(f"  Mean: {contrib_mean:.4f} ± {contrib_std:.4f}")
        print(f"  Range: [{np.min(self.episode_contributions):.4f}, "
              f"{np.max(self.episode_contributions):.4f}]")

        print(f"\nPAYOFFS:")
        print(f"  Mean: {payoff_mean:.4f} ± {payoff_std:.4f}")
        print(f"  Range: [{np.min(self.episode_payoffs):.4f}, "
              f"{np.max(self.episode_payoffs):.4f}]")

        # Correlation
        correlation = np.corrcoef(self.episode_contributions, self.episode_payoffs)[0, 1]
        print(f"\nCORRELATION: {correlation:.4f}")

        # Learning outcomes
        print(f"\nLEARNING OUTCOMES:")
        print(f"  Episodes with cooperation (>0.7): "
              f"{sum(1 for c in self.episode_contributions if c > 0.7)}")
        print(f"  Episodes with defection (<0.3): "
              f"{sum(1 for c in self.episode_contributions if c < 0.3)}")
        print(f"  Episodes with mixed strategy (0.3-0.7): "
              f"{sum(1 for c in self.episode_contributions if 0.3 <= c <= 0.7)}")

        # Emergence timing
        if self.cooperation_emergence_step:
            avg_coop_step = np.mean(list(self.cooperation_emergence_step.values()))
            print(f"  Average cooperation emergence: Step {avg_coop_step:.0f}")

        if self.defection_emergence_step:
            avg_def_step = np.mean(list(self.defection_emergence_step.values()))
            print(f"  Average defection emergence: Step {avg_def_step:.0f}")


if __name__ == "__main__":
    # Run the enhanced simulation
    simulation = Simulation()
    simulation.run_simulation()