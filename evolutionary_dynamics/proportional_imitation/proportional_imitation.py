import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import time
from datetime import datetime


class ContinuousPublicGoodGame:
    def __init__(self, population_size=2500, group_size=5, noise=0.01, imitation_strength=0.1, r=3.0, seed=42):
        """
        Initialize the Continuous Public Good Game simulation with proportional imitation.

        Args:
            population_size: Number of agents in the population
            group_size: Number of players in each PGG interaction
            noise: Small probability of random strategy mutation
            imitation_strength: Controls sensitivity to payoff differences (beta)
            r: Gain factor for the public good (multiplier)
            seed: Random seed for reproducibility
        """
        self.N = population_size
        self.n = group_size  # Group size
        self.noise = noise  # Exploration noise
        self.beta = imitation_strength  # Imitation strength (for Fermi rule)
        self.r = r  # Gain factor
        self.rng = np.random.RandomState(seed)

        # Grid size (square lattice)
        self.grid_size = int(np.sqrt(self.N))
        assert self.grid_size ** 2 == self.N, "Population size must be a perfect square"

        # Initialize strategies randomly in continuous space [0, 1]
        self.strategies = self.rng.random(size=(self.grid_size, self.grid_size))

        # Initialize next_strategies array for storing future strategy choices
        self.next_strategies = np.zeros((self.grid_size, self.grid_size))

        # Von Neumann neighborhood (4 neighbors: up, right, down, left)
        self.directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]

        # Pre-compute groups for each agent (optimization #1)
        self.agent_groups = {}
        self.participation_groups = {}

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # The group with this agent as center
                self.agent_groups[(i, j)] = self.compute_group(i, j)

                # All groups that this agent participates in
                self.participation_groups[(i, j)] = [self.compute_group(i, j)]
                for di, dj in self.directions:
                    ni, nj = (i + di) % self.grid_size, (j + dj) % self.grid_size
                    self.participation_groups[(i, j)].append(self.compute_group(ni, nj))

        # Track average contribution over time for analysis
        self.contribution_history = []

        # Track average contribution per experience
        self.experience_contributions = []

        # For storing per-round contribution levels
        self.strategy_snapshots = []

    def compute_group(self, i, j):
        """Compute the group centered at position (i, j)."""
        group = [(i, j)]  # Include focal agent
        for di, dj in self.directions:
            ni, nj = (i + di) % self.grid_size, (j + dj) % self.grid_size
            group.append((ni, nj))
        return group

    def calculate_payoffs(self):
        """
        Calculate payoffs for all agents using the continuous formula: πi = r*G/n - Ci
        where G is the sum of all contributions in the group.

        Returns:
            2D array of payoffs for all agents
        """
        payoffs = np.zeros((self.grid_size, self.grid_size))

        # For each agent position
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Calculate combined payoff from all games the agent participates in
                total_payoff = 0
                agent_contribution = self.strategies[i, j]

                # For each group the agent participates in
                for group in self.participation_groups[(i, j)]:
                    # Calculate total contribution to this group (G)
                    total_contribution = sum(self.strategies[x, y] for x, y in group)

                    # Calculate public good (r*G/n)
                    public_good = self.r * total_contribution / len(group)

                    # Calculate payoff: πi = r*G/n - Ci
                    game_payoff = public_good - agent_contribution

                    total_payoff += game_payoff

                # Average payoff across all games (5 games with Von Neumann neighborhood)
                payoffs[i, j] = total_payoff / len(self.participation_groups[(i, j)])

        return payoffs

    def update_strategies_within_experience(self):
        """
        Update strategies using the Fermi rule (proportional imitation) within an experience.
        """
        # Calculate payoffs for all agents
        payoffs = self.calculate_payoffs()

        # Create a copy of current strategies
        new_strategies = self.strategies.copy()

        # Update strategies for all agents
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Random strategy mutation with probability noise
                if self.rng.random() < self.noise:
                    # Small random adjustment to current strategy
                    mutation = self.rng.uniform(-0.1, 0.1)
                    new_strategies[i, j] = np.clip(self.strategies[i, j] + mutation, 0, 1)
                    continue

                # Select a random neighbor
                neighbors = []
                for di, dj in self.directions:
                    ni, nj = (i + di) % self.grid_size, (j + dj) % self.grid_size
                    neighbors.append((ni, nj))

                ni, nj = neighbors[self.rng.choice(len(neighbors))]

                # Calculate probability of adopting neighbor's strategy using Fermi rule
                # P(i → j) = 1 / (1 + e^(-β(πj - πi)))
                payoff_diff = payoffs[ni, nj] - payoffs[i, j]
                prob_imitation = 1 / (1 + np.exp(-self.beta * payoff_diff))

                # Adopt neighbor's strategy with calculated probability
                if self.rng.random() < prob_imitation:
                    # Move strategy toward neighbor's strategy (partial imitation)
                    new_strategies[i, j] = self.strategies[i, j] + 0.1 * (
                            self.strategies[ni, nj] - self.strategies[i, j])
                    # Ensure strategy stays within [0, 1]
                    new_strategies[i, j] = np.clip(new_strategies[i, j], 0, 1)

        # Apply the new strategies
        self.strategies = new_strategies

    def prepare_next_experience_strategies(self):
        """
        Calculate the next strategies for all agents based on their average payoffs
        across all games. These will be applied at the start of the next experience.
        """
        # Calculate payoffs for all agents
        payoffs = self.calculate_payoffs()

        # Initialize next strategies
        self.next_strategies = self.strategies.copy()

        # For each agent
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Random strategy mutation with probability noise
                if self.rng.random() < self.noise:
                    # Small random adjustment to current strategy
                    mutation = self.rng.uniform(-0.1, 0.1)
                    self.next_strategies[i, j] = np.clip(self.strategies[i, j] + mutation, 0, 1)
                    continue

                # Select a random neighbor
                neighbors = []
                for di, dj in self.directions:
                    ni, nj = (i + di) % self.grid_size, (j + dj) % self.grid_size
                    neighbors.append((ni, nj))

                ni, nj = neighbors[self.rng.choice(len(neighbors))]

                # Calculate probability of adopting neighbor's strategy using Fermi rule
                payoff_diff = payoffs[ni, nj] - payoffs[i, j]
                prob_imitation = 1 / (1 + np.exp(-self.beta * payoff_diff))

                # Adopt neighbor's strategy with calculated probability
                if self.rng.random() < prob_imitation:
                    # Move strategy toward neighbor's strategy
                    self.next_strategies[i, j] = self.strategies[i, j] + 0.1 * (
                            self.strategies[ni, nj] - self.strategies[i, j])
                    # Ensure strategy stays within [0, 1]
                    self.next_strategies[i, j] = np.clip(self.next_strategies[i, j], 0, 1)

    def run_single_experience(self, steps=1000, store_snapshots=False, snapshot_interval=100):
        """
        Run a single experience for a set number of steps.

        Args:
            steps: Number of steps in this experience
            store_snapshots: Whether to store snapshots during the experience
            snapshot_interval: How often to store snapshots

        Returns:
            Average contribution level during this experience
        """
        experience_contributions = []

        for t in range(steps):
            # Update strategies within the experience
            self.update_strategies_within_experience()

            # Record average contribution
            avg_contribution = np.mean(self.strategies)
            experience_contributions.append(avg_contribution)
            self.contribution_history.append(avg_contribution)

            # Store strategy snapshots if requested
            if store_snapshots and t % snapshot_interval == 0:
                self.strategy_snapshots.append(self.strategies.copy())

        # Calculate the average contribution for this experience
        avg_experience_contribution = np.mean(experience_contributions)
        self.experience_contributions.append(avg_experience_contribution)

        # Prepare strategies for the next experience
        self.prepare_next_experience_strategies()

        return avg_experience_contribution

    def apply_next_strategies(self):
        """
        Apply the next strategies prepared from the previous experience.
        """
        self.strategies = self.next_strategies.copy()

    def run_simulation(self, num_experiences=10, steps_per_experience=1000,
                       store_snapshots=False, snapshot_interval=100):
        """
        Run the simulation for multiple experiences.

        Args:
            num_experiences: Number of experiences to run
            steps_per_experience: Number of steps per experience
            store_snapshots: Whether to store strategy snapshots
            snapshot_interval: How often to store snapshots

        Returns:
            List of average contribution levels for each experience
        """
        # Clear histories
        self.contribution_history = []
        self.experience_contributions = []
        self.strategy_snapshots = []

        print(f"Running {num_experiences} experiences with {steps_per_experience} steps each...")

        # For each experience
        for exp in range(num_experiences):
            start_time = time.time()

            # Run a single experience
            avg_contribution = self.run_single_experience(
                steps=steps_per_experience,
                store_snapshots=store_snapshots,
                snapshot_interval=snapshot_interval
            )

            elapsed_time = time.time() - start_time
            print(f"Experience {exp + 1}/{num_experiences} completed. "
                  f"Average contribution: {avg_contribution:.4f}. "
                  f"Time: {elapsed_time:.2f}s")

            # Apply the next strategies for the next experience
            self.apply_next_strategies()

        return self.experience_contributions

    def run_r_value_simulation(self, r_values, num_experiences=10, steps_per_experience=1000):
        """
        Run simulations for different r values.

        Args:
            r_values: List of r values to test
            num_experiences: Number of experiences per r value
            steps_per_experience: Number of steps per experience

        Returns:
            DataFrame with results for each r value and experience
        """
        results = []

        for r in r_values:
            print(f"\nRunning simulation for r = {r}")

            # Set the r value
            self.r = r

            # Reset strategies to random initial state
            self.strategies = self.rng.random(size=(self.grid_size, self.grid_size))

            # Run simulation for this r value
            experience_contributions = self.run_simulation(
                num_experiences=num_experiences,
                steps_per_experience=steps_per_experience
            )

            # Record results
            for exp, avg_contribution in enumerate(experience_contributions):
                results.append({
                    'r': r,
                    'experience': exp + 1,
                    'average_contribution': avg_contribution
                })

        return pd.DataFrame(results)

    def visualize_grid(self, title="Continuous Public Good Game Grid"):
        """Visualize the current state of the grid with a continuous color scale."""
        # Create a sequential colormap from red (low contribution) to green (high contribution)
        cmap = LinearSegmentedColormap.from_list("contribution_cmap", ["red", "yellow", "green"])

        plt.figure(figsize=(10, 8))
        im = plt.imshow(self.strategies, cmap=cmap, vmin=0, vmax=1)
        cbar = plt.colorbar(im)
        cbar.set_label("Contribution Level (Ci)")
        plt.title(title)
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.show()

    def visualize_results(self, results_df):
        """
        Visualize average contribution as a function of gain factor r and experience.

        Args:
            results_df: DataFrame with simulation results
        """
        # Plot contribution levels across experiences for each r value
        r_values = results_df['r'].unique()

        plt.figure(figsize=(12, 8))

        for r in r_values:
            r_data = results_df[results_df['r'] == r]
            plt.plot(r_data['experience'], r_data['average_contribution'],
                     '-o', label=f'r = {r}')

        plt.xlabel('Experience Number')
        plt.ylabel('Average Contribution Level')
        plt.title('Contribution Levels Across Experiences for Different Gain Factors')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

        # Also create a bar chart for the final experience across r values
        final_exp = results_df['experience'].max()
        final_results = results_df[results_df['experience'] == final_exp]

        plt.figure(figsize=(10, 6))

        plt.bar(final_results['r'], final_results['average_contribution'], alpha=0.7,
                color='steelblue', edgecolor='black')

        # Add theoretical equilibrium line for fully rational agents (0 contribution)
        plt.axhline(y=0, color='red', linestyle='--', label='Nash Equilibrium (Ci=0)')

        # Add optimal collective contribution line
        plt.axhline(y=1, color='green', linestyle='--', label='Social Optimum (Ci=1)')

        plt.xlabel('Gain Factor (r)')
        plt.ylabel('Average Contribution Level')
        plt.title(f'Final Contribution Levels (Experience {final_exp})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

    def plot_contribution_over_time(self, window_size=100):
        """
        Plot average contribution over time with moving average smoothing.

        Args:
            window_size: Size of moving average window
        """
        plt.figure(figsize=(12, 6))

        # Raw contribution history
        plt.plot(self.contribution_history, 'lightgray', alpha=0.5, label='Raw')

        # Moving average for smoothing
        if len(self.contribution_history) > window_size:
            smoothed = []
            for i in range(len(self.contribution_history) - window_size + 1):
                smoothed.append(np.mean(self.contribution_history[i:i + window_size]))
            plt.plot(range(window_size - 1, len(self.contribution_history)),
                     smoothed, 'blue', label=f'Moving Avg ({window_size} steps)')

        # Mark experience boundaries
        steps_per_exp = len(self.contribution_history) // len(self.experience_contributions)
        for i in range(1, len(self.experience_contributions)):
            plt.axvline(x=i * steps_per_exp, color='red', linestyle='--', alpha=0.5)

        plt.xlabel('Time Steps')
        plt.ylabel('Average Contribution Level')
        plt.title(f'Contribution Dynamics Over Time (r={self.r})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

    def visualize_contribution_distribution(self, bins=20):
        """
        Visualize the distribution of contribution levels across agents.

        Args:
            bins: Number of bins for the histogram
        """
        plt.figure(figsize=(10, 6))

        # Flatten the strategies grid for histogram
        contributions = self.strategies.flatten()

        plt.hist(contributions, bins=bins, alpha=0.7, color='steelblue',
                 edgecolor='black', density=True)

        plt.xlabel('Contribution Level (Ci)')
        plt.ylabel('Density')
        plt.title(f'Distribution of Contribution Levels (r={self.r})')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def visualize_strategy_evolution(self, num_snapshots=4):
        """
        Visualize how the distribution of strategies evolves over time.

        Args:
            num_snapshots: Number of snapshots to display
        """
        if not self.strategy_snapshots:
            print("No strategy snapshots available. Run simulation with store_snapshots=True first.")
            return

        # Create a figure with subplots
        fig, axes = plt.subplots(1, num_snapshots, figsize=(16, 4))

        # Select evenly spaced snapshots
        indices = np.linspace(0, len(self.strategy_snapshots) - 1, num_snapshots, dtype=int)

        # Create a sequential colormap
        cmap = LinearSegmentedColormap.from_list("contribution_cmap", ["red", "yellow", "green"])

        for i, idx in enumerate(indices):
            snapshot = self.strategy_snapshots[idx]
            time_step = idx * (len(self.contribution_history) // len(self.strategy_snapshots))

            # Plot snapshot
            im = axes[i].imshow(snapshot, cmap=cmap, vmin=0, vmax=1)
            axes[i].set_title(f'Step {time_step}')
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        # Add colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cbar_ax, label='Contribution Level (Ci)')

        plt.suptitle(f'Evolution of Contribution Strategies (r={self.r})')
        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        plt.show()


# Example usage:
if __name__ == "__main__":
    # Initialize the Continuous PGG simulation
    pgg = ContinuousPublicGoodGame(population_size=2500, group_size=5,
                                   noise=0.01, imitation_strength=10.0, r=3.0, seed=42)

    # Define range of gain factors to test
    r_values = np.arange(1.0, 5.1, 0.5)  # From 1 to 5 with step size 0.5

    # Run simulations for each r value with multiple experiences
    results = pgg.run_r_value_simulation(r_values, num_experiences=100, steps_per_experience=10000)

    # Save results to CSV with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'continuous_pgg_experiences_{timestamp}.csv'
    results.to_csv(filename, index=False)
    print(f"Results saved to {filename}")

    # Visualize results
    pgg.visualize_results(results)

    # Run a detailed simulation for a specific r value
    pgg.r = 3.0
    pgg.strategies = pgg.rng.random(size=(pgg.grid_size, pgg.grid_size))
    pgg.run_simulation(num_experiences=5, steps_per_experience=1000,
                       store_snapshots=True, snapshot_interval=1000)

    # Plot contribution over time
    pgg.plot_contribution_over_time()

    # Visualize final grid state
    pgg.visualize_grid(title=f"Final Contribution Levels (r={pgg.r})")

    # Visualize contribution distribution
    pgg.visualize_contribution_distribution()

    # Visualize strategy evolution
    pgg.visualize_strategy_evolution()