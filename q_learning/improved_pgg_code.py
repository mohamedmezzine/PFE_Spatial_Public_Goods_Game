import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import time
from datetime import datetime
from joblib import Parallel, delayed


class ContinuousPublicGoodGameQLearning:
    def __init__(self, population_size=400, group_size=5, alpha=0.1, epsilon=0.2, gamma=0.95, actions=5,
                 experience_buffer_size=50, epsilon_decay=0.99, min_epsilon=0.05, seed=42):
        """
        Initialize the Continuous Public Good Game simulation with Q-learning and experience.

        Args:
            population_size: Number of agents in the population
            group_size: Number of players in each PGG interaction
            alpha: Learning rate for Q-learning
            epsilon: Exploration rate for epsilon-greedy policy
            gamma: Discount factor for future rewards
            actions: Number of discrete contribution levels (for Q-learning)
            experience_buffer_size: Size of experience buffer to store for each agent
            epsilon_decay: Rate at which epsilon decreases over time
            min_epsilon: Minimum exploration rate (won't decay below this)
            seed: Random seed for reproducibility
        """
        self.N = population_size
        self.n = group_size  # Group size
        self.alpha = alpha  # Learning rate
        self.initial_epsilon = epsilon  # Starting exploration rate
        self.epsilon = epsilon  # Current exploration rate
        self.epsilon_decay = epsilon_decay  # Rate at which exploration decreases
        self.min_epsilon = min_epsilon  # Minimum exploration rate
        self.gamma = gamma  # Discount factor
        self.num_actions = actions  # Number of possible contribution levels
        self.rng = np.random.RandomState(seed)

        # Grid size (square lattice)
        self.grid_size = int(np.sqrt(self.N))
        assert self.grid_size ** 2 == self.N, "Population size must be a perfect square"

        # Discretize contribution levels (0, 0.25, 0.5, 0.75, 1.0) for 5 actions
        self.action_values = np.linspace(0, 1, self.num_actions)

        # Initialize Q-tables for each agent
        self.q_tables = np.zeros((self.grid_size, self.grid_size, self.num_actions))
        
        # Initialize with a slight bias toward cooperation to break symmetry
        # This helps overcome initial learning barriers
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Slightly favor higher contribution actions in initial Q-values
                # with some random noise to ensure diversity
                self.q_tables[i, j] = np.linspace(0, 0.1, self.num_actions) + self.rng.normal(0, 0.05, self.num_actions)

        # Experience buffer for each agent (stores experiences as tuples of (state, action, reward))
        self.experience_buffer_size = experience_buffer_size
        self.experience_buffers = {}
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                self.experience_buffers[(i, j)] = []

        # Initialize strategies randomly (choosing from discrete action values)
        self.strategies = self.rng.choice(self.action_values, size=(self.grid_size, self.grid_size))

        # Von Neumann neighborhood (4 neighbors: up, right, down, left)
        self.directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]

        # Pre-compute groups for each agent (optimization)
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
        
        # Track average reward over time
        self.reward_history = []

        # For storing per-round contribution levels
        self.strategy_snapshots = []

        # Current r value (gain factor)
        self.r = 3.0

        # Episode counter
        self.episodes = 0
        
        # Theoretical critical r value (based on literature)
        self.theoretical_rc = self.n  # Group size is the theoretical critical point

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

                # Average payoff across all games
                payoffs[i, j] = total_payoff / len(self.participation_groups[(i, j)])

        return payoffs

    def get_state_representation(self, i, j):
        """
        Create a simple state representation based on neighbors' strategies.
        This helps agents learn context-specific strategies.
        
        Returns:
            An integer state ID
        """
        # Simple encoding: average contribution level of neighbors
        # Discretized into 3 levels: low, medium, high
        neighbors = []
        for di, dj in self.directions:
            ni, nj = (i + di) % self.grid_size, (j + dj) % self.grid_size
            neighbors.append(self.strategies[ni, nj])
        
        avg_contribution = np.mean(neighbors)
        
        # Discretize into state ID
        if avg_contribution < 0.33:
            return 0  # Low cooperation neighborhood
        elif avg_contribution < 0.67:
            return 1  # Medium cooperation neighborhood
        else:
            return 2  # High cooperation neighborhood

    def action_to_contribution(self, action):
        """Convert discrete action index to continuous contribution level."""
        return self.action_values[action]

    def find_action_index(self, contribution):
        """Find the closest action index for a given contribution level."""
        return np.abs(self.action_values - contribution).argmin()

    def update_strategies_qlearning(self):
        """
        Update strategies using Q-learning with experience replay.
        Improved to use state representation and prioritized experience replay.
        """
        # Calculate payoffs for current state
        payoffs = self.calculate_payoffs()
        
        # Store average reward
        self.reward_history.append(np.mean(payoffs))

        # Create a copy of current strategies
        new_strategies = self.strategies.copy()

        # Update Q-values and strategies for all agents
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Current state (based on neighborhood contribution patterns)
                current_state = self.get_state_representation(i, j)
                
                # Current action (contribution level)
                current_action = self.find_action_index(self.strategies[i, j])

                # Current reward (payoff)
                reward = payoffs[i, j]

                # Store experience in buffer
                self.experience_buffers[(i, j)].append((current_state, current_action, reward))

                # Keep buffer to defined size
                if len(self.experience_buffers[(i, j)]) > self.experience_buffer_size:
                    self.experience_buffers[(i, j)].pop(0)

                # Learn from experiences (prioritized experience replay)
                if len(self.experience_buffers[(i, j)]) > 0:
                    # Sample a mini-batch of experiences, prioritizing more recent ones
                    batch_size = min(10, len(self.experience_buffers[(i, j)]))
                    
                    # Weighted sampling - more recent experiences have higher probability
                    weights = np.linspace(0.5, 1.0, len(self.experience_buffers[(i, j)]))
                    weights = weights / np.sum(weights)  # Normalize
                    
                    mini_batch_indices = self.rng.choice(
                        len(self.experience_buffers[(i, j)]),
                        size=batch_size, 
                        replace=False,
                        p=weights
                    )

                    for idx in mini_batch_indices:
                        exp_state, exp_action, exp_reward = self.experience_buffers[(i, j)][idx]

                        # Update Q-value for this experience using Bellman equation
                        max_next_q = np.max(self.q_tables[i, j])
                        self.q_tables[i, j, exp_action] += self.alpha * (
                            exp_reward + self.gamma * max_next_q - self.q_tables[i, j, exp_action]
                        )

                # Choose next action using epsilon-greedy policy
                if self.rng.random() < self.epsilon:
                    # Exploration: choose random action
                    next_action = self.rng.choice(self.num_actions)
                else:
                    # Exploitation: choose best action from Q-table for current state
                    next_action = np.argmax(self.q_tables[i, j])

                # Update strategy based on the chosen action
                new_strategies[i, j] = self.action_to_contribution(next_action)

        # Decay epsilon (reduce exploration over time)
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        # Apply the new strategies
        self.strategies = new_strategies

    def run_simulation(self, time_steps=5000, store_snapshots=True, snapshot_interval=500):
        """
        Run the simulation for a specific gain factor r.

        Args:
            time_steps: Number of time steps to run
            store_snapshots: Whether to store strategy snapshots at intervals
            snapshot_interval: How often to store snapshots (in time steps)

        Returns:
            Average contribution level in the last 10% of time steps
        """
        # Clear contribution history
        self.contribution_history = []
        self.reward_history = []
        self.strategy_snapshots = []

        # Increment episode counter
        self.episodes += 1

        # Set epsilon based on episode (more exploration early on)
        self.epsilon = max(self.min_epsilon, self.initial_epsilon * (self.epsilon_decay ** self.episodes))

        # Run simulation for specified time steps
        for t in range(time_steps):
            # Update strategies
            self.update_strategies_qlearning()

            # Record average contribution
            avg_contribution = np.mean(self.strategies)
            self.contribution_history.append(avg_contribution)

            # Store strategy snapshots if requested
            if store_snapshots and t % snapshot_interval == 0:
                self.strategy_snapshots.append(self.strategies.copy())

            # Check for convergence (optional early stopping)
            if len(self.contribution_history) > 500:
                recent_contrib = np.mean(self.contribution_history[-500:])
                recent_std = np.std(self.contribution_history[-500:])
                
                # Stop if contribution level has stabilized (low standard deviation)
                if recent_std < 0.01 and t > 1000:
                    print(f"Converged at step {t} with contribution {recent_contrib:.4f}")
                    break

        # Return average contribution level in the last 10% of time steps
        return np.mean(self.contribution_history[-int(0.1 * len(self.contribution_history)):])

    def run_single_trial(self, r, trial_seed):
        """
        Run a single trial for a given r value.

        Args:
            r: Gain factor for the PGG
            trial_seed: Random seed for this trial

        Returns:
            Dictionary with results for this trial
        """
        # Set parameters for this trial
        self.r = r
        self.rng = np.random.RandomState(42 + trial_seed)

        # Reset strategies to random initial state
        self.strategies = self.rng.choice(self.action_values, size=(self.grid_size, self.grid_size))
        
        # We reset Q-tables when the r value changes significantly to prevent 
        # learning interference between very different game dynamics
        if trial_seed == 0:  # Only reset on first trial of each new r value
            # Initialize with slight bias toward cooperation to break symmetry
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    self.q_tables[i, j] = np.linspace(0, 0.1, self.num_actions) + self.rng.normal(0, 0.05, self.num_actions)

        # Run simulation
        avg_contribution = self.run_simulation(time_steps=3000)  # Reduced for practical runtime

        # Return results
        return {
            'r': r,
            'trial': trial_seed,
            'average_contribution': avg_contribution,
            'episode': self.episodes
        }

    def run_multiple_trials_parallel(self, r_values, num_trials=10, n_jobs=-1):
        """
        Run multiple trials for each gain factor value in parallel.

        Args:
            r_values: List of gain factor values to test
            num_trials: Number of trials per gain factor
            n_jobs: Number of parallel jobs (-1 for all available cores)

        Returns:
            DataFrame with results for all trials and r values
        """
        # Create a list of all tasks to parallelize
        tasks = []

        # For multi-experience learning, we want to run trials in sequence for each r value
        # to preserve the learning across trials
        results = []

        # Start timer
        start_time = time.time()
        print(f"Starting simulation for {len(r_values)} r values, {num_trials} trials each...")

        # For each r value
        for r in r_values:
            print(f"Running simulations for r = {r}")

            # Reset episodes counter for this r value
            self.episodes = 0

            # Run all trials for this r value sequentially to preserve experience
            for trial in range(num_trials):
                result = self.run_single_trial(r, trial)
                results.append(result)
                print(
                    f"  Completed trial {trial + 1}/{num_trials}, avg contribution: {result['average_contribution']:.4f}")

        # Calculate elapsed time
        elapsed_time = time.time() - start_time
        print(f"Completed all simulations in {elapsed_time:.2f} seconds")

        return pd.DataFrame(results)

    def visualize_grid(self, title="Continuous Public Good Game Grid (Q-Learning)"):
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
        plt.# Example usage:
if __name__ == "__main__":
    # Initialize the Continuous PGG simulation with Q-learning
    pgg = ContinuousPublicGoodGameQLearning(
        population_size=400,  # Using 400 agents (20x20 grid)
        group_size=5,         # Standard group size of 5
        alpha=0.1,            # Learning rate (reduced for more stable learning)
        epsilon=0.3,          # Starting exploration rate
        epsilon_decay=0.99,   # Slower epsilon decay for better exploration
        min_epsilon=0.05,     # Minimum exploration rate
        gamma=0.95,           # Discount factor for future rewards
        actions=5,            # Number of discrete contribution levels
        experience_buffer_size=100,  # Experience buffer size
        seed=42
    )
    
    print(f"Theoretical critical point should be at r = {pgg.n} (group size)")

    # First, find the critical point with high resolution r values
    critical_point, critical_results = pgg.find_critical_point(
        r_values=np.linspace(3.0, 7.0, 11),  # Test range centered around group size (5)
        num_trials=5  # Number of trials per r value
    )

    # Run additional visualizations for the critical region
    r_below = max(3.0, critical_point - 1.5)
    r_critical = critical_point
    r_above = min(7.0, critical_point + 1.5)
    
    # Define gain factors of interest (below critical, at critical, above critical)
    key_r_values = [r_below, r_critical, r_above]
    
    # Plot contribution dynamics over time for these key values
    pgg.plot_contribution_over_time(key_r_values)
    
    # Run a detailed simulation at the critical point
    print(f"\nRunning detailed simulation at critical point (r = {r_critical:.2f})...")
    pgg.r = r_critical
    pgg.strategies = pgg.rng.choice(pgg.action_values, size=(pgg.grid_size, pgg.grid_size))
    pgg.run_simulation(time_steps=5000, store_snapshots=True, snapshot_interval=1000)
    
    # Visualize final grid state at critical point
    pgg.visualize_grid(title=f"Final Contribution Levels at Critical Point (r={r_critical:.2f})")
    
    # Visualize contribution distribution
    pgg.visualize_contribution_distribution()
    
    # Visualize strategy evolution
    pgg.visualize_strategy_evolution(num_snapshots=5)
    
    # Visualize Q-table values
    pgg.visualize_qtable_values()
    
    # Optional: Run a more comprehensive test with various r values
    # Define range of gain factors to test
    r_values = np.concatenate([
        np.linspace(2.0, 4.0, 5),       # Below theoretical critical point
        np.linspace(4.0, 6.0, 11),      # Around theoretical critical point (higher resolution)
        np.linspace(6.0, 8.0, 5)        # Above theoretical critical point
    ])
    
    # Run simulations for all gain factors with multiple trials
    print(f"\nRunning comprehensive analysis across {len(r_values)} r values...")
    results = pgg.run_multiple_trials_parallel(r_values, num_trials=5)  # Reduced trials for faster execution
    
    # Save results to CSV with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'continuous_pgg_qlearning_experience_results_{timestamp}.csv'
    results.to_csv(filename, index=False)
    print(f"Results saved to {filename}")
    
    # Visualize results
    r_c = pgg.visualize_results(results)
    print(f"Critical gain factor from comprehensive analysis: {r_c:.2f}")
    print(f"Difference from theoretical critical point: {(r_c - pgg.n):.2f}")
    
    # Print final summary
    print("\nFinal Summary:")
    print(f"Theoretical critical point (r=n): {pgg.n}")
    print(f"Empirical critical point: {critical_point:.2f}")
    print(f"Difference: {(critical_point - pgg.n):.2f}")
        
    def find_critical_point(self, r_values=None, num_trials=10):
        """
        Find the critical gain factor (r_c) where contribution levels shift from defection to cooperation.
        
        Args:
            r_values: List of gain factor values to test (if None, generates values around theoretical critical point)
            num_trials: Number of trials per gain factor
            
        Returns:
            Estimated critical r value and dataframe with results
        """
        if r_values is None:
            # Generate r values focused around the theoretical critical point (group size)
            # with higher resolution near the expected transition
            r_values = np.concatenate([
                np.linspace(self.n * 0.5, self.n * 0.9, 5),  # Below critical point
                np.linspace(self.n * 0.9, self.n * 1.1, 10), # Around critical point (higher resolution)
                np.linspace(self.n * 1.1, self.n * 1.5, 5)   # Above critical point
            ])
        
        # Run simulations for all r values
        results = self.run_multiple_trials_parallel(r_values, num_trials=num_trials)
        
        # Calculate average contribution for each r value
        summary = results.groupby('r')['average_contribution'].mean().reset_index()
        
        # Find critical point (where average contribution crosses 0.5)
        cooperating_indices = summary['average_contribution'] > 0.5
        defecting_indices = summary['average_contribution'] <= 0.5
        
        if not any(cooperating_indices) or not any(defecting_indices):
            # If all values are above or below 0.5, we can't determine the exact critical point
            if all(cooperating_indices):
                print("All tested r values show cooperation. Try lower r values.")
                r_c = min(summary['r'])
            else:
                print("All tested r values show defection. Try higher r values.")
                r_c = max(summary['r'])
        else:
            # Find the r value where the transition occurs
            # We'll use linear interpolation between the closest points
            cooperating_r = min(summary.loc[cooperating_indices, 'r'])
            defecting_r = max(summary.loc[defecting_indices, 'r'])
            
            # Get the corresponding contribution values
            cooperating_contrib = summary.loc[summary['r'] == cooperating_r, 'average_contribution'].values[0]
            defecting_contrib = summary.loc[summary['r'] == defecting_r, 'average_contribution'].values[0]
            
            # Linear interpolation to find where contribution = 0.5
            if cooperating_contrib == defecting_contrib:
                r_c = (cooperating_r + defecting_r) / 2
            else:
                r_c = defecting_r + (cooperating_r - defecting_r) * \
                      (0.5 - defecting_contrib) / (cooperating_contrib - defecting_contrib)
        
        # Create plot
        plt.figure(figsize=(10, 6))
        plt.plot(summary['r'], summary['average_contribution'], 'o-', linewidth=2, markersize=8)
        
        # Add critical point
        plt.axvline(x=r_c, color='red', linestyle='--', label=f'Critical r = {r_c:.2f}')
        
        # Add theoretical prediction
        plt.axvline(x=self.n, color='green', linestyle='--', label=f'Theoretical r = {self.n}')
        
        # Add threshold line
        plt.axhline(y=0.5, color='gray', linestyle=':', label='Threshold (0.5)')
        
        plt.xlabel('Gain Factor (r)')
        plt.ylabel('Average Contribution Level')
        plt.title('Critical Transition in Public Good Game')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()
        
        print(f"Theoretical critical point (r=n): {self.n}")
        print(f"Empirical critical point (r_c): {r_c:.2f}")
        print(f"Difference: {(r_c - self.n):.2f}")
        
        return r_c, resultsshow()

    def visualize_results(self, results_df):
        """
        Visualize average contribution as a function of gain factor r.

        Args:
            results_df: DataFrame with simulation results
        """
        # For multi-episode data, get the latest episode for each r value
        latest_episodes = results_df.groupby('r')['episode'].max().reset_index()
        results_filtered = pd.merge(results_df, latest_episodes, on=['r', 'episode'])

        # Calculate mean and standard deviation across trials
        summary = results_filtered.groupby('r')['average_contribution'].agg(['mean', 'std']).reset_index()

        plt.figure(figsize=(10, 6))

        # Plot with error bands
        plt.plot(summary['r'], summary['mean'], '-o', color='blue', label='Mean Contribution Level')
        plt.fill_between(summary['r'],
                         summary['mean'] - summary['std'],
                         summary['mean'] + summary['std'],
                         alpha=0.3, color='blue')

        # Add theoretical equilibrium line for fully rational agents (0 contribution)
        plt.axhline(y=0, color='red', linestyle='--', label='Nash Equilibrium (Ci=0)')

        # Add optimal collective contribution line
        plt.axhline(y=1, color='green', linestyle='--', label='Social Optimum (Ci=1)')

        # Add theoretical critical value line at r = n (group size)
        plt.axvline(x=self.n, color='orange', linestyle='--', 
                   label=f'Theoretical Critical Value (r=n={self.n})')

        # Determine empirical critical gain factor (where avg contribution > 0.5)
        r_c = summary[summary['mean'] > 0.5]['r'].min() if any(summary['mean'] > 0.5) else None
        if r_c and r_c != self.n:  # Only show if different from theoretical
            plt.axvline(x=r_c, color='purple', linestyle='--', label=f'Empirical Critical r = {r_c:.2f}')

        plt.xlabel('Gain Factor (r)')
        plt.ylabel('Average Contribution Level')
        plt.title('Contribution Levels in Continuous Public Good Game with Q-Learning & Experience')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()
        
        # Create a more detailed plot around the critical region
        plt.figure(figsize=(10, 6))
        
        # Filter data points around the critical region
        critical_region = summary[(summary['r'] >= self.n * 0.7) & (summary['r'] <= self.n * 1.3)]
        
        plt.plot(critical_region['r'], critical_region['mean'], '-o', color='blue', 
                 linewidth=2, markersize=8, label='Mean Contribution Level')
        plt.fill_between(critical_region['r'],
                         critical_region['mean'] - critical_region['std'],
                         critical_region['mean'] + critical_region['std'],
                         alpha=0.3, color='blue')
        
        # Add theoretical critical value line
        plt.axvline(x=self.n, color='orange', linestyle='--', 
                   label=f'Theoretical Critical Value (r=n={self.n})')
        
        # Add horizontal line at contribution=0.5 for reference
        plt.axhline(y=0.5, color='black', linestyle='--', label='Contribution = 0.5')
        
        plt.xlabel('Gain Factor (r)')
        plt.ylabel('Average Contribution Level')
        plt.title('Critical Region Analysis: Contribution Level vs Gain Factor')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

        # Also create a visualization of how learning progresses across episodes for each r value
        plt.figure(figsize=(14, 8))

        # Get all r values
        r_values = sorted(results_df['r'].unique())

        # Create a 2x3 grid of subplots (or similar layout based on number of r values)
        rows = (len(r_values) + 2) // 3
        cols = min(3, len(r_values))
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3 * rows), sharex=True, sharey=True)
        axes = axes.flatten() if len(r_values) > 3 else [axes] if len(r_values) == 1 else axes

        for i, r in enumerate(r_values):
            r_data = results_df[results_df['r'] == r]
            ax = axes[i]
            ax.plot(r_data['episode'], r_data['average_contribution'], 'o-')
            ax.set_title(f'r = {r}')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            
            # Add reference line at group size
            if abs(r - self.n) < 0.01:  # If this r value is close to the group size
                ax.axvline(x=0, color='orange', linestyle='--', alpha=0.7)
                
            if i % cols == 0:
                ax.set_ylabel('Avg. Contribution')
            if i >= len(r_values) - cols:
                ax.set_xlabel('Episode')

        # Hide any unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle('Learning Progress Across Episodes by Gain Factor (r)', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

        return r_c

    def plot_contribution_over_time(self, r_values=[3.0, 4.0, 5.0, 6.0]):
        """
        Plot average contribution over time for selected r values.

        Args:
            r_values: List of gain factor values to visualize
        """
        plt.figure(figsize=(12, 6))

        for r in r_values:
            # Set gain factor
            self.r = r

            # Reset strategies to random initial state
            self.strategies = self.rng.choice(self.action_values, size=(self.grid_size, self.grid_size))

            # Reset Q-tables
            self.q_tables = np.zeros((self.grid_size, self.grid_size, self.num_actions))
            # Initialize with slight bias toward cooperation
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    self.q_tables[i, j] = np.linspace(0, 0.1, self.num_actions) + self.rng.normal(0, 0.05, self.num_actions)

            # Run a simulation for this r value
            self.run_simulation(time_steps=2000)  # Shorter time for visualization

            # Plot contribution level over time
            plt.plot(self.contribution_history, label=f'r = {r}')
            
            # Highlight when r = group size
            if r == self.n:
                plt.plot(self.contribution_history, label=f'r = {r} (= group size)', 
                         linewidth=3, linestyle='-', color='red')

        plt.xlabel('Time Steps')
        plt.ylabel('Average Contribution Level')
        plt.title('Contribution Dynamics Over Time for Different Gain Factors (Q-Learning)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()
        
        # Also plot average reward over time
        plt.figure(figsize=(12, 6))
        
        for r in r_values:
            # Set gain factor
            self.r = r

            # Reset strategies to random initial state
            self.strategies = self.rng.choice(self.action_values, size=(self.grid_size, self.grid_size))

            # Reset Q-tables
            self.q_tables = np.zeros((self.grid_size, self.grid_size, self.num_actions))
            # Initialize with slight bias toward cooperation 
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    self.q_tables[i, j] = np.linspace(0, 0.1, self.num_actions) + self.rng.normal(0, 0.05, self.num_actions)

            # Run a simulation for this r value
            self.run_simulation(time_steps=2000)  # Shorter time for visualization

            # Plot average reward over time
            plt.plot(self.reward_history, label=f'r = {r}')
            
            # Highlight when r = group size
            if r == self.n:
                plt.plot(self.reward_history, label=f'r = {r} (= group size)', 
                         linewidth=3, linestyle='-', color='red')

        plt.xlabel('Time Steps')
        plt.ylabel('Average Reward')
        plt.title('Average Reward Over Time for Different Gain Factors (Q-Learning)')
        plt.legend()
        plt.grid(True, alpha=0.3)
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
        plt.title(f'Distribution of Contribution Levels (r={self.r}, Q-Learning)')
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

        plt.suptitle(f'Evolution of Contribution Strategies (r={self.r}, Q-Learning)')
        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        plt.show()

    def visualize_qtable_values(self):
        """Visualize the Q-values for different contribution levels."""
        # Calculate average Q-value for each action across all agents
        avg_q_values = np.mean(self.q_tables, axis=(0, 1))

        plt.figure(figsize=(10, 6))
        plt.bar(self.action_values, avg_q_values, width=0.1, alpha=0.7)

        plt.xlabel('Contribution Level (Action)')
        plt.ylabel('Average Q-Value')
        plt.title(f'Average Q-Values by Action (r={self.r})')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Also create a detailed heatmap of Q-values for each state
        plt.figure(figsize=(12, 6))
        
        # Reshape Q-values for better visualization
        q_values_by_state = np.zeros((3, self.num_actions))  # 3 states, n actions
        
        # Sample Q-values across the grid
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                state = self.get_state_representation(i, j)
                q_values_by_state[state] += self.q_tables[i, j]
        
        # Average the Q-values
        counts = np.zeros(3)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                state = self.get_state_representation(i, j)
                counts[state] += 1
                
        for s in range(3):
            if counts[s] > 0:
                q_values_by_state[s] /= counts[s]
        
        # Create a heatmap
        plt.imshow(q_values_by_state, aspect='auto', cmap='viridis')
        plt.colorbar(label='Q-Value')
        
        # Labels
        plt.yticks([0, 1, 2], ['Low Coop\nNeighborhood', 'Medium Coop\nNeighborhood', 'High Coop\nNeighborhood'])
        plt.xticks(range(self.num_actions), [f'{a:.2f}' for a in self.action_values])
        
        plt.xlabel('Contribution Action')
        plt.ylabel('State (Neighbor Context)')
        plt.title(f'Q-Values by State and Action (r={self.r})')
        plt.tight_layout()
        plt.