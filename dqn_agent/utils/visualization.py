"""
Enhanced visualization utilities for the public good game simulation with episode and step comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def setup_output_dir():
    """Create output directory for saving visualizations if it doesn't exist."""
    output_dir = 'output'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir


def plot_grid_contributions(grid, episode, step, output_dir='output'):
    """
    Plot the contribution levels of all agents in the grid.

    Args:
        grid (numpy.ndarray): 2D grid of agent contribution levels
        episode (int): Current episode number
        step (int): Current step within the episode
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(grid, annot=True, cmap='YlGnBu', vmin=0, vmax=1,
                cbar_kws={'label': 'Contribution Level'})
    plt.title(f'Contribution Levels (Episode {episode}, Step {step})')
    plt.tight_layout()

    # Save the figure
    plt.savefig(f'{output_dir}/contributions_e{episode}_s{step}.png')
    plt.close()


def plot_average_contribution(contribution_history, output_dir='output'):
    """
    Plot the average contribution level over time.

    Args:
        contribution_history (list): List of average contributions per step
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(12, 6))
    plt.plot(contribution_history)
    plt.xlabel('Step')
    plt.ylabel('Average Contribution')
    plt.title('Average Contribution Over Time')
    plt.grid(True, alpha=0.3)

    # Save the figure
    plt.savefig(f'{output_dir}/average_contribution.png')
    plt.close()


def plot_episode_contributions(episode_contributions, output_dir='output'):
    """
    Plot average contributions for each episode.

    Args:
        episode_contributions (list): List of average contributions per episode
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, len(episode_contributions) + 1), episode_contributions, 'bo-', markersize=8)
    plt.xlabel('Episode')
    plt.ylabel('Average Contribution')
    plt.title('Average Contribution per Episode')
    plt.grid(True, alpha=0.3)

    # Add statistics
    mean_contrib = np.mean(episode_contributions)
    std_contrib = np.std(episode_contributions)
    plt.axhline(y=mean_contrib, color='r', linestyle='--', alpha=0.7,
                label=f'Mean: {mean_contrib:.3f}')
    plt.fill_between(range(1, len(episode_contributions) + 1),
                     mean_contrib - std_contrib, mean_contrib + std_contrib,
                     alpha=0.2, color='red', label=f'±1 Std: {std_contrib:.3f}')
    plt.legend()

    # Save the figure
    plt.savefig(f'{output_dir}/episode_contributions.png')
    plt.close()


def plot_episode_payoffs(episode_payoffs, output_dir='output'):
    """
    Plot average payoffs for each episode.

    Args:
        episode_payoffs (list): List of average payoffs per episode
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, len(episode_payoffs) + 1), episode_payoffs, 'go-', markersize=8)
    plt.xlabel('Episode')
    plt.ylabel('Average Payoff')
    plt.title('Average Payoff per Episode')
    plt.grid(True, alpha=0.3)

    # Add statistics
    mean_payoff = np.mean(episode_payoffs)
    std_payoff = np.std(episode_payoffs)
    plt.axhline(y=mean_payoff, color='r', linestyle='--', alpha=0.7,
                label=f'Mean: {mean_payoff:.3f}')
    plt.fill_between(range(1, len(episode_payoffs) + 1),
                     mean_payoff - std_payoff, mean_payoff + std_payoff,
                     alpha=0.2, color='red', label=f'±1 Std: {std_payoff:.3f}')
    plt.legend()

    # Save the figure
    plt.savefig(f'{output_dir}/episode_payoffs.png')
    plt.close()


def plot_episode_comparison(episode_contributions, episode_payoffs, output_dir='output'):
    """
    Plot contribution vs payoff comparison across episodes.

    Args:
        episode_contributions (list): List of average contributions per episode
        episode_payoffs (list): List of average payoffs per episode
        output_dir (str): Directory to save the plot
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12))

    episodes = range(1, len(episode_contributions) + 1)

    # Plot 1: Both contributions and payoffs over episodes
    ax1_twin = ax1.twinx()

    line1 = ax1.plot(episodes, episode_contributions, 'bo-', markersize=6, label='Contributions')
    line2 = ax1_twin.plot(episodes, episode_payoffs, 'go-', markersize=6, label='Payoffs')

    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Contribution', color='blue')
    ax1_twin.set_ylabel('Average Payoff', color='green')
    ax1.set_title('Contributions and Payoffs Across Episodes')
    ax1.grid(True, alpha=0.3)

    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    # Plot 2: Scatter plot of contribution vs payoff
    ax2.scatter(episode_contributions, episode_payoffs, alpha=0.7, s=60)

    # Add correlation coefficient
    correlation = np.corrcoef(episode_contributions, episode_payoffs)[0, 1]
    ax2.set_xlabel('Average Contribution')
    ax2.set_ylabel('Average Payoff')
    ax2.set_title(f'Contribution vs Payoff Correlation (r = {correlation:.3f})')
    ax2.grid(True, alpha=0.3)

    # Add trend line
    z = np.polyfit(episode_contributions, episode_payoffs, 1)
    p = np.poly1d(z)
    x_trend = np.linspace(min(episode_contributions), max(episode_contributions), 100)
    ax2.plot(x_trend, p(x_trend), "r--", alpha=0.8)

    # Plot 3: Distribution comparison
    ax3.hist(episode_contributions, alpha=0.7, bins=10, label='Contributions', density=True)
    ax3.hist(episode_payoffs, alpha=0.7, bins=10, label='Payoffs', density=True)
    ax3.set_xlabel('Value')
    ax3.set_ylabel('Density')
    ax3.set_title('Distribution of Episode Averages')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/episode_comparison.png')
    plt.close()


def plot_variance_analysis(episode_contributions, episode_payoffs, output_dir='output'):
    """
    Plot variance analysis to show randomness effects.

    Args:
        episode_contributions (list): List of average contributions per episode
        episode_payoffs (list): List of average payoffs per episode
        output_dir (str): Directory to save the plot
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Contribution variance over episodes
    contrib_var = []
    payoff_var = []
    window_size = max(3, len(episode_contributions) // 10)

    for i in range(window_size, len(episode_contributions)):
        contrib_window = episode_contributions[i - window_size:i]
        payoff_window = episode_payoffs[i - window_size:i]
        contrib_var.append(np.var(contrib_window))
        payoff_var.append(np.var(payoff_window))

    ax1.plot(range(window_size + 1, len(episode_contributions) + 1), contrib_var, 'b-', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Contribution Variance')
    ax1.set_title(f'Rolling Contribution Variance (Window={window_size})')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Payoff variance over episodes
    ax2.plot(range(window_size + 1, len(episode_payoffs) + 1), payoff_var, 'g-', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Payoff Variance')
    ax2.set_title(f'Rolling Payoff Variance (Window={window_size})')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Box plot of contributions
    ax3.boxplot([episode_contributions], labels=['Contributions'])
    ax3.set_ylabel('Average Contribution')
    ax3.set_title('Contribution Distribution Summary')
    ax3.grid(True, alpha=0.3)

    # Add individual points
    y_contrib = [1] * len(episode_contributions)
    jitter = np.random.normal(0, 0.05, len(episode_contributions))
    ax3.scatter(y_contrib + jitter, episode_contributions, alpha=0.6, s=30)

    # Plot 4: Box plot of payoffs
    ax4.boxplot([episode_payoffs], labels=['Payoffs'])
    ax4.set_ylabel('Average Payoff')
    ax4.set_title('Payoff Distribution Summary')
    ax4.grid(True, alpha=0.3)

    # Add individual points
    y_payoff = [1] * len(episode_payoffs)
    jitter = np.random.normal(0, 0.05, len(episode_payoffs))
    ax4.scatter(y_payoff + jitter, episode_payoffs, alpha=0.6, s=30)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/variance_analysis.png')
    plt.close()


def plot_step_comparison_detailed(all_step_data, output_dir='output'):
    """
    Create detailed step comparison plots across episodes.

    Args:
        all_step_data (dict): Dictionary with step data across episodes
        output_dir (str): Directory to save the plot
    """
    # Create comprehensive step comparison visualization
    fig = plt.figure(figsize=(20, 16))

    # Create a grid of subplots
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

    # Extract data for analysis
    steps = sorted(all_step_data.keys())
    num_episodes = len(all_step_data[steps[0]]['contributions']) if steps else 0

    # 1. Heatmap of contributions across steps and episodes
    ax1 = fig.add_subplot(gs[0, :2])
    contrib_matrix = np.zeros((num_episodes, len(steps)))
    for i, step in enumerate(steps):
        for j, contrib in enumerate(all_step_data[step]['contributions']):
            contrib_matrix[j, i] = contrib

    im1 = ax1.imshow(contrib_matrix, aspect='auto', cmap='viridis', interpolation='nearest')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Episode')
    ax1.set_title('Contribution Heatmap: Episodes vs Steps')
    plt.colorbar(im1, ax=ax1, label='Contribution Level')

    # Set ticks to show meaningful step numbers
    step_ticks = range(0, len(steps), max(1, len(steps) // 10))
    ax1.set_xticks(step_ticks)
    ax1.set_xticklabels([steps[i] for i in step_ticks])

    # 2. Heatmap of payoffs across steps and episodes
    ax2 = fig.add_subplot(gs[0, 2])
    payoff_matrix = np.zeros((num_episodes, len(steps)))
    for i, step in enumerate(steps):
        for j, payoff in enumerate(all_step_data[step]['payoffs']):
            payoff_matrix[j, i] = payoff

    im2 = ax2.imshow(payoff_matrix, aspect='auto', cmap='plasma', interpolation='nearest')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Episode')
    ax2.set_title('Payoff Heatmap: Episodes vs Steps')
    plt.colorbar(im2, ax=ax2, label='Payoff Level')
    ax2.set_xticks(step_ticks)
    ax2.set_xticklabels([steps[i] for i in step_ticks])

    # 3. Standard deviation across episodes for each step
    ax3 = fig.add_subplot(gs[1, 0])
    contrib_stds = [np.std(all_step_data[step]['contributions']) for step in steps]
    ax3.plot(steps, contrib_stds, 'b-', linewidth=2)
    ax3.set_xlabel('Step')
    ax3.set_ylabel('Contribution Std Dev')
    ax3.set_title('Contribution Variability Across Episodes')
    ax3.grid(True, alpha=0.3)

    # 4. Standard deviation of payoffs across episodes for each step
    ax4 = fig.add_subplot(gs[1, 1])
    payoff_stds = [np.std(all_step_data[step]['payoffs']) for step in steps]
    ax4.plot(steps, payoff_stds, 'r-', linewidth=2)
    ax4.set_xlabel('Step')
    ax4.set_ylabel('Payoff Std Dev')
    ax4.set_title('Payoff Variability Across Episodes')
    ax4.grid(True, alpha=0.3)

    # 5. Coefficient of variation over steps
    ax5 = fig.add_subplot(gs[1, 2])
    contrib_means = [np.mean(all_step_data[step]['contributions']) for step in steps]
    contrib_cv = [std/mean if mean != 0 else 0 for std, mean in zip(contrib_stds, contrib_means)]
    ax5.plot(steps, contrib_cv, 'g-', linewidth=2)
    ax5.set_xlabel('Step')
    ax5.set_ylabel('Coefficient of Variation')
    ax5.set_title('Contribution CV Across Episodes')
    ax5.grid(True, alpha=0.3)

    # 6. Box plots for selected steps
    ax6 = fig.add_subplot(gs[2, :])
    selected_steps = steps[::max(1, len(steps)//8)]  # Select ~8 steps evenly distributed
    selected_data = [all_step_data[step]['contributions'] for step in selected_steps]

    box_plot = ax6.boxplot(selected_data, labels=[f'Step {step}' for step in selected_steps])
    ax6.set_ylabel('Contribution Level')
    ax6.set_title('Distribution of Contributions at Selected Steps')
    ax6.grid(True, alpha=0.3)

    # Color the boxes (handle different matplotlib versions)
    colors = plt.cm.viridis(np.linspace(0, 1, len(selected_steps)))
    for i, color in enumerate(colors):
        try:
            # Try the standard approach for newer matplotlib versions
            if hasattr(box_plot['boxes'][i], 'set_facecolor'):
                box_plot['boxes'][i].set_facecolor(color)
                box_plot['boxes'][i].set_alpha(0.7)
            else:
                # Alternative approach for different matplotlib versions
                box_plot['boxes'][i].set_color(color)
        except (AttributeError, IndexError):
            # Fallback: just continue without coloring if there are issues
            pass

    # 7. Learning trajectory comparison - first vs last episodes
    ax7 = fig.add_subplot(gs[3, 0])
    if num_episodes >= 2:
        first_episode_contrib = [all_step_data[step]['contributions'][0] for step in steps]
        last_episode_contrib = [all_step_data[step]['contributions'][-1] for step in steps]

        ax7.plot(steps, first_episode_contrib, 'b-', linewidth=2, label='First Episode', alpha=0.8)
        ax7.plot(steps, last_episode_contrib, 'r-', linewidth=2, label='Last Episode', alpha=0.8)
        ax7.set_xlabel('Step')
        ax7.set_ylabel('Average Contribution')
        ax7.set_title('Learning: First vs Last Episode')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

    # 8. Correlation between contribution and payoff over steps
    ax8 = fig.add_subplot(gs[3, 1])
    correlations = []
    for step in steps:
        if len(all_step_data[step]['contributions']) > 2:
            corr = np.corrcoef(all_step_data[step]['contributions'],
                              all_step_data[step]['payoffs'])[0, 1]
            correlations.append(corr if not np.isnan(corr) else 0)
        else:
            correlations.append(0)

    ax8.plot(steps, correlations, 'purple', linewidth=2)
    ax8.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax8.set_xlabel('Step')
    ax8.set_ylabel('Correlation Coefficient')
    ax8.set_title('Contribution-Payoff Correlation by Step')
    ax8.grid(True, alpha=0.3)
    ax8.set_ylim(-1, 1)

    # 9. Convergence analysis - difference from final value
    ax9 = fig.add_subplot(gs[3, 2])
    final_contrib_means = [np.mean(all_step_data[step]['contributions']) for step in steps[-10:]]
    final_avg = np.mean(final_contrib_means)

    convergence = [abs(np.mean(all_step_data[step]['contributions']) - final_avg) for step in steps]
    ax9.semilogy(steps, convergence, 'orange', linewidth=2)
    ax9.set_xlabel('Step')
    ax9.set_ylabel('Distance from Final Average (log scale)')
    ax9.set_title('Convergence to Final State')
    ax9.grid(True, alpha=0.3)

    plt.suptitle('Comprehensive Step-wise Analysis Across Episodes', fontsize=16, y=0.98)
    plt.savefig(f'{output_dir}/step_comparison_detailed.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_episode_evolution_animation_data(all_step_data, output_dir='output'):
    """
    Create data files for potential animation of episode evolution.

    Args:
        all_step_data (dict): Dictionary with step data across episodes
        output_dir (str): Directory to save the data
    """
    steps = sorted(all_step_data.keys())
    num_episodes = len(all_step_data[steps[0]]['contributions']) if steps else 0

    # Create evolution data
    evolution_data = {
        'steps': steps,
        'episodes': list(range(1, num_episodes + 1)),
        'contribution_matrix': [],
        'payoff_matrix': [],
        'step_means': {'contributions': [], 'payoffs': []},
        'step_stds': {'contributions': [], 'payoffs': []}
    }

    for step in steps:
        evolution_data['contribution_matrix'].append(all_step_data[step]['contributions'])
        evolution_data['payoff_matrix'].append(all_step_data[step]['payoffs'])
        evolution_data['step_means']['contributions'].append(
            np.mean(all_step_data[step]['contributions'])
        )
        evolution_data['step_means']['payoffs'].append(
            np.mean(all_step_data[step]['payoffs'])
        )
        evolution_data['step_stds']['contributions'].append(
            np.std(all_step_data[step]['contributions'])
        )
        evolution_data['step_stds']['payoffs'].append(
            np.std(all_step_data[step]['payoffs'])
        )

    # Save as numpy file for potential future animation
    np.save(f'{output_dir}/evolution_data.npy', evolution_data)

    # Also create a simple CSV summary
    import csv
    with open(f'{output_dir}/step_summary.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Step', 'Mean_Contribution', 'Std_Contribution',
                        'Mean_Payoff', 'Std_Payoff', 'CV_Contribution'])

        for i, step in enumerate(steps):
            mean_contrib = evolution_data['step_means']['contributions'][i]
            std_contrib = evolution_data['step_stds']['contributions'][i]
            mean_payoff = evolution_data['step_means']['payoffs'][i]
            std_payoff = evolution_data['step_stds']['payoffs'][i]
            cv_contrib = std_contrib / mean_contrib if mean_contrib != 0 else 0

            writer.writerow([step, mean_contrib, std_contrib, mean_payoff, std_payoff, cv_contrib])


def plot_payoff_distribution(payoffs, episode, step, output_dir='output'):
    """
    Plot the distribution of payoffs across all agents.

    Args:
        payoffs (numpy.ndarray): 2D grid of agent payoffs
        episode (int): Current episode number
        step (int): Current step within the episode
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(payoffs.flatten(), kde=True, bins=20)
    plt.xlabel('Payoff')
    plt.ylabel('Frequency')
    plt.title(f'Payoff Distribution (Episode {episode}, Step {step})')

    # Save the figure
    plt.savefig(f'{output_dir}/payoff_dist_e{episode}_s{step}.png')
    plt.close()


def plot_learning_progress(episode_rewards, output_dir='output'):
    """
    Plot the learning progress as measured by average reward per episode.

    Args:
        episode_rewards (list): List of average rewards per episode
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(12, 6))
    plt.plot(episode_rewards)
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.title('Learning Progress Over Episodes')
    plt.grid(True, alpha=0.3)

    # Add a trend line
    if len(episode_rewards) > 1:
        z = np.polyfit(range(len(episode_rewards)), episode_rewards, 1)
        p = np.poly1d(z)
        plt.plot(range(len(episode_rewards)), p(range(len(episode_rewards))),
                 "r--", alpha=0.7, label=f"Trend: {z[0]:.5f}x + {z[1]:.5f}")
        plt.legend()

    # Save the figure
    plt.savefig(f'{output_dir}/learning_progress.png')
    plt.close()


def plot_strategies_evolution(strategy_history, output_dir='output'):
    """
    Plot how agent strategies evolve over time.

    Args:
        strategy_history (dict): Dictionary with keys as steps and values as
                                 distributions of chosen contribution levels
        output_dir (str): Directory to save the plot
    """
    plt.figure(figsize=(12, 8))

    # Prepare data
    steps = sorted(strategy_history.keys())
    contribution_levels = list(strategy_history[steps[0]].keys())

    # Create a matrix of values
    data = np.zeros((len(steps), len(contribution_levels)))
    for i, step in enumerate(steps):
        for j, level in enumerate(contribution_levels):
            data[i, j] = strategy_history[step][level]

    # Plot heatmap
    sns.heatmap(data,
                xticklabels=[f"{level:.1f}" for level in contribution_levels],
                yticklabels=[step if i % (len(steps) // 10) == 0 else "" for i, step in enumerate(steps)],
                cmap="viridis",
                cbar_kws={'label': 'Frequency'})

    plt.xlabel('Contribution Level')
    plt.ylabel('Step')
    plt.title('Evolution of Contribution Strategies Over Time')
    plt.tight_layout()

    # Save the figure
    plt.savefig(f'{output_dir}/strategy_evolution.png')
    plt.close()


def save_episode_statistics(episode_contributions, episode_payoffs, output_dir='output'):
    """
    Save detailed statistics about episode variations to a text file.

    Args:
        episode_contributions (list): List of average contributions per episode
        episode_payoffs (list): List of average payoffs per episode
        output_dir (str): Directory to save the statistics
    """
    stats_file = f'{output_dir}/episode_statistics.txt'

    with open(stats_file, 'w') as f:
        f.write("EPISODE STATISTICS SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        # Contribution statistics
        f.write("CONTRIBUTION STATISTICS:\n")
        f.write(f"Mean: {np.mean(episode_contributions):.4f}\n")
        f.write(f"Standard Deviation: {np.std(episode_contributions):.4f}\n")
        f.write(f"Minimum: {np.min(episode_contributions):.4f}\n")
        f.write(f"Maximum: {np.max(episode_contributions):.4f}\n")
        f.write(f"Range: {np.max(episode_contributions) - np.min(episode_contributions):.4f}\n")
        f.write(f"Coefficient of Variation: {np.std(episode_contributions) / np.mean(episode_contributions):.4f}\n\n")

        # Payoff statistics
        f.write("PAYOFF STATISTICS:\n")
        f.write(f"Mean: {np.mean(episode_payoffs):.4f}\n")
        f.write(f"Standard Deviation: {np.std(episode_payoffs):.4f}\n")
        f.write(f"Minimum: {np.min(episode_payoffs):.4f}\n")
        f.write(f"Maximum: {np.max(episode_payoffs):.4f}\n")
        f.write(f"Range: {np.max(episode_payoffs) - np.min(episode_payoffs):.4f}\n")
        f.write(f"Coefficient of Variation: {np.std(episode_payoffs) / np.mean(episode_payoffs):.4f}\n\n")

        # Correlation
        correlation = np.corrcoef(episode_contributions, episode_payoffs)[0, 1]
        f.write(f"CORRELATION BETWEEN CONTRIBUTIONS AND PAYOFFS: {correlation:.4f}\n\n")

        # Episode-by-episode data
        f.write("EPISODE-BY-EPISODE DATA:\n")
        f.write("Episode\tContribution\tPayoff\n")
        for i, (contrib, payoff) in enumerate(zip(episode_contributions, episode_payoffs)):
            f.write(f"{i + 1}\t{contrib:.4f}\t\t{payoff:.4f}\n")

    print(f"Statistics saved to {stats_file}")