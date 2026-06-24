"""
Analysis and visualization framework for Fermi rule parameter testing results.
Creates comprehensive plots and comparisons from CSV data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


class FermiAnalyzer:
    """Analyzes and visualizes Fermi rule parameter testing results."""

    def __init__(self, base_results_dir='parameter_tests_fermi'):
        self.base_results_dir = base_results_dir
        self.setup_plotting_style()

    def setup_plotting_style(self):
        """Set up consistent plotting style."""
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

    def analyze_single_parameter(self, param_name):
        """
        Analyze results for a single parameter test.

        Args:
            param_name (str): Name of parameter to analyze
        """
        param_dir = os.path.join(self.base_results_dir, f"{param_name}_test")

        if not os.path.exists(param_dir):
            print(f"Directory not found: {param_dir}")
            return

        print(f"Analyzing {param_name} parameter...")

        # Load summary data
        summary_file = os.path.join(param_dir, f"{param_name}_summary.csv")
        summary_df = pd.read_csv(summary_file)

        # Load detailed CSV files
        csv_files = glob.glob(os.path.join(param_dir, f"{param_name}_*.csv"))
        csv_files = [f for f in csv_files if 'summary' not in f]

        detailed_data = {}
        for csv_file in csv_files:
            param_value = os.path.basename(csv_file).replace(f"{param_name}_", "").replace(".csv", "")
            detailed_data[float(param_value)] = pd.read_csv(csv_file)

        # Create visualizations
        self._plot_parameter_summary(summary_df, param_name, param_dir)
        self._plot_learning_curves_comparison(detailed_data, param_name, param_dir)
        self._plot_parameter_heatmap(detailed_data, param_name, param_dir)
        self._plot_final_values_analysis(summary_df, param_name, param_dir)
        self._plot_fermi_specific_analysis(summary_df, detailed_data, param_name, param_dir)
        self._create_interactive_plots(detailed_data, param_name, param_dir)

        # Statistical analysis
        self._statistical_analysis(summary_df, param_name, param_dir)

        print(f"Analysis complete for {param_name}. Results saved in {param_dir}")

    def _plot_parameter_summary(self, summary_df, param_name, output_dir):
        """Plot summary statistics for parameter values."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        param_col = f"{param_name}_value"

        # Plot 1: Final contributions vs parameter value
        ax1.plot(summary_df[param_col], summary_df['final_avg_contribution'], 'bo-', markersize=8, linewidth=2)
        ax1.set_xlabel(f'{param_name.title()} Value')
        ax1.set_ylabel('Final Average Contribution')
        ax1.set_title(f'Final Contribution vs {param_name.title()}')
        ax1.grid(True, alpha=0.3)

        if param_name == 'multiplier':
            # Add vertical line at r=1 (Nash equilibrium boundary)
            ax1.axvline(x=1, color='red', linestyle='--', alpha=0.5, label='r=1 (Nash boundary)')
            ax1.legend()

        # Plot 2: Final payoffs vs parameter value
        ax2.plot(summary_df[param_col], summary_df['final_avg_payoff'], 'go-', markersize=8, linewidth=2)
        ax2.set_xlabel(f'{param_name.title()} Value')
        ax2.set_ylabel('Final Average Payoff')
        ax2.set_title(f'Final Payoff vs {param_name.title()}')
        ax2.grid(True, alpha=0.3)

        # Plot 3: Convergence indicator vs parameter value
        if 'converged' in summary_df.columns:
            converged_values = summary_df[summary_df['converged'] == True][param_col]
            non_converged_values = summary_df[summary_df['converged'] == False][param_col]

            ax3.scatter(converged_values, [1]*len(converged_values), color='green', s=100, label='Converged')
            ax3.scatter(non_converged_values, [0]*len(non_converged_values), color='red', s=100, label='Not Converged')
            ax3.set_xlabel(f'{param_name.title()} Value')
            ax3.set_ylabel('Convergence Status')
            ax3.set_title(f'Convergence vs {param_name.title()}')
            ax3.set_ylim(-0.5, 1.5)
            ax3.set_yticks([0, 1])
            ax3.set_yticklabels(['Not Converged', 'Converged'])
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            # Alternative: Contribution variance vs parameter value
            ax3.plot(summary_df[param_col], summary_df['episode_contribution_std'], 'ro-', markersize=8, linewidth=2)
            ax3.set_xlabel(f'{param_name.title()} Value')
            ax3.set_ylabel('Contribution Std Dev Across Episodes')
            ax3.set_title(f'Contribution Stability vs {param_name.title()}')
            ax3.grid(True, alpha=0.3)

        # Plot 4: Efficiency (contribution vs payoff)
        scatter = ax4.scatter(summary_df['final_avg_contribution'], summary_df['final_avg_payoff'],
                              c=summary_df[param_col], s=100, cmap='viridis', alpha=0.7)
        ax4.set_xlabel('Final Average Contribution')
        ax4.set_ylabel('Final Average Payoff')
        ax4.set_title('Efficiency Frontier')
        plt.colorbar(scatter, ax=ax4, label=f'{param_name.title()} Value')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{param_name}_summary_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_fermi_specific_analysis(self, summary_df, detailed_data, param_name, output_dir):
        """Create Fermi rule specific analysis plots."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        param_col = f"{param_name}_value"

        # Plot 1: Phase diagram (r vs contribution for beta parameter)
        if param_name == 'beta':
            # Create phase diagram showing how different beta values affect cooperation
            r_values = []
            contributions = []
            beta_values = []

            # Would need to load multiplier test results for complete phase diagram
            # For now, show contribution levels for different beta values
            ax1.plot(summary_df[param_col], summary_df['final_avg_contribution'], 'b-', linewidth=2)
            ax1.set_xlabel('Beta (Selection Intensity)')
            ax1.set_ylabel('Final Average Contribution')
            ax1.set_title('Effect of Selection Intensity on Cooperation')
            ax1.set_xscale('log')
            ax1.grid(True, alpha=0.3)

        elif param_name == 'multiplier':
            # Show theoretical predictions vs actual results
            r_values = summary_df[param_col].values
            actual_contributions = summary_df['final_avg_contribution'].values

            # Theoretical prediction for full defection when r < 1
            theoretical = np.where(r_values < 1, 0, np.minimum(1, (r_values - 1) / 2))

            ax1.plot(r_values, actual_contributions, 'bo-', label='Actual', markersize=8)
            ax1.plot(r_values, theoretical, 'r--', label='Theoretical (simplified)', linewidth=2)
            ax1.set_xlabel('r (Multiplier)')
            ax1.set_ylabel('Average Contribution')
            ax1.set_title('Actual vs Theoretical Predictions')
            ax1.axvline(x=1, color='gray', linestyle=':', alpha=0.5, label='r=1')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # Plot 2: Convergence time analysis
        convergence_times = []
        for param_value, data in detailed_data.items():
            # Find convergence time (when std becomes small)
            contribution_std = data.groupby('step')['avg_contribution_across_episodes'].std()
            converged_step = None

            for step in range(len(contribution_std)):
                if contribution_std.iloc[step] < 0.01:  # Convergence threshold
                    converged_step = step
                    break

            convergence_times.append({
                param_col: param_value,
                'convergence_time': converged_step if converged_step else len(data)
            })

        conv_df = pd.DataFrame(convergence_times)
        ax2.plot(conv_df[param_col], conv_df['convergence_time'], 'go-', markersize=8, linewidth=2)
        ax2.set_xlabel(f'{param_name.title()} Value')
        ax2.set_ylabel('Steps to Convergence')
        ax2.set_title('Convergence Speed Analysis')
        ax2.grid(True, alpha=0.3)

        # Plot 3: Distribution of final contributions
        param_values = sorted(detailed_data.keys())
        final_distributions = []

        for param_value in param_values[:8]:  # Limit to 8 for visibility
            data = detailed_data[param_value]
            # Get final step contributions from all episodes
            final_step = data[data['step'] == data['step'].max()]
            episode_cols = [col for col in data.columns if col.startswith('episode_') and col.endswith('_contribution')]

            if episode_cols:
                final_contribs = final_step[episode_cols].values.flatten()
                final_distributions.append(final_contribs)

        if final_distributions:
            ax3.violinplot(final_distributions, positions=range(len(final_distributions)),
                          showmeans=True, showmedians=True)
            ax3.set_xlabel(f'{param_name.title()} Value')
            ax3.set_ylabel('Final Contribution Distribution')
            ax3.set_title('Distribution of Final Contributions')
            ax3.set_xticks(range(len(final_distributions)))
            ax3.set_xticklabels([f'{v:.2f}' for v in param_values[:len(final_distributions)]])
            ax3.grid(True, alpha=0.3)

        # Plot 4: Strategy dynamics - proportion of cooperators/defectors over time
        if param_name == 'multiplier':
            # Show evolution of cooperation levels
            selected_r_values = [0, 0.75, 1.5, 2.5] if 0 in detailed_data else [0.5, 1.25, 2, 3]
            colors = plt.cm.viridis(np.linspace(0, 1, len(selected_r_values)))

            for i, r_val in enumerate(selected_r_values):
                if r_val in detailed_data:
                    data = detailed_data[r_val]
                    steps = data['step'].unique()
                    avg_contributions = data.groupby('step')['avg_contribution_across_episodes'].mean()

                    ax4.plot(steps, avg_contributions, color=colors[i],
                            linewidth=2, label=f'r={r_val}', alpha=0.8)

            ax4.set_xlabel('Step')
            ax4.set_ylabel('Average Contribution')
            ax4.set_title('Evolution of Cooperation for Different r Values')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{param_name}_fermi_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_learning_curves_comparison(self, detailed_data, param_name, output_dir):
        """Plot evolution curves for different parameter values."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        colors = plt.cm.viridis(np.linspace(0, 1, len(detailed_data)))

        for i, (param_value, data) in enumerate(sorted(detailed_data.items())):
            steps = data['step']
            contributions = data['avg_contribution_across_episodes']
            payoffs = data['avg_payoff_across_episodes']

            # Plot contributions
            ax1.plot(steps, contributions, color=colors[i], linewidth=2,
                     label=f'{param_name}={param_value}', alpha=0.8)

            # Plot payoffs
            ax2.plot(steps, payoffs, color=colors[i], linewidth=2,
                     label=f'{param_name}={param_value}', alpha=0.8)

        ax1.set_xlabel('Step')
        ax1.set_ylabel('Average Contribution')
        ax1.set_title(f'Evolution Curves: Contributions ({param_name.title()} Comparison)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel('Step')
        ax2.set_ylabel('Average Payoff')
        ax2.set_title(f'Evolution Curves: Payoffs ({param_name.title()} Comparison)')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{param_name}_evolution_curves_comparison.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_parameter_heatmap(self, detailed_data, param_name, output_dir):
        """Create heatmap showing parameter effects over time."""
        # Prepare data for heatmap
        param_values = sorted(detailed_data.keys())
        max_steps = max(len(data) for data in detailed_data.values())

        # Contribution heatmap
        contrib_matrix = np.zeros((len(param_values), max_steps))
        payoff_matrix = np.zeros((len(param_values), max_steps))

        for i, param_value in enumerate(param_values):
            data = detailed_data[param_value]
            steps = len(data)
            contrib_matrix[i, :steps] = data['avg_contribution_across_episodes']
            payoff_matrix[i, :steps] = data['avg_payoff_across_episodes']

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

        # Contribution heatmap
        im1 = ax1.imshow(contrib_matrix, aspect='auto', cmap='viridis', interpolation='bilinear')
        ax1.set_ylabel(f'{param_name.title()} Value')
        ax1.set_xlabel('Step')
        ax1.set_title(f'Contribution Evolution Heatmap ({param_name.title()})')
        ax1.set_yticks(range(len(param_values)))
        ax1.set_yticklabels([f'{v:.2f}' for v in param_values])
        plt.colorbar(im1, ax=ax1, label='Average Contribution')

        # Payoff heatmap
        im2 = ax2.imshow(payoff_matrix, aspect='auto', cmap='plasma', interpolation='bilinear')
        ax2.set_ylabel(f'{param_name.title()} Value')
        ax2.set_xlabel('Step')
        ax2.set_title(f'Payoff Evolution Heatmap ({param_name.title()})')
        ax2.set_yticks(range(len(param_values)))
        ax2.set_yticklabels([f'{v:.2f}' for v in param_values])
        plt.colorbar(im2, ax=ax2, label='Average Payoff')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{param_name}_evolution_heatmap.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_final_values_analysis(self, summary_df, param_name, output_dir):
        """Detailed analysis of final values."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        param_col = f"{param_name}_value"

        # Find optimal values
        best_contrib_idx = summary_df['final_avg_contribution'].idxmax()
        best_payoff_idx = summary_df['final_avg_payoff'].idxmax()
        most_stable_idx = summary_df['episode_contribution_std'].idxmin()

        # Plot 1: Bar chart of final contributions
        bars1 = ax1.bar(summary_df[param_col], summary_df['final_avg_contribution'], alpha=0.7)
        bars1[best_contrib_idx].set_color('red')
        ax1.set_xlabel(f'{param_name.title()} Value')
        ax1.set_ylabel('Final Average Contribution')
        ax1.set_title('Final Contributions by Parameter Value')
        ax1.axhline(y=summary_df['final_avg_contribution'].mean(), color='black',
                    linestyle='--', alpha=0.5, label='Mean')

        if param_name == 'multiplier':
            ax1.axvline(x=1, color='red', linestyle=':', alpha=0.5, label='r=1')
        ax1.legend()

        # Plot 2: Bar chart of final payoffs
        bars2 = ax2.bar(summary_df[param_col], summary_df['final_avg_payoff'], alpha=0.7, color='green')
        bars2[best_payoff_idx].set_color('red')
        ax2.set_xlabel(f'{param_name.title()} Value')
        ax2.set_ylabel('Final Average Payoff')
        ax2.set_title('Final Payoffs by Parameter Value')
        ax2.axhline(y=summary_df['final_avg_payoff'].mean(), color='black',
                    linestyle='--', alpha=0.5, label='Mean')
        ax2.legend()

        # Plot 3: Stability analysis
        bars3 = ax3.bar(summary_df[param_col], summary_df['episode_contribution_std'], alpha=0.7, color='orange')
        bars3[most_stable_idx].set_color('blue')
        ax3.set_xlabel(f'{param_name.title()} Value')
        ax3.set_ylabel('Contribution Std Dev')
        ax3.set_title('Stability Analysis (Lower = More Stable)')

        # Plot 4: Phase transition analysis (especially for multiplier)
        if param_name == 'multiplier':
            # Show sharp transition around r=1
            ax4.plot(summary_df[param_col], summary_df['final_avg_contribution'], 'bo-', markersize=10, linewidth=3)
            ax4.axvline(x=1, color='red', linestyle='--', linewidth=2, label='Critical Point (r=1)')
            ax4.set_xlabel('r (Multiplier)')
            ax4.set_ylabel('Final Average Contribution')
            ax4.set_title('Phase Transition in Cooperation')
            ax4.grid(True, alpha=0.3)
            ax4.legend()

            # Add shaded regions
            ax4.axvspan(0, 1, alpha=0.2, color='red', label='Defection Dominant')
            ax4.axvspan(1, 3, alpha=0.2, color='green', label='Cooperation Possible')
        else:
            # For beta, show effect on convergence
            if 'convergence_std' in summary_df.columns:
                ax4.plot(summary_df[param_col], summary_df['convergence_std'], 'purple', linewidth=2, marker='o')
                ax4.set_xlabel(f'{param_name.title()} Value')
                ax4.set_ylabel('Convergence Std Dev')
                ax4.set_title('Effect on Convergence Quality')
                ax4.grid(True, alpha=0.3)
                if param_name == 'beta':
                    ax4.set_xscale('log')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{param_name}_final_values_analysis.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # Print optimal values
        print(f"\nOptimal values for {param_name}:")
        print(f"  Best contribution: {param_name}={summary_df.loc[best_contrib_idx, param_col]:.3f} "
              f"(contrib={summary_df.loc[best_contrib_idx, 'final_avg_contribution']:.4f})")
        print(f"  Best payoff: {param_name}={summary_df.loc[best_payoff_idx, param_col]:.3f} "
              f"(payoff={summary_df.loc[best_payoff_idx, 'final_avg_payoff']:.4f})")
        print(f"  Most stable: {param_name}={summary_df.loc[most_stable_idx, param_col]:.3f} "
              f"(std={summary_df.loc[most_stable_idx, 'episode_contribution_std']:.4f})")

    def _create_interactive_plots(self, detailed_data, param_name, output_dir):
        """Create interactive plots using Plotly."""
        # Prepare data
        all_data = []
        for param_value, data in detailed_data.items():
            for _, row in data.iterrows():
                all_data.append({
                    'step': row['step'],
                    'param_value': param_value,
                    'contribution': row['avg_contribution_across_episodes'],
                    'payoff': row['avg_payoff_across_episodes'],
                    'contrib_std': row['std_contribution_across_episodes'],
                    'payoff_std': row['std_payoff_across_episodes']
                })

        df = pd.DataFrame(all_data)

        # Create interactive evolution curves
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=[f'Contribution Evolution ({param_name.title()})',
                            f'Payoff Evolution ({param_name.title()})'],
            vertical_spacing=0.12
        )

        param_values = sorted(detailed_data.keys())
        colors = px.colors.qualitative.Set3[:len(param_values)]

        for i, param_value in enumerate(param_values):
            param_data = df[df['param_value'] == param_value]

            # Contribution curve with confidence band
            fig.add_trace(
                go.Scatter(x=param_data['step'], y=param_data['contribution'],
                           mode='lines', name=f'{param_name}={param_value}',
                           line=dict(color=colors[i % len(colors)], width=2),
                           hovertemplate=f'{param_name}={param_value}<br>Step: %{{x}}<br>Contribution: %{{y:.4f}}<extra></extra>'),
                row=1, col=1
            )

            # Payoff curve
            fig.add_trace(
                go.Scatter(x=param_data['step'], y=param_data['payoff'],
                           mode='lines', name=f'{param_name}={param_value}',
                           line=dict(color=colors[i % len(colors)], width=2),
                           showlegend=False,
                           hovertemplate=f'{param_name}={param_value}<br>Step: %{{x}}<br>Payoff: %{{y:.4f}}<extra></extra>'),
                row=2, col=1
            )

        fig.update_layout(height=800, title_text=f"Interactive Evolution Curves - {param_name.title()} Analysis")
        fig.update_xaxes(title_text="Step", row=2, col=1)
        fig.update_yaxes(title_text="Average Contribution", row=1, col=1)
        fig.update_yaxes(title_text="Average Payoff", row=2, col=1)

        # Save interactive plot
        fig.write_html(os.path.join(output_dir, f'{param_name}_interactive_curves.html'))

    def _statistical_analysis(self, summary_df, param_name, output_dir):
        """Perform statistical analysis on parameter effects."""
        param_col = f"{param_name}_value"

        # Correlation analysis
        contrib_corr = stats.pearsonr(summary_df[param_col], summary_df['final_avg_contribution'])
        payoff_corr = stats.pearsonr(summary_df[param_col], summary_df['final_avg_payoff'])
        stability_corr = stats.pearsonr(summary_df[param_col], summary_df['episode_contribution_std'])

        # Save statistical report
        report_file = os.path.join(output_dir, f'{param_name}_statistical_report.txt')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(f"STATISTICAL ANALYSIS REPORT - {param_name.upper()} (FERMI RULE)\n")
            f.write("=" * 60 + "\n\n")

            f.write("MODEL: Fermi Rule Strategy Update\n")
            f.write("P(i<-j) = 1 / (1 + exp[-beta(pi_j - pi_i)])\n\n")

            f.write("CORRELATION ANALYSIS:\n")
            f.write(f"  {param_name} vs Final Contribution:\n")
            f.write(f"    Pearson r = {contrib_corr[0]:.4f}, p-value = {contrib_corr[1]:.6f}\n")
            f.write(f"  {param_name} vs Final Payoff:\n")
            f.write(f"    Pearson r = {payoff_corr[0]:.4f}, p-value = {payoff_corr[1]:.6f}\n")
            f.write(f"  {param_name} vs Stability (std dev):\n")
            f.write(f"    Pearson r = {stability_corr[0]:.4f}, p-value = {stability_corr[1]:.6f}\n\n")

            f.write("DESCRIPTIVE STATISTICS:\n")
            f.write(f"  Parameter range: {summary_df[param_col].min():.3f} - {summary_df[param_col].max():.3f}\n")
            f.write(f"  Contribution range: {summary_df['final_avg_contribution'].min():.4f} - {summary_df['final_avg_contribution'].max():.4f}\n")
            f.write(f"  Payoff range: {summary_df['final_avg_payoff'].min():.4f} - {summary_df['final_avg_payoff'].max():.4f}\n")
            f.write(f"  Stability range: {summary_df['episode_contribution_std'].min():.4f} - {summary_df['episode_contribution_std'].max():.4f}\n\n")

            # Optimal parameter analysis
            best_contrib = summary_df.loc[summary_df['final_avg_contribution'].idxmax()]
            best_payoff = summary_df.loc[summary_df['final_avg_payoff'].idxmax()]
            most_stable = summary_df.loc[summary_df['episode_contribution_std'].idxmin()]

            f.write("OPTIMAL PARAMETER VALUES:\n")
            f.write(f"  For highest contribution: {param_name} = {best_contrib[param_col]:.3f}\n")
            f.write(f"  For highest payoff: {param_name} = {best_payoff[param_col]:.3f}\n")
            f.write(f"  For highest stability: {param_name} = {most_stable[param_col]:.3f}\n\n")

            if param_name == 'multiplier':
                f.write("PHASE TRANSITION ANALYSIS:\n")
                # Find transition point
                transition_idx = None
                for i in range(len(summary_df) - 1):
                    if summary_df.iloc[i]['final_avg_contribution'] < 0.1 and summary_df.iloc[i+1]['final_avg_contribution'] > 0.1:
                        transition_idx = i
                        break

                if transition_idx is not None:
                    f.write(f"  Phase transition occurs between r = {summary_df.iloc[transition_idx][param_col]:.3f} and r = {summary_df.iloc[transition_idx+1][param_col]:.3f}\n")
                f.write("  Critical value (theoretical): r = 1.0\n")

            elif param_name == 'beta':
                f.write("SELECTION INTENSITY ANALYSIS:\n")
                f.write("  Low beta (< 1): More random strategy adoption\n")
                f.write("  High beta (> 10): Nearly deterministic best-response\n")
                f.write(f"  Optimal beta for cooperation: {best_contrib[param_col]:.3f}\n")

        print(f"Statistical report saved: {param_name}_statistical_report.txt")

    def compare_all_parameters(self):
        """Create cross-parameter comparison analysis."""
        param_dirs = [d for d in os.listdir(self.base_results_dir)
                      if os.path.isdir(os.path.join(self.base_results_dir, d)) and d.endswith('_test')]

        comparison_data = {}

        for param_dir in param_dirs:
            param_name = param_dir.replace('_test', '')
            summary_file = os.path.join(self.base_results_dir, param_dir, f"{param_name}_summary.csv")

            if os.path.exists(summary_file):
                comparison_data[param_name] = pd.read_csv(summary_file)

        if not comparison_data:
            print("No parameter test results found for comparison.")
            return

        # Create cross-parameter comparison plots
        self._plot_parameter_comparison(comparison_data)

        print("Cross-parameter comparison completed.")

    def _plot_parameter_comparison(self, comparison_data):
        """Plot comparison across all tested parameters."""
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        axes = axes.flatten()

        param_names = list(comparison_data.keys())

        for i, (param_name, data) in enumerate(comparison_data.items()):
            if i >= 4:  # Limit to 4 parameters for this plot
                break

            param_col = f"{param_name}_value"

            ax = axes[i]
            ax2 = ax.twinx()

            # Plot contribution and payoff on same axis
            line1 = ax.plot(data[param_col], data['final_avg_contribution'], 'bo-',
                            label='Contribution', markersize=6)
            line2 = ax2.plot(data[param_col], data['final_avg_payoff'], 'ro-',
                             label='Payoff', markersize=6)

            ax.set_xlabel(f'{param_name.title()} Value')
            ax.set_ylabel('Final Contribution', color='blue')
            ax2.set_ylabel('Final Payoff', color='red')
            ax.set_title(f'{param_name.title()} Effects (Fermi Rule)')

            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax.legend(lines, labels, loc='upper left')

            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.base_results_dir, 'fermi_parameter_comparison.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()


# Usage functions
def analyze_parameter_results(param_name):
    """Analyze results for a specific parameter."""
    analyzer = FermiAnalyzer()
    analyzer.analyze_single_parameter(param_name)


def analyze_all_parameters():
    """Analyze all parameter test results."""
    analyzer = FermiAnalyzer()

    # Find all parameter test directories
    param_dirs = [d for d in os.listdir(analyzer.base_results_dir)
                  if os.path.isdir(os.path.join(analyzer.base_results_dir, d)) and d.endswith('_test')]

    for param_dir in param_dirs:
        param_name = param_dir.replace('_test', '')
        analyzer.analyze_single_parameter(param_name)

    # Create cross-parameter comparison
    analyzer.compare_all_parameters()


if __name__ == "__main__":
    # Example usage
    analyze_all_parameters()