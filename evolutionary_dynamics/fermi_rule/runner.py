"""
Complete runner script for Fermi rule parameter testing and analysis.
Run this script to execute the full parameter testing pipeline.
"""

import os
import sys
from parameter_testing_framework import ParameterTester
from analysis_framework import analyze_parameter_results, analyze_all_parameters


def main():
    """Main execution function."""
    print("=" * 80)
    print("MULTI-AGENT PUBLIC GOODS GAME - FERMI RULE PARAMETER TESTING")
    print("=" * 80)

    # Initialize parameter tester
    tester = ParameterTester(base_output_dir='parameter_tests_fermi')

    # Step 1: Test individual parameters
    print("\nSTEP 1: INDIVIDUAL PARAMETER TESTING")
    print("-" * 50)

    # Test multiplier (r) parameter with specific values
    print("\n1. Testing MULTIPLIER (r) parameter...")
    print("   Values: [0, 0.5, 0.75, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3]")
    tester.run_single_parameter_test('multiplier')

    # Test beta (selection intensity) parameter
    print("\n2. Testing BETA (beta) parameter...")
    print("   Values: [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]")
    tester.run_single_parameter_test('beta')

    # Step 2: Test parameter combinations (optional)
    print("\nSTEP 2: PARAMETER COMBINATION TESTING (Optional)")
    print("-" * 60)

    run_combinations = input("Run parameter combination tests? This will test r x beta combinations (y/n): ").lower().strip()

    if run_combinations == 'y':
        print("\nTesting MULTIPLIER + BETA combination...")
        print("This will test all combinations of r and beta values (77 total combinations)")
        tester.run_multiple_parameter_test(['multiplier', 'beta'])

    # Step 3: Analysis and visualization
    print("\nSTEP 3: ANALYSIS AND VISUALIZATION")
    print("-" * 40)

    print("\nGenerating analysis reports and visualizations...")
    analyze_all_parameters()

    print("\n" + "=" * 80)
    print("FERMI RULE PARAMETER TESTING COMPLETED!")
    print("=" * 80)

    # Print summary of what was generated
    print("\nGENERATED OUTPUTS:")
    print("parameter_tests_fermi/")
    print("  |-- multiplier_test/")
    print("  |     |-- multiplier_0.csv")
    print("  |     |-- multiplier_0.5.csv")
    print("  |     |-- ... (CSV files for each r value)")
    print("  |     |-- multiplier_summary.csv")
    print("  |     |-- multiplier_summary_analysis.png")
    print("  |     |-- multiplier_evolution_curves_comparison.png")
    print("  |     |-- multiplier_evolution_heatmap.png")
    print("  |     |-- multiplier_final_values_analysis.png")
    print("  |     |-- multiplier_fermi_analysis.png")
    print("  |     |-- multiplier_interactive_curves.html")
    print("  |     |-- multiplier_statistical_report.txt")
    print("  |-- beta_test/")
    print("  |     |-- ... (similar files for beta)")
    print("  |-- multiplier_beta_combination_test/ (if selected)")
    print("  |-- fermi_parameter_comparison.png")

    print("\nKEY FINDINGS TO LOOK FOR:")
    print("1. Phase transition around r=1 in multiplier tests")
    print("2. Effect of beta on convergence speed and stability")
    print("3. Optimal parameter combinations for cooperation")
    print("4. Comparison with theoretical predictions")

    print("\nNEXT STEPS:")
    print("1. Check '*_fermi_analysis.png' for Fermi-specific insights")
    print("2. Review '*_statistical_report.txt' for phase transition analysis")
    print("3. Open HTML files for interactive exploration")
    print("4. Compare results with Q-learning approach")


def quick_test():
    """Quick test with just multiplier parameter for demonstration."""
    print("QUICK TEST: Testing only MULTIPLIER parameter with Fermi rule")
    print("-" * 50)

    tester = ParameterTester(base_output_dir='quick_test_fermi')

    # Test only multiplier with fewer values for speed
    # Override the parameter ranges for quick test
    tester.param_config.parameter_ranges['multiplier'] = [0, 1, 2, 3]

    tester.run_single_parameter_test('multiplier')

    # Analyze results
    from analysis_framework import FermiAnalyzer
    analyzer = FermiAnalyzer(base_results_dir='quick_test_fermi')
    analyzer.analyze_single_parameter('multiplier')

    print("\nQuick test completed! Check 'quick_test_fermi' folder.")


def theoretical_comparison():
    """Generate theoretical predictions for comparison."""
    print("THEORETICAL PREDICTIONS FOR FERMI RULE")
    print("-" * 40)

    import numpy as np
    import matplotlib.pyplot as plt

    # Theoretical predictions for different r values
    r_values = np.linspace(0, 3, 100)

    # For well-mixed population, equilibrium contribution depends on r
    # When r < 1: full defection is stable
    # When r > 1: mixed strategies possible

    theoretical_contrib = np.where(r_values < 1, 0, np.minimum(1, (r_values - 1) / 2))

    plt.figure(figsize=(10, 6))
    plt.plot(r_values, theoretical_contrib, 'r-', linewidth=2, label='Theoretical (well-mixed)')
    plt.axvline(x=1, color='black', linestyle='--', alpha=0.5, label='Critical point (r=1)')
    plt.xlabel('r (Multiplier)')
    plt.ylabel('Expected Contribution Level')
    plt.title('Theoretical Predictions for Public Goods Game')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('theoretical_predictions_fermi.png')
    plt.close()

    print("Theoretical predictions saved to 'theoretical_predictions_fermi.png'")
    print("\nKey theoretical insights:")
    print("- For r < 1: Defection dominates (contribution = 0)")
    print("- For r = 1: Critical transition point")
    print("- For r > 1: Cooperation becomes viable")
    print("- Spatial structure (von Neumann neighborhood) may enhance cooperation")


def custom_parameter_test():
    """Allow user to specify which parameters to test."""
    print("CUSTOM PARAMETER TESTING - FERMI RULE")
    print("-" * 40)

    available_params = ['multiplier', 'beta']

    print("Available parameters:")
    for i, param in enumerate(available_params, 1):
        print(f"  {i}. {param}")

    selected = input("\nEnter parameter numbers to test (e.g., '1' or '1,2'): ").strip()

    try:
        indices = [int(x.strip()) - 1 for x in selected.split(',')]
        params_to_test = [available_params[i] for i in indices if 0 <= i < len(available_params)]

        if not params_to_test:
            print("No valid parameters selected.")
            return

        print(f"\nTesting parameters: {params_to_test}")

        # Allow custom values
        tester = ParameterTester(base_output_dir='custom_test_fermi')

        for param in params_to_test:
            print(f"\nDefault values for {param}: {tester.param_config.parameter_ranges[param]}")
            use_custom = input("Use custom values? (y/n): ").lower().strip()

            if use_custom == 'y':
                custom_values = input("Enter values separated by commas: ").strip()
                try:
                    values = [float(x.strip()) for x in custom_values.split(',')]
                    tester.param_config.parameter_ranges[param] = values
                except ValueError:
                    print("Invalid values. Using defaults.")

        for param in params_to_test:
            print(f"\nTesting {param} with values: {tester.param_config.parameter_ranges[param]}")
            tester.run_single_parameter_test(param)

        # Analyze results
        from analysis_framework import FermiAnalyzer
        analyzer = FermiAnalyzer(base_results_dir='custom_test_fermi')
        for param in params_to_test:
            analyzer.analyze_single_parameter(param)

        print("\nCustom testing completed!")

    except ValueError:
        print("Invalid input format. Please use numbers separated by commas.")


if __name__ == "__main__":
    # Check command line arguments
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()

        if command == 'quick':
            quick_test()
        elif command == 'custom':
            custom_parameter_test()
        elif command == 'theory':
            theoretical_comparison()
        elif command == 'analyze':
            if len(sys.argv) > 2:
                from analysis_framework import FermiAnalyzer
                analyzer = FermiAnalyzer()
                analyzer.analyze_single_parameter(sys.argv[2])
            else:
                analyze_all_parameters()
        else:
            print("Unknown command. Available: quick, custom, theory, analyze")
    else:
        # Interactive menu
        print("SELECT TESTING MODE:")
        print("1. Full parameter testing (r and beta)")
        print("2. Quick test (multiplier only with 4 values)")
        print("3. Custom parameter selection")
        print("4. Generate theoretical predictions")
        print("5. Analysis only (if tests already completed)")

        choice = input("\nEnter choice (1-5): ").strip()

        if choice == '1':
            main()
        elif choice == '2':
            quick_test()
        elif choice == '3':
            custom_parameter_test()
        elif choice == '4':
            theoretical_comparison()
        elif choice == '5':
            analyze_all_parameters()
        else:
            print("Invalid choice. Please run again and select 1-5.")

# USAGE EXAMPLES:
# python runner.py              # Interactive menu
# python runner.py quick        # Quick test with multiplier only
# python runner.py custom       # Custom parameter selection
# python runner.py theory       # Generate theoretical predictions
# python runner.py analyze      # Analysis only
# python runner.py analyze multiplier  # Analyze specific parameter