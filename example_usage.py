"""
Example Usage Script for Parallel Transformer Simulator
Demonstrates how to use the simulator programmatically without GUI
"""

import sys
import os

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import from test file to avoid tkinter dependency
from test_core_functionality import (
    TransformerData,
    TransformerLoadSharing,
    ODESolver
)
import numpy as np


class DynamicSimulation:
    """Dynamic simulation of transformer load transients"""

    def __init__(self, load_sharing):
        self.load_sharing = load_sharing
        self.time_constant_a = 0.5  # seconds
        self.time_constant_b = 0.3  # seconds

    def differential_equations(self, t, y):
        """
        Differential equations for transformer dynamics
        y[0] = Load A (kVA)
        y[1] = Load B (kVA)
        """
        # Target loads based on impedance
        target_load = self.target_load_profile(t)
        results = self.load_sharing.calculate_load_sharing(target_load, self.pf)

        target_a = results['transformer_a']['load_kva']
        target_b = results['transformer_b']['load_kva']

        # First-order dynamics with time constants
        dydt = [
            (target_a - y[0]) / self.time_constant_a,
            (target_b - y[1]) / self.time_constant_b
        ]

        return dydt

    def target_load_profile(self, t):
        """Load profile vs time"""
        # Step change at t=1s, ramp change at t=3s
        if t < 1.0:
            return self.initial_load
        elif t < 3.0:
            return self.step_load
        else:
            # Ramp
            ramp_rate = 20  # kVA/s
            return min(self.step_load + ramp_rate * (t - 3.0), self.max_load)

    def simulate(self, initial_load, step_load, max_load, pf, duration, dt, solver='rk45'):
        """Run dynamic simulation"""
        self.initial_load = initial_load
        self.step_load = step_load
        self.max_load = max_load
        self.pf = pf

        # Initial conditions
        results_0 = self.load_sharing.calculate_load_sharing(initial_load, pf)
        y0 = [
            results_0['transformer_a']['load_kva'],
            results_0['transformer_b']['load_kva']
        ]

        # Solve ODE
        if solver == 'euler':
            t, y = ODESolver.euler(self.differential_equations, y0, (0, duration), dt)
        else:  # rk45
            t, y = ODESolver.rk45(self.differential_equations, y0, (0, duration), dt)

        # Calculate additional parameters
        total_load = np.array([self.target_load_profile(ti) for ti in t])
        loading_a = (y[:, 0] / self.load_sharing.trans_a.rating_kva) * 100
        loading_b = (y[:, 1] / self.load_sharing.trans_b.rating_kva) * 100

        return {
            'time': t,
            'load_a': y[:, 0],
            'load_b': y[:, 1],
            'total_load': total_load,
            'loading_a_percent': loading_a,
            'loading_b_percent': loading_b
        }


def example_1_basic_load_sharing():
    """
    Example 1: Basic Load Sharing Problem

    Problem: Two transformers are connected in parallel to supply a common
    load of 125 kVA at 0.8 power-factor lagging.
    - Transformer A: 100 kVA, R=0.9%, X=10%
    - Transformer B: 50 kVA, R=1.0%, X=5%

    Question: How will the transformers share the load?
    """
    print("=" * 80)
    print("EXAMPLE 1: Basic Parallel Transformer Load Sharing")
    print("=" * 80)

    # Define transformers
    trans_a = TransformerData(
        rating_kva=100,
        resistance_percent=0.9,
        reactance_percent=10,
        name="Transformer A"
    )

    trans_b = TransformerData(
        rating_kva=50,
        resistance_percent=1.0,
        reactance_percent=5,
        name="Transformer B"
    )

    # Create load sharing calculator
    load_sharing = TransformerLoadSharing(trans_a, trans_b)

    # Calculate load distribution
    results = load_sharing.calculate_load_sharing(
        total_load_kva=125,
        power_factor=0.8
    )

    # Display results
    print("\nINPUT PARAMETERS:")
    print(f"  Total Load: {results['total_load_kva']} kVA")
    print(f"  Power Factor: {results['power_factor']} lagging")

    print("\nTRANSFORMER A (100 kVA):")
    ta = results['transformer_a']
    print(f"  Impedance: {ta['impedance_pu']:.6f} p.u.")
    print(f"  |Z|: {ta['impedance_mag']:.6f} p.u.")
    print(f"  ∠Z: {ta['impedance_angle']:.2f}°")
    print(f"  Load: {ta['load_kva']:.2f} kVA")
    print(f"  Real Power: {ta['load_kw']:.2f} kW")
    print(f"  Reactive Power: {ta['load_kvar']:.2f} kVAR")
    print(f"  Loading: {ta['loading_percent']:.2f}%")
    if ta['loading_percent'] > 100:
        print("  ⚠️  WARNING: OVERLOADED!")

    print("\nTRANSFORMER B (50 kVA):")
    tb = results['transformer_b']
    print(f"  Impedance: {tb['impedance_pu']:.6f} p.u.")
    print(f"  |Z|: {tb['impedance_mag']:.6f} p.u.")
    print(f"  ∠Z: {tb['impedance_angle']:.2f}°")
    print(f"  Load: {tb['load_kva']:.2f} kVA")
    print(f"  Real Power: {tb['load_kw']:.2f} kW")
    print(f"  Reactive Power: {tb['load_kvar']:.2f} kVAR")
    print(f"  Loading: {tb['loading_percent']:.2f}%")
    if tb['loading_percent'] > 100:
        print("  ⚠️  WARNING: OVERLOADED!")

    print("\nSUMMARY:")
    total_supplied = ta['load_kva'] + tb['load_kva']
    print(f"  Total supplied: {total_supplied:.2f} kVA")
    print(f"  Verification: {abs(total_supplied - 125):.6f} kVA error")
    print(f"  Load ratio (A:B): {ta['load_kva']/tb['load_kva']:.3f}:1")

    print("\nINTERPRETATION:")
    print("  The transformers share the load based on their impedance.")
    print("  Lower impedance → Higher load share")
    if tb['loading_percent'] > 100:
        print("  ⚠️  Transformer B is overloaded (>100% rating)")
        print("  Consider using a larger transformer or reducing the load.")

    return results


def example_2_dynamic_simulation():
    """
    Example 2: Dynamic Simulation

    Simulates transient response when load changes
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Dynamic Simulation of Load Changes")
    print("=" * 80)

    # Define transformers
    trans_a = TransformerData(100, 0.9, 10, "Transformer A")
    trans_b = TransformerData(50, 1.0, 5, "Transformer B")

    # Setup simulation
    load_sharing = TransformerLoadSharing(trans_a, trans_b)
    dynamic_sim = DynamicSimulation(load_sharing)

    print("\nSIMULATION PARAMETERS:")
    print("  Initial Load: 75 kVA")
    print("  Step Load: 125 kVA at t=1s")
    print("  Ramp Load: 125→150 kVA starting at t=3s")
    print("  Power Factor: 0.8")
    print("  Duration: 5 seconds")
    print("  Solver: RK45 (4th order Runge-Kutta)")

    # Run simulation
    print("\nRunning simulation...")
    results = dynamic_sim.simulate(
        initial_load=75,
        step_load=125,
        max_load=150,
        pf=0.8,
        duration=5.0,
        dt=0.01,
        solver='rk45'
    )

    print("  ✓ Simulation complete")
    print(f"  Time points: {len(results['time'])}")

    print("\nTRANSFORMER A RESPONSE:")
    print(f"  Initial load: {results['load_a'][0]:.2f} kVA")
    print(f"  After step (t=1s): {results['load_a'][100]:.2f} kVA")
    print(f"  Final load: {results['load_a'][-1]:.2f} kVA")
    print(f"  Peak load: {np.max(results['load_a']):.2f} kVA")
    print(f"  Peak loading: {np.max(results['loading_a_percent']):.2f}%")

    print("\nTRANSFORMER B RESPONSE:")
    print(f"  Initial load: {results['load_b'][0]:.2f} kVA")
    print(f"  After step (t=1s): {results['load_b'][100]:.2f} kVA")
    print(f"  Final load: {results['load_b'][-1]:.2f} kVA")
    print(f"  Peak load: {np.max(results['load_b']):.2f} kVA")
    print(f"  Peak loading: {np.max(results['loading_b_percent']):.2f}%")

    print("\nTRANSIENT BEHAVIOR:")
    print("  The transformers respond to load changes with first-order dynamics.")
    print("  Time constants represent thermal and electrical inertia.")

    if np.max(results['loading_a_percent']) > 100 or np.max(results['loading_b_percent']) > 100:
        print("  ⚠️  WARNING: Overloading detected during transient!")

    return results


def example_3_multiple_scenarios():
    """
    Example 3: Compare Different Load Scenarios
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Multiple Load Scenarios Comparison")
    print("=" * 80)

    # Define transformers
    trans_a = TransformerData(100, 0.9, 10, "Transformer A")
    trans_b = TransformerData(50, 1.0, 5, "Transformer B")

    load_sharing = TransformerLoadSharing(trans_a, trans_b)

    # Test different loads
    loads = [50, 100, 125, 150]
    pf = 0.8

    print("\nLOAD SHARING AT DIFFERENT LOAD LEVELS:")
    print(f"Power Factor: {pf}")
    print("\n" + "-" * 80)
    print(f"{'Load':<10} {'Trans A':<15} {'Trans B':<15} {'Loading A':<15} {'Loading B':<15}")
    print(f"{'(kVA)':<10} {'(kVA)':<15} {'(kVA)':<15} {'(%)':<15} {'(%)':<15}")
    print("-" * 80)

    for load in loads:
        results = load_sharing.calculate_load_sharing(load, pf)
        ta = results['transformer_a']
        tb = results['transformer_b']

        status = ""
        if ta['loading_percent'] > 100 or tb['loading_percent'] > 100:
            status = " ⚠️"

        print(f"{load:<10.1f} {ta['load_kva']:<15.2f} {tb['load_kva']:<15.2f} "
              f"{ta['loading_percent']:<15.2f} {tb['loading_percent']:<15.2f}{status}")

    print("-" * 80)
    print("\nOBSERVATIONS:")
    print("  1. Load sharing ratio remains constant regardless of total load")
    print("  2. Both transformers reach their limits at approximately the same load level")
    print("  3. The 50 kVA transformer (B) limits the total capacity")


def example_4_ode_solver_comparison():
    """
    Example 4: Compare ODE Solvers
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 4: ODE Solver Comparison")
    print("=" * 80)

    # Define a simple test ODE: dy/dt = -y, y(0) = 1
    # Analytical solution: y(t) = e^(-t)
    def test_ode(t, y):
        return [-y[0]]

    y0 = [1.0]
    t_span = (0, 5)

    print("\nTest ODE: dy/dt = -y, y(0) = 1")
    print("Analytical solution: y(t) = e^(-t)")

    print("\n" + "-" * 80)
    print(f"{'Solver':<15} {'Time Step':<15} {'Final Value':<15} {'Error':<15} {'Time':<10}")
    print("-" * 80)

    import time

    for dt in [0.1, 0.05, 0.01]:
        # Euler
        start = time.time()
        t_euler, y_euler = ODESolver.euler(test_ode, y0, t_span, dt)
        time_euler = (time.time() - start) * 1000  # ms
        error_euler = abs(y_euler[-1][0] - np.exp(-t_euler[-1]))

        print(f"{'Euler':<15} {dt:<15.3f} {y_euler[-1][0]:<15.6f} {error_euler:<15.6f} {time_euler:<10.2f}ms")

        # RK45
        start = time.time()
        t_rk45, y_rk45 = ODESolver.rk45(test_ode, y0, t_span, dt)
        time_rk45 = (time.time() - start) * 1000  # ms
        error_rk45 = abs(y_rk45[-1][0] - np.exp(-t_rk45[-1]))

        print(f"{'RK45':<15} {dt:<15.3f} {y_rk45[-1][0]:<15.6f} {error_rk45:<15.6f} {time_rk45:<10.2f}ms")
        print()

    analytical = np.exp(-5.0)
    print(f"{'Analytical':<15} {'-':<15} {analytical:<15.6f} {0:<15.6f} {'-':<10}")
    print("-" * 80)

    print("\nCONCLUSIONS:")
    print("  1. RK45 is significantly more accurate than Euler")
    print("  2. Smaller time steps improve accuracy for both methods")
    print("  3. RK45 is recommended for dynamic simulations")


def main():
    """Run all examples"""
    print("\n" + "=" * 80)
    print("PARALLEL TRANSFORMER SIMULATOR - USAGE EXAMPLES")
    print("=" * 80)

    try:
        # Example 1: Basic load sharing
        example_1_basic_load_sharing()

        # Example 2: Dynamic simulation
        example_2_dynamic_simulation()

        # Example 3: Multiple scenarios
        example_3_multiple_scenarios()

        # Example 4: ODE solver comparison
        example_4_ode_solver_comparison()

        print("\n" + "=" * 80)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("=" * 80)

        print("\nNEXT STEPS:")
        print("  1. Run the GUI application: python3 parallel_transformer_simulator.py")
        print("  2. Experiment with different transformer parameters")
        print("  3. Try different load scenarios")
        print("  4. Use dynamic simulation to analyze transient behavior")
        print("\nFor GUI usage, ensure Tkinter is installed:")
        print("  Ubuntu/Debian: sudo apt-get install python3-tk")
        print("\n")

    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
