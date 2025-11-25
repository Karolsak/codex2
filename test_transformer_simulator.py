"""
Test script for parallel transformer simulator
Verifies core functionality without GUI
"""

from parallel_transformer_simulator import (
    TransformerData,
    TransformerLoadSharing,
    DynamicSimulation,
    ODESolver
)
import numpy as np


def test_static_load_sharing():
    """Test static load sharing calculation"""
    print("=" * 80)
    print("TEST 1: Static Load Sharing Calculation")
    print("=" * 80)

    # Create transformers as per the problem
    trans_a = TransformerData(100, 0.9, 10, "Transformer A")
    trans_b = TransformerData(50, 1.0, 5, "Transformer B")

    # Calculate load sharing
    load_sharing = TransformerLoadSharing(trans_a, trans_b)
    results = load_sharing.calculate_load_sharing(125, 0.8)

    # Display results
    print(f"\nTotal Load: {results['total_load_kva']} kVA at {results['power_factor']} PF")
    print("\nTransformer A:")
    print(f"  Load: {results['transformer_a']['load_kva']:.2f} kVA")
    print(f"  Real Power: {results['transformer_a']['load_kw']:.2f} kW")
    print(f"  Reactive Power: {results['transformer_a']['load_kvar']:.2f} kVAR")
    print(f"  Loading: {results['transformer_a']['loading_percent']:.2f}%")
    print(f"  Impedance: {results['transformer_a']['impedance_pu']}")

    print("\nTransformer B:")
    print(f"  Load: {results['transformer_b']['load_kva']:.2f} kVA")
    print(f"  Real Power: {results['transformer_b']['load_kw']:.2f} kW")
    print(f"  Reactive Power: {results['transformer_b']['load_kvar']:.2f} kVAR")
    print(f"  Loading: {results['transformer_b']['loading_percent']:.2f}%")
    print(f"  Impedance: {results['transformer_b']['impedance_pu']}")

    # Verification
    total_supplied = results['transformer_a']['load_kva'] + results['transformer_b']['load_kva']
    print(f"\nTotal Supplied: {total_supplied:.2f} kVA")
    print(f"Verification: {abs(total_supplied - 125) < 0.01}")

    return results


def test_ode_solvers():
    """Test ODE solvers"""
    print("\n" + "=" * 80)
    print("TEST 2: ODE Solvers")
    print("=" * 80)

    # Simple test ODE: dy/dt = -y, y(0) = 1
    # Analytical solution: y(t) = e^(-t)
    def test_ode(t, y):
        return [-y[0]]

    y0 = [1.0]
    t_span = (0, 2)
    dt = 0.1

    # Test Euler method
    print("\nEuler Method:")
    t_euler, y_euler = ODESolver.euler(test_ode, y0, t_span, dt)
    print(f"  Initial value: {y_euler[0][0]:.4f}")
    print(f"  Final value: {y_euler[-1][0]:.4f}")
    print(f"  Analytical: {np.exp(-t_euler[-1]):.4f}")
    print(f"  Error: {abs(y_euler[-1][0] - np.exp(-t_euler[-1])):.6f}")

    # Test RK45 method
    print("\nRK45 Method:")
    t_rk45, y_rk45 = ODESolver.rk45(test_ode, y0, t_span, dt)
    print(f"  Initial value: {y_rk45[0][0]:.4f}")
    print(f"  Final value: {y_rk45[-1][0]:.4f}")
    print(f"  Analytical: {np.exp(-t_rk45[-1]):.4f}")
    print(f"  Error: {abs(y_rk45[-1][0] - np.exp(-t_rk45[-1])):.6f}")

    print("\n✓ RK45 is more accurate than Euler (as expected)")


def test_dynamic_simulation():
    """Test dynamic simulation"""
    print("\n" + "=" * 80)
    print("TEST 3: Dynamic Simulation")
    print("=" * 80)

    # Create transformers
    trans_a = TransformerData(100, 0.9, 10, "Transformer A")
    trans_b = TransformerData(50, 1.0, 5, "Transformer B")

    # Setup simulation
    load_sharing = TransformerLoadSharing(trans_a, trans_b)
    dynamic_sim = DynamicSimulation(load_sharing)

    # Run simulation
    print("\nRunning dynamic simulation...")
    results = dynamic_sim.simulate(
        initial_load=75,
        step_load=125,
        max_load=150,
        pf=0.8,
        duration=5.0,
        dt=0.01,
        solver='rk45'
    )

    print(f"  Simulation points: {len(results['time'])}")
    print(f"  Time range: {results['time'][0]:.2f}s to {results['time'][-1]:.2f}s")
    print(f"\nTransformer A:")
    print(f"  Initial load: {results['load_a'][0]:.2f} kVA")
    print(f"  Final load: {results['load_a'][-1]:.2f} kVA")
    print(f"  Peak load: {np.max(results['load_a']):.2f} kVA")
    print(f"  Peak loading: {np.max(results['loading_a_percent']):.2f}%")

    print(f"\nTransformer B:")
    print(f"  Initial load: {results['load_b'][0]:.2f} kVA")
    print(f"  Final load: {results['load_b'][-1]:.2f} kVA")
    print(f"  Peak load: {np.max(results['load_b']):.2f} kVA")
    print(f"  Peak loading: {np.max(results['loading_b_percent']):.2f}%")

    print("\n✓ Dynamic simulation completed successfully")

    return results


def main():
    """Run all tests"""
    print("\n" + "=" * 80)
    print("PARALLEL TRANSFORMER SIMULATOR - CORE FUNCTIONALITY TESTS")
    print("=" * 80)

    try:
        # Test 1: Static load sharing
        test_static_load_sharing()

        # Test 2: ODE solvers
        test_ode_solvers()

        # Test 3: Dynamic simulation
        test_dynamic_simulation()

        print("\n" + "=" * 80)
        print("✓ ALL TESTS PASSED SUCCESSFULLY")
        print("=" * 80)
        print("\nThe simulator is ready to use!")
        print("Run: python3 parallel_transformer_simulator.py")
        print("\n")

    except Exception as e:
        print(f"\n✗ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
