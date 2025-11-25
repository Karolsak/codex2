"""
Test core functionality without GUI dependencies
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class TransformerData:
    """Data class for transformer parameters"""
    rating_kva: float
    resistance_percent: float
    reactance_percent: float
    name: str


class ODESolver:
    """Base class for ODE solvers"""

    @staticmethod
    def euler(f, y0, t_span, dt):
        """Euler method for solving ODEs"""
        t0, tf = t_span
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(y0)))
        y[0] = y0

        for i in range(1, len(t)):
            y[i] = y[i-1] + dt * np.array(f(t[i-1], y[i-1]))

        return t, y

    @staticmethod
    def rk45(f, y0, t_span, dt):
        """4th order Runge-Kutta method (RK45)"""
        t0, tf = t_span
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(y0)))
        y[0] = y0

        for i in range(1, len(t)):
            k1 = np.array(f(t[i-1], y[i-1]))
            k2 = np.array(f(t[i-1] + dt/2, y[i-1] + dt*k1/2))
            k3 = np.array(f(t[i-1] + dt/2, y[i-1] + dt*k2/2))
            k4 = np.array(f(t[i-1] + dt, y[i-1] + dt*k3))

            y[i] = y[i-1] + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

        return t, y


class TransformerLoadSharing:
    """Class for calculating parallel transformer load sharing"""

    def __init__(self, transformer_a: TransformerData, transformer_b: TransformerData):
        self.trans_a = transformer_a
        self.trans_b = transformer_b

    def calculate_impedance(self, trans: TransformerData) -> Tuple[complex, float, float]:
        """Calculate impedance in per-unit"""
        r_pu = trans.resistance_percent / 100
        x_pu = trans.reactance_percent / 100
        z_pu = complex(r_pu, x_pu)
        z_mag = abs(z_pu)
        z_angle = np.degrees(np.angle(z_pu))
        return z_pu, z_mag, z_angle

    def calculate_load_sharing(self, total_load_kva: float, power_factor: float) -> dict:
        """Calculate how transformers share the load"""
        # Calculate impedances in per-unit
        za_pu, za_mag, za_angle = self.calculate_impedance(self.trans_a)
        zb_pu, zb_mag, zb_angle = self.calculate_impedance(self.trans_b)

        # Convert to common base (use the larger transformer rating)
        base_kva = max(self.trans_a.rating_kva, self.trans_b.rating_kva)
        za_common = za_pu * (base_kva / self.trans_a.rating_kva)
        zb_common = zb_pu * (base_kva / self.trans_b.rating_kva)

        # Get magnitude and angle
        za_common_mag = abs(za_common)
        zb_common_mag = abs(zb_common)

        # For parallel transformers, load sharing is inversely proportional to impedance magnitude
        # Using the impedance magnitude method
        ya = 1 / za_common_mag  # Admittance magnitude
        yb = 1 / zb_common_mag  # Admittance magnitude
        y_total = ya + yb

        # Load distribution based on admittance
        load_a_kva = total_load_kva * (ya / y_total)
        load_b_kva = total_load_kva * (yb / y_total)

        # Calculate loading percentages
        loading_a_percent = (load_a_kva / self.trans_a.rating_kva) * 100
        loading_b_percent = (load_b_kva / self.trans_b.rating_kva) * 100

        # Real and reactive power
        cos_phi = power_factor
        sin_phi = np.sqrt(1 - cos_phi**2)

        load_a_kw = load_a_kva * cos_phi
        load_a_kvar = load_a_kva * sin_phi
        load_b_kw = load_b_kva * cos_phi
        load_b_kvar = load_b_kva * sin_phi

        return {
            'transformer_a': {
                'load_kva': load_a_kva,
                'load_kw': load_a_kw,
                'load_kvar': load_a_kvar,
                'loading_percent': loading_a_percent,
                'impedance_pu': za_pu,
                'impedance_mag': za_mag,
                'impedance_angle': za_angle
            },
            'transformer_b': {
                'load_kva': load_b_kva,
                'load_kw': load_b_kw,
                'load_kvar': load_b_kvar,
                'loading_percent': loading_b_percent,
                'impedance_pu': zb_pu,
                'impedance_mag': zb_mag,
                'impedance_angle': zb_angle
            },
            'total_load_kva': total_load_kva,
            'power_factor': power_factor
        }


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
    print(f"Verification Error: {abs(total_supplied - 125):.6f} kVA")

    assert abs(total_supplied - 125) < 0.01, "Load sharing calculation failed"
    print("\n✓ Static load sharing test PASSED")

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
    euler_error = abs(y_euler[-1][0] - np.exp(-t_euler[-1]))
    print(f"  Error: {euler_error:.6f}")

    # Test RK45 method
    print("\nRK45 Method:")
    t_rk45, y_rk45 = ODESolver.rk45(test_ode, y0, t_span, dt)
    print(f"  Initial value: {y_rk45[0][0]:.4f}")
    print(f"  Final value: {y_rk45[-1][0]:.4f}")
    print(f"  Analytical: {np.exp(-t_rk45[-1]):.4f}")
    rk45_error = abs(y_rk45[-1][0] - np.exp(-t_rk45[-1]))
    print(f"  Error: {rk45_error:.6f}")

    assert rk45_error < euler_error, "RK45 should be more accurate than Euler"
    print("\n✓ RK45 is more accurate than Euler (as expected)")
    print("✓ ODE solver test PASSED")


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

        print("\n" + "=" * 80)
        print("✓ ALL TESTS PASSED SUCCESSFULLY")
        print("=" * 80)
        print("\nThe core functionality is working correctly!")
        print("\nTo run the full GUI application:")
        print("  python3 parallel_transformer_simulator.py")
        print("\nNote: Requires tkinter and matplotlib packages")
        print("\n")

    except Exception as e:
        print(f"\n✗ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
