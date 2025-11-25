# Parallel Transformer Load Sharing Simulator

## Overview
Advanced Python + Tkinter application for analyzing parallel transformer operations with dynamic simulation capabilities. This tool is designed for practical electrical engineering applications.

## Problem Statement
**Example Problem:** Two transformers are connected in parallel to supply a common load of 125 kVA at 0.8 power-factor lagging.
- **Transformer A:** 100 kVA rating, 0.9% resistance, 10% reactance
- **Transformer B:** 50 kVA rating, 1.0% resistance, 5% reactance

**Question:** How will the two transformers share the common load?

## Features

### 1. Static Load Sharing Analysis
- Calculates load distribution based on transformer impedances
- Per-unit impedance calculations
- Real and reactive power breakdown
- Loading percentage analysis
- Impedance diagram visualization

### 2. Dynamic Simulation
- Transient response modeling
- Multiple ODE solvers (RK45 - 4th order Runge-Kutta, Euler)
- Time-domain analysis
- Step response and ramp response
- Load trajectory visualization

### 3. Advanced GUI
- **Main Menu:** File, Simulation, and Help menus
- **Input Parameters:**
  - Transformer ratings, resistances, and reactances
  - Load parameters with interactive sliders
  - Simulation settings (duration, time step, solver selection)
- **Control Buttons:** Start, Stop, Reset
- **Real-time Visualization:** 4 synchronized plots
  - Load distribution over time
  - Transformer loading percentages
  - Load sharing ratios
  - Phase plane diagrams
- **Auto-scaling:** Responsive interface that adjusts to window size

### 4. Calculation Modules
- **TransformerLoadSharing:** Static analysis using complex impedance
- **DynamicSimulation:** Differential equation solver with first-order dynamics
- **ODESolver:** Multiple numerical integration methods

## Requirements

### Python Packages
```bash
pip install numpy matplotlib
```

### System Requirements
- Python 3.7+
- Tkinter (usually included with Python)
- For Ubuntu/Debian: `sudo apt-get install python3-tk`
- For macOS: Tkinter is included with Python
- For Windows: Tkinter is included with Python

## Installation

1. Ensure all requirements are installed:
```bash
pip install numpy matplotlib
```

2. Verify Tkinter installation:
```bash
python3 -c "import tkinter; print('Tkinter is installed')"
```

## Usage

### Running the Application
```bash
python3 parallel_transformer_simulator.py
```

### Running Tests (No GUI Required)
```bash
python3 test_transformer_simulator.py
```

## How to Use

### Static Analysis
1. Enter transformer parameters (ratings, resistance, reactance)
2. Adjust total load and power factor using sliders
3. Click "Calculate Static" button
4. View results in the visualization panel and results text area

### Dynamic Simulation
1. Enter transformer parameters
2. Set simulation parameters (duration, time step)
3. Choose ODE solver (RK45 recommended for accuracy)
4. Click "Start" button
5. Observe real-time dynamic response
6. Click "Stop" to halt simulation
7. Click "Reset" to clear results

## Technical Details

### Load Sharing Calculation
Transformers in parallel share load inversely proportional to their impedances:

```
Z_pu = R_% + jX_%
Load_A / Load_B = Z_B / Z_A
```

### Differential Equations
The dynamic behavior is modeled using first-order differential equations:

```
dLoad_A/dt = (Target_A - Load_A) / τ_A
dLoad_B/dt = (Target_B - Load_B) / τ_B
```

Where τ is the time constant (electrical and thermal inertia).

### ODE Solvers

#### Euler Method (1st order)
```
y_{n+1} = y_n + h·f(t_n, y_n)
```

#### RK45 Method (4th order)
```
k1 = f(t_n, y_n)
k2 = f(t_n + h/2, y_n + h·k1/2)
k3 = f(t_n + h/2, y_n + h·k2/2)
k4 = f(t_n + h, y_n + h·k3)
y_{n+1} = y_n + (h/6)·(k1 + 2k2 + 2k3 + k4)
```

## Visualizations

The application provides 4 real-time plots:

1. **Load Distribution:** Shows how kVA is shared between transformers
2. **Loading Percentage:** Indicates % of rated capacity used
3. **Power Breakdown:** Real (kW) and Reactive (kVAR) power components
4. **Impedance Diagram:** R-X plane representation of transformer impedances

## Example Results

For the default problem (125 kVA, 0.8 PF):

**Transformer A (100 kVA):**
- Load: ~83.3 kVA
- Loading: ~83.3%
- Real Power: ~66.6 kW
- Reactive Power: ~50 kVAR

**Transformer B (50 kVA):**
- Load: ~41.7 kVA
- Loading: ~83.4%
- Real Power: ~33.4 kW
- Reactive Power: ~25 kVAR

## Advanced Features

### Auto-scaling
The interface automatically adjusts when the window is resized, maintaining optimal visualization.

### Thread Safety
Dynamic simulations run in background threads to keep the GUI responsive.

### Debouncing
Window resize events are debounced to prevent excessive redrawing.

### Professional Visualization
- Color-coded transformers
- Grid overlays
- Legend labels
- Value annotations
- Font styling

## Practical Applications

1. **Transformer Selection:** Determine optimal transformer sizes
2. **Overload Protection:** Identify overloading conditions
3. **System Planning:** Analyze load distribution before installation
4. **Training:** Educational tool for power systems courses
5. **What-if Analysis:** Test different configurations quickly

## Troubleshooting

### "ModuleNotFoundError: No module named 'tkinter'"
- Linux: `sudo apt-get install python3-tk`
- Verify: `python3 -c "import tkinter"`

### "No display"
- Requires graphical environment
- Cannot run in headless SSH session without X11 forwarding

### Simulation takes too long
- Increase time step (dt)
- Decrease simulation duration
- Use Euler solver instead of RK45 (faster but less accurate)

## File Structure
```
parallel_transformer_simulator.py  - Main application
test_transformer_simulator.py      - Test suite (no GUI)
README_TRANSFORMER_SIMULATOR.md    - This file
```

## Code Structure

### Classes

1. **TransformerData:** Data container for transformer parameters
2. **ODESolver:** Numerical integration methods (Euler, RK45)
3. **TransformerLoadSharing:** Static load sharing calculations
4. **DynamicSimulation:** Dynamic transient simulation
5. **ParallelTransformerGUI:** Main GUI application

## Contributing
This is an educational and professional tool. Suggestions for improvements are welcome.

## License
Open source - free for educational and commercial use.

## Author
Advanced Electrical Engineering Simulator
Version 1.0

---

## Quick Start Example

```python
from parallel_transformer_simulator import TransformerData, TransformerLoadSharing

# Define transformers
trans_a = TransformerData(100, 0.9, 10, "Transformer A")
trans_b = TransformerData(50, 1.0, 5, "Transformer B")

# Calculate load sharing
load_sharing = TransformerLoadSharing(trans_a, trans_b)
results = load_sharing.calculate_load_sharing(125, 0.8)

# Display results
print(f"Trans A Load: {results['transformer_a']['load_kva']:.2f} kVA")
print(f"Trans B Load: {results['transformer_b']['load_kva']:.2f} kVA")
```

## Notes

- Always ensure transformers have compatible voltage ratings
- Monitor loading percentages to avoid overload
- RK45 solver is recommended for accurate dynamic simulations
- Use static analysis first to understand steady-state behavior
- Dynamic simulation shows transient response to load changes
