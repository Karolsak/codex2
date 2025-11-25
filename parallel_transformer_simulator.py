"""
Parallel Transformer Load Sharing Simulator
Advanced electrical engineering tool with dynamic simulation capabilities
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.animation as animation
from dataclasses import dataclass
from typing import Tuple, List
import threading
import time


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


class DynamicSimulation:
    """Dynamic simulation of transformer load transients"""

    def __init__(self, load_sharing: TransformerLoadSharing):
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


class ParallelTransformerGUI:
    """Main GUI application"""

    def __init__(self, root):
        self.root = root
        self.root.title("Parallel Transformer Load Sharing Simulator")
        self.root.geometry("1400x900")

        # Simulation control
        self.simulation_running = False
        self.animation_obj = None
        self.sim_results = None
        self.current_frame = 0

        # Default parameters
        self.trans_a = TransformerData(100, 0.9, 10, "Transformer A")
        self.trans_b = TransformerData(50, 1.0, 5, "Transformer B")

        self.create_menu()
        self.create_main_layout()
        self.bind_resize_event()

    def create_menu(self):
        """Create main menu"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Reset to Default", command=self.reset_defaults)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)

        # Simulation menu
        sim_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Simulation", menu=sim_menu)
        sim_menu.add_command(label="Static Analysis", command=self.run_static_analysis)
        sim_menu.add_command(label="Dynamic Simulation", command=self.run_dynamic_simulation)

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)

    def create_main_layout(self):
        """Create main layout with all components"""
        # Main container with auto-resizing
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left panel - Input parameters
        left_frame = ttk.LabelFrame(main_frame, text="Input Parameters", padding=10)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        # Right panel - Visualization
        right_frame = ttk.LabelFrame(main_frame, text="Visualization", padding=10)
        right_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        # Bottom panel - Results
        bottom_frame = ttk.LabelFrame(main_frame, text="Results", padding=10)
        bottom_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)

        # Configure grid weights for auto-scaling
        main_frame.columnconfigure(0, weight=1, minsize=400)
        main_frame.columnconfigure(1, weight=3, minsize=800)
        main_frame.rowconfigure(0, weight=3)
        main_frame.rowconfigure(1, weight=1)

        self.create_input_panel(left_frame)
        self.create_visualization_panel(right_frame)
        self.create_results_panel(bottom_frame)

    def create_input_panel(self, parent):
        """Create input parameters panel"""
        # Transformer A parameters
        ttk.Label(parent, text="Transformer A Parameters", font=('Arial', 10, 'bold')).grid(
            row=0, column=0, columnspan=2, pady=10, sticky='w')

        ttk.Label(parent, text="Rating (kVA):").grid(row=1, column=0, sticky='w', pady=5)
        self.trans_a_rating = ttk.Entry(parent, width=15)
        self.trans_a_rating.insert(0, "100")
        self.trans_a_rating.grid(row=1, column=1, pady=5)

        ttk.Label(parent, text="Resistance (%):").grid(row=2, column=0, sticky='w', pady=5)
        self.trans_a_r = ttk.Entry(parent, width=15)
        self.trans_a_r.insert(0, "0.9")
        self.trans_a_r.grid(row=2, column=1, pady=5)

        ttk.Label(parent, text="Reactance (%):").grid(row=3, column=0, sticky='w', pady=5)
        self.trans_a_x = ttk.Entry(parent, width=15)
        self.trans_a_x.insert(0, "10")
        self.trans_a_x.grid(row=3, column=1, pady=5)

        # Transformer B parameters
        ttk.Label(parent, text="Transformer B Parameters", font=('Arial', 10, 'bold')).grid(
            row=4, column=0, columnspan=2, pady=(20, 10), sticky='w')

        ttk.Label(parent, text="Rating (kVA):").grid(row=5, column=0, sticky='w', pady=5)
        self.trans_b_rating = ttk.Entry(parent, width=15)
        self.trans_b_rating.insert(0, "50")
        self.trans_b_rating.grid(row=5, column=1, pady=5)

        ttk.Label(parent, text="Resistance (%):").grid(row=6, column=0, sticky='w', pady=5)
        self.trans_b_r = ttk.Entry(parent, width=15)
        self.trans_b_r.insert(0, "1.0")
        self.trans_b_r.grid(row=6, column=1, pady=5)

        ttk.Label(parent, text="Reactance (%):").grid(row=7, column=0, sticky='w', pady=5)
        self.trans_b_x = ttk.Entry(parent, width=15)
        self.trans_b_x.insert(0, "5")
        self.trans_b_x.grid(row=7, column=1, pady=5)

        # Load parameters with sliders
        ttk.Label(parent, text="Load Parameters", font=('Arial', 10, 'bold')).grid(
            row=8, column=0, columnspan=2, pady=(20, 10), sticky='w')

        # Total load slider
        ttk.Label(parent, text="Total Load (kVA):").grid(row=9, column=0, sticky='w', pady=5)
        self.load_label = ttk.Label(parent, text="125")
        self.load_label.grid(row=9, column=1, sticky='w', pady=5)
        self.load_slider = ttk.Scale(parent, from_=10, to=200, orient='horizontal',
                                     command=self.update_load_label)
        self.load_slider.set(125)
        self.load_slider.grid(row=10, column=0, columnspan=2, sticky='ew', pady=5)

        # Power factor slider
        ttk.Label(parent, text="Power Factor:").grid(row=11, column=0, sticky='w', pady=5)
        self.pf_label = ttk.Label(parent, text="0.80")
        self.pf_label.grid(row=11, column=1, sticky='w', pady=5)
        self.pf_slider = ttk.Scale(parent, from_=0.5, to=1.0, orient='horizontal',
                                   command=self.update_pf_label)
        self.pf_slider.set(0.8)
        self.pf_slider.grid(row=12, column=0, columnspan=2, sticky='ew', pady=5)

        # Simulation parameters
        ttk.Label(parent, text="Simulation Parameters", font=('Arial', 10, 'bold')).grid(
            row=13, column=0, columnspan=2, pady=(20, 10), sticky='w')

        ttk.Label(parent, text="Duration (s):").grid(row=14, column=0, sticky='w', pady=5)
        self.duration_entry = ttk.Entry(parent, width=15)
        self.duration_entry.insert(0, "5.0")
        self.duration_entry.grid(row=14, column=1, pady=5)

        ttk.Label(parent, text="Time Step (s):").grid(row=15, column=0, sticky='w', pady=5)
        self.dt_entry = ttk.Entry(parent, width=15)
        self.dt_entry.insert(0, "0.01")
        self.dt_entry.grid(row=15, column=1, pady=5)

        ttk.Label(parent, text="ODE Solver:").grid(row=16, column=0, sticky='w', pady=5)
        self.solver_combo = ttk.Combobox(parent, values=['RK45', 'Euler'], width=13)
        self.solver_combo.set('RK45')
        self.solver_combo.grid(row=16, column=1, pady=5)

        # Control buttons
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=17, column=0, columnspan=2, pady=20)

        self.start_btn = ttk.Button(button_frame, text="Start", command=self.start_simulation)
        self.start_btn.grid(row=0, column=0, padx=5)

        self.stop_btn = ttk.Button(button_frame, text="Stop", command=self.stop_simulation,
                                    state='disabled')
        self.stop_btn.grid(row=0, column=1, padx=5)

        self.reset_btn = ttk.Button(button_frame, text="Reset", command=self.reset_simulation)
        self.reset_btn.grid(row=0, column=2, padx=5)

        ttk.Button(button_frame, text="Calculate Static",
                  command=self.run_static_analysis).grid(row=1, column=0, columnspan=3, pady=10)

    def create_visualization_panel(self, parent):
        """Create visualization panel with matplotlib"""
        # Create figure with subplots
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.fig.patch.set_facecolor('#f0f0f0')

        # Create subplots
        self.ax1 = self.fig.add_subplot(2, 2, 1)
        self.ax2 = self.fig.add_subplot(2, 2, 2)
        self.ax3 = self.fig.add_subplot(2, 2, 3)
        self.ax4 = self.fig.add_subplot(2, 2, 4)

        self.fig.tight_layout(pad=3.0)

        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Initialize plots
        self.plot_initial_state()

    def create_results_panel(self, parent):
        """Create results display panel"""
        # Create text widget with scrollbar
        text_frame = ttk.Frame(parent)
        text_frame.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.results_text = tk.Text(text_frame, height=10, wrap=tk.WORD,
                                    yscrollcommand=scrollbar.set, font=('Courier', 9))
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.results_text.yview)

        # Display initial message
        self.results_text.insert('1.0', "Ready to perform calculations...\n\n")
        self.results_text.insert('end', "Click 'Calculate Static' for steady-state analysis\n")
        self.results_text.insert('end', "Click 'Start' for dynamic simulation\n")

    def plot_initial_state(self):
        """Plot initial empty state"""
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.clear()
            ax.grid(True, alpha=0.3)

        self.ax1.set_title('Load Distribution (kVA)')
        self.ax1.set_xlabel('Time (s)')
        self.ax1.set_ylabel('Load (kVA)')

        self.ax2.set_title('Loading Percentage (%)')
        self.ax2.set_xlabel('Time (s)')
        self.ax2.set_ylabel('Loading (%)')

        self.ax3.set_title('Load Sharing Comparison')
        self.ax3.set_ylabel('Load (kVA)')

        self.ax4.set_title('Impedance Diagram')
        self.ax4.set_xlabel('Resistance (p.u.)')
        self.ax4.set_ylabel('Reactance (p.u.)')

        self.canvas.draw()

    def update_load_label(self, value):
        """Update load slider label"""
        self.load_label.config(text=f"{float(value):.1f}")

    def update_pf_label(self, value):
        """Update power factor slider label"""
        self.pf_label.config(text=f"{float(value):.2f}")

    def get_transformer_parameters(self):
        """Get transformer parameters from input fields"""
        try:
            trans_a = TransformerData(
                rating_kva=float(self.trans_a_rating.get()),
                resistance_percent=float(self.trans_a_r.get()),
                reactance_percent=float(self.trans_a_x.get()),
                name="Transformer A"
            )

            trans_b = TransformerData(
                rating_kva=float(self.trans_b_rating.get()),
                resistance_percent=float(self.trans_b_r.get()),
                reactance_percent=float(self.trans_b_x.get()),
                name="Transformer B"
            )

            total_load = float(self.load_slider.get())
            pf = float(self.pf_slider.get())

            return trans_a, trans_b, total_load, pf
        except ValueError as e:
            messagebox.showerror("Input Error", f"Invalid input: {str(e)}")
            return None, None, None, None

    def run_static_analysis(self):
        """Run static load sharing analysis"""
        trans_a, trans_b, total_load, pf = self.get_transformer_parameters()
        if trans_a is None:
            return

        # Calculate load sharing
        load_sharing = TransformerLoadSharing(trans_a, trans_b)
        results = load_sharing.calculate_load_sharing(total_load, pf)

        # Display results
        self.display_static_results(results)

        # Plot static results
        self.plot_static_results(results)

    def display_static_results(self, results):
        """Display static analysis results"""
        self.results_text.delete('1.0', tk.END)

        self.results_text.insert('end', "="*80 + "\n")
        self.results_text.insert('end', "PARALLEL TRANSFORMER LOAD SHARING ANALYSIS\n")
        self.results_text.insert('end', "="*80 + "\n\n")

        self.results_text.insert('end', f"Total Load: {results['total_load_kva']:.2f} kVA\n")
        self.results_text.insert('end', f"Power Factor: {results['power_factor']:.2f} lagging\n\n")

        # Transformer A
        self.results_text.insert('end', "-" * 80 + "\n")
        self.results_text.insert('end', "TRANSFORMER A:\n")
        self.results_text.insert('end', "-" * 80 + "\n")
        ta = results['transformer_a']
        self.results_text.insert('end', f"  Load (kVA):        {ta['load_kva']:.2f}\n")
        self.results_text.insert('end', f"  Load (kW):         {ta['load_kw']:.2f}\n")
        self.results_text.insert('end', f"  Load (kVAR):       {ta['load_kvar']:.2f}\n")
        self.results_text.insert('end', f"  Loading:           {ta['loading_percent']:.2f}%\n")
        self.results_text.insert('end', f"  Impedance (p.u.):  {ta['impedance_pu']:.4f}\n")
        self.results_text.insert('end', f"  |Z| (p.u.):        {ta['impedance_mag']:.4f}\n")
        self.results_text.insert('end', f"  ∠Z (degrees):      {ta['impedance_angle']:.2f}°\n\n")

        # Transformer B
        self.results_text.insert('end', "-" * 80 + "\n")
        self.results_text.insert('end', "TRANSFORMER B:\n")
        self.results_text.insert('end', "-" * 80 + "\n")
        tb = results['transformer_b']
        self.results_text.insert('end', f"  Load (kVA):        {tb['load_kva']:.2f}\n")
        self.results_text.insert('end', f"  Load (kW):         {tb['load_kw']:.2f}\n")
        self.results_text.insert('end', f"  Load (kVAR):       {tb['load_kvar']:.2f}\n")
        self.results_text.insert('end', f"  Loading:           {tb['loading_percent']:.2f}%\n")
        self.results_text.insert('end', f"  Impedance (p.u.):  {tb['impedance_pu']:.4f}\n")
        self.results_text.insert('end', f"  |Z| (p.u.):        {tb['impedance_mag']:.4f}\n")
        self.results_text.insert('end', f"  ∠Z (degrees):      {tb['impedance_angle']:.2f}°\n\n")

        # Summary
        self.results_text.insert('end', "="*80 + "\n")
        self.results_text.insert('end', "SUMMARY:\n")
        self.results_text.insert('end', "="*80 + "\n")
        total_supplied = ta['load_kva'] + tb['load_kva']
        self.results_text.insert('end', f"  Total supplied:    {total_supplied:.2f} kVA\n")
        self.results_text.insert('end', f"  Load difference:   {abs(total_supplied - results['total_load_kva']):.4f} kVA\n")

        if ta['loading_percent'] > 100 or tb['loading_percent'] > 100:
            self.results_text.insert('end', "\n  ⚠️  WARNING: One or more transformers are overloaded!\n")

    def plot_static_results(self, results):
        """Plot static analysis results"""
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.clear()

        ta = results['transformer_a']
        tb = results['transformer_b']

        # Plot 1: Load distribution bar chart
        transformers = ['Trans A', 'Trans B']
        loads = [ta['load_kva'], tb['load_kva']]
        colors = ['#3498db', '#e74c3c']

        bars = self.ax1.bar(transformers, loads, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        self.ax1.axhline(y=results['total_load_kva'], color='green', linestyle='--',
                        label=f"Total Load: {results['total_load_kva']:.1f} kVA")
        self.ax1.set_ylabel('Load (kVA)', fontweight='bold')
        self.ax1.set_title('Load Distribution', fontweight='bold', fontsize=12)
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            self.ax1.text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.1f}',
                         ha='center', va='bottom', fontweight='bold')

        # Plot 2: Loading percentage
        loadings = [ta['loading_percent'], tb['loading_percent']]
        bars = self.ax2.bar(transformers, loadings, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        self.ax2.axhline(y=100, color='red', linestyle='--', label='100% Rating')
        self.ax2.set_ylabel('Loading (%)', fontweight='bold')
        self.ax2.set_title('Transformer Loading', fontweight='bold', fontsize=12)
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)

        for bar in bars:
            height = bar.get_height()
            self.ax2.text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.1f}%',
                         ha='center', va='bottom', fontweight='bold')

        # Plot 3: Power breakdown (Real and Reactive)
        x = np.arange(len(transformers))
        width = 0.35

        kw_vals = [ta['load_kw'], tb['load_kw']]
        kvar_vals = [ta['load_kvar'], tb['load_kvar']]

        self.ax3.bar(x - width/2, kw_vals, width, label='Real Power (kW)',
                    color='#2ecc71', alpha=0.7, edgecolor='black')
        self.ax3.bar(x + width/2, kvar_vals, width, label='Reactive Power (kVAR)',
                    color='#f39c12', alpha=0.7, edgecolor='black')

        self.ax3.set_ylabel('Power', fontweight='bold')
        self.ax3.set_title('Real and Reactive Power Distribution', fontweight='bold', fontsize=12)
        self.ax3.set_xticks(x)
        self.ax3.set_xticklabels(transformers)
        self.ax3.legend()
        self.ax3.grid(True, alpha=0.3)

        # Plot 4: Impedance diagram (R-X plane)
        za = ta['impedance_pu']
        zb = tb['impedance_pu']

        self.ax4.plot([0, za.real], [0, za.imag], 'o-', color='#3498db',
                     linewidth=2, markersize=10, label='Trans A')
        self.ax4.plot([0, zb.real], [0, zb.imag], 's-', color='#e74c3c',
                     linewidth=2, markersize=10, label='Trans B')

        # Add impedance magnitude circles
        theta = np.linspace(0, 2*np.pi, 100)
        for z, color, label in [(za, '#3498db', 'A'), (zb, '#e74c3c', 'B')]:
            mag = abs(z)
            x_circle = mag * np.cos(theta)
            y_circle = mag * np.sin(theta)
            self.ax4.plot(x_circle, y_circle, '--', color=color, alpha=0.3, linewidth=1)

        self.ax4.set_xlabel('Resistance (p.u.)', fontweight='bold')
        self.ax4.set_ylabel('Reactance (p.u.)', fontweight='bold')
        self.ax4.set_title('Impedance Diagram', fontweight='bold', fontsize=12)
        self.ax4.legend()
        self.ax4.grid(True, alpha=0.3)
        self.ax4.axis('equal')

        self.fig.tight_layout()
        self.canvas.draw()

    def start_simulation(self):
        """Start dynamic simulation"""
        if self.simulation_running:
            return

        trans_a, trans_b, total_load, pf = self.get_transformer_parameters()
        if trans_a is None:
            return

        try:
            duration = float(self.duration_entry.get())
            dt = float(self.dt_entry.get())
            solver = self.solver_combo.get().lower()

            if duration <= 0 or dt <= 0:
                raise ValueError("Duration and time step must be positive")

        except ValueError as e:
            messagebox.showerror("Input Error", f"Invalid simulation parameters: {str(e)}")
            return

        # Update button states
        self.simulation_running = True
        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')

        # Run simulation in thread
        self.run_dynamic_simulation_thread(trans_a, trans_b, total_load, pf, duration, dt, solver)

    def run_dynamic_simulation_thread(self, trans_a, trans_b, total_load, pf, duration, dt, solver):
        """Run dynamic simulation in background thread"""
        def simulate():
            load_sharing = TransformerLoadSharing(trans_a, trans_b)
            dynamic_sim = DynamicSimulation(load_sharing)

            # Define load profile
            initial_load = total_load * 0.6
            step_load = total_load
            max_load = total_load * 1.2

            self.sim_results = dynamic_sim.simulate(
                initial_load, step_load, max_load, pf, duration, dt, solver
            )

            # Update GUI in main thread
            self.root.after(0, self.plot_dynamic_results)

        thread = threading.Thread(target=simulate, daemon=True)
        thread.start()

    def plot_dynamic_results(self):
        """Plot dynamic simulation results"""
        if self.sim_results is None:
            return

        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.clear()

        t = self.sim_results['time']
        load_a = self.sim_results['load_a']
        load_b = self.sim_results['load_b']
        total_load = self.sim_results['total_load']
        loading_a = self.sim_results['loading_a_percent']
        loading_b = self.sim_results['loading_b_percent']

        # Plot 1: Load vs Time
        self.ax1.plot(t, load_a, label='Transformer A', color='#3498db', linewidth=2)
        self.ax1.plot(t, load_b, label='Transformer B', color='#e74c3c', linewidth=2)
        self.ax1.plot(t, total_load, label='Total Load', color='green',
                     linewidth=2, linestyle='--')
        self.ax1.set_xlabel('Time (s)', fontweight='bold')
        self.ax1.set_ylabel('Load (kVA)', fontweight='bold')
        self.ax1.set_title('Load Distribution Over Time', fontweight='bold', fontsize=12)
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)

        # Plot 2: Loading percentage
        self.ax2.plot(t, loading_a, label='Transformer A', color='#3498db', linewidth=2)
        self.ax2.plot(t, loading_b, label='Transformer B', color='#e74c3c', linewidth=2)
        self.ax2.axhline(y=100, color='red', linestyle='--', label='100% Rating')
        self.ax2.set_xlabel('Time (s)', fontweight='bold')
        self.ax2.set_ylabel('Loading (%)', fontweight='bold')
        self.ax2.set_title('Transformer Loading Over Time', fontweight='bold', fontsize=12)
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)

        # Plot 3: Load sharing ratio
        ratio = load_a / (load_a + load_b) * 100
        self.ax3.plot(t, ratio, color='#9b59b6', linewidth=2)
        self.ax3.set_xlabel('Time (s)', fontweight='bold')
        self.ax3.set_ylabel('Trans A Share (%)', fontweight='bold')
        self.ax3.set_title('Load Sharing Ratio', fontweight='bold', fontsize=12)
        self.ax3.grid(True, alpha=0.3)
        self.ax3.set_ylim([0, 100])

        # Plot 4: Phase plane (Load A vs Load B)
        self.ax4.plot(load_a, load_b, color='#16a085', linewidth=2)
        self.ax4.plot(load_a[0], load_b[0], 'go', markersize=10, label='Start')
        self.ax4.plot(load_a[-1], load_b[-1], 'ro', markersize=10, label='End')
        self.ax4.set_xlabel('Trans A Load (kVA)', fontweight='bold')
        self.ax4.set_ylabel('Trans B Load (kVA)', fontweight='bold')
        self.ax4.set_title('Phase Plane: Load Trajectory', fontweight='bold', fontsize=12)
        self.ax4.legend()
        self.ax4.grid(True, alpha=0.3)

        self.fig.tight_layout()
        self.canvas.draw()

        # Display summary
        self.display_dynamic_summary()

        # Stop simulation
        self.stop_simulation()

    def display_dynamic_summary(self):
        """Display dynamic simulation summary"""
        self.results_text.delete('1.0', tk.END)

        self.results_text.insert('end', "="*80 + "\n")
        self.results_text.insert('end', "DYNAMIC SIMULATION RESULTS\n")
        self.results_text.insert('end', "="*80 + "\n\n")

        t = self.sim_results['time']
        load_a = self.sim_results['load_a']
        load_b = self.sim_results['load_b']
        loading_a = self.sim_results['loading_a_percent']
        loading_b = self.sim_results['loading_b_percent']

        self.results_text.insert('end', f"Simulation Duration: {t[-1]:.2f} seconds\n")
        self.results_text.insert('end', f"Time Steps: {len(t)}\n")
        self.results_text.insert('end', f"ODE Solver: {self.solver_combo.get()}\n\n")

        self.results_text.insert('end', "-" * 80 + "\n")
        self.results_text.insert('end', "TRANSFORMER A:\n")
        self.results_text.insert('end', "-" * 80 + "\n")
        self.results_text.insert('end', f"  Initial Load:      {load_a[0]:.2f} kVA\n")
        self.results_text.insert('end', f"  Final Load:        {load_a[-1]:.2f} kVA\n")
        self.results_text.insert('end', f"  Peak Load:         {np.max(load_a):.2f} kVA\n")
        self.results_text.insert('end', f"  Average Load:      {np.mean(load_a):.2f} kVA\n")
        self.results_text.insert('end', f"  Peak Loading:      {np.max(loading_a):.2f}%\n\n")

        self.results_text.insert('end', "-" * 80 + "\n")
        self.results_text.insert('end', "TRANSFORMER B:\n")
        self.results_text.insert('end', "-" * 80 + "\n")
        self.results_text.insert('end', f"  Initial Load:      {load_b[0]:.2f} kVA\n")
        self.results_text.insert('end', f"  Final Load:        {load_b[-1]:.2f} kVA\n")
        self.results_text.insert('end', f"  Peak Load:         {np.max(load_b):.2f} kVA\n")
        self.results_text.insert('end', f"  Average Load:      {np.mean(load_b):.2f} kVA\n")
        self.results_text.insert('end', f"  Peak Loading:      {np.max(loading_b):.2f}%\n\n")

        if np.max(loading_a) > 100 or np.max(loading_b) > 100:
            self.results_text.insert('end', "⚠️  WARNING: Overloading detected during simulation!\n")

    def stop_simulation(self):
        """Stop simulation"""
        self.simulation_running = False
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')

    def reset_simulation(self):
        """Reset simulation"""
        self.stop_simulation()
        self.sim_results = None
        self.plot_initial_state()
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert('1.0', "Simulation reset. Ready for new calculations.\n")

    def reset_defaults(self):
        """Reset all parameters to defaults"""
        self.trans_a_rating.delete(0, tk.END)
        self.trans_a_rating.insert(0, "100")
        self.trans_a_r.delete(0, tk.END)
        self.trans_a_r.insert(0, "0.9")
        self.trans_a_x.delete(0, tk.END)
        self.trans_a_x.insert(0, "10")

        self.trans_b_rating.delete(0, tk.END)
        self.trans_b_rating.insert(0, "50")
        self.trans_b_r.delete(0, tk.END)
        self.trans_b_r.insert(0, "1.0")
        self.trans_b_x.delete(0, tk.END)
        self.trans_b_x.insert(0, "5")

        self.load_slider.set(125)
        self.pf_slider.set(0.8)
        self.duration_entry.delete(0, tk.END)
        self.duration_entry.insert(0, "5.0")
        self.dt_entry.delete(0, tk.END)
        self.dt_entry.insert(0, "0.01")
        self.solver_combo.set('RK45')

        self.reset_simulation()

    def bind_resize_event(self):
        """Bind window resize event for auto-scaling"""
        self.root.bind('<Configure>', self.on_window_resize)
        self.last_resize_time = 0

    def on_window_resize(self, event):
        """Handle window resize with debouncing"""
        current_time = time.time()
        if current_time - self.last_resize_time > 0.5:  # Debounce 0.5 seconds
            self.last_resize_time = current_time
            if self.canvas:
                self.canvas.draw()

    def show_about(self):
        """Show about dialog"""
        about_text = """
Parallel Transformer Load Sharing Simulator
Version 1.0

Advanced electrical engineering tool for analyzing
parallel transformer operations.

Features:
• Static load sharing analysis
• Dynamic transient simulation
• Multiple ODE solvers (RK45, Euler)
• Real-time visualization
• Auto-scaling interface

Developed for practical electrical engineering applications
        """
        messagebox.showinfo("About", about_text)

    def run_dynamic_simulation(self):
        """Menu command for dynamic simulation"""
        self.start_simulation()


def main():
    """Main application entry point"""
    root = tk.Tk()
    app = ParallelTransformerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
