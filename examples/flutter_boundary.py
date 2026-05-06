"""
Panel flutter analysis demo for a 2D simply-supported panel.

Generates a four-panel validation figure:
  (a) Frequency coalescence diagram (4 modes)
  (b) Eigenvalue growth rate vs lambda (4 modes)
  (c) Convergence of lambda_cr with number of Galerkin modes
  (d) Effect of in-plane compressive loading on the flutter boundary

Also prints a dimensional worked example for an aluminum skin panel at M=2.

Output: docs/validation.png
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from panel_flutter.solver import (
    PanelFlutterSolver,
    PanelProperties,
    FlowProperties,
)

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")


# ------------------------------------------------------------------ #
# (a) Frequency coalescence
# ------------------------------------------------------------------ #
def plot_frequency_coalescence(ax, n_modes=4):
    solver = PanelFlutterSolver(n_modes=n_modes)
    lam_max = 380.0
    lambdas, eigs = solver.frequency_tracking(
        lam_range=(0.0, lam_max), n_points=800
    )
    result = solver.find_flutter_boundary(lam_range=(0.0, lam_max))

    # Plot only the positive-frequency branches
    plotted = 0
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
              "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    for j in range(eigs.shape[1]):
        freq = np.imag(eigs[:, j])
        if np.nanmean(freq) > 1.0:
            ax.plot(lambdas, freq, "-", color=colors[plotted % len(colors)],
                    linewidth=1.0, label=f"Mode {plotted + 1}")
            plotted += 1

    if result is not None:
        ax.axvline(result.lambda_cr, color="red", linestyle="--", linewidth=0.9,
                   label=f"lambda_cr = {result.lambda_cr:.1f}")

    ax.set_xlabel("lambda")
    ax.set_ylabel("Frequency  Im(p)")
    ax.set_title(f"Frequency coalescence ({n_modes} modes)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)


# ------------------------------------------------------------------ #
# (b) Growth rate
# ------------------------------------------------------------------ #
def plot_growth_rate(ax, n_modes=4):
    solver = PanelFlutterSolver(n_modes=n_modes)
    lam_max = 380.0
    lambdas, eigs = solver.frequency_tracking(
        lam_range=(0.0, lam_max), n_points=800
    )
    result = solver.find_flutter_boundary(lam_range=(0.0, lam_max))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
              "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    plotted = 0
    for j in range(eigs.shape[1]):
        freq = np.imag(eigs[:, j])
        growth = np.real(eigs[:, j])
        if np.nanmean(freq) > 1.0:
            ax.plot(lambdas, growth, "-", color=colors[plotted % len(colors)],
                    linewidth=1.0, label=f"Mode {plotted + 1}")
            plotted += 1

    ax.axhline(0.0, color="black", linewidth=0.5)
    if result is not None:
        ax.axvline(result.lambda_cr, color="red", linestyle="--", linewidth=0.9,
                   label="Flutter onset")

    ax.set_xlabel("lambda")
    ax.set_ylabel("Growth rate  Re(p)")
    ax.set_title(f"Stability diagram ({n_modes} modes)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.25)


# ------------------------------------------------------------------ #
# (c) Convergence study
# ------------------------------------------------------------------ #
def plot_convergence(ax):
    mode_counts = [2, 3, 4, 5, 6, 8, 10, 12, 16]
    solver_tmp = PanelFlutterSolver(n_modes=2)
    conv = solver_tmp.convergence_study(mode_counts=mode_counts,
                                        lam_range=(0.0, 500.0))

    ns = sorted(conv.keys())
    lams = [conv[n] for n in ns]

    analytical_2 = PanelFlutterSolver.analytical_2mode_critical_lambda()

    ax.plot(ns, lams, "ko-", markersize=5, linewidth=1.2, label="Computed")
    ax.axhline(analytical_2, color="red", linestyle=":", linewidth=1.0,
               label=f"Analytical (2-mode) = {analytical_2:.2f}")

    for n, lam in zip(ns, lams):
        if lam is not None:
            ax.annotate(f"{lam:.1f}", (n, lam),
                        textcoords="offset points", xytext=(7, 5), fontsize=6.5)

    ax.set_xlabel("Number of Galerkin modes N")
    ax.set_ylabel("Critical lambda_cr")
    ax.set_title("Convergence of flutter boundary")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)
    ax.set_xticks(ns)

    return conv


# ------------------------------------------------------------------ #
# (d) In-plane loading effect
# ------------------------------------------------------------------ #
def plot_inplane_effect(ax, n_modes=6):
    ratios = np.linspace(0.0, 0.95, 20)
    r_x_cr = np.pi**2   # first Euler buckling load (nondimensional)
    lam_crs = []

    solver = PanelFlutterSolver(n_modes=n_modes)
    for ratio in ratios:
        r_x = ratio * r_x_cr
        result = solver.find_flutter_boundary(
            lam_range=(0.0, 500.0), n_scan=4000, r_x=r_x
        )
        lam_crs.append(result.lambda_cr if result else np.nan)

    ax.plot(ratios, lam_crs, "ko-", markersize=4, linewidth=1.2)
    ax.set_xlabel("Compressive load  R_x / R_x,cr")
    ax.set_ylabel("Critical lambda_cr")
    ax.set_title(f"Flutter boundary vs in-plane load ({n_modes} modes)")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.25)


# ------------------------------------------------------------------ #
# Dimensional worked example
# ------------------------------------------------------------------ #
def dimensional_example():
    panel = PanelProperties(
        length=0.5,
        thickness=0.001,
        density=2700.0,
        modulus=70e9,
        poisson=0.3,
    )
    flow = FlowProperties(mach=2.0, density=0.4)

    solver = PanelFlutterSolver(n_modes=8)
    result = solver.find_flutter_boundary(lam_range=(0.0, 500.0))

    if result is None:
        print("No flutter found in range.")
        return

    v_cr = solver.critical_velocity(panel, flow, result.lambda_cr)
    q_cr = solver.critical_dynamic_pressure(panel, flow, result.lambda_cr)

    print("\nDimensional Example")
    print("-" * 50)
    print(f"  Panel length       : {panel.length * 1000:.0f} mm")
    print(f"  Panel thickness    : {panel.thickness * 1000:.1f} mm")
    print(f"  Material           : Aluminum (E = 70 GPa, nu = 0.3, rho = 2700 kg/m^3)")
    print(f"  Flexural rigidity  : D = {panel.flexural_rigidity:.4f} N*m")
    print(f"  Flow Mach number   : {flow.mach}")
    print(f"  Freestream density : {flow.density} kg/m^3")
    print(f"  Modes used         : {result.n_modes}")
    print(f"  Critical lambda    : {result.lambda_cr:.2f}")
    print(f"  Critical velocity  : {v_cr:.1f} m/s")
    print(f"  Critical dyn. press: {q_cr:.1f} Pa")

    return result


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
def main():
    print("=" * 60)
    print("  Panel Flutter Analysis: 2D Simply-Supported Panel")
    print("  Aerodynamics: First-Order (Linear) Piston Theory")
    print("=" * 60)

    os.makedirs(DOCS_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        "Panel Flutter Validation: Galerkin Method with Piston Theory",
        fontsize=13, fontweight="bold", y=0.98,
    )

    print("\n[1/4] Frequency coalescence diagram ...")
    plot_frequency_coalescence(axes[0, 0], n_modes=4)

    print("[2/4] Stability (growth rate) diagram ...")
    plot_growth_rate(axes[0, 1], n_modes=4)

    print("[3/4] Convergence study ...")
    conv = plot_convergence(axes[1, 0])

    print("[4/4] In-plane loading effect ...")
    plot_inplane_effect(axes[1, 1], n_modes=6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(DOCS_DIR, "validation.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nValidation plot saved to {out_path}")

    # Print convergence table
    analytical_2 = PanelFlutterSolver.analytical_2mode_critical_lambda()
    print("\nConvergence Table")
    print("-" * 40)
    print(f"  {'N':>4s}   {'lambda_cr':>10s}   {'error vs analytical 2-mode':>10s}")
    for n in sorted(conv.keys()):
        lam = conv[n]
        if lam is not None:
            err = abs(lam - analytical_2) / analytical_2 * 100 if n == 2 else None
            err_str = f"{err:.4f}%" if err is not None else ""
            print(f"  {n:4d}   {lam:10.2f}   {err_str}")
    print(f"\n  Analytical 2-mode: lambda_cr = {analytical_2:.4f}")

    # Verify 2-mode result
    two_mode_computed = conv.get(2)
    if two_mode_computed is not None:
        rel_err = abs(two_mode_computed - analytical_2) / analytical_2
        assert rel_err < 1e-3, (
            f"2-mode result {two_mode_computed:.4f} does not match "
            f"analytical {analytical_2:.4f}"
        )
        print(f"  2-mode verification: PASS (error = {rel_err:.2e})")

    dim_result = dimensional_example()

    print("\nDone.")


if __name__ == "__main__":
    main()
