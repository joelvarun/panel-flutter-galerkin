# panel-flutter-galerkin

Galerkin eigenvalue solver for 2D simply-supported panel flutter with first-order piston theory aerodynamics.

## Problem Statement

Skin panels on aircraft and spacecraft flying at supersonic and hypersonic speeds can undergo aeroelastic flutter: a dynamic instability in which aerodynamic pressure forces couple with structural vibration modes, causing self-excited oscillations that grow without bound. Predicting the flutter boundary (the critical flight condition at which the panel becomes unstable) is a core task in structural sizing for high-speed vehicle design.

The governing equation for a 2D panel strip in supersonic flow is a fourth-order PDE coupling plate bending with linearized aerodynamic loading. Closed-form solutions exist only for the simplest cases; general parametric studies require a numerical eigenvalue approach.

## What This Project Does

This solver discretizes the panel flutter PDE using a Galerkin expansion with sinusoidal mode shapes and models the aerodynamic loading with first-order (linear) piston theory. The result is a state-space eigenvalue problem whose complex eigenvalues directly indicate stability: flutter onset occurs when the real part of any eigenvalue crosses zero.

Capabilities:

- Compute the critical nondimensional dynamic pressure (lambda_cr) for a simply-supported panel
- Track eigenvalue frequencies and growth rates across a range of dynamic pressures
- Produce frequency coalescence diagrams showing the classical mode-merging mechanism of panel flutter
- Study convergence of the flutter boundary with the number of Galerkin modes
- Include the effect of in-plane compressive loading (thermal stress, mechanical preload), showing how compressive loads reduce the flutter boundary toward the buckling limit
- Convert between nondimensional results and dimensional quantities for specific panel geometries and flight conditions

## Why This Is Useful

No clean, validated, open-source Python implementation of the classical panel flutter eigenvalue problem exists. The standard tools for panel flutter analysis (Nastran SOL 145, ZAERO, STAR-CCM+) are commercial and heavyweight. pyNastran can post-process flutter results but does not solve the eigenvalue problem itself.

This tool fills a gap for:

- **Teaching**: the panel flutter problem is a staple of graduate aeroelasticity courses, and students need a transparent solver they can read, modify, and experiment with
- **Preliminary design**: quick parametric sweeps over panel thickness, length, Mach number, and thermal load before committing to a full FEA/aeroelastic model
- **Validation**: a lightweight reference implementation for checking results from larger codes

## Architecture

The solver follows a linear data flow from input parameters through Galerkin matrix assembly, state-space formulation, eigenvalue computation, and flutter detection.

[View architecture diagram in FigJam](https://www.figma.com/board/4L7WNKtpaz5cGQ0OVXiEpK)

The architecture diagram shows the complete pipeline: panel and flow properties are nondimensionalized, Galerkin modes generate the structural stiffness, in-plane loading, and aerodynamic coupling matrices, these are assembled into a state-space system, and scipy's eigenvalue solver determines stability across a sweep of dynamic pressure values.

## Validation

![Validation](docs/validation.png)

The figure above contains four validation panels:

**(a) Frequency coalescence (4 modes).** As the nondimensional dynamic pressure lambda increases, the frequencies of Mode 1 and Mode 2 approach each other and merge at lambda_cr = 340.6. This frequency coalescence is the classical mechanism of panel flutter and matches the qualitative behavior described in the literature (Dowell, "Panel Flutter: A Review of the Aeroelastic Stability of Plates and Shells," AIAA Journal, Vol. 8, No. 3, 1970).

**(b) Stability diagram (4 modes).** The growth rate Re(p) of all eigenvalues remains at zero (neutral stability) below the flutter boundary, and one branch becomes positive immediately above it. The sharp transition confirms clean detection of the Hamiltonian Hopf bifurcation.

**(c) Convergence study.** The critical lambda is computed with 2 through 16 Galerkin modes. The 2-mode numerical result (274.0) matches the exact analytical formula lambda_cr = 45 pi^4 / 16 = 273.96 to machine precision (relative error 6.2e-14). With increasing modes, the converged value is lambda_cr = 343.4. The non-monotonic convergence (2-mode value is lower than the converged result) is a known property of Galerkin approximations for non-conservative systems (Bolotin, "Nonconservative Problems of the Theory of Elastic Stability," 1963). The 2-mode result is conservative: it predicts flutter at a lower dynamic pressure than the converged boundary.

**(d) In-plane loading.** As the compressive in-plane load R_x approaches the Euler buckling load (R_x / R_x,cr = 1), the flutter boundary drops monotonically from lambda_cr = 343 to approximately 270. This coupling between buckling and flutter is physically expected: compressive preload softens the panel, making it more susceptible to aerodynamic instability.

| Metric | Reference | Predicted | Agreement |
|--------|-----------|-----------|-----------|
| lambda_cr (2-mode, analytical) | 273.963 (exact: 45 pi^4 / 16) | 273.963 | 6.2e-14 relative error |
| lambda_cr (converged, 16 modes) | 343.4 (self-converged) | 343.4 | Converged to 0.01 across N=12 to N=16 |

## How to Run

```bash
# Clone the repository
git clone https://github.com/joelvarun/panel-flutter-galerkin.git
cd panel-flutter-galerkin

# Install dependencies
pip install -r requirements.txt

# Run the demo (generates docs/validation.png and prints results)
python examples/flutter_boundary.py
```

### Using the solver in your own scripts

```python
from panel_flutter import PanelFlutterSolver, PanelProperties, FlowProperties

# Nondimensional analysis
solver = PanelFlutterSolver(n_modes=8)
result = solver.find_flutter_boundary(lam_range=(0, 500))
print(f"Critical lambda: {result.lambda_cr:.2f}")

# Dimensional analysis for a specific panel and flow
panel = PanelProperties(
    length=0.5,          # 500 mm panel
    thickness=0.001,     # 1 mm thick
    density=2700.0,      # aluminum
    modulus=70e9,
    poisson=0.3,
)
flow = FlowProperties(mach=2.0, density=0.4)

v_cr = solver.critical_velocity(panel, flow, result.lambda_cr)
print(f"Critical velocity: {v_cr:.1f} m/s")

# Frequency tracking for coalescence plots
lambdas, eigenvalues = solver.frequency_tracking(lam_range=(0, 400))

# With in-plane compressive load (fraction of buckling load)
import numpy as np
r_x = 0.5 * np.pi**2   # 50% of Euler buckling load
result_loaded = solver.find_flutter_boundary(lam_range=(0, 500), r_x=r_x)
```

## Example Output

```
Panel Flutter Analysis: 2D Simply-Supported Panel
Aerodynamics: First-Order (Linear) Piston Theory

Convergence Table
     N    lambda_cr
     2       274.0
     3       352.4
     4       340.6
     5       343.7
     6       343.1
     8       343.3
    10       343.3
    12       343.4
    16       343.4

  Analytical 2-mode: lambda_cr = 273.9631
  2-mode verification: PASS (error = 6.16e-14)

Dimensional Example
  Panel: 500 mm x 1.0 mm aluminum
  Flexural rigidity: D = 6.4103 N*m
  Flow: M = 2.0, rho_inf = 0.4 kg/m^3
  Critical lambda: 343.30
  Critical velocity: 276.1 m/s
  Critical dynamic pressure: 15246.3 Pa
```

## Formulation

The nondimensional governing equation for a 2D simply-supported panel in supersonic flow is:

```
w'''' + R_x * w'' + w_tt + lambda * w' + g_a * w_t = 0
```

where primes denote spatial derivatives (d/dxi), dots denote time derivatives (d/dtau), and:

- `lambda = rho_inf * V^2 * a^3 / (D * beta)` is the nondimensional dynamic pressure
- `g_a = rho_inf * V * a^2 / (beta * sqrt(D * rho_s * h))` is the aerodynamic damping parameter
- `R_x = -N_x * a^2 / D` is the in-plane load ratio (positive = compression)
- `beta = sqrt(M^2 - 1)` is the Prandtl-Glauert factor
- `D = E * h^3 / (12 * (1 - nu^2))` is the flexural rigidity

The Galerkin expansion `w(xi, tau) = sum q_n(tau) * sin(n * pi * xi)` reduces this PDE to a system of coupled ODEs, which is cast as a first-order state-space eigenvalue problem and solved with scipy.

## References

- Dowell, E.H., "Panel Flutter: A Review of the Aeroelastic Stability of Plates and Shells," AIAA Journal, Vol. 8, No. 3, 1970.
- Dowell, E.H., "Nonlinear Oscillations of a Fluttering Plate," AIAA Journal, Vol. 4, No. 7, 1966.
- Bolotin, V.V., "Nonconservative Problems of the Theory of Elastic Stability," Pergamon Press, 1963.
- Bisplinghoff, R.L., Ashley, H., and Halfman, R.L., "Aeroelasticity," Addison-Wesley, 1955.
