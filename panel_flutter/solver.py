"""
Galerkin solver for 2D simply-supported panel flutter with piston theory.

Governing equation (nondimensional):

    w'''' + R_x * w'' + w_tt + lambda * w' + g_a * w_t = 0

where primes denote d/dxi, dots denote d/dtau, and:

    xi     = x / a                              (nondimensional coordinate)
    tau    = t * sqrt(D / (rho_s * h * a^4))    (nondimensional time)
    lambda = rho_inf * V^2 * a^3 / (D * beta)  (nondimensional dynamic pressure)
    g_a    = rho_inf * V * a^2 / (beta * sqrt(D * rho_s * h))  (aerodynamic damping)
    R_x    = -N_x * a^2 / D                    (in-plane load ratio, positive = compression)
    beta   = sqrt(M^2 - 1)
    D      = E * h^3 / (12 * (1 - nu^2))       (flexural rigidity)

Galerkin modes: phi_n(xi) = sin(n * pi * xi) for n = 1, ..., N

The aerodynamic coupling matrix element C(m,n) arises from the integral:
    integral_0^1 phi_n'(xi) * phi_m(xi) dxi

which evaluates to 4*m*n / (m^2 - n^2) when m+n is odd, and zero otherwise.
"""

import numpy as np
from scipy import linalg
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class PanelProperties:
    """Dimensional panel properties for a simply-supported flat panel."""
    length: float       # Panel streamwise length [m]
    thickness: float    # Panel thickness [m]
    density: float      # Material density [kg/m^3]
    modulus: float      # Young's modulus [Pa]
    poisson: float      # Poisson's ratio [-]

    @property
    def flexural_rigidity(self) -> float:
        """Plate flexural rigidity D [N*m]."""
        return self.modulus * self.thickness**3 / (12.0 * (1.0 - self.poisson**2))

    @property
    def mass_per_area(self) -> float:
        """Areal mass density [kg/m^2]."""
        return self.density * self.thickness


@dataclass
class FlowProperties:
    """Freestream properties for a supersonic flow (M > 1)."""
    mach: float         # Freestream Mach number
    density: float      # Freestream density [kg/m^3]

    @property
    def beta(self) -> float:
        """Prandtl-Glauert compressibility factor sqrt(M^2 - 1)."""
        if self.mach <= 1.0:
            raise ValueError("Mach number must be > 1 for supersonic piston theory")
        return np.sqrt(self.mach**2 - 1.0)


@dataclass
class FlutterResult:
    """Output of a flutter boundary computation."""
    lambda_cr: float                # Critical nondimensional dynamic pressure
    n_modes: int                    # Number of Galerkin modes used
    flutter_frequency: float        # Nondimensional frequency at coalescence
    q_cr: Optional[float] = None    # Dimensional critical dynamic pressure [Pa], if computed
    v_cr: Optional[float] = None    # Dimensional critical velocity [m/s], if computed


class PanelFlutterSolver:
    """
    Galerkin eigenvalue solver for 2D simply-supported panel flutter.

    The solver builds structural stiffness, in-plane loading, and aerodynamic
    coupling matrices for a user-specified number of sinusoidal Galerkin modes.
    Flutter onset is detected by scanning the nondimensional dynamic pressure
    parameter lambda and finding the value at which the largest real part of
    the state-space eigenvalues crosses zero.
    """

    def __init__(self, n_modes: int = 6):
        if n_modes < 2:
            raise ValueError("Need at least 2 modes for flutter analysis")
        self.n_modes = n_modes
        self._build_base_matrices()

    def _build_base_matrices(self):
        """Assemble structural stiffness and aerodynamic coupling matrices."""
        N = self.n_modes
        ns = np.arange(1, N + 1, dtype=float)

        # Structural stiffness: K_s(n,n) = (n*pi)^4
        self.K_struct = np.diag((ns * np.pi) ** 4)

        # In-plane loading stiffness: K_ip(n,n) = -(n*pi)^2
        # Multiply by R_x to get the contribution (positive R_x = compression)
        self.K_inplane = np.diag(-(ns * np.pi) ** 2)

        # Aerodynamic coupling from first-order piston theory.
        # C(m,n) = 4*m*n / (m^2 - n^2) when m+n is odd, zero otherwise.
        self.C_aero = np.zeros((N, N))
        for m in range(1, N + 1):
            for n in range(1, N + 1):
                if m != n and (m + n) % 2 == 1:
                    self.C_aero[m - 1, n - 1] = 4.0 * m * n / (m**2 - n**2)

    def build_system_matrix(self, lam: float, g_a: float = 0.0,
                            r_x: float = 0.0) -> np.ndarray:
        """
        Assemble the 2N x 2N state-space matrix.

        State vector x = [q_1 ... q_N, dq_1/dtau ... dq_N/dtau].
        Returns A such that dx/dtau = A * x.
        """
        N = self.n_modes
        K_total = self.K_struct + r_x * self.K_inplane + lam * self.C_aero

        A = np.zeros((2 * N, 2 * N))
        A[:N, N:] = np.eye(N)
        A[N:, :N] = -K_total
        A[N:, N:] = -g_a * np.eye(N)
        return A

    def eigenvalue_analysis(self, lam: float, g_a: float = 0.0,
                            r_x: float = 0.0) -> np.ndarray:
        """
        Compute eigenvalues of the state-space system.

        Returns 2N complex eigenvalues p. The panel is unstable (flutter)
        when max(Re(p)) > 0.
        """
        A = self.build_system_matrix(lam, g_a, r_x)
        return linalg.eigvals(A)

    def find_flutter_boundary(self, lam_range: Tuple[float, float] = (0.0, 500.0),
                              n_scan: int = 2000, g_a: float = 0.0,
                              r_x: float = 0.0,
                              tol: float = 1e-8) -> Optional[FlutterResult]:
        """
        Locate the critical lambda at flutter onset.

        Performs a coarse linear scan over lambda, then refines with bisection.
        Returns None if no instability is found within lam_range.
        """
        lo_bound, hi_bound = lam_range
        lambdas = np.linspace(lo_bound, hi_bound, n_scan)
        dl = lambdas[1] - lambdas[0]

        # Coarse scan
        flutter_lam = None
        for lam in lambdas:
            eigs = self.eigenvalue_analysis(lam, g_a, r_x)
            if np.max(np.real(eigs)) > tol:
                flutter_lam = lam
                break

        if flutter_lam is None:
            return None

        # Bisection refinement
        lo = max(flutter_lam - dl, lo_bound)
        hi = flutter_lam
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            eigs = self.eigenvalue_analysis(mid, g_a, r_x)
            if np.max(np.real(eigs)) > tol:
                hi = mid
            else:
                lo = mid

        lam_cr = 0.5 * (lo + hi)

        # Determine coalescence frequency at the flutter boundary
        eigs_at_cr = self.eigenvalue_analysis(lam_cr, g_a, r_x)
        pos_freqs = np.abs(np.imag(eigs_at_cr[np.imag(eigs_at_cr) > 1.0]))
        flutter_freq = float(np.median(pos_freqs)) if len(pos_freqs) > 0 else 0.0

        return FlutterResult(
            lambda_cr=lam_cr,
            n_modes=self.n_modes,
            flutter_frequency=flutter_freq,
        )

    def frequency_tracking(self, lam_range: Tuple[float, float] = (0.0, 400.0),
                           n_points: int = 600, g_a: float = 0.0,
                           r_x: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track eigenvalues across a sweep of lambda.

        Returns
        -------
        lambdas : (n_points,) array
        eigenvalues : (n_points, 2*N) complex array, sorted by imaginary part
        """
        lambdas = np.linspace(lam_range[0], lam_range[1], n_points)
        N = self.n_modes
        all_eigs = np.zeros((n_points, 2 * N), dtype=complex)

        prev_eigs = None
        for i, lam in enumerate(lambdas):
            eigs = self.eigenvalue_analysis(lam, g_a, r_x)
            if prev_eigs is not None:
                # Distance-based assignment for smooth tracking
                eigs = _match_eigenvalues(prev_eigs, eigs)
            else:
                eigs = eigs[np.argsort(np.imag(eigs))]
            all_eigs[i] = eigs
            prev_eigs = eigs.copy()

        return lambdas, all_eigs

    def convergence_study(self, mode_counts: Optional[list] = None,
                          lam_range: Tuple[float, float] = (0.0, 500.0),
                          g_a: float = 0.0, r_x: float = 0.0) -> dict:
        """
        Compute lambda_cr for several mode counts to assess convergence.

        Returns dict mapping n_modes -> lambda_cr.
        """
        if mode_counts is None:
            mode_counts = [2, 3, 4, 5, 6, 8, 10, 12]

        results = {}
        for n in mode_counts:
            solver = PanelFlutterSolver(n_modes=n)
            result = solver.find_flutter_boundary(
                lam_range=lam_range, n_scan=4000, g_a=g_a, r_x=r_x
            )
            results[n] = result.lambda_cr if result else None
        return results

    # ------------------------------------------------------------------ #
    # Analytical reference values
    # ------------------------------------------------------------------ #

    @staticmethod
    def analytical_2mode_critical_lambda() -> float:
        """
        Exact critical lambda for the undamped 2-mode case (no in-plane load).

        Derived from the frequency coalescence condition for 2 modes:

            det[K_s + lambda*C_a - omega^2 * I] = 0

        Setting the discriminant of the resulting quartic in omega^2 to zero
        gives lambda_cr = 45 * pi^4 / 16.
        """
        return 45.0 * np.pi**4 / 16.0

    # ------------------------------------------------------------------ #
    # Dimensional conversions
    # ------------------------------------------------------------------ #

    @staticmethod
    def dimensional_lambda(panel: PanelProperties, flow: FlowProperties,
                           velocity: float) -> float:
        """Compute nondimensional lambda from dimensional V, panel, and flow."""
        return (flow.density * velocity**2 * panel.length**3
                / (panel.flexural_rigidity * flow.beta))

    @staticmethod
    def critical_velocity(panel: PanelProperties, flow: FlowProperties,
                          lam_cr: float) -> float:
        """Back out the dimensional flutter velocity from lambda_cr."""
        return np.sqrt(
            lam_cr * panel.flexural_rigidity * flow.beta
            / (flow.density * panel.length**3)
        )

    @staticmethod
    def critical_dynamic_pressure(panel: PanelProperties, flow: FlowProperties,
                                  lam_cr: float) -> float:
        """Dimensional critical dynamic pressure q_cr = 0.5 * rho * V_cr^2."""
        v_cr = PanelFlutterSolver.critical_velocity(panel, flow, lam_cr)
        return 0.5 * flow.density * v_cr**2


def _match_eigenvalues(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """
    Reorder curr to best match prev using minimum-distance assignment.

    This prevents spurious jumps in eigenvalue tracking plots when modes
    exchange ordering.
    """
    n = len(prev)
    matched = np.empty_like(curr)
    used = set()
    # Greedy nearest-neighbor (adequate for smooth sweeps)
    for i in range(n):
        dists = np.abs(curr - prev[i])
        for j in np.argsort(dists):
            if j not in used:
                matched[i] = curr[j]
                used.add(j)
                break
    return matched
