"""
Panel flutter solver using Galerkin method with piston theory aerodynamics.

Solves the 2D simply-supported panel flutter eigenvalue problem to find
the critical dynamic pressure at flutter onset.
"""

from .solver import PanelFlutterSolver, PanelProperties, FlowProperties, FlutterResult

__all__ = [
    "PanelFlutterSolver",
    "PanelProperties",
    "FlowProperties",
    "FlutterResult",
]
