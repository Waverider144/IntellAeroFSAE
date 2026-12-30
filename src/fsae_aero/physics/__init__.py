"""IntellAero FSAE physics solvers (high-order AC-FR, h/p-AMR, cut-cell, IBM, FSI)."""

from .hp_ac_fr_solver import HPACFRConfig, HPAdaptationReport, HPAdaptiveACFRSolver

__all__ = ["HPACFRConfig", "HPAdaptationReport", "HPAdaptiveACFRSolver"]
