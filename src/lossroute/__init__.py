"""Measure how scalar objectives weight the cells of a training batch."""

from .audit import audit
from .reference import Batch, Grid, Objective, Reducer, coefficients, denominator, partition
from .render import to_html, to_json, to_text, write_html
from .report import Case, Report, Witness, compare
from .sweep import diagnostic_batches, matching_objectives

__version__ = "0.1.0"

__all__ = [
    "Batch",
    "Case",
    "Grid",
    "Objective",
    "Reducer",
    "Report",
    "Witness",
    "__version__",
    "audit",
    "coefficients",
    "compare",
    "denominator",
    "diagnostic_batches",
    "matching_objectives",
    "partition",
    "to_html",
    "to_json",
    "to_text",
    "write_html",
]
