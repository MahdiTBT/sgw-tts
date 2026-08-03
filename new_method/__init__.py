"""
DMA Global Master Curve Package
================================

A publication-quality Python package for constructing DMA (Dynamic Mechanical
Analysis) master curves using global simultaneous optimization of all
time-temperature shift factors.

Main classes:
    DMADataReader     - Read and clean DMA frequency sweep data from T*.txt files
    GlobalMasterCurve - Build master curves via global optimization
    PronyFitter       - Fit Prony series (generalized Maxwell) to master curve
    TemperatureModels - Fit WLF, Arrhenius, and polynomial shift factor models

Quick start:
    from new_method import DMADataReader, GlobalMasterCurve, PronyFitter, TemperatureModels
    from new_method.utils import configure_plotting
"""

from .data_reader import DMADataReader
from .global_master_curve import GlobalMasterCurve, ShiftResult
from .prony_fitter import PronyFitter, PronyResult
from .temperature_models import TemperatureModels
from .comparison_methods import (
    PyviscoMethod, MastercurvesMethod,
    CFSMethod, MinArcLengthMethod, MNATMethod,
    MethodResult,
)
from .kramers_kronig_method import KramersKronigMethod
from .cdf_method import CDFMethod
from .utils import configure_plotting, compute_kk_score, generate_synthetic_dma

__version__ = '1.0.0'
__all__ = [
    'DMADataReader',
    'GlobalMasterCurve',
    'ShiftResult',
    'PronyFitter',
    'PronyResult',
    'TemperatureModels',
    'PyviscoMethod',
    'MastercurvesMethod',
    'CFSMethod',
    'MinArcLengthMethod',
    'MNATMethod',
    'KramersKronigMethod',
    'CDFMethod',
    'MethodResult',
    'configure_plotting',
    'compute_kk_score',
    'generate_synthetic_dma',
]
