"""Machine-checkable proofs about tree-ensemble credit models."""
from .model import Ensemble, UnsupportedModel, load
from .search import MonotoneResult, RecourseResult, check_monotone, find_recourse
from .checker import CertificateError, check_certificate

__version__ = "0.1.0"
__all__ = ["Ensemble", "UnsupportedModel", "load", "check_monotone", "find_recourse",
           "MonotoneResult", "RecourseResult", "check_certificate", "CertificateError"]
