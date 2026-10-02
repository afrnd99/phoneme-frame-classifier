"""Speaker-independent frame-level phone classification on the German PD2 corpus."""

from .predict import PredictedSegment, Predictor

__all__ = ["Predictor", "PredictedSegment"]
