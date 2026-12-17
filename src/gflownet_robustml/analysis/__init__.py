"""Aggregation and plotting of the result files written by the experiment runners."""

from gflownet_robustml.analysis.aggregate import Curve, aggregate
from gflownet_robustml.analysis.load import load_metrics
from gflownet_robustml.analysis.report import build_report, build_sequence_report
from gflownet_robustml.analysis.sequence import (
    ReuseSaving,
    SequenceCurve,
    aggregate_sequence,
    reuse_savings,
)

__all__ = [
    "Curve",
    "ReuseSaving",
    "SequenceCurve",
    "aggregate",
    "aggregate_sequence",
    "build_report",
    "build_sequence_report",
    "load_metrics",
    "reuse_savings",
]
