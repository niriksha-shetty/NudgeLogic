"""
decision_engine/__init__.py
===========================
Phase 2: Decision Engine, Constrained Policy Optimization & Multi-Action NBA Assignment.
"""
from decision_engine.segment_allocator import UpliftSegmenter, SegmentResult
from decision_engine.budget_optimizer import ConstrainedPolicyOptimizer, PolicyResult
from decision_engine.multi_action_policy import MultiActionEngine, ActionSpec, NBAResult

__all__ = [
    "UpliftSegmenter",
    "SegmentResult",
    "ConstrainedPolicyOptimizer",
    "PolicyResult",
    "MultiActionEngine",
    "ActionSpec",
    "NBAResult",
]
