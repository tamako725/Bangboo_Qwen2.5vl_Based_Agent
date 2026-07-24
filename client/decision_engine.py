"""Compatibility module for tools/tests that use the Rule-Based filename."""

import sys

import bundled_decision_engine as _implementation

sys.modules[__name__] = _implementation
