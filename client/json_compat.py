"""Convert scientific-Python values into types accepted by stdlib JSON."""

from __future__ import annotations

import json

import numpy as np


def to_json_native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): to_json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_native(item) for item in value]
    return value


def dumps(value, **kwargs):
    return json.dumps(to_json_native(value), **kwargs)
