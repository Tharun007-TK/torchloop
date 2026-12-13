"""Edge deployment utilities for torchloop.

    from torchloop.edge import deploy_to_edge, estimate_model, to_c_array
"""

from torchloop.edge.deploy import deploy_to_edge
from torchloop.edge.estimate import estimate_model
from torchloop.edge.firmware import (
    DEVICE_PROFILES,
    check_device_budget,
    estimate_tensor_arena,
    to_c_array,
)
from torchloop.edge.ops import check_ops

__all__ = [
    "DEVICE_PROFILES",
    "check_ops",
    "check_device_budget",
    "deploy_to_edge",
    "estimate_model",
    "estimate_tensor_arena",
    "to_c_array",
]
