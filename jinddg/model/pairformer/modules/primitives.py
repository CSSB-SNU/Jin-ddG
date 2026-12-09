import math
from enum import Enum
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Float
from scipy.stats import truncnorm


def _trunc_normal_init(
    weights: Float[torch.Tensor, "fan_out fan_in"],
    scale: float = 1.0,
    a: float = -2,
    b: float = 2,
    fan: Literal["in", "out", "avg"] = "in",
) -> None:
    """Initialize weights with truncated normal distribution."""
    fan_out, fan_in = weights.shape
    if fan == "in":
        f = fan_in
    elif fan == "out":
        f = fan_out
    elif fan == "avg":
        f = (fan_in + fan_out) / 2
    else:
        msg = f"Invalid fan option: {fan}. Choose from 'in', 'out', 'avg'."
        raise ValueError(msg)

    scale = scale / max(1, f)
    std = math.sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=weights.numel())
    samples = np.reshape(samples, weights.shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device, dtype=weights.dtype))


class _Init:
    """An initializer with its arguments bound. Python 3.13 makes functools.partial a method descriptor,
    which Enum no longer registers as a member, so the values are plain callables instead."""

    def __init__(self, fn, **kwargs):
        self.fn, self.kwargs = fn, kwargs

    def __call__(self, data):
        return self.fn(data, **self.kwargs)


class InitType(Enum):
    """Enum for initialization types."""

    DEFAULT = _Init(_trunc_normal_init, scale=1.0)
    RELU = _Init(_trunc_normal_init, scale=2.0)
    NORMAL = _Init(nn.init.kaiming_normal_, nonlinearity="linear")
    GLOROT = _Init(nn.init.xavier_uniform_)
    GATING = _Init(nn.init.zeros_)
    ZERO = _Init(nn.init.zeros_)  # noqa: PIE796
    ONE = _Init(nn.init.ones_)

    def apply(self, data: torch.Tensor) -> None:
        """Apply the initialization to weights and bias."""
        self.value(data)


class Linear(nn.Linear):
    """A Linear layer with built-in nonstandard initializations.

    Parameters
    ----------
    in_features : int
        Size of each input sample.
    out_features : int
        Size of each output sample.
    bias : bool
        If set to `False`, the layer will not learn an additive bias.
    dtype : torch.dtype, optional
        The desired data type of the layer.
    init : str
        The initializer to use. Supported options are:
        - "default": LeCun fan-in truncated normal initialization.
        - "relu": He initialization using a truncated normal distribution.
        - "normal": Normal initialization with standard deviation `1/sqrt(fan_in)`.
        - "glorot": Fan-average Glorot uniform initialization.
        - "gating": Weights=0, Bias=1.
        - "zero": Weights=0, Bias=0.
        - "one": Weights=1, Bias=0.

    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        dtype: torch.dtype | None = None,
        init: Literal[
            "default",
            "relu",
            "normal",
            "glorot",
            "gating",
            "zero",
            "one",
        ] = "default",
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        self.init = init
        InitType[init.upper()].apply(self.weight)
        if self.bias is not None:
            if init == "gating":
                InitType["ONE"].apply(self.bias)
            if init in {"zero", "one"}:
                InitType["ZERO"].apply(self.bias)


class Dropout(nn.Module):
    """Dropout layer that can drop entire rows or columns.

    Parameters
    ----------
    broadcast_dim : int, optional
        Dimension to broadcast the dropout mask over. If None, standard dropout is
        applied.
    p_drop : float
        Probability of dropping a unit.

    """

    def __init__(
        self,
        broadcast_dim: int | None = None,
        p_drop: float = 0.15,
    ) -> None:
        super().__init__()
        self.broadcast_dim = broadcast_dim
        self.p_drop = p_drop

    def forward(self, x: Float[torch.Tensor, "*"]) -> Float[torch.Tensor, "*"]:
        """Forward pass."""
        if not self.training or self.p_drop == 0.0:
            return x
        shape = list(x.shape)
        if self.broadcast_dim is not None:
            shape[self.broadcast_dim] = 1
        mask = torch.rand(shape, device=x.device, dtype=x.dtype) > self.p_drop
        return x * mask / (1.0 - self.p_drop)
