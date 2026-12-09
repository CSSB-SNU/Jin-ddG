import torch
import torch.nn as nn
from jaxtyping import Float

from jinddg.model.pairformer import typecheck
from jinddg.model.pairformer.modules import kernels
from jinddg.model.pairformer.modules.exceptions import ImplementationType, InvalidImplementationError
from jinddg.model.pairformer.modules.primitives import Linear

from .ops import swish_gate


class Transition(nn.Module):
    """Transition layer with SwiGLU activation.

    Parameters
    ----------
    d_hidden : int
        Dimension of the input and output features.
    n : int
        Expansion factor.
    implementation : ImplementationType
        Implementation to use.

    """

    def __init__(
        self,
        d_hidden: int = 128,
        n: int = 4,
        implementation: ImplementationType = ImplementationType.PYTORCH,
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.n = n
        self.implementation = implementation

        self.ln_in = nn.LayerNorm(d_hidden)
        self.expand_a = Linear(d_hidden, d_hidden * n, bias=False, init="glorot")
        self.expand_b = Linear(d_hidden, d_hidden * n, bias=False, init="glorot")
        self.squeeze = Linear(d_hidden * n, d_hidden, bias=False, init="zero")

    @typecheck
    def forward(self, x: Float[torch.Tensor, "*"]) -> Float[torch.Tensor, "*"]:
        """Forward pass."""
        x = self.ln_in(x)

        if self.implementation == ImplementationType.PYTORCH:
            a = self.expand_a(x)
            b = self.expand_b(x)
            x = swish_gate(a, b)
            return self.squeeze(x)

        if self.implementation == ImplementationType.TRITON:
            return kernels.triton_transition(
                x,
                self.expand_a.weight,
                self.expand_b.weight,
                self.squeeze.weight,
                self.n,
            )

        raise InvalidImplementationError(self.implementation)
