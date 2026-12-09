import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Bool, Float

from jinddg.model.pairformer import typecheck
from jinddg.model.pairformer.modules.primitives import Linear


class OuterProduct(nn.Module):
    """Outer product single represetation to pair representation.

    Parameters
    ----------
    d_single : int
        Dimension of single representation.
    d_pair : int
        Dimension of pair representation.
    d_hidden : int
        Dimension of hidden layer.

    """

    def __init__(
        self,
        d_single: int,
        d_pair: int,
        d_hidden: int = 32,
    ) -> None:
        super().__init__()

        self.ln_single = nn.LayerNorm(d_single)
        self.to_left = Linear(d_single, d_hidden, bias=False, init="default")
        self.to_right = Linear(d_single, d_hidden, bias=False, init="default")
        self.to_out = Linear(d_hidden * d_hidden, d_pair, bias=True, init="zero")

    @typecheck
    def forward(
        self,
        single: Float[torch.Tensor, "B L d_single"],
    ) -> Float[torch.Tensor, "B L L d_pair"]:
        """Forward pass."""
        single = self.ln_single(single)
        left = self.to_left(single)
        right = self.to_right(single)

        out = torch.einsum("bid,bje->bijde", left, right)
        out = rearrange(out, "B L1 L2 d1 d2 -> B L1 L2 (d1 d2)")
        return self.to_out(out)


class OuterProductMean(nn.Module):
    """Outer product mean of MSA representation to pair representation.

    Normalization uses ``clamp(min=1)`` on the mask count instead of adding a
    small epsilon, following the Boltz approach.  AlphaFold3 and Protenix add
    ``eps`` (1e-3) to the denominator.

    Parameters
    ----------
    d_msa : int
        Dimension of MSA representation.
    d_pair : int
        Dimension of pair representation.
    d_hidden : int
        Dimension of hidden layer.

    """

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_hidden: int = 32,
    ) -> None:
        super().__init__()

        self.ln_msa = nn.LayerNorm(d_msa)
        self.to_left = Linear(d_msa, d_hidden, bias=False)
        self.to_right = Linear(d_msa, d_hidden, bias=False)
        self.to_out = Linear(d_hidden * d_hidden, d_pair, bias=True, init="zero")

    @typecheck
    def forward(
        self,
        msa: Float[torch.Tensor, "B M L d_msa"],
        mask: Bool[torch.Tensor, "B M L"] | None = None,
    ) -> Float[torch.Tensor, "B L L d_pair"]:
        """Forward pass."""
        msa = self.ln_msa(msa)
        left = self.to_left(msa)
        right = self.to_right(msa)

        if mask is None:
            mask = torch.ones(msa.shape[:3], dtype=torch.bool, device=msa.device)

        left = left * mask[..., None]
        right = right * mask[..., None]
        out = torch.einsum("bmid,bmje->bijde", left, right)
        out = rearrange(out, "B L1 L2 D1 D2 -> B L1 L2 (D1 D2)")

        norm = torch.einsum("bmi,bmj->bij", mask.float(), mask.float())
        out = out / norm.clamp(min=1)[..., None]

        return self.to_out(out)
