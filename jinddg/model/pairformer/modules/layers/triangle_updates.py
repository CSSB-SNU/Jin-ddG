import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from cuequivariance_torch import triangle_attention, triangle_multiplicative_update
from einops import rearrange
from jaxtyping import Bool, Float

from jinddg.model.pairformer import typecheck
from jinddg.model.pairformer.modules import kernels
from jinddg.model.pairformer.modules.exceptions import ImplementationType, InvalidImplementationError
from jinddg.model.pairformer.modules.primitives import Linear

from .ops import sigmoid_gate

# cuequivariance casts the bias to each kernel's preferred dtype (float32 on
# non-SM100f, q.dtype on SM100f) and emits a per-call performance advisory. The
# cast is correct and cheap for this small tensor, so silence the advisory
# process-wide: a scoped filter would not catch it when the warning fires during
# torch.compile/dynamo tracing of the kernel.
warnings.filterwarnings(
    "ignore",
    message=".*kernel expects bias to be.*",
    category=UserWarning,
)


class TriangleMultiplication(nn.Module):
    """Unified implementation of triangular multiplicative update.

    Parameters
    ----------
    d_pair : int
        Dimension of pair representation.
    d_hidden : int | None
        Hidden dimension for left/right projections. Defaults to ``d_pair`` when *None*.
        Not supported with the TRITON implementation.
    outgoing : bool
        Whether to use outgoing edges.
    implementation : ImplementationType
        Implementation to use.

    """

    def __init__(
        self,
        d_pair: int = 128,
        *,
        d_hidden: int | None = None,
        outgoing: bool = True,
        implementation: ImplementationType = ImplementationType.PYTORCH,
    ) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.implementation = implementation

        if d_hidden is None:
            d_hidden = d_pair

        if d_hidden != d_pair and implementation == ImplementationType.TRITON:
            msg = (
                f"d_hidden != d_pair ({d_hidden} != {d_pair}) is not "
                f"supported with TRITON implementation"
            )
            raise ValueError(msg)

        self.ln_pair = nn.LayerNorm(d_pair)
        self.to_left = Linear(d_pair, d_hidden, bias=False, init="default")
        self.to_left_gate = Linear(d_pair, d_hidden, bias=False, init="zero")
        self.to_right = Linear(d_pair, d_hidden, bias=False, init="default")
        self.to_right_gate = Linear(d_pair, d_hidden, bias=False, init="zero")

        self.ln_out = nn.LayerNorm(d_hidden)
        self.to_gate = Linear(d_pair, d_pair, bias=False, init="zero")
        self.to_out = Linear(d_hidden, d_pair, bias=False, init="zero")

    def _kernel_tm1(self, pair: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.implementation == ImplementationType.PYTORCH:
            left = sigmoid_gate(self.to_left_gate(pair), self.to_left(pair))
            right = sigmoid_gate(self.to_right_gate(pair), self.to_right(pair))
            return left, right

        if self.implementation == ImplementationType.TRITON:
            return kernels.triton_tm1(
                pair,
                self.to_left.weight.T,
                self.to_left_gate.weight.T,
                self.to_right.weight.T,
                self.to_right_gate.weight.T,
            )

        raise InvalidImplementationError(self.implementation)

    def _kernel_tm2(self, pair: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.implementation == ImplementationType.PYTORCH:
            return sigmoid_gate(self.to_gate(pair), self.to_out(out))

        if self.implementation == ImplementationType.TRITON:
            return kernels.triton_tm2(
                pair,
                out,
                self.to_gate.weight.T,
                self.to_out.weight.T,
            )

        raise InvalidImplementationError(self.implementation)

    @typecheck
    def forward(
        self,
        pair: Float[torch.Tensor, "B L L d_pair"],
        mask: Bool[torch.Tensor, "B L"] | None = None,
    ) -> Float[torch.Tensor, "B L L d_pair"]:
        """Forward pass."""
        if self.implementation == ImplementationType.CUEQUIVARIANCE:
            return self._forward_cuequivariance(pair, mask)

        pair = self.ln_pair(pair)
        left, right = self._kernel_tm1(pair)

        if mask is not None:
            mask_2d = mask.unsqueeze(-1) & mask.unsqueeze(-2)
            left = left * mask_2d[..., None]
            right = right * mask_2d[..., None]

        if self.outgoing:
            out = torch.einsum("bikd,bjkd->bijd", left, right)
        else:
            out = torch.einsum("bkid,bkjd->bijd", left, right)

        out = self.ln_out(out)
        return self._kernel_tm2(pair, out)

    def _forward_cuequivariance(
        self,
        pair: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        mask_2d = None
        if mask is not None:
            mask_2d = mask.unsqueeze(-1) & mask.unsqueeze(-2)

        return triangle_multiplicative_update(
            pair,
            direction="outgoing" if self.outgoing else "incoming",
            mask=mask_2d,
            norm_in_weight=self.ln_pair.weight,
            norm_in_bias=self.ln_pair.bias,
            p_in_weight=torch.cat(
                [self.to_left.weight, self.to_right.weight],
                dim=0,
            ),
            g_in_weight=torch.cat(
                [self.to_left_gate.weight, self.to_right_gate.weight],
                dim=0,
            ),
            norm_out_weight=self.ln_out.weight,
            norm_out_bias=self.ln_out.bias,
            p_out_weight=self.to_out.weight,
            g_out_weight=self.to_gate.weight,
        )


class TriangleAttention(nn.Module):
    """Unified implementation of triangular gated self-attention.

    Parameters
    ----------
    d_pair : int
        Dimension of pair representation.
    n_head : int
        Number of attention heads.
    d_hidden : int | None
        Total hidden dimension for QKV projections.  Defaults to ``d_pair`` when *None*.
        Must be divisible by ``n_head``.
    starting : bool
        Whether the attention is around the "starting" node.
    use_self_attention : bool
        Whether to use self-attention.
    use_qk_norm : bool
        Whether to apply RMSNorm to query and key projections.
    implementation : ImplementationType
        Implementation to use.

    """

    def __init__(
        self,
        d_pair: int = 128,
        n_head: int = 4,
        *,
        d_hidden: int | None = None,
        starting: bool = True,
        use_self_attention: bool = True,
        use_qk_norm: bool = False,
        implementation: ImplementationType = ImplementationType.PYTORCH,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.starting = starting
        self.use_self_attention = use_self_attention
        self.use_qk_norm = use_qk_norm
        self.implementation = implementation

        if d_hidden is None:
            d_hidden = d_pair

        if d_hidden % n_head != 0:
            msg = f"d_hidden ({d_hidden}) must be divisible by n_head ({n_head})"
            raise ValueError(msg)

        self.ln_pair = nn.LayerNorm(d_pair)
        if use_self_attention:
            self.to_query = Linear(d_pair, d_hidden, bias=False, init="glorot")
            self.to_key = Linear(d_pair, d_hidden, bias=False, init="glorot")

            if use_qk_norm:
                d_head = d_hidden // n_head
                self.norm_query = nn.RMSNorm(d_head)
                self.norm_key = nn.RMSNorm(d_head)

        self.to_value = Linear(d_pair, d_hidden, bias=False, init="glorot")
        self.to_bias = Linear(d_pair, n_head, bias=False, init="default")
        self.to_gate = Linear(d_pair, d_hidden, bias=False, init="gating")
        self.to_out = Linear(d_hidden, d_pair, bias=False, init="zero")

    def _kernel_triangle_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        if self.implementation == ImplementationType.PYTORCH:
            query.mul_(query.shape[-1] ** -0.5)
            attention = torch.einsum("bhijd,bhikd->bhijk", query, key)
            attention = attention + bias[:, :, None, :, :]
            attention = F.softmax(attention, dim=-1)
            return torch.einsum("bhijk,bhikd->bhijd", attention, value)

        if self.implementation == ImplementationType.TRITON:
            return kernels.triton_triangle_attention_pair_bias(
                query,
                key,
                value,
                bias,
            )

        if self.implementation == ImplementationType.CUEQUIVARIANCE:
            q = rearrange(query, "B H L1 L2 D -> B L1 H L2 D")
            k = rearrange(key, "B H L1 L2 D -> B L1 H L2 D")
            v = rearrange(value, "B H L1 L2 D -> B L1 H L2 D")
            out = triangle_attention(q, k, v, bias.unsqueeze(1))
            return rearrange(out, "B L1 H L2 D -> B H L1 L2 D")  # ty: ignore[invalid-return-type]

        raise InvalidImplementationError(self.implementation)

    @typecheck
    def forward(
        self,
        pair: Float[torch.Tensor, "B L L d_pair"],
        mask: Bool[torch.Tensor, "B L"] | None = None,
    ) -> Float[torch.Tensor, "B L L d_pair"]:
        """Forward pass."""
        if not self.starting:
            pair = rearrange(pair, "B I J D -> B J I D").contiguous()
        pair = self.ln_pair(pair)
        value = self.to_value(pair)
        bias = self.to_bias(pair)

        value = rearrange(value, "B L L2 (H D) -> B H L L2 D", H=self.n_head)
        bias = rearrange(bias, "B L L2 H -> B H L L2")
        if mask is not None:
            bias = bias.masked_fill(
                ~mask[:, None, None, :], torch.finfo(bias.dtype).min
            )

        if self.use_self_attention:
            query = self.to_query(pair)
            key = self.to_key(pair)

            query = rearrange(query, "B L L2 (H D) -> B H L L2 D", H=self.n_head)
            key = rearrange(key, "B L L2 (H D) -> B H L L2 D", H=self.n_head)

            if self.use_qk_norm:
                query = self.norm_query(query)
                key = self.norm_key(key)

            out = self._kernel_triangle_attention(query, key, value, bias)
        else:
            attention = F.softmax(bias, dim=-1)
            out = torch.einsum("bhjk,bhikd->bhijd", attention, value)

        out = rearrange(out, "B H L L2 D -> B L L2 (H D)")
        out = sigmoid_gate(self.to_gate(pair), out)
        out = self.to_out(out)

        if not self.starting:
            out = rearrange(out, "B J I D -> B I J D")
        return out
