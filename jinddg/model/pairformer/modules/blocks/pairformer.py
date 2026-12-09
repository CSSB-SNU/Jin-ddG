import torch
from jaxtyping import Bool, Float
from pydantic import BaseModel, model_validator
from torch import nn
from torch.utils.checkpoint import checkpoint_sequential
from typing_extensions import Self

from jinddg.model.pairformer import typecheck
from jinddg.model.pairformer.modules.exceptions import ImplementationType
from jinddg.model.pairformer.modules.layers import (
    AttentionPairBias,
    Transition,
    TriangleAttention,
    TriangleMultiplication,
)
from jinddg.model.pairformer.modules.primitives import Dropout


class PairformerBlock(nn.Module):
    """A single Pairformer block."""

    def __init__(
        self,
        d_single: int = 384,
        d_pair: int = 128,
        n_head_tri_attention: int = 4,
        n_head_attention: int = 16,
        p_drop: float = 0.25,
        *,
        use_self_attention: bool = True,
        use_qk_norm: bool = False,
        implementation: ImplementationType = ImplementationType.PYTORCH,
    ) -> None:
        super().__init__()

        self.tri_multi_outgoing = TriangleMultiplication(
            d_pair=d_pair,
            outgoing=True,
            implementation=implementation,
        )
        self.tri_multi_incoming = TriangleMultiplication(
            d_pair=d_pair,
            outgoing=False,
            implementation=implementation,
        )
        self.tri_atten_starting = TriangleAttention(
            d_pair=d_pair,
            n_head=n_head_tri_attention,
            starting=True,
            use_self_attention=use_self_attention,
            use_qk_norm=use_qk_norm,
            implementation=implementation,
        )
        self.tri_atten_ending = TriangleAttention(
            d_pair=d_pair,
            n_head=n_head_tri_attention,
            starting=False,
            use_self_attention=use_self_attention,
            use_qk_norm=use_qk_norm,
            implementation=implementation,
        )
        self.drop_col = Dropout(broadcast_dim=2, p_drop=p_drop)
        self.drop_row = Dropout(broadcast_dim=1, p_drop=p_drop)
        self.transition_pair = Transition(
            d_pair,
            implementation=implementation
            if implementation != ImplementationType.CUEQUIVARIANCE
            else ImplementationType.TRITON,
        )

        self.attention_pair_bias = AttentionPairBias(
            d_single=d_single,
            d_pair=d_pair,
            n_head=n_head_attention,
            use_qk_norm=use_qk_norm,
        )
        self.transition_single = Transition(d_single)

    @typecheck
    def forward(
        self,
        pair: Float[torch.Tensor, "B L L d_pair"],
        single: Float[torch.Tensor, "B L d_single"],
        mask: Bool[torch.Tensor, "B L"] | None = None,
    ) -> tuple[
        Float[torch.Tensor, "B L L d_pair"],
        Float[torch.Tensor, "B L d_single"],
    ]:
        """Forward pass."""
        pair = pair + self.drop_row(self.tri_multi_outgoing(pair, mask))
        pair = pair + self.drop_row(self.tri_multi_incoming(pair, mask))
        pair = pair + self.drop_row(self.tri_atten_starting(pair, mask))
        pair = pair + self.drop_col(self.tri_atten_ending(pair, mask))
        pair = pair + self.transition_pair(pair)

        single = single + self.attention_pair_bias(single, pair, mask)
        single = single + self.transition_single(single)
        return pair, single


class Pairformer(nn.Module):
    """The Pairformer stack consisting of multiple Pairformer blocks."""

    class Config(BaseModel):
        """Configuration for Pairformer module."""

        d_single: int = 384
        d_pair: int = 128
        n_head_tri_attention: int = 4
        n_head_attention: int = 16
        p_drop: float = 0.25
        use_self_attention: bool = True
        use_qk_norm: bool = False
        implementation: ImplementationType = ImplementationType.PYTORCH
        n_block: int = 4
        n_checkpoint_segments: int | None = None

        @model_validator(mode="after")
        def check_checkpoint_segments(self) -> Self:
            """Check n_checkpoint_segments is valid."""
            if self.n_checkpoint_segments is None:
                return self
            if (
                self.n_checkpoint_segments > self.n_block
                or self.n_checkpoint_segments < 1
            ):
                msg = (
                    "n_checkpoint_segments must be between 1 and n_block. "
                    f"Got n_checkpoint_segments={self.n_checkpoint_segments} "
                    f"and n_block={self.n_block}."
                )
                raise ValueError(msg)
            return self

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

        self.blocks = nn.ModuleList(
            [
                PairformerBlock(
                    d_single=config.d_single,
                    d_pair=config.d_pair,
                    n_head_tri_attention=config.n_head_tri_attention,
                    n_head_attention=config.n_head_attention,
                    p_drop=config.p_drop,
                    use_self_attention=config.use_self_attention,
                    use_qk_norm=config.use_qk_norm,
                    implementation=config.implementation,
                )
                for _ in range(config.n_block)
            ],
        )

    @typecheck
    def forward(
        self,
        pair: Float[torch.Tensor, "B L L d_pair"],
        single: Float[torch.Tensor, "B L d_single"],
        mask: Bool[torch.Tensor, "B L"] | None = None,
    ) -> tuple[
        Float[torch.Tensor, "B L L d_pair"],
        Float[torch.Tensor, "B L d_single"],
    ]:
        """Forward pass."""
        if self.config.n_checkpoint_segments is None:
            for block in self.blocks:
                pair, single = block(pair, single, mask)
        else:

            def run_module(module):  # noqa: ANN001, ANN202
                def forward(inputs):  # noqa: ANN001, ANN202
                    p, s = inputs
                    return module(p, s, mask)

                return forward

            pair, single = checkpoint_sequential(
                [run_module(b) for b in self.blocks],
                segments=self.config.n_checkpoint_segments,
                use_reentrant=False,
                input=(pair, single),
            )

        return pair, single
