"""Import shim for the team-gm submodule's Pairformer.

The Pairformer stack only needs pure-torch math, but importing it drags in two
heavy / fragile top-level dependencies that are NEVER exercised under
``ImplementationType.PYTORCH``:

  * ``lightning.fabric.wrappers`` -- imported by ``team_gm.core.client`` and
    ``team_gm.core.callbacks.ema`` (``_FabricDataLoader`` / ``_FabricModule``),
    reached via ``team_gm/__init__.py`` -> ``from .core import ...``.
  * ``cuequivariance_torch`` -- imported at the top of
    ``team_gm.modules.layers.triangle_updates`` (``triangle_attention`` /
    ``triangle_multiplicative_update``); only called on the CUEQUIVARIANCE path.

Rather than installing those (a CUDA-matched cuequivariance wheel is brittle),
we inject minimal ``sys.modules`` stubs BEFORE importing ``team_gm``. ``triton``
(needed by ``team_gm.modules.kernels``) is a real dependency that ships with the
CUDA pytorch build, so it is left alone.

Usage::

    from jinddg.model._teamgm_import import Pairformer, ImplementationType
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

# team-gm is a SUBMODULE, vendored NEXT TO this file (jinddg/model/team-gm) since 2026-08-31 --
# only jinddg.model.model_multi_mut uses it, so it sits with its one consumer rather than at the
# repository root. `.parent`, not parents[N]: a depth-counting anchor is what breaks silently every
# time this file moves, and it has moved twice already.
_TEAMGM_SRC = Path(__file__).resolve().parent / "team-gm" / "src"


def _install_stub(name: str, attrs: dict[str, object]) -> None:
    """Register a stub module (and its parent packages) in sys.modules if the
    real package is absent. Never clobbers a genuinely importable package."""
    if name in sys.modules:
        return
    try:  # if the real thing is installed, use it
        __import__(name)
        return
    except Exception:  # noqa: BLE001 -- any import failure -> stub it
        pass
    # materialise parent packages (e.g. "lightning", "lightning.fabric")
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            mod = types.ModuleType(parent)
            mod.__path__ = []  # mark as package so submodule import works
            sys.modules[parent] = mod
            if i > 1:
                setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
    leaf = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(leaf, k, v)
    sys.modules[name] = leaf
    if len(parts) > 1:
        setattr(sys.modules[".".join(parts[:-1])], parts[-1], leaf)


def _unused(*_a, **_k):  # noqa: ANN002, ANN003
    raise RuntimeError(
        "team-gm CUEQUIVARIANCE/lightning path invoked, but only "
        "ImplementationType.PYTORCH is supported in this project."
    )


class _StubType:
    """Placeholder standing in for lightning's private wrapper classes.
    Only referenced in isinstance()/type annotations that we never hit."""


def _bootstrap() -> None:
    if str(_TEAMGM_SRC) not in sys.path:
        sys.path.insert(0, str(_TEAMGM_SRC))
    _install_stub(
        "lightning.fabric.wrappers",
        {"_FabricDataLoader": _StubType, "_FabricModule": _StubType},
    )
    _install_stub(
        "cuequivariance_torch",
        {"triangle_attention": _unused, "triangle_multiplicative_update": _unused},
    )


_bootstrap()

from team_gm.modules.blocks.pairformer import Pairformer, PairformerBlock  # noqa: E402
from team_gm.modules.exceptions import ImplementationType  # noqa: E402
from team_gm.modules.layers import OuterProduct  # noqa: E402

__all__ = ["ImplementationType", "OuterProduct", "Pairformer", "PairformerBlock"]
