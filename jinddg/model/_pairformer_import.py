"""Import shim for the Pairformer blocks in ``jinddg/model/pairformer``.

Usage::

    from jinddg.model._pairformer_import import Pairformer, ImplementationType
"""
from __future__ import annotations

import sys
import types


def _install_stub(name: str, attrs: dict[str, object]) -> None:
    """Register a stub module (and its parent packages) in sys.modules if the
    real package is absent. Never clobbers a genuinely importable package."""
    if name in sys.modules:
        return
    try:  # if the real thing is installed, use it
        __import__(name)
        return
    except Exception:  # any import failure -> stub it
        pass
    # materialise parent packages (e.g. "pkg", "pkg.sub")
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


def _unused(*_a, **_k):
    raise RuntimeError(
        "CUEQUIVARIANCE path invoked, but only "
        "ImplementationType.PYTORCH is supported in this project."
    )


def _bootstrap() -> None:
    _install_stub(
        "cuequivariance_torch",
        {"triangle_attention": _unused, "triangle_multiplicative_update": _unused},
    )


_bootstrap()

from jinddg.model.pairformer.modules.blocks.pairformer import Pairformer, PairformerBlock
from jinddg.model.pairformer.modules.exceptions import ImplementationType
from jinddg.model.pairformer.modules.layers import OuterProduct

__all__ = ["ImplementationType", "OuterProduct", "Pairformer", "PairformerBlock"]
