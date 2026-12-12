"""Allowlist the classes our own caches persist, so torch 2.6 can read them back.

PyTorch 2.6 defaults ``torch.load`` to ``weights_only=True``, which refuses anything outside a
small allowlist of builtins. The AV-latent handoff cache persists a ``comfy.nested_tensor.NestedTensor``
inside its payload, so every read raised

    Unsupported global: GLOBAL comfy.nested_tensor.NestedTensor

and the cache was written and never reused: a segment asked to continue from its predecessor
rendered from its prompt alone.

Import this module before any cache read. It has no package-relative imports on purpose, so it
can be unit-tested outside ComfyUI's import machinery.
"""
from __future__ import annotations

_installed = False


def install() -> bool:
    """Allowlist NestedTensor. Returns True when the allowlist is in place."""
    global _installed
    if _installed:
        return True
    try:
        import torch

        from comfy.nested_tensor import NestedTensor

        add = getattr(torch.serialization, "add_safe_globals", None)
        if add is None:  # torch < 2.6 has no allowlist and needs none
            _installed = True
            return True
        add([NestedTensor])
        _installed = True
        return True
    except Exception:  # older torch, or the class moved: reads degrade to a cache miss
        return False

