"""Allowlist the classes our own caches persist, so a guarded torch can read them back.

torch.load now defaults to ``weights_only=True`` in builds where the unpickler refuses anything
outside an allowlist. The AV-latent handoff cache persists a ``comfy.nested_tensor.NestedTensor``
inside its payload, and its read site passes ``weights_only=True`` **explicitly**, so every read
raised

    Unsupported global: GLOBAL comfy.nested_tensor.NestedTensor

and the cache was written and never reused: a segment asked to continue from its predecessor
rendered from its prompt alone.

Import this module before any cache read. It has no package-relative imports on purpose, so it can
be unit-tested outside ComfyUI's import machinery.

``install()`` reports True only when the allowlist is actually in place. A build without
``add_safe_globals`` cannot be prepared, and the caller's explicit ``weights_only=True`` will still
fail, so saying True there would be a false success - it returns False and logs once.
"""
from __future__ import annotations

import logging

_installed = False
_reported = False

log = logging.getLogger("ComfyUI-MiniMax-H3-Motion-Director.torch_safe_globals")


def install() -> bool:
    """Allowlist NestedTensor. True only when a guarded load can read it afterwards."""
    global _installed, _reported
    if _installed:
        return True
    try:
        import torch

        from comfy.nested_tensor import NestedTensor

        add = getattr(torch.serialization, "add_safe_globals", None)
        if add is None:
            if not _reported:
                log.warning(
                    "torch %s has no add_safe_globals: the AV-latent handoff cache cannot be allowed "
                    "for weights_only reads, so those reads will keep failing and be skipped",
                    getattr(torch, "__version__", "?"),
                )
                _reported = True
            return False
        add([NestedTensor])
        _installed = True
        return True
    except Exception as exc:  # class moved, or comfy not importable: reads degrade to a miss
        if not _reported:
            log.warning("could not allowlist comfy NestedTensor for weights_only reads: %s", exc)
            _reported = True
        return False

