# SPDX-License-Identifier: Apache-2.0
"""Model-specific safetensors iterator filtering for DeepSeek-V4.1."""

from __future__ import annotations

import re
from typing import Callable, Optional

_SKIP_PREFIXES = ("vision.", "aligner.", "image_", "mtp.")
_EXPERT_RE = re.compile(r"^layers\.\d+\.ffn\.experts\.(\d+)\.")
_SKIP_CURRENT: Optional[Callable[[str], bool]] = None


def make_v41_skip_filter(ep_start: int, ep_end: int) -> Callable[[str], bool]:
    def skip(name: str) -> bool:
        if name.startswith(_SKIP_PREFIXES):
            return True
        if "engram.embed." in name:
            return True
        match = _EXPERT_RE.match(name)
        if match is not None:
            expert = int(match.group(1))
            return not (ep_start <= expert < ep_end)
        return False

    return skip


def current_skip_filter() -> Optional[Callable[[str], bool]]:
    return _SKIP_CURRENT


def install_weight_filter(skip: Optional[Callable[[str], bool]]) -> None:
    """Install/replace the active filter; wrapping is idempotent."""
    global _SKIP_CURRENT
    _SKIP_CURRENT = skip

    import vllm.model_executor.model_loader.default_loader as default_loader
    import vllm.model_executor.model_loader.weight_utils as weight_utils

    def _wrap(orig):
        if getattr(orig, "_hpu_v41_filter_wrapped", False):
            return orig

        def wrapped(*args, **kwargs):
            predicate = _SKIP_CURRENT
            for name, tensor in orig(*args, **kwargs):
                if predicate is not None and predicate(name):
                    continue
                yield name, tensor

        wrapped._hpu_v41_filter_wrapped = True
        return wrapped

    for module in (default_loader, weight_utils):
        for attr in ("safetensors_weights_iterator", "multi_thread_safetensors_weights_iterator"):
            fn = getattr(module, attr, None)
            if fn is not None:
                setattr(module, attr, _wrap(fn))
