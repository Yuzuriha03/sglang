# SPDX-License-Identifier: Apache-2.0
"""Model forward API 1.0 for installed SGLang plugins."""

from __future__ import annotations

import importlib
from typing import Any, Callable, Optional, Protocol, Sequence

import msgspec
import torch

from sglang.kernels.plugin_kernels.amd.spec import (
    Feature,
    Numerics,
    Requirements,
)
from sglang.kernels.plugin_kernels.megakernel.spec import BuildContext

API_VERSION = 1  # Only breaking changes advance the major version.
_REGISTRY: dict[tuple[str, str, str], str] = {}


class KVPoolLayout(msgspec.Struct, frozen=True):
    """An optional target KV pool. SRT still owns slots, page allocation and the draft.

    The factory receives size (tokens), page_size, dtype and device by keyword.
    bytes_per_token includes all target layers on this rank, excluding the draft.
    """

    page_size: int
    bytes_per_token: int
    build: Callable[..., Any]

    def __post_init__(self):
        if self.page_size <= 0 or self.bytes_per_token <= 0 or not callable(self.build):
            raise ValueError(
                "a KV layout requires a positive budget and a pool factory"
            )


class BuiltModelForward(Protocol):
    """A bound forward with the loaded model's inputs and outputs.

    For graphs capturing only the transformer, also implement forward_body
    with the layer module's signature. Call that module normally from forward
    so SRT's temporary graph replay override takes effect. Implement
    refill_prefill_graph and linear_prefill_graph_seqs from SupportsPrefillBody
    when providing a body. Optional prepare runs before each graph capture.
    """

    def forward(self, *args: Any, **kwargs: Any) -> Any: ...


Builder = Callable[[torch.nn.Module, Any, BuildContext], BuiltModelForward]


class ModelForwardSpec(msgspec.Struct, frozen=True):
    """Build after weight transforms and before KV sizing.

    build_draft, when supplied, receives the draft's model and config. The
    target build can also name a SupportsDSparkRuntime for the whole round.
    Failures after selection abort startup or execution without an eager retry.
    """

    name: str
    api_version: int
    device_targets: frozenset[str]
    tp_sizes: frozenset[int]
    features: frozenset[Feature]
    requires: Requirements
    numerics: Numerics
    build: Builder
    build_draft: Optional[Builder] = None
    # A provider needing the untransformed checkpoint can subclass the stock
    # model and override load_weights. It must preserve the loader contract.
    model_class: Optional[Callable[..., type[torch.nn.Module]]] = None
    model_disable_reasons: Optional[Callable[[torch.nn.Module, Any], list[str]]] = None
    config_disable_reasons: Optional[Callable[[Any, Any], list[str]]] = None


def register(*, architecture: str, target: str, backend: str, path: str) -> None:
    """Register an exact, lazy binding independently of device megakernels."""
    key = (architecture, target, backend)
    if _REGISTRY.setdefault(key, path) != path:
        raise ValueError(
            f"model forward already registered for {key}: {_REGISTRY[key]}"
        )


def resolve(
    architectures: Sequence[str], *, target: str, backend: str, expected=None
) -> tuple[tuple[str, str], ModelForwardSpec]:
    """Use only import paths registered by plugins, never the CLI value."""
    for arch in architectures or ():
        path = _REGISTRY.get((arch, target, backend))
        if path:
            break
    else:
        raise ValueError(
            f"--model-forward-backend {backend!r} is not registered for "
            f"{architectures} on {target}"
        )
    registration = (arch, path)
    if expected is not None and (backend, registration) != expected:
        raise ValueError(
            f"worker model forward {backend, registration} differs from launcher {expected}"
        )
    module, _, attr = path.partition(":")
    spec = getattr(importlib.import_module(module), attr)
    if (
        not isinstance(spec, ModelForwardSpec)
        or type(spec.api_version) is not int
        or spec.api_version != API_VERSION
    ):
        raise ValueError(
            f"{path} must provide a ModelForwardSpec for API {API_VERSION}.0"
        )
    if target not in spec.device_targets:
        raise ValueError(f"{path} does not support {target}")
    return registration, spec
