# SPDX-License-Identifier: Apache-2.0
"""Install named target and draft forwards after loading weights and before KV sizing."""

from __future__ import annotations

import logging
from functools import wraps

from sglang.kernels.plugin_kernels.megakernel.spec import BuildContext
from sglang.kernels.plugin_kernels.model_forward import KVPoolLayout, resolve
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.kernel_plugins.amd.binding import (
    _gather_tp,
    config_disable_reasons,
    deadline_s,
)
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_exec,
    get_parallel,
    get_schedule,
)

logger = logging.getLogger(__name__)


def _resolve(hf_config, backend, expected=None, *, draft=False):
    from sglang.srt.platforms import current_platform

    if not current_platform.is_rocm():
        raise ValueError("--model-forward-backend currently requires ROCm")
    if draft:
        # The launcher selects the provider by target. Its draft builder
        # receives the draft configuration and checks the loaded model.
        _, (target_arch, _) = expected
        architectures = [target_arch]
    else:
        architectures = hf_config.architectures
    return resolve(
        architectures,
        target=current_platform.device_name,
        backend=backend,
        expected=expected,
    )


def validate_model_forward(server_args):
    """Check the final launch settings before any worker initializes HIP."""
    cfg = resolving_view(server_args)
    if cfg.model_forward_backend is None:
        return
    for name in ("enable_megakernel", "enable_amd_monokernel", "enable_xpu_monokernel"):
        if getattr(cfg, name):
            raise ValueError(
                f"--model-forward-backend cannot be used with --{name.replace('_', '-')}"
            )

    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config
    selection, spec = _resolve(hf_config, cfg.model_forward_backend)
    reasons = config_disable_reasons(
        spec=spec, cfg=cfg, tp_sizes=spec.tp_sizes, model_config=model_config
    )
    if reasons:
        raise ValueError(f"{spec.name} cannot serve this setup: " + ", ".join(reasons))
    server_args._model_forward_selection = (cfg.model_forward_backend, selection)


def forward_model_class(model_class, model_config, selection):
    """Select a loader subclass before quantization consumes checkpoint weights."""
    backend, _ = selection
    draft = model_config.is_draft_model
    _, spec = _resolve(
        model_config.hf_config,
        backend,
        selection,
        draft=draft,
    )
    if spec.model_class is None or (draft and spec.build_draft is None):
        return model_class
    selected = spec.model_class(model_class, draft=draft)
    if not isinstance(selected, type) or not issubclass(selected, model_class):
        raise TypeError("model forward must preserve the checkpoint loader class")
    return selected


def _agree(phase, run):
    """Propagate local errors before a peer enters the next phase."""
    try:
        result, identity = run()
        error = None
    except Exception as exc:
        identity, error = None, f"{type(exc).__name__}: {exc}"
    reports = _gather_tp((identity, error))
    if error or any(failure or other != identity for other, failure in reports):
        raise ValueError(f"model forward {phase} failed across TP ranks: {reports}")
    return result


def _dispatch(original, replacement):
    if not callable(replacement):
        raise TypeError("expected a callable model forward")

    @wraps(original)
    def forward(*args, **kwargs):
        return replacement(*args, **kwargs)

    return forward


def _install(*, server_args, model, hf_config, tokens_per_request, draft=False):
    """Stage both callables before publishing either on any TP rank."""

    def preflight():
        backend = get_exec().kernel.model_forward_backend
        selection, spec = _resolve(
            hf_config, backend, server_args._model_forward_selection, draft=draft
        )
        builder = spec.build_draft if draft else spec.build
        if spec.tp_sizes and get_parallel().tp_size not in spec.tp_sizes:
            raise ValueError(f"{spec.name} does not support this TP size")
        if not draft and spec.model_disable_reasons is not None:
            reasons = spec.model_disable_reasons(model, hf_config)
            if reasons:
                raise ValueError(", ".join(reasons))
        return (spec, builder), (
            backend,
            selection,
            spec.name,
            draft,
            builder is not None,
            tokens_per_request,
        )

    spec, builder = _agree("preflight", preflight)
    if builder is None:
        return

    def build():
        context = BuildContext(
            widths=(),
            tokens_per_request=tokens_per_request,
            deadline_s=deadline_s(get_device().watchdog_timeout),
        )
        built = builder(model, hf_config, context)
        forward = _dispatch(model.forward, built.forward)
        body = getattr(built, "forward_body", None)
        inner = None
        if body is not None:
            for name in ("refill_prefill_graph", "linear_prefill_graph_seqs"):
                if not callable(getattr(built, name, None)):
                    raise TypeError(f"forward_body requires {name}")
            from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
                _resolve_transformer_layer_model,
            )

            inner = _resolve_transformer_layer_model(model)
            if inner is model:
                raise ValueError("forward_body needs a separate transformer module")
            body = _dispatch(inner.forward, body)
        elif not draft and get_exec().graph.cuda_graph_config.prefill.backend in (
            "breakable",
            "full",
        ):
            raise ValueError("prefill graphs require forward_body")
        runtime = getattr(built, "dspark_runtime", "")
        if not isinstance(runtime, str) or (draft and runtime):
            raise TypeError("only the target can name a DSpark runtime")
        layout = getattr(built, "pool_layout", None)
        if layout is not None:
            if draft or not isinstance(layout, KVPoolLayout):
                raise TypeError("only the target can offer a KVPoolLayout")
            if layout.page_size != get_schedule().page_size:
                raise ValueError(
                    f"the model forward requires --page-size {layout.page_size}"
                )
        return (built, forward, inner, body), (
            spec.name,
            body is not None,
            hasattr(built, "prepare"),
            runtime,
            (layout.page_size, layout.bytes_per_token) if layout is not None else None,
        )

    built, forward, inner, body = _agree("build", build)
    if inner is not None:
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            set_external_prefill_body,
        )

        inner.forward = body
        set_external_prefill_body(model, built)
    model.forward = forward
    model.__dict__["_model_forward"] = built
    model._derived_weight_cache_error = (
        "Online weight updates are unsupported with --model-forward-backend "
        f"{get_exec().kernel.model_forward_backend}"
    )
    if get_parallel().tp_rank == 0:
        logger.info(
            "Installed model forward %s on ROCm (%s)",
            spec.name,
            "draft" if draft else "target",
        )


def install_model_forward(
    *,
    server_args,
    model,
    hf_config,
    is_draft,
    capture_tail_hooks,
    decode_num_tokens_per_req,
):
    """Select one installer after all model weight transforms."""
    if (
        not get_context().is_config_namespace_published("exec")
        or get_exec().kernel.model_forward_backend is None
    ):
        from sglang.srt.kernel_plugins.nvidia.binding import install_megakernel

        install_megakernel(
            model=model,
            hf_config=hf_config,
            capture_tail_hooks=capture_tail_hooks,
            is_draft=is_draft,
            launch_provider=getattr(server_args, "_nvidia_megakernel_provider", None),
        )
        return
    _install(
        server_args=server_args,
        model=model,
        hf_config=hf_config,
        tokens_per_request=decode_num_tokens_per_req(),
        draft=is_draft,
    )


def prepare_model_forward(runner):
    """Rebind provider resources before capture and after warmup resets."""
    built = runner.model.__dict__.get("_model_forward")
    if built is None:
        from sglang.srt.kernel_plugins.nvidia.binding import prepare_megakernel

        prepare_megakernel(runner)
    elif hasattr(built, "prepare"):

        def prepare():
            built.prepare(
                token_to_kv_pool=runner.token_to_kv_pool,
                req_to_token_pool=runner.req_to_token_pool,
                attn_backend=runner.attn_backend,
            )
            return None, None

        _agree("preparation", prepare)
