# SPDX-License-Identifier: Apache-2.0
"""Named ROCm forwards via the existing megakernel registry and dispatch."""

from __future__ import annotations

import logging

from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuildContext,
    KVPoolLayout,
    SupportsPrefillBody,
    find_spec_with_path,
    find_target_registration,
)
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.kernel_plugins.amd.binding import _gather_tp
from sglang.srt.kernel_plugins.nvidia import binding
from sglang.srt.plugins.hook_registry import HookSource
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_exec,
    get_parallel,
    get_schedule,
)

logger = logging.getLogger(__name__)


def _resolve(architectures, expected=None):
    from sglang.srt.platforms import current_platform

    if not current_platform.is_rocm():
        raise ValueError("--model-forward-backend mono requires ROCm")
    target = current_platform.device_name
    registration = find_target_registration(architectures, target=target)
    if not registration:
        raise ValueError(
            f"no model forward is registered for {architectures} on {target}"
        )
    if expected is not None and registration != expected:
        raise ValueError(
            f"worker provider {registration} differs from launcher {expected}"
        )
    spec, _, why = find_spec_with_path(
        architectures=[registration[0]], isa=target, allow_default=False
    )
    if spec is None:
        raise ValueError(why)
    return registration, spec


def validate_model_forward(server_args):
    cfg = resolving_view(server_args)
    if cfg.model_forward_backend is None:
        return
    if cfg.model_forward_backend != "mono":
        raise ValueError(
            f"unknown --model-forward-backend {cfg.model_forward_backend!r}"
        )
    for name in ("enable_megakernel", "enable_amd_monokernel", "enable_xpu_monokernel"):
        if getattr(cfg, name):
            raise ValueError(
                f"--model-forward-backend cannot be used with --{name.replace('_', '-')}"
            )
    model_config = model_config_of(server_args)
    hf = model_config.hf_config
    selection, spec = _resolve(hf.architectures)
    reasons = binding.provider_requirements(
        spec=spec, cfg=cfg, hf_config=hf, model_config=model_config
    )
    if reasons:
        raise ValueError(f"{spec.name} cannot serve this setup: " + ", ".join(reasons))
    server_args._model_forward_selection = selection


def install_megakernel_hooks(server_args, *, gpu_id):
    selection = getattr(server_args, "_model_forward_selection", None)
    if selection is None:
        return binding.install_megakernel_hooks(server_args, gpu_id=gpu_id)
    _, spec = _resolve(model_config_of(server_args).hf_config.architectures, selection)
    if spec.register_hooks is not None:
        binding.apply_provider_hooks(
            spec, HookSource(plugin_name=selection[1], dist_name=None)
        )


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


class _Views:
    """The model already receives the complete ForwardBatch at each entry."""

    def prefill_view(self):
        return None

    def forward_view(self, batch):
        return batch


def _install(*, server_args, model, hf_config, tokens_per_request, draft=False):
    """Stage both callables before publishing either on any TP rank."""

    def preflight():
        expected = server_args._model_forward_selection
        archs = [expected[0]] if draft else hf_config.architectures
        key, spec = _resolve(archs, expected)
        if get_parallel().tp_size not in spec.requires.tp_sizes:
            raise ValueError(f"{spec.name} does not support this TP size")
        if not draft and spec.model_disable_reasons is not None:
            if reasons := spec.model_disable_reasons(model, hf_config):
                raise ValueError(", ".join(reasons))
        return spec, (key, spec.name, draft, tokens_per_request)

    spec = _agree("preflight", preflight)

    def build():
        context = BuildContext(
            widths=(),
            tokens_per_request=tokens_per_request,
            deadline_s=binding.deadline_s(get_device().watchdog_timeout),
        )
        built = spec.build(model, hf_config, context)
        if not callable(built.plan) or not callable(built.forward):
            raise TypeError("a model forward must implement plan and forward")
        dispatch = binding._Dispatch(
            built=built, original=model.forward, binding=_Views()
        )
        inner = body = None
        if isinstance(built, SupportsPrefillBody):
            for fn in (
                built.plan_body,
                built.forward_body,
                built.refill_prefill_graph,
                built.linear_prefill_graph_seqs,
            ):
                if not callable(fn):
                    raise TypeError("SupportsPrefillBody requires callable methods")
            from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
                _resolve_transformer_layer_model,
            )

            inner = _resolve_transformer_layer_model(model)
            if inner is model:
                raise ValueError("forward_body needs a separate transformer module")
            body = dispatch.wrapped_body(inner.forward)
        elif not draft and get_exec().graph.cuda_graph_config.prefill.backend in (
            "breakable",
            "full",
        ):
            raise ValueError("prefill graphs require SupportsPrefillBody")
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
        return (built, dispatch.wrapped(), inner, body), (
            tuple(built.widths),
            body is not None,
            callable(getattr(built, "wrap_attention_backend", None)),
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
    model._derived_weight_cache_error = f"Online weight updates are unsupported with --model-forward-backend {get_exec().kernel.model_forward_backend}"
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
