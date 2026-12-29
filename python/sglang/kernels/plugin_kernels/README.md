# `plugin_kernels` — plugin kernel backend

The contracts of external kernel libraries that load as SGLang plugins and
replace a model's step with kernels specialized for one model, configuration
and platform. Today they serve small-batch decode and verify steps; prefill or
high-throughput specializations fit here too. `KernelBackend.PLUGIN` records
them; the [kernels README](../README.md) explains how a backend relates to the
operator groups. These are kernel plugins, not the platform plugins that add a
device.

## Layout

The code is split at the kernel/runtime boundary.

```
kernels/plugin_kernels/      # provider contracts and registration
  model_forward.py           #   complete target forwards from named providers
  megakernel/spec.py         #   shared megakernel contract and target-aware registry
  amd/spec.py                #   AMD monokernel contract and registry
  <hardware>/<model>/        #   thin wrappers around the library's kernels
srt/kernel_plugins/          # SGLang's integration
  nvidia/settings.py         #   NVIDIA provider launch settings
  <hardware>/binding.py      #   startup checks, weight observation, TP agreement,
                             #   CUDA graph coverage, forward dispatch and fallback,
                             #   and the runtime state handed to the plugin
```

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--model-forward-backend mono` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
| `xpu/` | `--enable-xpu-monokernel` | [sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) |

## How a plugin runs

A library registers its specs through the `sglang.srt.plugins` entry point.
With its server flag set, `srt/kernel_plugins/<hardware>/binding.py`:
- checks the spec against the resolved configuration at argument resolution,
  before the weights load, and stops the server listing every reason it cannot
  serve;
- builds the spec once the model is prepared;
- replaces that model's forward for the steps the spec covers; every other step
  runs the model's own forward.

The kernels stay in their libraries. Megakernel providers import the shared
contract from `sglang.kernels.plugin_kernels.megakernel.spec`. AMD monokernel providers import `sglang.kernels.plugin_kernels.amd.spec`. The
runtime integrations live in `sglang.srt.kernel_plugins.<hardware>`. Unit tests are in
`test/registered/unit/kernel_plugins/<hardware>/`.

## Launch compatibility

The launcher checks the resolved server arguments before loading weights. The
binding supplies conservative defaults for launch options such as pipeline
parallelism and speculative decoding. A provider can override a default by
listing the argument in `Requirements.server_args`. An empty set admits any
resolved value for that key. Use `config_disable_reasons` for constraints
involving multiple settings and `model_disable_reasons` for loaded-model
checks.

API v5 uses `Requirements.device_targets` for device targeting and replaces
`MegakernelSpec.features` with these argument-level requirements. Use `Requirements.ragged_verify_modes` to declare supported
speculative verify modes.

### Model forwards on ROCm

Register a [`ModelForwardSpec`](model_forward.py) for API 1.0 (`api_version=1`)
from the package's `sglang.srt.plugins` entry point. The command
`--model-forward-backend example` selects the matching registration
for the model and device. Omit the flag for SGLang's built-in forward.
Leave `--enable-megakernel` and `--enable-amd-monokernel` off when selecting a forward.

```python
from sglang.kernels.plugin_kernels.model_forward import register

register(
    architecture="ExampleForCausalLM",
    target="rocm",
    backend="example",
    path="example.forward:SPEC",
)
```

SGLang checks AMD launch requirements before starting HIP. After loading
weights and before sizing KV, each rank calls `build(model, hf_config, context)`.
All ranks must agree before SGLang installs either callable.

- `forward` preserves the loaded model's inputs and outputs. For prefill graphs,
  also provide `forward_body` and the two metadata methods described in
  [`SupportsPrefillBody`](megakernel/spec.py). Call the transformer module from
  `forward` so replay can temporarily replace its body.
- `build_draft` optionally builds a separate forward for the draft model.
  The target can name a `dspark_runtime` for the full decode round.
  Otherwise SGLang orchestrates proposal, verification and acceptance.
- A target can supply a `KVPoolLayout` with a page size, bytes per token and
  pool factory. SGLang adds the draft budget separately. An optional
  `prepare(*, token_to_kv_pool, req_to_token_pool, attn_backend)` on the built
  provider must tolerate repeated calls before graph capture.

Once a forward starts, failures propagate. Retrying the original model could
write the same KV entries twice.

### Out-of-tree platform selection

An out-of-tree platform can opt in with `PlatformCapabilities.supports_megakernel`
and return its device target from `get_megakernel_target()`. The method must
return the same target in the launcher, tokenizer, and workers without
initializing the device runtime. A general plugin registers an exact entry
with `register(architecture=..., target=..., path=...)`. Platform defaults
can use `find_target_registration()` to consult registration metadata before
loading a provider.

Pass `--enable-megakernel` to select an exact match and validate it against the
resolved launch settings. Without the flag, SGLang uses the ordinary model
path. An explicit request fails at startup if there is no exact match. The
launcher records the selection so a model worker can verify it against the
registrations loaded at startup.
Installation in an out-of-tree model worker requires the platform execution
lifecycle.

## Operators

An external kernel exposed as an operator registers into its logical group
(`ops/<group>/__init__.py`) with `KernelSpec(op="<group>.<name>",
backend=KernelBackend.PLUGIN,
target="sglang.kernels.plugin_kernels.<hardware>.<model>.<module>:<function>")`;
callers import the `ops.<group>` facade.
