# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for a named provider using the shared megakernel contract."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.plugin_kernels.megakernel import spec as api
from sglang.srt.kernel_plugins import model_forward as binding
from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import bind_dspark_runtime
from sglang.srt.runtime_context import (
    get_parallel,
    get_schedule,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Identity()

    def forward(self, input_ids, positions, forward_batch):
        return input_ids


class Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()

    def forward(self, input_ids, positions, forward_batch, *, scale=1):
        return self.model(input_ids, positions, forward_batch) * scale


class Provider:
    widths = ()
    pool_layout = api.KVPoolLayout(page_size=128, bytes_per_token=16, build=object)
    dspark_runtime = f"{__name__}:Runtime"

    def __init__(self, model, *_):
        self.model = model

    def plan(self, input_ids, forward_batch, **kwargs):
        return api.Step("prefill", input_ids.numel())

    plan_body = plan

    def forward(self, step, original, *args, **kwargs):
        return self.model.model(*args) * kwargs.get("scale", 1)

    def refill_prefill_graph(self, metadata, forward_batch):
        pass

    def linear_prefill_graph_seqs(self, backend):
        return None

    def forward_body(self, step, original, x, *args):
        return x + 1


class Runtime:
    bindings = {"verify_executor"}
    target_graph_runner = draft_graph_runner = None

    def __init__(self, binding, built):
        self.executor = binding.pull("verify_executor")


SPEC = api.MegakernelSpec(
    name="tower",
    max_rows=0,
    api_version=api.MEGAKERNEL_API_VERSION,
    requires=api.Requirements(
        device_targets=frozenset({"rocm"}), tp_sizes=frozenset({1})
    ),
    numerics=api.Numerics(api.NumericsKind.BITWISE),
    build=Provider,
)


class TestModelForward(CustomTestCase):
    def test_registration_is_exact_and_matches_the_launcher(self):
        platform = SimpleNamespace(is_rocm=lambda: True, device_name="rocm")
        with (
            patch.dict(api._REGISTRY, clear=True),
            patch("sglang.srt.platforms.current_platform", platform),
        ):
            path = f"{__name__}:SPEC"
            api.register(architecture="Tower", path=path)
            with self.assertRaisesRegex(ValueError, "no model forward"):
                binding._resolve(["Tower"])
            api.register(architecture="Tower", target="rocm", path=path)
            key, spec = binding._resolve(["Tower"])
            self.assertEqual(key, ("Tower", path))
            self.assertIs(spec, SPEC)
            with self.assertRaisesRegex(ValueError, "differs from launcher"):
                binding._resolve(["Tower"], ("Tower", "other:SPEC"))

    def test_peer_failure_leaves_both_forwards_intact(self):
        args = ServerArgs(model_path="dummy", model_forward_backend="mono")
        publish(args, role="test")
        self.addCleanup(reset_context)
        args._model_forward_selection = ("Tower", f"{__name__}:SPEC")
        model = Tower()
        signature = inspect.signature(model.forward)
        x = torch.tensor(2)

        def install():
            binding._install(
                server_args=args,
                model=model,
                hf_config=SimpleNamespace(architectures=["Tower"]),
                tokens_per_request=1,
            )

        failures = iter((None, "peer build error"))

        def reports(report):
            return [report, (report[0], next(failures))]

        with (
            get_parallel().override(tp_group=SimpleNamespace(world_size=1), tp_rank=0),
            get_schedule().override(page_size=128),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch.object(
                binding, "_resolve", return_value=(args._model_forward_selection, SPEC)
            ),
        ):
            with (
                patch.object(binding, "_gather_tp", side_effect=reports),
                self.assertRaisesRegex(ValueError, "peer build error"),
            ):
                install()
            with (
                patch.object(Provider, "forward_body", None),
                self.assertRaisesRegex(ValueError, "SupportsPrefillBody"),
            ):
                install()
            self.assertEqual(model(x, None, None, scale=3).item(), 6)
            self.assertNotIn("forward", vars(model))
            self.assertNotIn("forward", vars(model.model))
            install()
            self.assertEqual(inspect.signature(model.forward), signature)
            self.assertEqual(model(x, None, None, scale=3).item(), 9)
            model.model.forward = lambda x, *_: x + 5
            self.assertEqual(model(x, None, None, scale=3).item(), 21)
            executor = object()
            runtime = bind_dspark_runtime(
                SimpleNamespace(_verify_executor=executor), model
            )
            self.assertIs(runtime.executor, executor)


if __name__ == "__main__":
    unittest.main()
