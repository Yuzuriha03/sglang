# SPDX-License-Identifier: Apache-2.0
"""Provider selection, rank agreement and graph replay on a tiny CPU model."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from msgspec.structs import replace

from sglang.kernels.plugin_kernels import model_forward as api
from sglang.kernels.plugin_kernels.amd.spec import Numerics, NumericsKind, Requirements
from sglang.kernels.plugin_kernels.megakernel import spec as megakernel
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


class Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential()
        self.model.layers = torch.nn.Identity()

    def forward(self, x, *, scale=1):
        return self.model(x) * scale


class Provider:
    pool_layout = api.KVPoolLayout(page_size=128, bytes_per_token=16, build=object)
    dspark_runtime = f"{__name__}:Runtime"

    def __init__(self, model, *_):
        self.model = model

    def forward(self, *args, **kwargs):
        return self.model.model(*args) * kwargs.get("scale", 1)

    def refill_prefill_graph(self, metadata, forward_batch):
        pass

    def linear_prefill_graph_seqs(self, backend):
        return None

    def forward_body(self, x):
        return x + 1


class Runtime:
    bindings = {"verify_executor"}
    target_graph_runner = draft_graph_runner = None

    def __init__(self, binding, built):
        self.executor = binding.pull("verify_executor")


SPEC = api.ModelForwardSpec(
    name="tower",
    api_version=1,
    device_targets=frozenset({"cpu"}),
    tp_sizes=frozenset({1}),
    features=frozenset(),
    requires=Requirements(),
    numerics=Numerics(NumericsKind.BITWISE),
    build=Provider,
)
OLD = replace(SPEC, api_version=0)


class TestModelForward(CustomTestCase):
    def test_selection_is_exact_and_separate_from_megakernels(self):
        with (
            patch.dict(api._REGISTRY, clear=True),
            patch.dict(megakernel._REGISTRY, clear=True),
        ):
            for backend, attr in (("example", "SPEC"), ("old", "OLD")):
                api.register(
                    architecture="Tower",
                    target="cpu",
                    backend=backend,
                    path=f"{__name__}:{attr}",
                )
            megakernel.register(architecture="Tower", target="cpu", path="legacy:SPEC")
            self.assertIs(
                api.resolve(["Tower"], target="cpu", backend="example")[1], SPEC
            )
            self.assertEqual(
                megakernel.find_target_registration(["Tower"], target="cpu"),
                ("Tower", "legacy:SPEC"),
            )
            with self.assertRaisesRegex(ValueError, "not registered"):
                api.resolve(["Tower"], target="other", backend="example")
            with self.assertRaisesRegex(ValueError, "API"):
                api.resolve(["Tower"], target="cpu", backend="old")
            with self.assertRaisesRegex(ValueError, "differs from launcher"):
                api.resolve(
                    ["Tower"],
                    target="cpu",
                    backend="example",
                    expected=("old", ("Tower", "bad:SPEC")),
                )

    def test_selection_reaches_the_checkpoint_loader(self):
        selection = ("example", ("Tower", f"{__name__}:SPEC"))
        target = SimpleNamespace(hf_config=object(), is_draft_model=False)
        draft = SimpleNamespace(hf_config=object(), is_draft_model=True)

        class Packed(Tower):
            pass

        def choose(cls, *, draft):
            self.assertIs(cls, Tower)
            return object if draft else Packed

        spec = replace(SPEC, model_class=choose)
        with patch.object(
            binding, "_resolve", return_value=(selection[1], spec)
        ) as resolve:
            self.assertIs(binding.forward_model_class(Tower, target, selection), Packed)
            resolve.assert_called_once_with(
                target.hf_config, "example", selection, draft=False
            )
            # No draft builder means no intervention in the draft checkpoint.
            self.assertIs(binding.forward_model_class(Tower, draft, selection), Tower)
            resolve.return_value = (selection[1], replace(spec, build_draft=Provider))
            with self.assertRaisesRegex(TypeError, "preserve"):
                binding.forward_model_class(Tower, draft, selection)

    def test_peer_failure_leaves_both_forwards_intact(self):
        args = ServerArgs(model_path="dummy", model_forward_backend="example")
        publish(args, role="test")
        self.addCleanup(reset_context)
        args._model_forward_selection = ("example", ("Tower", f"{__name__}:SPEC"))
        model = Tower()
        signature = inspect.signature(model.forward)
        x = torch.tensor(2)

        def install():
            binding._install(
                server_args=args, model=model, hf_config=None, tokens_per_request=1
            )

        failures = iter((None, "peer build error"))

        def reports(report):
            return [report, (report[0], next(failures))]

        with (
            get_parallel().override(tp_group=SimpleNamespace(world_size=1), tp_rank=0),
            # Providers can resolve the page size without a CLI value.
            get_schedule().override(page_size=128),
            patch.object(
                binding,
                "_resolve",
                return_value=(args._model_forward_selection[1], SPEC),
            ),
        ):
            with (
                patch.object(binding, "_gather_tp", side_effect=reports),
                self.assertRaisesRegex(ValueError, "peer build error"),
            ):
                install()
            self.assertEqual(model(x, scale=3).item(), 6)
            self.assertNotIn("forward", vars(model))
            self.assertNotIn("forward", vars(model.model))
            install()
            self.assertEqual(inspect.signature(model.forward), signature)
            self.assertEqual(model(x, scale=3).item(), 9)
            model.model.forward = lambda x: x + 5
            self.assertEqual(model(x, scale=3).item(), 21)
            executor = object()
            runtime = bind_dspark_runtime(
                SimpleNamespace(_verify_executor=executor), model
            )
            self.assertIs(runtime.executor, executor)


if __name__ == "__main__":
    unittest.main()
