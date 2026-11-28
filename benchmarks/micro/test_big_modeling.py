# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Big model inference: device map planning, checkpoint loading and offloaded forward passes."""

import pytest
import torch
from conftest import TinyDecoder

from accelerate import cpu_offload, init_empty_weights
from accelerate.utils import (
    compute_module_sizes,
    find_tied_parameters,
    get_balanced_memory,
    infer_auto_device_map,
    load_checkpoint_in_model,
    save,
)


@pytest.fixture
def meta_model():
    """A 7B-like layout (32 blocks) on the meta device: no memory is allocated for the weights."""
    with init_empty_weights():
        model = TinyDecoder(num_layers=32, hidden_size=4096, intermediate_size=11008, vocab_size=32000)
    model.tie_weights()
    return model


def test_init_empty_weights(benchmark):
    def build():
        with init_empty_weights():
            return TinyDecoder(num_layers=8, hidden_size=1024, intermediate_size=2048, vocab_size=8192)

    model = benchmark(build)
    assert model.lm_head.weight.device == torch.device("meta")


def test_compute_module_sizes(benchmark, meta_model):
    sizes = benchmark(compute_module_sizes, meta_model, dtype=torch.float16)
    assert sizes[""] > 0


def test_find_tied_parameters(benchmark, meta_model):
    tied = benchmark(find_tied_parameters, meta_model)
    assert tied == [["embed_tokens.weight", "lm_head.weight"]]


@pytest.mark.parametrize("fallback_allocation", [False, True], ids=["default", "fallback_allocation"])
def test_infer_auto_device_map(benchmark, meta_model, fallback_allocation):
    # The ~10GB fp16 model does not fit on four 1GB accelerators and 4GB of CPU RAM: the rest goes to disk.
    max_memory = {0: "1GB", 1: "1GB", 2: "1GB", 3: "1GB", "cpu": "4GB"}
    device_map = benchmark(
        infer_auto_device_map,
        meta_model,
        max_memory=max_memory,
        no_split_module_classes=["DecoderBlock"],
        dtype=torch.float16,
        fallback_allocation=fallback_allocation,
    )
    assert "disk" in device_map.values()


def test_get_balanced_memory(benchmark, meta_model):
    max_memory = {0: "16GB", 1: "16GB", 2: "16GB", 3: "16GB", "cpu": "64GB"}
    benchmark(
        get_balanced_memory,
        meta_model,
        max_memory=max_memory,
        no_split_module_classes=["DecoderBlock"],
        dtype=torch.float16,
    )


def test_load_checkpoint_in_model(benchmark, tmp_path, tiny_decoder):
    checkpoint = tmp_path / "model.safetensors"
    state_dict = {k: v for k, v in tiny_decoder.state_dict().items() if k != "lm_head.weight"}
    save(state_dict, checkpoint, safe_serialization=True)
    with init_empty_weights():
        model = TinyDecoder()
    model.tie_weights()

    benchmark(load_checkpoint_in_model, model, str(checkpoint), device_map={"": "cpu"})
    assert torch.equal(model.layers[0].q_proj.weight, tiny_decoder.layers[0].q_proj.weight)


def test_cpu_offload_forward(benchmark, tiny_decoder):
    """Forward pass where every submodule loads its weights from the offloaded state dict through hooks."""
    input_ids = torch.randint(0, 256, (1, 8))
    expected = tiny_decoder(input_ids)
    model = cpu_offload(tiny_decoder, execution_device=torch.device("cpu"))

    with torch.no_grad():
        output = benchmark(model, input_ids)
    torch.testing.assert_close(output, expected)
