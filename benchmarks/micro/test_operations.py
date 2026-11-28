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
"""Nested-batch utilities that run on every training or inference step."""

import pytest
import torch

from accelerate.utils import (
    concatenate,
    convert_to_fp32,
    find_batch_size,
    find_device,
    get_data_structure,
    initialize_tensors,
    pad_across_processes,
    send_to_device,
)


def make_batch(batch_size=8, seq_len=32):
    """A tokenized batch shaped like the ones a `transformers` data collator returns."""
    return {
        "input_ids": torch.randint(0, 1000, (batch_size, seq_len)),
        "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        "labels": torch.randint(0, 1000, (batch_size, seq_len)),
        "pixel_values": [torch.zeros(3, 8, 8) for _ in range(batch_size)],
        "meta": {"lengths": torch.full((batch_size,), seq_len), "ids": list(range(batch_size)), "split": "train"},
    }


def make_model_outputs(num_layers=12, batch_size=4, seq_len=16, hidden=32):
    """Model outputs with per-layer hidden states, as returned with `output_hidden_states=True`."""
    return {
        "loss": torch.tensor(1.0, dtype=torch.bfloat16),
        "logits": torch.zeros(batch_size, seq_len, hidden, dtype=torch.bfloat16),
        "hidden_states": tuple(
            torch.zeros(batch_size, seq_len, hidden, dtype=torch.bfloat16) for _ in range(num_layers)
        ),
        "past_key_values": [
            (torch.zeros(batch_size, 2, seq_len, 8, dtype=torch.float16),) * 2 for _ in range(num_layers)
        ],
    }


@pytest.mark.parametrize("skip_keys", [None, ["meta"]], ids=["all", "skip_keys"])
def test_send_to_device(benchmark, skip_keys):
    batch = make_batch()
    device = torch.device("cpu")
    benchmark(send_to_device, batch, device, skip_keys=skip_keys)


def test_convert_to_fp32(benchmark):
    outputs = make_model_outputs()
    result = benchmark(convert_to_fp32, outputs)
    assert result["logits"].dtype == torch.float32


def test_find_batch_size(benchmark):
    batch = make_batch()
    assert benchmark(find_batch_size, batch) == 8


def test_find_device(benchmark):
    outputs = make_model_outputs()
    assert benchmark(find_device, outputs) == torch.device("cpu")


def test_data_structure_roundtrip(benchmark):
    # The structure that the main process broadcasts when dispatching batches; it has no 0-d tensors.
    outputs = {k: v for k, v in make_model_outputs().items() if k != "loss"}

    def roundtrip():
        return initialize_tensors(get_data_structure(outputs))

    benchmark(roundtrip)


def test_concatenate(benchmark):
    # Per-step predictions accumulated during evaluation; the scalar loss cannot be concatenated.
    steps = [{k: v for k, v in make_model_outputs(num_layers=4).items() if k != "loss"} for _ in range(8)]
    result = benchmark(concatenate, steps)
    assert result["logits"].shape[0] == 32


def test_pad_across_processes(benchmark):
    outputs = make_model_outputs()
    benchmark(pad_across_processes, outputs, dim=1)
