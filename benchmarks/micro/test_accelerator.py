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
"""Overhead of the `Accelerator` API in a training and evaluation loop.

The model is tiny so that the measurement is dominated by what Accelerate adds around the PyTorch calls.
"""

import pytest
import torch
from conftest import TinyDecoder

from accelerate import Accelerator
from accelerate.state import AcceleratorState, GradientState, PartialState


@pytest.fixture
def accelerator():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    yield accelerator
    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    PartialState._reset_state()


def test_prepare(benchmark, accelerator):
    def setup():
        torch.manual_seed(0)
        model = TinyDecoder()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        return (model, optimizer, scheduler), {}

    def teardown(*objects):
        # Drop the references without `free_memory()`, whose `gc.collect()` would dominate the measurement.
        accelerator._models.clear()
        accelerator._optimizers.clear()
        accelerator._schedulers.clear()

    benchmark.pedantic(accelerator.prepare, setup=setup, teardown=teardown, rounds=20, warmup_rounds=1)


def test_training_step(benchmark, accelerator, tiny_decoder):
    optimizer = torch.optim.SGD(tiny_decoder.parameters(), lr=0.01)
    model, optimizer = accelerator.prepare(tiny_decoder, optimizer)
    input_ids = torch.randint(0, 256, (2, 8))

    def accumulation_cycle():
        # One optimizer update with `gradient_accumulation_steps=2`.
        for _ in range(2):
            with accelerator.accumulate(model):
                logits = model(input_ids)
                loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), input_ids.view(-1))
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        return loss

    benchmark(accumulation_cycle)


def test_gather_for_metrics(benchmark, accelerator):
    predictions = {"logits": torch.zeros(4, 16), "labels": torch.zeros(4, dtype=torch.long)}
    benchmark(accelerator.gather_for_metrics, predictions)
