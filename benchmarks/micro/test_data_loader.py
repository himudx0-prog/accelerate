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
"""Per-batch overhead that the prepared data loaders add on top of `torch.utils.data.DataLoader`."""

import pytest
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler

from accelerate.data_loader import BatchSamplerShard, prepare_data_loader, skip_first_batches


class TokenDataset(Dataset):
    def __init__(self, length=256, seq_len=16):
        self.input_ids = torch.arange(length * seq_len).reshape(length, seq_len)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx], "labels": self.input_ids[idx]}


@pytest.mark.parametrize("num_processes", [1, 8])
def test_iterate_prepared_dataloader(benchmark, num_processes):
    dataloader = DataLoader(TokenDataset(), batch_size=4)
    prepared = prepare_data_loader(
        dataloader, device=torch.device("cpu"), num_processes=num_processes, process_index=0, put_on_device=True
    )

    def run_epoch():
        return sum(1 for _ in prepared)

    assert benchmark(run_epoch) == 64 // num_processes


def test_skip_first_batches(benchmark):
    dataloader = DataLoader(TokenDataset(), batch_size=4)
    prepared = prepare_data_loader(dataloader, device=torch.device("cpu"), num_processes=1, process_index=0)

    def resume_epoch():
        return sum(1 for _ in skip_first_batches(prepared, num_batches=32))

    assert benchmark(resume_epoch) == 32


@pytest.mark.parametrize("split_batches", [False, True], ids=["per_process", "split_batches"])
def test_batch_sampler_shard(benchmark, split_batches):
    batch_sampler = BatchSampler(SequentialSampler(range(4096)), batch_size=64, drop_last=False)
    shard = BatchSamplerShard(batch_sampler, num_processes=8, process_index=3, split_batches=split_batches)

    def iterate():
        return sum(len(batch) for batch in shard)

    benchmark(iterate)
