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
import pytest
import torch
from torch import nn


# A single intra-op thread keeps the measurements deterministic and comparable across machines.
torch.set_num_threads(1)


class DecoderBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        h = self.input_layernorm(x)
        x = x + self.o_proj(self.q_proj(h) * self.k_proj(h) + self.v_proj(h))
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(torch.relu(self.up_proj(h)))


class TinyDecoder(nn.Module):
    """Transformer-shaped model: embeddings, a stack of blocks and a head tied to the embeddings."""

    def __init__(self, num_layers=4, hidden_size=64, intermediate_size=128, vocab_size=256):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(hidden_size, intermediate_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.tie_weights()

    def tie_weights(self):
        # `init_empty_weights` replaces every registered parameter, which breaks a tie made in `__init__`:
        # call this again after building the model under it, like `transformers` does.
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


@pytest.fixture
def tiny_decoder():
    torch.manual_seed(0)
    return TinyDecoder()
