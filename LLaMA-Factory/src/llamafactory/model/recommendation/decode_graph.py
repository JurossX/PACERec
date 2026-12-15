"""Generation-only CUDA graphs over native Qwen3.5 decoder layers.

Python wrapper parsing and graph-payload injection stay outside capture. Parameters
are shared with training, so every replay sees the latest optimizer update. Neither
LoRA weights nor generated hidden states are cached across optimizer steps.
"""
from collections import OrderedDict
import math

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import logging

logger = logging.get_logger(__name__)


class CopyOnAssign(list):
    """Native recurrent layers assign new states; retain graph-stable addresses."""
    def __setitem__(self, index, value):
        current = self[index]
        if current is None:
            super().__setitem__(index, value.clone())
        elif current is not value:
            current.copy_(value)


class DecodeCache(Qwen3_5DynamicCache):
    def __init__(self, config, source, capacity):
        super().__init__(config)
        self.capacity = capacity
        self.length = source.get_seq_length()
        device = source.key_cache[self.transformer_layers[0]].device
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        for index in self.transformer_layers:
            for name in ('key_cache', 'value_cache'):
                old = getattr(source, name)[index]
                shape = list(old.shape)
                shape[2] = capacity
                getattr(self, name)[index] = old.new_zeros(shape)
        self.conv_states = CopyOnAssign([None] * len(self.layer_types))
        self.recurrent_states = CopyOnAssign([None] * len(self.layer_types))
        self.reset(source)

    def reset(self, source):
        self.length = source.get_seq_length()
        for index in self.transformer_layers:
            for name in ('key_cache', 'value_cache'):
                dest = getattr(self, name)[index]
                dest.zero_()
                dest[:, :, :self.length].copy_(getattr(source, name)[index][:, :, :self.length])
        for index, kind in enumerate(self.layer_types):
            if kind == 'linear_attention':
                self.conv_states[index] = source.conv_states[index]
                self.recurrent_states[index] = source.recurrent_states[index]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.key_cache[layer_idx].index_copy_(2, self.position, key_states)
        self.value_cache[layer_idx].index_copy_(2, self.position, value_states)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.capacity, 0


class DecodeGraph:
    def __init__(self, host, source, embeds, position_ids, attention_mask, capacity):
        self.host = host
        self.cache = DecodeCache(host.config, source, capacity)
        self.embeds = torch.empty_like(embeds)
        self.positions = torch.empty((3, embeds.shape[0], 1), dtype=torch.long, device=embeds.device)
        self.mask = torch.empty((embeds.shape[0], 1, 1, capacity), dtype=embeds.dtype, device=embeds.device)
        self.graph = None
        self.load_inputs(embeds, position_ids, attention_mask)

    def load_inputs(self, embeds, position_ids, attention_mask):
        length = self.cache.length
        if length >= self.cache.capacity:
            raise RuntimeError('Decode CUDA graph cache capacity exceeded.')
        self.embeds.copy_(embeds)
        self.cache.position.fill_(length)
        if position_ids is None:
            self.positions.fill_(length)
        else:
            if position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
            elif position_ids.shape[0] == 4:
                position_ids = position_ids[1:]
            self.positions.copy_(position_ids)
        self.mask.fill_(torch.finfo(self.mask.dtype).min)
        active = self.mask[..., :length + 1]
        active.zero_()
        if attention_mask is not None:
            active.masked_fill_(~attention_mask[:, None, None, :length + 1].bool(), torch.finfo(self.mask.dtype).min)

    def forward(self):
        # Capture FP32 LoRA -> compute-dtype casts inside the graph. An autocast
        # weight cache created during warmup would otherwise freeze old weights.
        device_type = self.embeds.device.type
        with torch.autocast(device_type, enabled=torch.is_autocast_enabled(device_type),
                            dtype=torch.get_autocast_dtype(device_type), cache_enabled=False):
            return self._forward_layers()

    def _forward_layers(self):
        # Native layers/LoRA/rotary/norm/head; only the decode-specific mask and
        # fixed cache update differ from TextModel.forward's dynamic allocation.
        model = self.host.model
        hidden = self.embeds
        rotary = model.rotary_emb(hidden, self.positions)
        for layer in model.layers:
            hidden = layer(
                hidden, position_embeddings=rotary, position_ids=self.positions,
                attention_mask=self.mask if layer.layer_type == 'full_attention' else None,
                past_key_values=self.cache, cache_position=self.cache.position, use_cache=True,
            )
        hidden = model.norm(hidden)
        return self.host.lm_head(hidden)

    def capture(self, source):
        # Warm up Triton/autotuning on a side stream BEFORE capture. Each warmup
        # advances state, so restore the untouched native prefill cache afterwards.
        stream = torch.cuda.Stream(device=self.embeds.device)
        stream.wait_stream(torch.cuda.current_stream(self.embeds.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.forward()
            self.cache.reset(source)
        torch.cuda.current_stream(self.embeds.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.logits = self.forward()
        self.cache.reset(source)

    def run(self):
        self.graph.replay()
        self.cache.length += 1
        return CausalLMOutputWithPast(logits=self.logits, past_key_values=self.cache)


class DecodeGraphPool:
    def __init__(self):
        self.graphs = OrderedDict()
        self.disabled = False
        self.captures = 0
        self.replays = 0
        self.fallbacks = 0
        self.fingerprint = None

    def begin_generation(self, host):
        fingerprint = tuple((name, parameter.data_ptr(), parameter.dtype)
                            for name, parameter in host.named_parameters())
        if self.fingerprint != fingerprint:
            self.graphs.clear()
            self.fingerprint = fingerprint

    def decode(self, host, embeds, source, positions, mask):
        if self.disabled:
            return None
        new_sequence = not isinstance(source, DecodeCache)
        if new_sequence:
            max_new = int(getattr(host, '_decode_graph_max_new_tokens', 1536))
            # Coarse buckets reuse captures across variable-length prompts.
            capacity = math.ceil((source.get_seq_length() + max_new) / 2048) * 2048
            key = (embeds.shape[0], capacity, embeds.dtype, embeds.device,
                   torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'))
            runner = self.graphs.get(key)
            if runner is None:
                # Bound reserved graph memory when prompts/batch sizes vary.
                while len(self.graphs) >= 2:
                    self.graphs.popitem(last=False)
                try:
                    runner = DecodeGraph(host, source, embeds, positions, mask, capacity)
                    runner.capture(source)
                except (RuntimeError, NotImplementedError) as exc:
                    self.disabled = True
                    self.fallbacks += 1
                    logger.warning('Decode CUDA graph capture unavailable; using eager generation: %s', exc, exc_info=True)
                    return None  # The caller's native prefill cache is untouched.
                self.graphs[key] = runner
                self.captures += 1
                logger.info('Captured Qwen3.5 decode CUDA graph: batch=%s capacity=%s.', embeds.shape[0], capacity)
            else:
                runner.cache.reset(source)
                self.graphs.move_to_end(key)
            self.active = runner
        else:
            runner = self.active
            if source is not runner.cache:
                raise RuntimeError('Decode CUDA graph cache belongs to a different generation.')
        runner.load_inputs(embeds, positions, mask)
        result = runner.run()
        self.replays += 1
        return result
