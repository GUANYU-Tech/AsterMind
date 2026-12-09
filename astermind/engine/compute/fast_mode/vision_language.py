"""Shared single-card BF16 Roofline primitives for image-to-text workloads."""

from dataclasses import dataclass
from math import floor

from .predictor import causal_pairs


VLM_HARDWARE_IDS = frozenset(("nvidia_h200", "metax_c500"))
PHASES = ("vision_encoding", "prefill", "decode")
BF16_BYTES = 2


def linear_time(hardware, rows, in_features, out_features):
    weights = in_features * out_features
    activations = rows * (in_features + out_features)
    return hardware.roofline(2 * rows * weights, BF16_BYTES * (weights + activations))


@dataclass(frozen=True)
class DenseDecoder:
    layers: int
    width: int
    kv_width: int
    ffn_width: int
    vocab_size: int

    def step(self, hardware, query, history):
        return self.batched_step(hardware, ((query, history),))

    def batched_step(self, hardware, sequences):
        width, kv = self.width, self.kv_width
        tokens = sum(query for query, _ in sequences)
        attended = sum(history + query for query, history in sequences)
        pairs = sum(causal_pairs(query, history) for query, history in sequences)
        attention = hardware.roofline(
            4 * pairs * width,
            BF16_BYTES * (2 * attended * kv + 4 * tokens * width),
        )
        layer = (linear_time(hardware, tokens, width, width + 2 * kv)
                 + attention
                 + linear_time(hardware, tokens, width, width)
                 + linear_time(hardware, tokens, width, 2 * self.ffn_width)
                 + linear_time(hardware, tokens, self.ffn_width, width))
        # Only the last query position produces next-token logits.
        return self.layers * layer + linear_time(hardware, len(sequences), width, self.vocab_size)

    def decode_span(self, hardware, contexts, steps):
        """Sum decode while the active sequences are unchanged."""
        if not steps:
            return 0.
        count = len(contexts)
        attended = sum(contexts) + count
        effective_compute = (hardware.fp16_flops or hardware.bf16_flops) * hardware.tensor_efficiency
        effective_bandwidth = hardware.hbm_bytes * hardware.hbm_efficiency
        compute_slope = 4 * self.width / effective_compute
        memory_slope = 2 * BF16_BYTES * self.kv_width / effective_bandwidth
        memory_base = 4 * BF16_BYTES * count * self.width / effective_bandwidth

        def at(step):
            return self.batched_step(hardware, tuple((1, context + step) for context in contexts))

        first, last = at(0), at(steps - 1)
        # All decode terms are affine in step except for the possible switch
        # from bandwidth-bound attention to compute-bound attention.
        slope_difference = compute_slope - memory_slope
        if slope_difference > 0:
            boundary = floor((memory_base / slope_difference - attended) / count) + 1
            if 0 < boundary < steps:
                return (boundary * (first + at(boundary - 1))
                        + (steps - boundary) * (at(boundary) + last)) / 2
        return steps * (first + last) / 2

    def generation(self, hardware, context, output_tokens):
        return self.step(hardware, context, 0), self.decode_span(hardware, (context,), output_tokens - 1)
