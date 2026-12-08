"""Shared single-card BF16 Roofline primitives for image-to-text workloads."""

from dataclasses import dataclass

from .predictor import causal_pairs


HARDWARE_ID = "nvidia_h200"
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

    def generation(self, hardware, context, output_tokens):
        prefill = self.step(hardware, context, 0)
        steps = output_tokens - 1
        if steps == 0:
            return prefill, 0.
        # On H200 these decoders' single-query attention is bandwidth-bound.
        # With resident KV, its traffic grows linearly across steps.
        first = self.step(hardware, 1, context)
        last = self.step(hardware, 1, context + steps - 1)
        return prefill, steps * (first + last) / 2
