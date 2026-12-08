"""Qwen2.5-VL-3B-Instruct on one H200, with one 448x448 RGB image per request."""

from astermind.builder.config.observation import SINGLE_IMAGE_VISION_TOKENS

from .hardware import Hardware
from .vision_language import BF16_BYTES, DenseDecoder, linear_time


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# Checkpoint 66285546d2b821cf421d4f5eb2576359d3770cd3, BF16.
IMAGE_PX, PATCH_PX, WINDOW_PX = 448, 14, 112
CHANNELS, TEMPORAL_PATCH, SPATIAL_MERGE = 3, 2, 2
VISION_WIDTH, VISION_FFN = 1280, 3420
WINDOW_LAYERS, GLOBAL_LAYERS = 28, 4
DECODER = DenseDecoder(layers=36, width=2048, kv_width=2 * 128, ffn_width=11008, vocab_size=151936)


def vision_time(hardware, images=1):
    image_patches = (IMAGE_PX // PATCH_PX) ** 2
    patches = images * image_patches
    window_patches = (WINDOW_PX // PATCH_PX) ** 2
    # Still-image preprocessing repeats the frame within one temporal patch.
    embed = linear_time(hardware, patches, CHANNELS * TEMPORAL_PATCH * PATCH_PX**2, VISION_WIDTH)
    width = VISION_WIDTH
    common = (linear_time(hardware, patches, width, 3 * width)
              + linear_time(hardware, patches, width, width)
              + 2 * linear_time(hardware, patches, width, VISION_FFN)
              + linear_time(hardware, patches, VISION_FFN, width))
    traffic = BF16_BYTES * 4 * patches * width
    window_attention = hardware.roofline(4 * patches * window_patches * width, traffic)
    global_attention = hardware.roofline(4 * patches * image_patches * width, traffic)
    layers = WINDOW_LAYERS * (common + window_attention) + GLOBAL_LAYERS * (common + global_attention)
    merged_width = SPATIAL_MERGE**2 * width
    visual_tokens = images * SINGLE_IMAGE_VISION_TOKENS
    projector = (linear_time(hardware, visual_tokens, merged_width, merged_width)
                 + linear_time(hardware, visual_tokens, merged_width, DECODER.width))
    return embed + layers + projector


def estimate_qwen_vl(prompt_tokens, output_tokens):
    hardware = Hardware()
    context = SINGLE_IMAGE_VISION_TOKENS + prompt_tokens
    return vision_time(hardware), *DECODER.generation(hardware, context, output_tokens)


def estimate_qwen_vl_batch(workloads):
    hardware = Hardware()
    contexts = tuple(SINGLE_IMAGE_VISION_TOKENS + item.prompt_tokens for item in workloads)
    steps = tuple(item.output_tokens - 1 for item in workloads)
    prefill = DECODER.batched_step(hardware, tuple((length, 0) for length in contexts))
    decode = 0.
    first = 0
    # Re-evaluate when a sequence finishes. In each interval, attention is
    # bandwidth-bound on H200 and resident KV traffic grows linearly.
    for end in sorted(set(steps) - {0}):
        active = [context for context, count in zip(contexts, steps, strict=True) if count >= end]
        start_time = DECODER.batched_step(hardware, tuple((1, context + first) for context in active))
        final_time = DECODER.batched_step(hardware, tuple((1, context + end - 1) for context in active))
        decode += (end - first) * (start_time + final_time) / 2
        first = end
    return vision_time(hardware, len(workloads)), prefill, decode
