"""Qwen2.5-VL-3B-Instruct on one GPU, with one RGB image per request."""

from astermind.builder.config.observation import DEFAULT_VLM_IMAGE_PX

from .hardware import Hardware
from .vision_language import BF16_BYTES, DenseDecoder, linear_time


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# Checkpoint 66285546d2b821cf421d4f5eb2576359d3770cd3, BF16.
PATCH_PX, WINDOW_PX = 14, 112
CHANNELS, TEMPORAL_PATCH, SPATIAL_MERGE = 3, 2, 2
VISION_WIDTH, VISION_FFN = 1280, 3420
WINDOW_LAYERS, GLOBAL_LAYERS = 28, 4
IMAGE_ALIGNMENT_PX = PATCH_PX * SPATIAL_MERGE
MAX_IMAGE_PX = 3584
DECODER = DenseDecoder(layers=36, width=2048, kv_width=2 * 128, ffn_width=11008, vocab_size=151936)


def model_image_px(camera_px):
    aligned = round(camera_px / IMAGE_ALIGNMENT_PX) * IMAGE_ALIGNMENT_PX
    return max(2 * IMAGE_ALIGNMENT_PX, min(MAX_IMAGE_PX, aligned))


def vision_tokens(image_px):
    return (image_px // IMAGE_ALIGNMENT_PX) ** 2


def vision_time(hardware, image_sizes):
    patch_sides = tuple(size // PATCH_PX for size in image_sizes)
    patches = sum(side ** 2 for side in patch_sides)
    window_side = WINDOW_PX // PATCH_PX
    # The final window along each axis may contain fewer patches.
    window_pairs = sum(
        ((side // window_side) * window_side ** 2 + (side % window_side) ** 2) ** 2
        for side in patch_sides
    )
    global_pairs = sum(side ** 4 for side in patch_sides)
    # Still-image preprocessing repeats the frame within one temporal patch.
    embed = linear_time(hardware, patches, CHANNELS * TEMPORAL_PATCH * PATCH_PX**2, VISION_WIDTH)
    width = VISION_WIDTH
    common = (linear_time(hardware, patches, width, 3 * width)
              + linear_time(hardware, patches, width, width)
              + 2 * linear_time(hardware, patches, width, VISION_FFN)
              + linear_time(hardware, patches, VISION_FFN, width))
    traffic = BF16_BYTES * 4 * patches * width
    window_attention = hardware.roofline(4 * window_pairs * width, traffic)
    global_attention = hardware.roofline(4 * global_pairs * width, traffic)
    layers = WINDOW_LAYERS * (common + window_attention) + GLOBAL_LAYERS * (common + global_attention)
    merged_width = SPATIAL_MERGE**2 * width
    visual_tokens = patches // SPATIAL_MERGE**2
    projector = (linear_time(hardware, visual_tokens, merged_width, merged_width)
                 + linear_time(hardware, visual_tokens, merged_width, DECODER.width))
    return embed + layers + projector


def estimate_qwen_vl(prompt_tokens, output_tokens, *, image_px=DEFAULT_VLM_IMAGE_PX, hardware=None):
    hardware = hardware or Hardware()
    context = vision_tokens(image_px) + prompt_tokens
    return vision_time(hardware, (image_px,)), *DECODER.generation(hardware, context, output_tokens)


def estimate_qwen_vl_batch(workloads, *, image_sizes=None, hardware=None):
    hardware = hardware or Hardware()
    if image_sizes is None:
        image_sizes = (DEFAULT_VLM_IMAGE_PX,) * len(workloads)
    contexts = tuple(vision_tokens(size) + item.prompt_tokens
                     for size, item in zip(image_sizes, workloads, strict=True))
    steps = tuple(item.output_tokens - 1 for item in workloads)
    prefill = DECODER.batched_step(hardware, tuple((length, 0) for length in contexts))
    decode = 0.
    first = 0
    for end in sorted(set(steps) - {0}):
        active = tuple(context + first for context, count in zip(contexts, steps, strict=True) if count >= end)
        decode += DECODER.decode_span(hardware, active, end - first)
        first = end
    return vision_time(hardware, image_sizes), prefill, decode
