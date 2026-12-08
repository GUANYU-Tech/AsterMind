"""Fast Mode estimates for one EarthDial-4B RGB tile on one H200."""

from astermind.builder.config.observation import SINGLE_IMAGE_VISION_TOKENS

from .hardware import Hardware
from .vision_language import BF16_BYTES, DenseDecoder, linear_time


MODEL_ID = "earthdial-4b-rgb"

# EarthDial_4B_RGB checkpoint ae752c478051e573d30fc6b8478d733f32d7d651.
TILE_PX, PATCH_PX, CHANNELS = 448, 14, 3
VISION_WIDTH, VISION_FFN, VISION_LAYERS = 1024, 4096, 24
DECODER = DenseDecoder(layers=32, width=3072, kv_width=3072, ffn_width=8192, vocab_size=32035)


def vision_time(hardware):
    patches = (TILE_PX // PATCH_PX) ** 2
    tokens = patches + 1  # InternViT attends to the CLS token, then discards it.
    width = VISION_WIDTH
    patch_embedding = linear_time(hardware, patches, CHANNELS * PATCH_PX**2, width)
    layer = (linear_time(hardware, tokens, width, 3 * width)
             + hardware.roofline(4 * tokens**2 * width, BF16_BYTES * 4 * tokens * width)
             + linear_time(hardware, tokens, width, width)
             + linear_time(hardware, tokens, width, VISION_FFN)
             + linear_time(hardware, tokens, VISION_FFN, width))
    # The 2x2 pixel rearrangement converts four patches to one wider token.
    rearrange = hardware.roofline(0, BF16_BYTES * 2 * patches * width)
    projection = (linear_time(hardware, SINGLE_IMAGE_VISION_TOKENS, 4 * width, DECODER.width)
                  + linear_time(hardware, SINGLE_IMAGE_VISION_TOKENS, DECODER.width, DECODER.width))
    return patch_embedding + VISION_LAYERS * layer + rearrange + projection


def estimate_earthdial(prompt_tokens, output_tokens):
    hardware = Hardware()
    context = SINGLE_IMAGE_VISION_TOKENS + prompt_tokens
    return vision_time(hardware), *DECODER.generation(hardware, context, output_tokens)
