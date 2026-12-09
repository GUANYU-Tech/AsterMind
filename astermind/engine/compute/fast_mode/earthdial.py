"""Fast Mode estimates for EarthDial-4B RGB on one GPU."""

from astermind.builder.config.observation import DEFAULT_VLM_IMAGE_PX, EARTHDIAL_TOKENS_PER_TILE

from .hardware import Hardware
from .vision_language import BF16_BYTES, DenseDecoder, linear_time


MODEL_ID = "earthdial-4b-rgb"

# EarthDial_4B_RGB checkpoint ae752c478051e573d30fc6b8478d733f32d7d651.
TILE_PX, PATCH_PX, CHANNELS = DEFAULT_VLM_IMAGE_PX, 14, 3
VISION_WIDTH, VISION_FFN, VISION_LAYERS = 1024, 4096, 24
DECODER = DenseDecoder(layers=32, width=3072, kv_width=3072, ffn_width=8192, vocab_size=32035)


def tiles_for_camera(camera_px):
    # Square inputs, using the demo's six-tile limit and an overview tile.
    return 5 if camera_px ** 2 > 2 * TILE_PX ** 2 else 1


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
    projection = (linear_time(hardware, EARTHDIAL_TOKENS_PER_TILE, 4 * width, DECODER.width)
                  + linear_time(hardware, EARTHDIAL_TOKENS_PER_TILE, DECODER.width, DECODER.width))
    return patch_embedding + VISION_LAYERS * layer + rearrange + projection


def estimate_earthdial(prompt_tokens, output_tokens, *, image_tiles=1, hardware=None):
    hardware = hardware or Hardware()
    context = image_tiles * EARTHDIAL_TOKENS_PER_TILE + prompt_tokens
    return image_tiles * vision_time(hardware), *DECODER.generation(hardware, context, output_tokens)
