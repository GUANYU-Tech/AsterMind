"""Image products use one UTF-8 JSON header line followed by the image payload."""
import json


def encode_image_header(metadata):
    return (json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def image_content(format_name, data_bytes, **properties):
    metadata = dict(format=format_name, data_bytes=data_bytes, **properties)
    header_bytes = len(encode_image_header(metadata))
    return dict(metadata=metadata, metadata_bytes=header_bytes, bytes=header_bytes + data_bytes)


def raw_frame(camera):
    return image_content("RAW", camera.raw_image_bytes, width_pixels=camera.pixels, height_pixels=camera.pixels,
                         bands=camera.bands, bits_per_sample=camera.bits_per_sample, sample_type="uint",
                         layout="row-major-pixel-interleaved", packing="msb-first")
