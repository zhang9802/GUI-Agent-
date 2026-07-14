"""
图像处理工具函数

提供图像与 base64 编码之间的转换功能（供 VLM 调用使用）。
"""

import io
import base64
from PIL import Image


def encode_image_to_base64(
    image: Image.Image,
    image_format: str = "PNG",
    include_data_prefix: bool = True
) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format=image_format)
    base64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    if include_data_prefix:
        return f"data:image/{image_format.lower()};base64,{base64_str}"
    return base64_str


def decode_base64_to_image(base64_str: str, mode: str = "RGB") -> Image.Image:
    if base64_str.startswith("data:image"):
        base64_str = base64_str.split(",", 1)[-1]
    image_bytes = base64.b64decode(base64_str)
    image = Image.open(io.BytesIO(image_bytes))
    if mode:
        image = image.convert(mode)
    return image


def encode_image_url(image: Image.Image, image_format: str = "PNG") -> str:
    return encode_image_to_base64(image, image_format, include_data_prefix=True)
