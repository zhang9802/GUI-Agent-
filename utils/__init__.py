"""
工具函数模块

此模块提供一些常用的工具函数，供选手在实现 Agent 时使用。
"""

from .image_utils import (
    encode_image_to_base64,
    decode_base64_to_image,
    encode_image_url,
)
from .parser import parse_action
from .perception import (
    PerceptionModule,
    OCREngine,
    SimpleIconDetector,
    merge_text_blocks,
    draw_perception_infos,
    perceive_image,
    perceive_and_format,
)
from .prompt import build_messages
from .memory import Memory
__all__ = [
    "encode_image_to_base64",
    "decode_base64_to_image",
    "encode_image_url",
    "parse_action",
    "PerceptionModule",
    "OCREngine",
    "SimpleIconDetector",
    "merge_text_blocks",
    "draw_perception_infos",
    "perceive_image",
    "perceive_and_format",
    "build_messages",
    "Memory",
]