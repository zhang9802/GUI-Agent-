"""
增强的感知模块

参考 Mobile-Agent-v2 的感知架构，包含：
1. VLM 感知（主要）：直接送截图给 VLM 提取可交互元素
2. OCR 感知（兜底）：RapidOCR 文本检测 + 文本块聚合
3. 图标检测与描述
4. 感知信息构建

核心设计：
- VLM 感知优先，OCR 作为兜底方案
- 将截图中的视觉元素提取为结构化信息
- 包含坐标和文本描述，供 LLM 决策使用
"""

import copy
import io
import json
import logging
import re
import base64
from typing import Dict, List, Any, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from rapidocr_onnxruntime import RapidOCR

logger = logging.getLogger(__name__)


# ======================
# VLM 感知引擎（主要方案）
# ======================

PERCEPTION_ELEMENT_TYPES = {
    "search_bar": 100,
    "search_button": 85,
    "search_icon": 80,
    "search_placeholder": 60,
    "search_area": 55,
    "input_box": 50,
    "ad": -10,
    "promotion": -10,
    "promotion_poster": -10,
    "text": 1,
    "icon": 1,
}


class VLMPerceiver:
    """
    基于 VLM 的感知引擎。

    直接将截图发送给 VLM，让模型识别屏幕上的可交互元素。
    支持的结构化输出格式：

        {"text": "文字", "bbox": [x1, y1, x2, y2], "type": "text"}
        {"text": "搜索栏", "bbox": [x1, y1, x2, y2], "type": "search_bar"}
        {"text": "搜索", "bbox": [x1, y1, x2, y2], "type": "search_button"}
        {"text": "icon: 放大镜", "bbox": [x1, y1, x2, y2], "type": "icon"}
    """

    def __init__(self, call_api_fn=None):
        """
        Args:
            call_api_fn: API 调用函数，签名为 (messages) -> response
        """
        self._call_api_fn = call_api_fn

    def set_api_fn(self, call_api_fn):
        """设置 API 调用函数。"""
        self._call_api_fn = call_api_fn

    @staticmethod
    def _encode_image(image: Image.Image, fmt: str = "PNG") -> str:
        buffered = io.BytesIO()
        image.save(buffered, format=fmt)
        return f"data:image/{fmt.lower()};base64,{base64.b64encode(buffered.getvalue()).decode()}"

    def perceive(
        self,
        image: Image.Image,
        instruction: str = "",
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """
        使用 VLM 从截图提取感知信息。

        Args:
            image: PIL Image 对象
            instruction: 用户指令（用于引导 VLM 关注关键元素）

        Returns:
            (perception_infos, width, height)
            - perception_infos: 结构化感知信息列表
            - width, height: 截图尺寸（像素）
        """
        w, h = image.size

        if self._call_api_fn is None:
            return [], w, h

        prompt = f"""你是一个 GUI 感知模块。请仔细分析这张手机截图。

【屏幕尺寸】{w} x {h} 像素

【用户任务】{instruction}

【最重要 — 搜索栏识别】：这是任务成败的关键！
- 搜索栏是屏幕上最高优先级的交互元素，必须首先识别
- 搜索栏的典型外观：
  * 细长的横向矩形条，通常位于屏幕顶部区域（y < {int(h * 0.25)} 像素）
  * 宽度占屏幕宽度的 50% 以上，高度为屏幕高度的 2%~8%
  * 内部通常有占位文字（如"搜索"、"请输入"、"🔍 搜索"等浅灰色文字）
  * 左侧或右侧常有放大镜图标
- 如果你看到任何一个疑似搜索栏，请务必用 type="search_bar" 标注
- 搜索栏示例标注：{{"text": "搜索框占位文字内容", "bbox": [x1, y1, x2, y2], "type": "search_bar"}}
- 如果有搜索按钮（"搜索"文字按钮，或放大镜图标），用 type="search_button" 标注

【其他可交互元素】：
- 按钮、图标、文字链接、输入框（input_box）、菜单项
- 弹窗关闭按钮（「✕」「X」「关闭」「跳过」「知道了」等）

【广告/推荐内容 — 降低优先级】：
- 识别并标注页面中的广告（ad）、推荐海报（promotion / promotion_poster）元素
- 这类内容通常出现在屏幕**中间区域**（y 约在 {int(h * 0.2)} ~ {int(h * 0.8)} 像素之间）
- 广告/推荐内容的特征：大尺寸图片 banner、带有"广告""推荐""推广""热门"等标签的卡片、浮层海报、视频间广告
- 将这类元素标注为 type="ad" 或 type="promotion"，它们会自动排在感知列表末尾
- 不要将广告/推荐内容误标注为可交互按钮

输出格式（严格按以下 JSON Lines 格式，每行一个元素，不要有其他文字）：

{{"text": "搜索", "bbox": [x1, y1, x2, y2], "type": "search_bar"}}
{{"text": "搜索", "bbox": [x1, y1, x2, y2], "type": "search_button"}}
{{"text": "文字内容", "bbox": [x1, y1, x2, y2], "type": "text"}}
{{"text": "广告", "bbox": [x1, y1, x2, y2], "type": "ad"}}

重要规则：
- bbox 必须是 4 个整数的像素坐标 [x1, y1, x2, y2]，代表元素左上角和右下角
- 搜索栏（search_bar）和搜索按钮（search_button）必须识别，不得遗漏；如果无法确定，先标注 search_bar
- 只输出实际可见且可点击的元素，最多 30 个（广告和推荐内容不计入此上限，但请尽量精简）
- text 为空或不可见时不输出
- type 可选值：search_bar / search_button / search_icon / search_placeholder / search_area / input_box / ad / promotion / promotion_poster / icon / text
- 搜索相关类型（search_bar / search_button / search_icon / search_placeholder / search_area）优先级最高，search_bar 最高
- 广告/推荐类型（ad / promotion / promotion_poster）优先级最低，放在列表末尾
- 如果无法确定具体类型，倾向于使用 text 而非随意标注"""

        img_url = self._encode_image(image)
        messages = [
            {"role": "user", "content": prompt},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}]},
        ]

        try:
            response = self._call_api_fn(messages)
            content = response.choices[0].message.content
        except Exception as e:
            logger.warning(f"[VLMPerceiver] VLM call failed: {e}")
            return [], w, h

        return self._parse_response(content, w, h)

    def _parse_response(
        self, content: str, w: int, h: int
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """解析 VLM 响应文本为感知信息列表。"""
        perception_infos = []

        for line in content.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue

            # 尝试提取 JSON 对象
            obj = None
            try:
                obj = json.loads(line)
            except Exception:
                m = re.search(r"\{[\s\S]*\}", line)
                if m:
                    try:
                        obj = json.loads(m.group(0))
                    except Exception:
                        continue
                continue

            text = str(obj.get("text", "")).strip()
            if not text or text.lower() in ("none", "null", "icon: none"):
                continue

            # 解析 bbox（像素坐标）
            bbox_raw = obj.get("bbox", [])
            if not bbox_raw or len(bbox_raw) < 4:
                continue

            try:
                x1 = max(0, int(float(bbox_raw[0])))
                y1 = max(0, int(float(bbox_raw[1])))
                x2 = max(0, int(float(bbox_raw[2])))
                y2 = max(0, int(float(bbox_raw[3])))
            except (ValueError, TypeError):
                continue

            # 交换顺序确保 x1<=x2, y1<=y2
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # 元素类型和优先级
            elem_type = str(obj.get("type", "text")).lower().strip()
            priority = PERCEPTION_ELEMENT_TYPES.get(elem_type, 1)

            perception_infos.append({
                "text": text,
                "coordinates": [cx, cy],
                "bbox": [x1, y1, x2, y2],
                "type": elem_type if elem_type in PERCEPTION_ELEMENT_TYPES else "text",
                "priority": priority,
            })

        logger.info(f"[VLMPerceiver] Parsed {len(perception_infos)} elements from VLM response")
        return perception_infos, w, h


# ======================
# 工具函数
# ======================

def order_point(coor):
    """对四边形顶点按顺时针排序"""
    arr = np.array(coor).reshape([4, 2])
    sum_ = np.sum(arr, 0)
    centroid = sum_ / arr.shape[0]
    theta = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    sort_points = arr[np.argsort(theta)]
    sort_points = sort_points.reshape([4, -1])
    if sort_points[0][0] > centroid[0]:
        sort_points = np.concatenate([sort_points[3:], sort_points[:3]])
    sort_points = sort_points.reshape([4, 2]).astype('float32')
    return sort_points


def calculate_iou(box1, box2):
    """计算两个包围盒的 IoU"""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    unionArea = box1Area + box2Area - interArea
    iou = interArea / unionArea if unionArea > 0 else 0

    return iou


def calculate_box_area(box):
    """计算包围盒面积"""
    return (box[2] - box[0]) * (box[3] - box[1])


def crop_image(img, position):
    """
    使用透视变换裁剪图像

    Args:
        img: PIL Image 或 numpy array
        position: 四边形顶点坐标

    Returns:
        裁剪后的图像
    """
    def distance(x1, y1, x2, y2):
        return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    position = position.tolist()
    # 按 x 排序
    for i in range(4):
        for j in range(i+1, 4):
            if position[i][0] > position[j][0]:
                tmp = position[j]
                position[j] = position[i]
                position[i] = tmp

    if position[0][1] > position[1][1]:
        tmp = position[0]
        position[0] = position[1]
        position[1] = tmp

    if position[2][1] > position[3][1]:
        tmp = position[2]
        position[2] = position[3]
        position[3] = tmp

    x1, y1 = position[0][0], position[0][1]
    x2, y2 = position[2][0], position[2][1]
    x3, y3 = position[3][0], position[3][1]
    x4, y4 = position[1][0], position[1][1]

    img_width = distance((x1+x4)/2, (y1+y4)/2, (x2+x3)/2, (y2+y3)/2)
    img_height = distance((x1+x2)/2, (y1+y2)/2, (x4+x3)/2, (y4+y3)/2)

    out_w, out_h = int(img_width), int(img_height)

    # 转换为 numpy array（确保是 RGB）
    if isinstance(img, Image.Image):
        img_arr = np.array(img.convert("RGB"))
    else:
        img_arr = img

    # 构建透视变换矩阵（从目标坐标系反推到源图像）
    # 源四边形 -> 目标矩形
    src_pts = np.array([[x1, y1], [x2, y2], [x4, y4], [x3, y3]], dtype=np.float64)
    dst_pts = np.array([[0, 0], [out_w - 1, 0], [0, out_h - 1], [out_w - 1, out_h - 1]], dtype=np.float64)

    # 使用直接线性变换（DLT）求解单应性矩阵 H，使 dst = H * src
    # 手动求解 3x3 透视变换矩阵
    A = []
    b = []
    for i in range(4):
        sx, sy = src_pts[i]
        dx, dy = dst_pts[i]
        A.append([sx, sy, 1, 0, 0, 0, -dx*sx, -dx*sy, -dx])
        A.append([0, 0, 0, sx, sy, 1, -dy*sx, -dy*sy, -dy])
        b.append(dx)
        b.append(dy)
    A = np.array(A)
    b = np.array(b)
    H_flat, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    H = H_flat.reshape(3, 3)
    H /= H[2, 2]

    # 预计算逆变换：对于输出图像的每个像素 (u,v)，找到源图像中对应的 (x,y)
    H_inv = np.linalg.inv(H)

    def _transform(output_coords):
        u, v = output_coords
        x = (H_inv[0, 0] * u + H_inv[0, 1] * v + H_inv[0, 2]) / (H_inv[2, 0] * u + H_inv[2, 1] * v + H_inv[2, 2])
        y = (H_inv[1, 0] * u + H_inv[1, 1] * v + H_inv[1, 2]) / (H_inv[2, 0] * u + H_inv[2, 1] * v + H_inv[2, 2])
        return (y, x)  # scipy convention: (row, col)

    # 使用 scipy.ndimage.geometric_transform 进行透视变换
    dst_arr = ndimage.geometric_transform(
        img_arr, _transform,
        output_shape=(out_h, out_w),
        order=1,  # 双线性插值
        mode='constant', cval=0
    )

    return dst_arr


# ======================
# OCR 模块
# ======================

class OCREngine:
    """OCR 识别引擎"""

    def __init__(self):
        self.ocr = RapidOCR()

    def detect_and_recognize(self, image: Image.Image) -> tuple:
        """
        对图像进行 OCR 检测和识别

        Args:
            image: PIL Image 对象

        Returns:
            (text_list, coordinate_list)
            - text_list: 识别出的文本列表
            - coordinate_list: 对应的坐标列表 [x1, y1, x2, y2]
        """
        # 转换为 numpy array（处理 RGBA 和灰度图）
        img_array = np.array(image)
        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
            # RGBA 转 RGB
            img_array = img_array[:, :, :3]
        elif len(img_array.shape) == 2:
            # 灰度图转 RGB
            img_array = np.stack([img_array] * 3, axis=-1)

        # RapidOCR 检测+识别（直接使用 numpy array）
        result, _ = self.ocr(img_array)

        if result is None:
            return [], []

        text_list = []
        coordinate_list = []

        for item in result:
            # RapidOCR 返回格式: [box, text, score]
            box = item[0]
            text = item[1]
            score = item[2]

            # 计算包围盒 (x1, y1, x2, y2)
            x_coords = [p[0] for p in box]
            y_coords = [p[1] for p in box]
            x1, x2 = min(x_coords), max(x_coords)
            y1, y2 = min(y_coords), max(y_coords)

            text_list.append(text)
            coordinate_list.append([x1, y1, x2, y2])

        return text_list, coordinate_list


# ======================
# 文本块聚合
# ======================

def merge_text_blocks(text_list: list, coordinates_list: list,
                       vertical_threshold: int = 10,
                       horizontal_gap: int = 30,
                       height_diff_threshold: int = 10) -> tuple:
    """
    合并横向排列的相邻文本块

    参考 Mobile-Agent-v2 的 merge_text_blocks 函数：
    - 同一行的文本（y坐标接近）会合并成一个文本块
    - 合并时保持原有顺序

    Args:
        text_list: 文本列表
        coordinates_list: 坐标列表 [x1, y1, x2, y2]
        vertical_threshold: y方向容差，像素
        horizontal_gap: 文本块之间水平间隔阈值
        height_diff_threshold: 高度差异阈值

    Returns:
        (merged_text_list, merged_coordinates_list)
    """
    if not text_list or not coordinates_list:
        return [], []

    # 按 y 坐标（顶部）排序，再按 x 坐标排序
    sorted_indices = sorted(
        range(len(coordinates_list)),
        key=lambda k: (coordinates_list[k][1], coordinates_list[k][0])
    )

    sorted_texts = [text_list[i] for i in sorted_indices]
    sorted_coords = [coordinates_list[i] for i in sorted_indices]

    num_blocks = len(sorted_texts)
    merged_flags = [False] * num_blocks
    merged_texts = []
    merged_coords = []

    for i in range(num_blocks):
        if merged_flags[i]:
            continue

        # 起始块
        anchor = i
        group_texts = [sorted_texts[anchor]]
        group_coords = [sorted_coords[anchor]]
        merged_flags[anchor] = True

        # 查找可合并的后续块
        for j in range(i + 1, num_blocks):
            if merged_flags[j]:
                continue

            anchor_coord = group_coords[-1]  # 当前组最后一个坐标
            j_coord = sorted_coords[j]

            # 检查是否满足合并条件：
            # 1. x 坐标接近（水平间隔在阈值内）
            # 2. y 坐标接近（在垂直容差内）
            # 3. 高度相近
            x_aligned = abs(anchor_coord[0] - j_coord[0]) < vertical_threshold
            y_gap = j_coord[1] - anchor_coord[3]
            y_aligned = -vertical_threshold <= y_gap < horizontal_gap
            height_similar = abs(
                (anchor_coord[3] - anchor_coord[1]) - (j_coord[3] - j_coord[1])
            ) < height_diff_threshold

            if x_aligned and y_aligned and height_similar:
                group_texts.append(sorted_texts[j])
                group_coords.append(j_coord)
                merged_flags[j] = True

        # 合并当前组
        merged_text = "\n".join(group_texts)

        # 计算合并后的包围盒
        min_x1 = min(c[0] for c in group_coords)
        min_y1 = min(c[1] for c in group_coords)
        max_x2 = max(c[2] for c in group_coords)
        max_y2 = max(c[3] for c in group_coords)

        merged_texts.append(merged_text)
        merged_coords.append([min_x1, min_y1, max_x2, max_y2])

    return merged_texts, merged_coords


# ======================
# 感知信息构建
# ======================

class PerceptionModule:
    """
    增强的感知模块

    感知流程：
        1. VLM 感知（主要）：直接送截图给 VLM 提取可交互元素
        2. OCR 感知（兜底）：RapidOCR 文本检测 + 文本块聚合 + 搜索栏检测
        3. 搜索栏元素会被标记为高优先级（"search_bar"）

    使用方式：
        module = PerceptionModule(call_api_fn=agent._call_api)
        infos = module.get_perception_infos(image, instruction="搜索内容")
    """

    def __init__(self, call_api_fn=None):
        """
        Args:
            call_api_fn: API 调用函数（可选，VLM 感知需要）
        """
        self._call_api_fn = call_api_fn
        self._vlm_perceiver = VLMPerceiver(call_api_fn=call_api_fn)
        self._ocr_engine = OCREngine()
        self._search_bar_detector = SearchBarDetector()

    def set_api_fn(self, call_api_fn):
        """设置 API 调用函数（用于运行时注入）。"""
        self._call_api_fn = call_api_fn
        self._vlm_perceiver.set_api_fn(call_api_fn)

    def get_perception_infos(
        self,
        image: Image.Image,
        instruction: str = "",
        use_vlm: bool = True,
    ) -> list:
        """
        获取感知信息列表

        Args:
            image: PIL Image 对象
            instruction: 用户指令（用于引导 VLM 关注关键元素）
            use_vlm: 是否优先使用 VLM 感知（默认 True）

        Returns:
            感知信息列表，每个元素包含：
            {
                "text": str,           # 文本内容或图标描述
                "coordinates": list,   # 中心坐标 [x, y]
                "bbox": list,          # 包围盒 [x1, y1, x2, y2]
                "type": str,           # "text" / "icon" / "search_bar" / "search_button"
                "priority": int,       # 优先级（数字越大优先级越高）
            }
            搜索栏元素会被放在列表前面，优先级为 100。
        """
        w, h = image.size

        # 1. VLM 感知（主要方案）
        if use_vlm and self._call_api_fn is not None:
            try:
                vlm_infos, _, _ = self._vlm_perceiver.perceive(image, instruction)
                if vlm_infos:
                    logger.info(f"[PerceptionModule] VLM extracted {len(vlm_infos)} elements")
                    # VLM 感知成功，按优先级排序返回
                    vlm_infos.sort(key=lambda x: x.get("priority", 0), reverse=True)
                    return vlm_infos
                else:
                    logger.info("[PerceptionModule] VLM returned empty, falling back to OCR")
            except Exception as e:
                logger.warning(f"[PerceptionModule] VLM perception failed: {e}, falling back to OCR")

        # 2. OCR 感知（兜底方案）
        return self._ocr_perception(image)

    def _ocr_perception(self, image: Image.Image) -> list:
        """
        OCR 感知兜底方案（当 VLM 不可用时使用）。

        流程：OCR 检测 → 文本块聚合 → 搜索栏检测 → 感知信息构建。
        """
        perception_infos = []

        # OCR 检测和识别
        text_list, coordinates_list = self._ocr_engine.detect_and_recognize(image)

        if not text_list:
            return []

        # 文本块聚合
        merged_texts, merged_coords = merge_text_blocks(text_list, coordinates_list)

        # 搜索栏检测（视觉 + OCR 关键词双重检测）
        search_bar_coords = self._search_bar_detector.detect(image, merged_coords)

        # 构建感知信息（搜索栏优先）
        search_bar_bboxes = set()
        for sb_bbox in search_bar_coords:
            x1, y1, x2, y2 = sb_bbox
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            search_bar_bboxes.add((x1, y1, x2, y2))
            perception_infos.append({
                "text": "搜索栏",
                "coordinates": [cx, cy],
                "bbox": sb_bbox,
                "type": "search_bar",
                "priority": 100,
            })

        # 搜索栏检测的 OCR 关键词
        search_keywords_lower = {
            kw.lower() for kw in [
                "搜索", "搜索内容", "搜索框", "搜索栏",
                "搜索一下", "搜一搜", "查找", "搜索图标",
                "放大镜", "🔍", "请输入", "请搜索",
            ]
        }
        search_button_keywords_lower = {
            kw.lower() for kw in [
                "搜索", "搜索按钮", "确认", "确定",
            ]
        }

        for text, coords in zip(merged_texts, merged_coords):
            if not text or not coords:
                continue

            x1, y1, x2, y2 = coords
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            text_lower = text.lower()
            bw = x2 - x1
            bh = y2 - y1

            is_search_text = any(kw in text_lower for kw in search_keywords_lower)
            is_search_button = any(kw in text_lower for kw in search_button_keywords_lower)
            is_large_input = bw > 300 and bh < 60 and is_search_text

            if is_search_text or is_large_input:
                covered = False
                for sb in search_bar_bboxes:
                    iou = self._calc_iou((x1, y1, x2, y2), sb)
                    if iou > 0.3:
                        covered = True
                        break
                if not covered:
                    search_bar_bboxes.add((x1, y1, x2, y2))
                    perception_infos.append({
                        "text": text,
                        "coordinates": [center_x, center_y],
                        "bbox": coords,
                        "type": "search_bar",
                        "priority": 90,
                    })
                    continue

            if is_search_button and 100 < bw < 200 and bh < 60:
                perception_infos.append({
                    "text": f"搜索按钮: {text}",
                    "coordinates": [center_x, center_y],
                    "bbox": coords,
                    "type": "search_bar",
                    "priority": 85,
                })
                continue

            perception_infos.append({
                "text": text,
                "coordinates": [center_x, center_y],
                "bbox": coords,
                "type": "text",
                "priority": 1,
            })

        perception_infos.sort(key=lambda x: x.get("priority", 0), reverse=True)
        return perception_infos

    @staticmethod
    def _calc_iou(box1: tuple, box2: tuple) -> float:
        """计算两个包围盒的 IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def format_for_prompt(self, perception_infos: list) -> str:
        """
        将感知信息格式化为 prompt 文本

        Args:
            perception_infos: 感知信息列表

        Returns:
            格式化的字符串，搜索栏元素会标注优先级
        """
        lines = []
        for info in perception_infos:
            coords = info.get("coordinates", [0, 0])
            text = info.get("text", "")
            info_type = info.get("type", "text")
            priority = info.get("priority", 1)

            if text:
                prefix = ""
                if info_type == "search_bar" or priority >= 90:
                    prefix = "[搜索栏] "
                elif priority >= 85:
                    prefix = "[搜索相关] "
                lines.append(f"{coords}; {prefix}{text}")
        return "\n".join(lines)


# ======================
# 可视化工具
# ======================

def draw_perception_infos(
    image: Image.Image,
    perception_infos: list,
    output_path: str = None,
    point_size: int = 5,
    show_text: bool = True
) -> Image.Image:
    """
    在图像上绘制感知信息（调试用）

    Args:
        image: PIL Image 对象
        perception_infos: 感知信息列表
        output_path: 输出路径（可选）
        point_size: 点的半径
        show_text: 是否显示文本

    Returns:
        绘制后的图像
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)

    for info in perception_infos:
        coords = info.get("coordinates", [0, 0])
        text = info.get("text", "")
        bbox = info.get("bbox", [])
        info_type = info.get("type", "text")
        priority = info.get("priority", 1)

        x, y = int(coords[0]), int(coords[1])

        # 颜色：搜索栏=绿色高亮，普通文本=红色，图标=蓝色
        if info_type == "search_bar" or priority >= 90:
            color = "green"
        elif priority >= 85:
            color = "yellow"
        elif info_type == "text":
            color = "red"
        else:
            color = "blue"

        # 绘制中心点
        draw.ellipse(
            (x - point_size, y - point_size, x + point_size, y + point_size),
            fill=color
        )

        # 绘制包围盒
        if len(bbox) == 4:
            draw.rectangle(bbox, outline=color, width=2)

        # 绘制文本
        if show_text and text:
            draw.text((x + point_size + 5, y - 10), text[:30], fill=color)

    if output_path:
        img.save(output_path)

    return img


# ======================
# 简单图标检测器（基于颜色和形状）
# ======================

class SimpleIconDetector:
    """
    简单的图标检测器

    基于以下启发式规则检测图标区域：
    1. 小尺寸的矩形区域
    2. 与周围颜色对比明显
    3. 位于常见图标位置（底部栏、顶部栏等）

    这是一个简化版本，生产环境建议使用 GroundingDINO 等模型
    """

    def __init__(
        self,
        min_size: int = 30,
        max_size: int = 150,
        min_aspect: float = 0.5,
        max_aspect: float = 2.0
    ):
        self.min_size = min_size
        self.max_size = max_size
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect

    def detect(self, image: Image.Image) -> list:
        """
        检测图标区域

        Args:
            image: PIL Image 对象

        Returns:
            包围盒列表 [[x1, y1, x2, y2], ...]
        """
        img_rgb = np.array(image.convert("RGB"))
        height, width = img_rgb.shape[:2]

        # 转换为灰度图
        gray = np.mean(img_rgb, axis=2).astype(np.uint8)

        # 边缘检测（Canny 等效：sobel + magnitude + double threshold）
        sobel_x = ndimage.sobel(gray, axis=1)
        sobel_y = ndimage.sobel(gray, axis=0)
        magnitude = np.hypot(sobel_x, sobel_y)

        # 双阈值处理（Canny 风格的强弱边缘）
        low_thresh = 50 / 255.0 * magnitude.max() if magnitude.max() > 0 else 10
        high_thresh = 150 / 255.0 * magnitude.max() if magnitude.max() > 0 else 30
        edges = np.zeros_like(magnitude)
        edges[magnitude >= high_thresh] = 255
        edges[(magnitude >= low_thresh) & (magnitude < high_thresh)] = 128

        # 边缘细化（简单的二值化）
        edges = (edges > 0).astype(np.uint8) * 255

        # 连通域分析（替代 findContours）
        labeled, num_features = ndimage.label(edges)
        boxes = []

        for region_idx in range(1, num_features + 1):
            region_mask = (labeled == region_idx)
            rows, cols = np.where(region_mask)

            if len(rows) == 0 or len(cols) == 0:
                continue

            x, y = int(cols.min()), int(rows.min())
            w, h = int(cols.max()) - x + 1, int(rows.max()) - y + 1

            # 大小过滤
            if w < self.min_size or h < self.min_size:
                continue
            if w > self.max_size or h > self.max_size:
                continue

            # 宽高比过滤
            aspect = w / h if h > 0 else 0
            if aspect < self.min_aspect or aspect > self.max_aspect:
                continue

            # 面积过滤
            area = w * h
            if area < self.min_size * self.min_size:
                continue

            boxes.append([x, y, x + w, y + h])

        # 非极大值抑制
        boxes = self._non_max_suppression(boxes)

        return boxes

    def _non_max_suppression(self, boxes: list, iou_threshold: float = 0.5) -> list:
        """非极大值抑制"""
        if not boxes:
            return []

        boxes_arr = np.array(boxes)
        x1 = boxes_arr[:, 0]
        y1 = boxes_arr[:, 1]
        x2 = boxes_arr[:, 2]
        y2 = boxes_arr[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = areas.argsort()[::-1]

        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(boxes[i])

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)

            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return keep


# ======================
# 搜索栏检测器（基于视觉特征）
# ======================

class SearchBarDetector:
    """
    搜索栏视觉检测器。

    检测策略（基于启发式规则）：
    1. 搜索栏通常位于屏幕顶部（y < 屏幕高度的 15%）
    2. 搜索栏是横向矩形，宽高比大（通常 > 3:1）
    3. 搜索栏内通常有占位文字（placeholder）
    4. 搜索栏附近通常有放大镜图标

    检测方法：
    1. 边缘检测 + 形态学操作找到细长矩形
    2. 颜色分析找到输入框区域
    3. 结合 OCR 结果找 "搜索" 占位符文本
    """

    def __init__(
        self,
        top_region_ratio: float = 0.18,
        min_aspect: float = 2.5,
        min_width_ratio: float = 0.3,
        max_height_ratio: float = 0.06,
    ):
        """
        Args:
            top_region_ratio: 搜索栏所在顶部区域占屏幕高度的比例
            min_aspect: 搜索栏最小宽高比（宽/高）
            min_width_ratio: 搜索栏最小宽度占屏幕宽度的比例
            max_height_ratio: 搜索栏最大高度占屏幕高度的比例
        """
        self.top_region_ratio = top_region_ratio
        self.min_aspect = min_aspect
        self.min_width_ratio = min_width_ratio
        self.max_height_ratio = max_height_ratio

    def detect(self, image: Image.Image, ocr_coords: list = None) -> list:
        """
        检测搜索栏区域。

        Args:
            image: PIL Image 对象
            ocr_coords: 已有的 OCR 坐标列表 [[x1, y1, x2, y2], ...]，用于辅助判断

        Returns:
            搜索栏包围盒列表 [[x1, y1, x2, y2], ...]
        """
        img_rgb = np.array(image.convert("RGB"))
        height, width = img_rgb.shape[:2]

        # 限制顶部检测区域
        top_y_max = int(height * self.top_region_ratio)

        # 转换为灰度图
        gray = np.mean(img_rgb, axis=2).astype(np.uint8)
        gray_top = gray[:top_y_max]

        candidates = []

        # 方法1：边缘检测 + 形态学操作找细长矩形
        sobel_x = ndimage.sobel(gray_top, axis=1)
        sobel_y = ndimage.sobel(gray_top, axis=0)
        magnitude = np.hypot(sobel_x, sobel_y)

        low_thresh = 50 / 255.0 * magnitude.max() if magnitude.max() > 0 else 10
        high_thresh = 150 / 255.0 * magnitude.max() if magnitude.max() > 0 else 30
        edges = np.zeros_like(magnitude)
        edges[magnitude >= high_thresh] = 255
        edges[(magnitude >= low_thresh) & (magnitude < high_thresh)] = 128
        edges = (edges > 0).astype(np.uint8) * 255

        # 形态学膨胀（矩形核）
        kernel = np.ones((5, 30), dtype=np.uint8)  # h, w
        dilated = ndimage.binary_dilation(edges > 0, structure=kernel, iterations=2).astype(np.uint8) * 255

        # 连通域分析（替代 findContours）
        labeled, num_features = ndimage.label(dilated > 0)

        for region_idx in range(1, num_features + 1):
            region_mask = (labeled == region_idx)
            rows, cols = np.where(region_mask)

            if len(rows) == 0 or len(cols) == 0:
                continue

            x, y = int(cols.min()), int(rows.min())
            w, h = int(cols.max()) - x + 1, int(rows.max()) - y + 1
            aspect = w / h if h > 0 else 0
            width_ratio = w / width
            height_ratio = h / height

            if (aspect >= self.min_aspect
                    and width_ratio >= self.min_width_ratio
                    and height_ratio <= self.max_height_ratio
                    and w >= 80 and h >= 20):
                candidates.append([x, y, x + w, min(y + h, top_y_max)])

        # 方法2：分析 OCR 结果中是否有搜索相关文本（如 "搜索" 占位符）
        if ocr_coords:
            for bbox in ocr_coords:
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox
                    w = x2 - x1
                    h = y2 - y1
                    aspect = w / h if h > 0 else 0
                    width_ratio = w / width

                    # 搜索占位符通常是宽而矮的元素
                    if (aspect >= self.min_aspect
                            and width_ratio >= self.min_width_ratio
                            and y1 <= top_y_max
                            and w >= 80):
                        candidates.append([x1, y1, x2, y2])

        if not candidates:
            return []

        # NMS 去重
        kept = self._non_max_suppression(candidates)
        return kept

    def _non_max_suppression(self, boxes: list, iou_threshold: float = 0.5) -> list:
        """非极大值抑制"""
        if not boxes:
            return []

        boxes_arr = np.array(boxes)
        x1 = boxes_arr[:, 0]
        y1 = boxes_arr[:, 1]
        x2 = boxes_arr[:, 2]
        y2 = boxes_arr[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = areas.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(boxes[i])

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)

            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return keep


# ======================
# 便捷函数
# ======================

def perceive_image(
    image: Image.Image,
    detect_icons: bool = False,
    icon_detector: SimpleIconDetector = None
) -> list:
    """
    感知图像的便捷函数

    Args:
        image: PIL Image 对象
        detect_icons: 是否检测图标
        icon_detector: 图标检测器

    Returns:
        感知信息列表
    """
    module = PerceptionModule()
    return module.get_perception_infos(
        image,
        detect_icons=detect_icons,
        icon_detector=icon_detector
    )


def perceive_and_format(
    image: Image.Image,
    detect_icons: bool = False
) -> str:
    """
    感知图像并格式化为 prompt 文本

    Args:
        image: PIL Image 对象
        detect_icons: 是否检测图标

    Returns:
        格式化的感知信息字符串
    """
    module = PerceptionModule()
    infos = module.get_perception_infos(image, detect_icons=detect_icons)
    return module.format_for_prompt(infos)
