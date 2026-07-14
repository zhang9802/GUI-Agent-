"""
纯 VLM Prompt 构造器

核心设计：让 VLM 专注于"理解界面 + 输出正确动作类型"，而不是猜测精确坐标。
引导策略：
  1. 告知屏幕尺寸 [480x1056]，帮助 VLM 理解比例
  2. 根据任务类型告知"这一步应该做什么"，而非直接给坐标
  3. CLICK 的精确坐标由 phase_hint 提供精确值
  4. TYPE 的文本从任务指令中提取，prompt 明确告知
"""

import base64
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from agent import TaskType
except Exception:
    class TaskType:
        SEARCH = "SEARCH"
        APP_NAVIGATE = "APP_NAVIGATE"
        BROWSE = "BROWSE"
        PLAYBACK = "PLAYBACK"
        COMPLEX = "COMPLEX"


def encode_image(image):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()


# 每个任务类型的标准流程模板
_TASK_WORKFLOWS = {
    # 搜索类：打开APP → 点搜索区 → TYPE → 点搜索按钮 → 点结果 → 播放
    TaskType.SEARCH: [
        "OPEN: 打开APP（如芒果TV、爱奇艺等）",
        "CLICK: 点击顶部搜索图标或搜索框",
        "TYPE: 输入搜索关键词",
        "CLICK: 点击键盘「搜索」按钮",
        "CLICK: 点击搜索结果列表中的目标项",
        "PLAYBACK: 播放内容",
    ],
    # 播放类：打开APP → 直接点播放 → COMPLETE
    TaskType.PLAYBACK: [
        "OPEN: 打开APP",
        "CLICK: 在内容列表中点击目标内容",
        "PLAYBACK: 等待加载，然后COMPLETE",
    ],
    # 打开APP类：打开APP → 导航 → 点目标 → 播放
    TaskType.APP_NAVIGATE: [
        "OPEN: 打开APP",
        "CLICK: 点击APP内的目标入口",
        "CLICK: 继续点击直到找到目标内容",
        "PLAYBACK: 点击播放按钮",
    ],
    # 浏览类
    TaskType.BROWSE: [
        "OPEN: 打开APP（如有需要）",
        "CLICK: 浏览并找到目标内容",
        "PLAYBACK: 点击播放或查看",
    ],
}


def build_messages(
    instruction,
    image,
    history=None,
    plan=None,
    last_typed=None,
    target_keywords=None,
    phase_hint=None,
    task_type=None,
    screen_shape=None,      # (width, height)，来自 ref.json
    current_phase_index=None,  # 当前是第几步
    total_phases=None,      # 总共几步
):
    """
    构造发给 VLM 的 messages。

    screen_shape: (width, height)，如 (480, 1056)
    """

    # ── 基本信息填充 ─────────────────────────────────────────────────
    history_text = "\n".join(
        [f"Step {h['step']}: {h['action']} {h.get('params', {})}" for h in history]
    ) if history else "无"

    last_typed_text = last_typed if last_typed else "无"

    # 从任务指令中提取搜索词
    search_kw = ""
    if target_keywords and len(target_keywords) > 0:
        search_kw = target_keywords[0]

    # 搜索类任务从指令中提第二个关键词（如"干锅排骨"、"孟子义"）
    extra_kw = ""
    if target_keywords and len(target_keywords) > 1:
        extra_kw = target_keywords[1]

    # ── 屏幕尺寸 ─────────────────────────────────────────────────────
    screen_info = ""
    if screen_shape:
        w, h = screen_shape
        screen_info = (
            f"\n【屏幕信息】\n"
            f"截图尺寸：{w} x {h} 像素\n"
            f"归一化坐标 [0,1000]：x = pixel_x / {w} * 1000, y = pixel_y / {h} * 1000\n"
        )

    # ── 任务流程 ─────────────────────────────────────────────────────
    workflow_lines = []
    if task_type and task_type in _TASK_WORKFLOWS:
        workflow_lines = _TASK_WORKFLOWS[task_type]

    workflow_text = ""
    if workflow_lines:
        workflow_text = "【任务流程（参考）】\n" + "\n".join(
            [f"{i+1}. {line}" for i, line in enumerate(workflow_lines)]
        ) + "\n"

    # ── 动作约束（phase_hint） ────────────────────────────────────────
    hint_text = ""
    if phase_hint:
        hint_text = f"\n【当前步骤约束】（必须遵守）\n{phase_hint}\n"

    # ── 输出格式说明 ──────────────────────────────────────────────────
    output_format = """【输出格式】（严格按此，只输出两行，不要其他内容）

ACTION: <动作> : <参数>
REASON: <1句话>

【CLICK — 必须带坐标】
CLICK:[[x,y]]  ← 归一化坐标 [0, 1000]
  例：屏幕中央 → CLICK:[[500,500]]，右上角 → CLICK:[[880,150]]

【TYPE — 输入文本】
TYPE: [["要输入的文字"]]
  例：TYPE: [["狂飙"]]

【SCROLL — 谨慎使用】
SCROLL: [[x1,y1],[x2,y2]]

【OPEN — 打开APP】
OPEN: [["APP名称"]]
  例：OPEN: [["芒果TV"]]，OPEN: [["爱奇艺"]]
  ★ APP名称必须准确：如"芒果TV"不是"芒果"、"爱奇艺"不是"奇艺"

【COMPLETE — 播放完成后】
COMPLETE: []"""

    # ── 示例 ─────────────────────────────────────────────────────────
    examples = f"""【示例】

任务：在芒果TV搜索"狂飙"
截图：顶部左侧有搜索图标
ACTION: CLICK : [[120,120]]
REASON: 点击顶部左侧搜索图标

任务：输入搜索关键词
ACTION: TYPE : [["狂飙"]]
REASON: 在搜索框中输入狂飙

任务：点击搜索按钮
截图：键盘右下角有"搜索"按钮
ACTION: CLICK : [[850,850]]
REASON: 点击键盘搜索按钮

任务：点击第一条结果
截图：列表在屏幕中上部
ACTION: CLICK : [[500,320]]
REASON: 点击第一条搜索结果

任务：播放中
ACTION: COMPLETE : []
REASON: 视频播放，任务完成"""

    # ── 组装完整 prompt ────────────────────────────────────────────────
    prompt_parts = []

    prompt_parts.append("你是一个移动端 GUI Agent。仔细观察截图，决定下一步操作。")
    prompt_parts.append(screen_info)
    prompt_parts.append(workflow_text)

    # 任务特定上下文
    if search_kw:
        prompt_parts.append(f"\n【搜索关键词】{search_kw}\n")
    if extra_kw:
        prompt_parts.append(f"【额外关键词】{extra_kw}\n")

    prompt_parts.append(f"\n【任务指令】{instruction}\n")
    prompt_parts.append(hint_text)
    prompt_parts.append(output_format)
    prompt_parts.append(examples)

    if history_text != "无":
        prompt_parts.append(f"\n【历史操作】\n{history_text}\n")
    if last_typed_text != "无":
        prompt_parts.append(f"【最近输入】{last_typed_text}\n")

    prompt_parts.append("\n现在执行任务。")

    prompt = "\n".join(prompt_parts)

    return [
        {"role": "user", "content": prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image(image)}
                }
            ]
        }
    ]
