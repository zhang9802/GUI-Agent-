"""
GUI Agent 实现 —— ReAct 架构

继承自 BaseAgent，基于截图进行决策。
集成 rapidocr-onnxruntime OCR 感知能力，提高对界面文字的识别准确率。

ReAct 三元素：
  - OBSERVE  ：观察屏幕，积累对当前界面的理解（可多轮积累）
  - INTERACT ：提出动作意图（可多轮积累，直到同类型动作积累 ≥ 3 轮才执行）
  - EXECUTE  ：执行最终动作（当动作被确认执行后）

动作类型：OPEN / CLICK / SCROLL / TYPE / COMPLETE
"""

import logging
import re

from agent_base import (
    BaseAgent,
    AgentInput,
    AgentOutput,
    ACTION_CLICK,
    ACTION_SCROLL,
    ACTION_TYPE,
    ACTION_OPEN,
    ACTION_COMPLETE,
)
from utils.perception import OCREngine, merge_text_blocks
from utils.parser import parse_action
from utils.memory import Memory
import difflib

logger = logging.getLogger(__name__)
logger.disabled = True

# ──────────────────────────────────────────
# ReAct 常量
# ──────────────────────────────────────────

REACT_OBSERVE  = "OBSERVE"   # 观察：积累对屏幕的理解
REACT_INTERACT = "INTERACT"   # 交互意图：提出下一步动作方案（等待积累确认）
REACT_EXECUTE  = "EXECUTE"    # 执行：确认执行已积累的动作

# 同类型动作积累多少次后触发 EXECUTE（搜索/点击类）
# 方案 A（激进）：改为 1 = 立即执行，无需积累
INTERACT_THRESHOLD = 1

# ──────────────────────────────────────────
# App 名称候选列表（用于 TYPE 文本校正）
# ──────────────────────────────────────────
APP_NAME_CANDIDATES = [
    "微信", "QQ", "TIM", "微博", "陌陌", "探探", "Soul", "小红书", "知乎", "贴吧",
    "抖音", "快手", "哔哩哔哩", "B站", "西瓜视频", "火山视频",
    "爱奇艺", "腾讯视频", "优酷", "芒果TV", "咪咕视频",
    "QQ音乐", "网易云音乐", "酷狗音乐", "酷我音乐",
    "淘宝", "天猫", "京东", "拼多多", "唯品会", "苏宁易购", "闲鱼",
    "支付宝", "云闪付", "数字人民币", "京东金融", "度小满",
    "高德地图", "百度地图", "腾讯地图", "滴滴出行", "曹操出行", "哈啰", "美团打车", "去哪儿旅行",
    "美团", "大众点评", "饿了么", "盒马", "京东到家", "58同城", "赶集网",
    "浏览器", "QQ浏览器", "UC浏览器", "夸克", "Chrome", "百度浏览器",
    "WPS", "WPS Office", "百度网盘", "夸克网盘", "迅雷", "扫描全能王",
    "有道云笔记", "印象笔记", "备忘录", "便签", "文件管理",
    "钉钉", "企业微信", "飞书", "腾讯会议", "Zoom", "学习通", "雨课堂",
    "王者荣耀", "和平精英", "原神", "蛋仔派对", "英雄联盟手游",
    "电话", "联系人", "信息", "短信", "相机", "相册", "设置",
    "应用商店", "应用市场", "文件管理器", "时钟", "日历", "计算器", "天气",
]

def build_candidate_pool():
    pool = []
    mapping = {}
    for app in APP_NAME_CANDIDATES:
        pool.append(app)
        mapping[app] = app
    return pool, mapping

POOL, MAPPING = build_candidate_pool()

def match_app_name(text, score_threshold=70):
    """对 TYPE 文本中的 app 名称做相似度匹配。"""
    import unicodedata
    if not text:
        return None, 0
    norm = unicodedata.normalize('NFKC', text).lower()
    best_name, best_score = None, 0
    for candidate in POOL:
        cand_norm = unicodedata.normalize('NFKC', candidate).lower()
        if norm == cand_norm:
            score = 100
        elif norm in cand_norm or cand_norm in norm:
            score = 90
        else:
            set_t = set(norm)
            set_c = set(cand_norm)
            inter = len(set_t & set_c)
            union = len(set_t | set_c)
            score = int(inter / union * 100) if union else 0
        key = (score, -len(candidate))
        if key > (best_score, -len(best_name or '')):
            best_name, best_score = candidate, score
    if best_score < score_threshold:
        return None, best_score
    return MAPPING[best_name], best_score


# ──────────────────────────────────────────
# 动作计数器（跨 cycle 积累）
# ──────────────────────────────────────────

class ActionCounter:
    """
    记录每种动作类型连续出现的次数。
    同类型动作积累到阈值后，允许执行。
    """
    def __init__(self, threshold: int = 3):
        self.threshold = threshold
        self._counts = {}   # { action_type: count }

    def bump(self, action: str) -> int:
        """对动作类型 +1，返回当前计数。"""
        self._counts[action] = self._counts.get(action, 0) + 1
        return self._counts[action]

    def can_execute(self, action: str) -> bool:
        """该动作是否已达到积累阈值。"""
        return self._counts.get(action, 0) >= self.threshold

    def reset(self):
        self._counts = {}


# ──────────────────────────────────────────
# ReAct Agent
# ──────────────────────────────────────────

class Agent(BaseAgent):
    """
    GUI Agent —— ReAct 架构

    感知流程（ReAct Loop）：
        1. OBSERVE 轮：OCR 感知 + LLM 观察推理（积累对屏幕的理解）
        2. INTERACT 轮：LLM 提动作意图（积累，直到同类型动作 ≥ 3 轮）
        3. EXECUTE  轮：动作确认执行，交给执行器

    核心改进：
        - 引入 OBSERVE/INTERACT/EXECUTE 三元素，让 LLM 先观察再行动
        - 动作积累机制：同类动作重复出现 3 次 = 确认执行（减少冲动误操作）
        - 多轮交互中积累上下文，减少单步决策失误
    """

    def _initialize(self):
        """初始化感知模块和记忆模块"""
        self._ocr_engine = OCREngine()
        self._memory = Memory()
        self._action_counter = ActionCounter(threshold=INTERACT_THRESHOLD)
        logger.info("[Agent] Initialized: OCR + Memory + ActionCounter(ReAct)")

    def reset(self):
        """重置 Agent 状态"""
        self._memory.reset()
        self._action_counter.reset()

    # ────────────────────────────────────────────────
    # 感知层
    # ────────────────────────────────────────────────

    def _get_ocr_context(self, image) -> str:
        """
        只对截图的顶部 20% 和底部 20% 区域进行 OCR 感知，
        返回格式化的文字和坐标上下文。
        """
        w, h = image.size
        top_h = int(h * 0.2)
        bot_y = int(h * 0.8)

        text_list, coord_list = [], []

        if top_h > 0:
            img_top = image.crop((0, 0, w, top_h))
            t, c = self._ocr_engine.detect_and_recognize(img_top)
            text_list.extend(t)
            coord_list.extend(list(c))

        if bot_y < h:
            img_bot = image.crop((0, bot_y, w, h))
            t, c = self._ocr_engine.detect_and_recognize(img_bot)
            text_list.extend(t)
            coord_list.extend((x1, y1 + bot_y, x2, y2 + bot_y) for (x1, y1, x2, y2) in c)

        if not text_list:
            return ""

        merged_texts, merged_coords = merge_text_blocks(text_list, coord_list)

        parts = []
        for text, (x1, y1, x2, y2) in zip(merged_texts, merged_coords):
            nx1 = int(x1 / w * 1000)
            ny1 = int(y1 / h * 1000)
            nx2 = int(x2 / w * 1000)
            ny2 = int(y2 / h * 1000)
            cx = (nx1 + nx2) // 2
            cy = (ny1 + ny2) // 2
            display = text[:40] + "..." if len(text) > 40 else text
            parts.append(f'"{display}"   [{cx},{cy}]')

        # 精简 OCR 输出（仅保留前 15 项以减少 token 消耗）
        ocr_lines = "\n  ".join(parts)
        if len(parts) > 15:
            ocr_lines = "\n  ".join(parts[:15])
            return f"[OCR 感知结果（共 {len(merged_texts)} 项，显示前15项）]\n  {ocr_lines}\n  ..."
        return f"[OCR 感知结果（共 {len(merged_texts)} 项）]\n  {ocr_lines}"

    # ────────────────────────────────────────────────
    # Prompt 构建（ReAct 多轮格式）
    # ────────────────────────────────────────────────

    def _build_system_prompt(self, instruction: str, step: int, history_text: str,
                              cycles_summary: str, current_phase: str, ocr_context: str = "") -> str:
        """
        构建 ReAct 专用的 system prompt。
        """
        search_flow_guide = """【★★★ 搜索流程 — 必须严格遵循以下三步 ★★★】

【第一步：点击搜索栏】
  ★ 找到屏幕顶部的搜索栏
  ★ 点击搜索栏进入搜索输入模式
  ★ 不要被推荐栏目、热门内容所吸引！

【第二步：输入搜索内容】
  ★ 使用 TYPE 动作在搜索框中输入关键词
  ★ 输入内容必须完整准确，不得遗漏或拼错

【第三步：点击搜索/确认按钮】
  ★ 找到「搜索图标」按钮，点击执行搜索

  典型错误：
    ✗ 输入后直接滑动结果列表
    ✗ 点击搜索栏后没有输入就直接点搜索
    ✗ 跳过搜索栏直接点击推荐内容"""

        ad_warning = """【重要 — 全屏广告检测】
在执行任何操作前，务必先检查当前页面是否存在全屏广告或弹窗：
  ★ 全屏广告特征：覆盖整个屏幕、无法滚动、必须关闭才能继续
  ★ 关闭方式：通常点击右上角「✕」或「跳过」按钮
  ★ 如果发现全屏广告，先 CLICK 关闭广告，再继续执行原任务
"""

        video_guide = """【视频播放引导】
  ★ 如果当前页面是视频详情页且存在「立即播放」按钮，必须：
    步骤1：点击「立即播放」或「播放」按钮，进入播放器页面
    步骤2：在播放器中再选择具体集数或内容
  ★ 如果当前页面是播放页，直接点击用户需要的集数或内容
"""

        filter_guide = """【筛选操作引导】
  如果任务包含筛选条件（如时间范围、视频类型等），必须：
  步骤1：点击「筛选」或「筛选器」按钮（通常在页面右上角）
  步骤2：在弹出的筛选面板中依次选择所需条件
"""

        name_confusion = """【易混淆剧名 — 务必区分清楚】
  ★ 《狂飙》和《狂飙·正义接力》是完全不同的两部剧，不要混淆！
  ★ 其他易混淆剧名也请仔细核对剧名全称，不要看到部分关键词就点击。
"""

        action_space = """【动作空间】

OPEN: [["应用名称"]]
  例：OPEN: [["芒果TV"]]，OPEN: [["爱奇艺"]]
  ★ APP名称必须准确，如"芒果TV"不是"芒果"

CLICK: [[x, y]]
  例：CLICK: [[500,500]]，CLICK: [[120,80]]
  ★ 只能点击：按钮、图标、链接、列表项


TYPE: [["要输入的文字"]] 
  例：TYPE: [["狂飙"]]


SCROLL: [[x1,y1],[x2,y2]]
  例：SCROLL: [[500,800],[500,200]]（从下往上滑）
  ★ 谨慎使用，确保滑动方向正确

COMPLETE: []
  ★ 不要点击立即支付、立即付款、立即下单等危险动作按钮，判断是否完成任务，如果完成任务输出COMPLETE
  ★ 如果不确定任务是否完成，不要输出 COMPLETE，继续尝试"""

        output_format = """【输出格式】（严格按此格式输出）

当前阶段：{current_phase}

  当 current_phase = "observe" 时（第1步：观察屏幕）：
    OBSERVE: <界面关键元素：顶部导航、搜索栏、主要内容等>
    THINK:   <分析：任务是否完成？目标内容在哪？下一步是什么？（不超过50字）>

  当 current_phase = "interact" 时（第2步：执行动作 - 直接执行，无需等待）：
    INTERACT: <动作类型> : <参数>
    THINK:    <为什么选择这个动作（不超过20字）>""".format(current_phase=current_phase)

        system_prompt = "\n\n".join([
            "你是一个移动端 GUI Agent。【单步执行模式】OBSERVE + 立即 INTERACT 并执行（无需等待积累）。",
            f"【屏幕尺寸】480x1056 像素，归一化坐标 [0, 1000]",
            f"【任务指令】{instruction}",
            f"【当前步数】第 {step} 步",
            # f"\n{search_flow_guide}",
            f"\n{ad_warning}",
            (f"\n【当前屏幕顶部的OCR识别结果】\n{ocr_context}" if ocr_context else ""),
            f"\n{action_space}",
            "\n【历史操作（最近3步）】",
            history_text if history_text else "无",
            f"\n{output_format}",
        ])
        # 过滤掉空字符串，避免连续的空行
        prompt_parts = [p for p in system_prompt.split("\n\n") if p.strip()]
        system_prompt = "\n\n".join(prompt_parts)

        return system_prompt

    # ────────────────────────────────────────────────
    # ReAct 循环
    # ────────────────────────────────────────────────

    def _run_react_loop(self, input_data: AgentInput):
        """
        ReAct 主循环：
          observe → interact → observe → interact → ... → execute

        返回最终要执行的 AgentOutput。
        """
        instruction = input_data.instruction
        image = input_data.current_image
        step = input_data.step_count
        # 构建 history 文本 —— 从 AgentMemory 读取（包含 think）
        history = self._memory.history
        w, h = image.size

        # 构建 history 文本
        history_text = self._build_history_text(history)

        # 积累的 cycle 历史（用于 prompt 中给 LLM 看）
        cycles = []          # List[dict]  每个 cycle: {phase, observe, interact, execute}

        # 当前状态
        current_phase = "observe"   # 初始阶段：先观察
        interact_accumulator = {}  # {action_type: count}
        pending_action = None      # 等待执行的 INTERACT

        max_cycles = 2  # 方案 A：只循环 2 次，第一次主要决策，第二次备用
        final_output = None
        final_think = None

        for cycle_idx in range(1, max_cycles + 1):
            logger.info(f"[ReAct] Cycle {cycle_idx}, phase={current_phase}, "
                        f"accumulator={interact_accumulator}, pending={pending_action}")

            # 获取 OCR 感知结果（每轮都重新感知）
            ocr_context = self._get_ocr_context(image)

            # 构建 cycles_summary（单步模式下简化处理）
            cycles_summary = "" if cycle_idx == 1 else self._format_cycles_minimal(cycles)

            # 构建 system prompt
            system_prompt = self._build_system_prompt(
                instruction=instruction,
                step=step,
                history_text=history_text,
                cycles_summary=cycles_summary,
                current_phase=current_phase,
                ocr_context=ocr_context,
            )

            # 图片 base64
            img_b64 = self._encode_image(image)

            # 组装消息（图片 + 文字各一条 user message）
            messages = [
                {"role": "user", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_b64}},
                    ],
                },
            ]

            # 调用 LLM
            # 记录完整 prompt 到日志（方便调试）
            logger.info(f"[ReAct] Cycle {cycle_idx} prompt:\n{'='*60}\n{system_prompt}\n{'='*60}")

            try:
                response = self._call_api(messages)
                raw_output = response.choices[0].message.content
            except Exception as e:
                logger.error(f"[ReAct] API call failed: {e}")
                return AgentOutput(action="", parameters={}, raw_output=f"API Error: {e}")

            logger.info(f"[ReAct] Cycle {cycle_idx} raw output:\n{raw_output}")

            # 解析 LLM 输出
            parsed = self._parse_react_output(raw_output)
            logger.info(f"[ReAct] Cycle {cycle_idx} parsed keys: {list(parsed.keys())}, phase={parsed.get('phase','')}")
            phase_detected = parsed.get("phase", "")
            observe_text = parsed.get("observe", "")
            think_text = parsed.get("think", "")
            action_str = parsed.get("action_str", "")
            reason_text = parsed.get("reason", "")
            logger.info(f"[ReAct] action_str={repr(action_str)}")

            # ═══════════════════════════════════════════
            # 阶段 1：OBSERVE —— 积累对屏幕的理解
            # ═══════════════════════════════════════════
            if current_phase == "observe":
                # 保存这个观察结果
                cycle_record = {
                    "phase": "observe",
                    "observe": observe_text,
                    "think": think_text,
                }
                cycles.append(cycle_record)

                # 下一步：进入 INTERACT 阶段
                current_phase = "interact"
                continue

            # ═══════════════════════════════════════════
            # 阶段 2：INTERACT —— 提出动作意图并积累
            # ═══════════════════════════════════════════
            if current_phase == "interact":
                # 解析动作
                action, params = self._parse_action_only(action_str)

                if action == "NONE" or not action_str.strip():
                    # LLM 没有给出动作，继续观察
                    current_phase = "observe"
                    cycle_record = {
                        "phase": "interact",
                        "observe": "(未提出有效动作，继续观察)",
                        "think": think_text or "(无推理)",
                        "action": None,
                    }
                    cycles.append(cycle_record)
                    continue

                # 记录这个动作意图
                cycle_record = {
                    "phase": "interact",
                    "observe": observe_text,
                    "think": think_text,
                    "action": action,
                    "params": params,
                    "reason": reason_text,
                }
                cycles.append(cycle_record)

                # 动作积累计数
                interact_accumulator[action] = interact_accumulator.get(action, 0) + 1
                count = interact_accumulator[action]

                logger.info(f"[ReAct] INTERACT: {action}, count={count}/{INTERACT_THRESHOLD}")

                # COMPLETE 动作直接执行（无需积累）
                if action == ACTION_COMPLETE:
                    logger.info("[ReAct] COMPLETE detected, executing directly")
                    final_output = self._make_agent_output(
                        action=ACTION_COMPLETE,
                        params={},
                        reason=reason_text or "任务完成",
                        raw=raw_output,
                        response=response,
                    )
                    final_think = think_text
                    break

                # 达到积累阈值 → 确认执行
                if count >= INTERACT_THRESHOLD:
                    logger.info(f"[ReAct] Threshold reached for {action}, executing")
                    final_output = self._make_agent_output(
                        action=action,
                        params=params,
                        reason=reason_text or self._default_reason(action, params),
                        raw=raw_output,
                        response=response,
                    )
                    final_think = think_text
                    break

                # 未达到阈值：再观察一轮
                current_phase = "observe"
                continue

            # ═══════════════════════════════════════════
            # 理论上不会走到这里
            # ═══════════════════════════════════════════
            logger.warning(f"[ReAct] Unexpected state: phase={current_phase}")
            break

        # 如果循环结束仍未得到结果，给一个兜底
        if final_output is None:
            logger.warning("[ReAct] Loop ended without final output, using last observe")
            final_output = AgentOutput(
                action="",
                parameters={},
                raw_output="[ReAct] Max cycles reached, no action determined",
            )

        return final_output, final_think

    def _make_agent_output(self, action: str, params: dict, reason: str,
                             raw: str, response) -> AgentOutput:
        """
        构造最终的 AgentOutput，包含类型校正。
        """
        # TYPE 动作：校正 app 名称别名
        if action == ACTION_TYPE:
            text = params.get("text", "")
            if text:
                out_text, score_text = match_app_name(text)
                if score_text > 70:
                    params = dict(params)
                    params["text"] = out_text

        usage = self.extract_usage_info(response)
        return AgentOutput(
            action=action,
            parameters=params,
            raw_output=raw,
            usage=usage,
        )

    def _default_reason(self, action: str, params: dict) -> str:
        """没有 REASON 时用动作类型生成默认理由。"""
        if action == ACTION_CLICK:
            point = params.get("point", [0, 0])
            return f"点击坐标 [{point[0]},{point[1]}]"
        if action == ACTION_TYPE:
            text = params.get("text", "")
            return f"输入「{text}」"
        if action == ACTION_OPEN:
            return f"打开 {params.get('app_name', '')}"
        if action == ACTION_SCROLL:
            sp = params.get("start_point", [0, 0])
            ep = params.get("end_point", [0, 0])
            return f"从 {sp} 滑动到 {ep}"
        if action == ACTION_COMPLETE:
            return "任务完成"
        return f"执行动作 {action}"

    # ────────────────────────────────────────────────
    # 解析 LLM 的 ReAct 输出
    # ────────────────────────────────────────────────

    def _parse_react_output(self, text: str) -> dict:
        """
        从 LLM 的 ReAct 输出中提取字段。

        支持的格式（空格容错）：
          OBSERVE: <观察内容>
          THINK:   <推理（不超过50字）>

          INTERACT: CLICK : [[x, y]]
          INTERACT:CLICK : [[x, y]]
          INTERACT:CLICK: [[x, y]]
          THINK:    <为什么（不超过50字）>

          EXECUTE:  TYPE : [["狂飙"]]
          REASON:   <理由>
        """
        result = {}
        lines = text.strip().split('\n')

        # ── 逐行解析 ──────────────────────────────────
        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # OBSERVE（可能跨多行）
            if line.upper().startswith("OBSERVE") and ':' in line:
                key, val = line.split(':', 1)
                # 收集后续行直到下一个标签
                content_lines = [val.strip()]
                j = i + 1
                while j < len(lines) and not self._is_label_line(lines[j]):
                    content_lines.append(lines[j].strip())
                    j += 1
                result["observe"] = ' '.join(content_lines).strip()
                result["phase"] = "observe"
                i = j
                continue

            # INTERACT / EXECUTE
            if line.upper().startswith("INTERACT") or line.upper().startswith("EXECUTE"):
                label = "INTERACT" if line.upper().startswith("INTERACT") else "EXECUTE"
                result["phase"] = "interact" if label == "INTERACT" else "execute"
                # 找冒号后面的内容：INTERACT: <action> : <params>
                after_label = line[len(label):].lstrip()   # 去掉标签本身
                if after_label.startswith(':'):
                    after_label = after_label[1:].lstrip()

                # 格式：A : [["..."]]  或  A: [["..."]]
                # 先按 " : " 分割，再按 ":" 分割
                if ' : ' in after_label:
                    parts = after_label.split(' : ', 1)
                elif after_label.startswith('"') or after_label.startswith('['):
                    # 没有空格分隔符：直接解析
                    parts = ['', after_label]
                else:
                    parts = after_label.split(':', 1)

                action_name = parts[0].strip().upper()
                params_part = parts[1].strip() if len(parts) > 1 else ''
                result["action_str"] = f"{action_name}: {params_part}"

                # 找对应的 THINK 行（可能在下一行）
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if next_line.upper().startswith("THINK"):
                        result["think"] = next_line.split(':', 1)[1].strip()
                        i += 2
                        continue
                i += 1
                continue

            # THINK
            if line.upper().startswith("THINK") and ':' in line:
                _, val = line.split(':', 1)
                result["think"] = val.strip()
                i += 1
                continue

            # REASON
            if line.upper().startswith("REASON") and ':' in line:
                _, val = line.split(':', 1)
                result["reason"] = val.strip()
                i += 1
                continue

            i += 1

        return result

    def _is_label_line(self, line: str) -> bool:
        """判断一行是否是标签行（OBSERVE/THINK/INTERACT/EXECUTE/REASON）。"""
        stripped = line.strip().upper()
        return any(stripped.startswith(p) for p in ["OBSERVE", "THINK", "INTERACT", "EXECUTE", "REASON"])

    def _parse_action_only(self, action_str: str):
        """
        解析动作字符串，提取动作类型和参数。
        复用 parse_action + fallback_parse。
        """
        if not action_str.strip():
            return "NONE", {}

        logger.info(f"[ReAct] _parse_action_only input: {repr(action_str)}")
        # 优先用 parse_action（标准格式）
        action, params = parse_action(action_str)
        if action != "NONE":
            logger.info(f"[ReAct] parse_action success: {action} {params}")
            return action, params

        # fallback
        action, params = self._fallback_parse(action_str)
        logger.info(f"[ReAct] fallback result: {action} {params}")
        return action, params

    # ────────────────────────────────────────────────
    # 辅助方法
    # ────────────────────────────────────────────────

    def _build_history_text(self, history: list) -> str:
        """
        将历史动作转换为自然语言描述。
        优先从 LLM 的 THINK 提取语义描述，兜底用动作摘要。
        方案 A：只保留最近 3 步，精简 Prompt
        """
        lines = []
        for idx, h in enumerate(history[-3:], start=1):
            think = h.get("think", "") or ""
            raw = h.get("raw", "") or ""
            action = h.get("action", "?")
            params = h.get("params", {})

            # 优先用 think
            if think:
                # 截断过长内容
                desc = think[:60] + "..." if len(think) > 60 else think
            else:
                # 兜底：解析 raw_output 中的 REASON
                reason = self._extract_reason(raw)
                if reason:
                    desc = reason
                else:
                    # 最后兜底：动作摘要
                    desc = self._summarize_action(action, params)

            lines.append(f"步骤-{idx}：{desc}")

        return "\n".join(lines) if lines else "无"

    def _format_cycles_minimal(self, cycles: list) -> str:
        """
        方案 A：精简版 cycles 总结（只在第二个 cycle 时使用）。
        用极简形式展示前一个周期的结果。
        """
        if not cycles or len(cycles) < 2:
            return ""
        
        # 只展示最后一条（前一个 cycle 的结果）
        c = cycles[-1]
        phase = c.get("phase", "?")
        if phase == "interact":
            action = c.get("action", "?")
            params = c.get("params", {})
            reason = c.get("reason", "")
            summary = f"前一步尝试：{action}"
            if reason:
                summary += f" - {reason[:30]}"
            return f"【前一轮结果】{summary}"
        return ""

    def _summarize_action(self, action: str, params: dict) -> str:
        """将动作转换为自然语言描述。"""
        if action == ACTION_CLICK:
            return "点击页面"
        if action == ACTION_TYPE:
            text = params.get("text", "")
            return f"输入「{text}」"
        if action == ACTION_OPEN:
            return f"打开 {params.get('app_name', '')}"
        if action == ACTION_SCROLL:
            sp = params.get("start_point", [0, 0])
            ep = params.get("end_point", [0, 0])
            dx, dy = ep[0] - sp[0], ep[1] - sp[1]
            if abs(dy) > abs(dx):
                direction = "上" if dy < 0 else "下"
            else:
                direction = "左" if dx < 0 else "右"
            return f"向{direction}滑动"
        if action == ACTION_COMPLETE:
            return "任务完成"
        return f"{action}"

    def _extract_reason(self, raw_output: str) -> str:
        """从 LLM 原始输出中提取 REASON 部分。"""
        if not raw_output:
            return ""
        m = re.search(r"REASON\s*:\s*([^\n]+)", raw_output, re.IGNORECASE)
        if m:
            reason = m.group(1).strip()
            reason = re.sub(r"[。.\"']+$", "", reason).strip()
            return reason
        return ""

    # ────────────────────────────────────────────────
    # 核心决策（对外接口）
    # ────────────────────────────────────────────────

    def act(self, input_data: AgentInput) -> AgentOutput:
        """
        Agent 核心决策方法 —— ReAct 架构入口。
        """
        logger.info(f"[Agent] ReAct act() step={input_data.step_count}")

        # 重置积累（每步独立）
        self._action_counter.reset()

        # 记录到记忆
        output, think = self._run_react_loop(input_data)

        # 同时更新内存
        self._memory.add(
            step=input_data.step_count,
            action=output.action,
            params=output.parameters,
            raw=output.raw_output,
            think=think,
        )

        logger.info(f"[Agent] Final decision: action={output.action}, params={output.parameters}")
        return output

    # ────────────────────────────────────────────────
    # Fallback 解析
    # ────────────────────────────────────────────────

    def _fallback_parse(self, text: str):
        """备用解析：当 parse_action 失败时使用。"""
        text = text.strip()

        if re.search(r"\bCOMPLETE\b", text, re.I):
            return ACTION_COMPLETE, {}

        m = re.search(r'TYPE\s*:\s*\[\[\s*(["\'])(.*?)\1\s*\]\]', text, re.DOTALL)
        if m:
            return ACTION_TYPE, {"text": m.group(2)}

        m = re.search(
            r"CLICK\s*:\s*\[\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]\]",
            text, re.I,
        )
        if m:
            fx, fy = float(m.group(1)), float(m.group(2))
            if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                x, y = int(round(fx * 1000)), int(round(fy * 1000))
            else:
                x, y = int(round(fx)), int(round(fy))
            x = max(0, min(1000, x))
            y = max(0, min(1000, y))
            return ACTION_CLICK, {"point": [x, y]}

        m = re.search(r'OPEN\s*:\s*\[\[\s*(["\'])(.*?)\1\s*\]\]', text, re.DOTALL)
        if m:
            return ACTION_OPEN, {"app_name": m.group(2).strip()}

        m = re.search(
            r"SCROLL\s*:\s*\[\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]\s*,"
            r"\s*\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]\]",
            text, re.I,
        )
        if m:
            coords = []
            for g in [m.group(1), m.group(2), m.group(3), m.group(4)]:
                v = float(g)
                if 0.0 <= v <= 1.0:
                    coords.append(int(round(v * 1000)))
                else:
                    coords.append(int(round(v)))
            coords = [max(0, min(1000, c)) for c in coords]
            return ACTION_SCROLL, {
                "start_point": [coords[0], coords[1]],
                "end_point": [coords[2], coords[3]],
            }

        logger.warning(f"[Agent] Fallback parse failed for: {text[:100]}")
        return "NONE", {}
