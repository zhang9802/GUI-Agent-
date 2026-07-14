"""
动作解析器

支持格式：
  CLICK: [[x, y]]
  TYPE: ['输入内容']
  SCROLL: [[x1, y1], [x2, y2]]
  OPEN: ['应用名']
  COMPLETE: []

JSON 格式（归一化 0-1000）：
  CLICK: {"action": "CLICK", "parameters": {"point": [[x, y]]}}
  TYPE:  {"action": "TYPE",  "parameters": {"text": ["内容"]}}
  SCROLL:{"action": "SCROLL","parameters": {"start_point": [[x1,y1]], "end_point": [[x2,y2]]}}
  OPEN:  {"action": "OPEN",  "parameters": {"app_name": ["应用名"]}}
  COMPLETE:{"action": "COMPLETE","parameters": {}}
"""

import json
import re
from typing import Any, Dict, Optional, Tuple

from agent_base import (
    ACTION_CLICK,
    ACTION_TYPE,
    ACTION_SCROLL,
    ACTION_OPEN,
    ACTION_COMPLETE,
    VALID_ACTIONS,
)


# ======================================================================
# 工具函数
# ======================================================================

def _clamp_int_0_1000(v: Any) -> Optional[int]:
    try:
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            iv = int(round(float(v)))
        else:
            s = str(v).strip()
            if not s:
                return None
            iv = int(round(float(s)))
    except Exception:
        return None
    return max(0, min(1000, iv))


def _coerce_point_01(v: Any) -> Optional[list]:
    """将 [0,1] / [0,1000] 范围归一化到 [0,1000]。"""
    if isinstance(v, (list, tuple)) and len(v) == 2:
        raw_x, raw_y = v[0], v[1]
        if isinstance(raw_x, float) and 0.0 <= raw_x <= 1.0:
            x = int(round(raw_x * 1000))
            y = int(round(raw_y * 1000))
        else:
            x = _clamp_int_0_1000(raw_x)
            y = _clamp_int_0_1000(raw_y)
        if x is None or y is None:
            return None
        return [x, y]
    return None


# ======================================================================
# JSON 解析
# ======================================================================

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.I)


def _first_json_obj(text: str) -> Optional[Dict[str, Any]]:
    candidates = []
    m = _FENCE_RE.search(text)
    if m:
        candidates.append(m.group(1).strip())
    candidates.append(text.strip())

    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        start = c.find("{")
        end = c.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = c[start:end + 1]
            try:
                obj = json.loads(snippet)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def _normalize_from_json(obj: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    action = (
        obj.get("action") or obj.get("Action") or obj.get("ACTION")
        or obj.get("name") or obj.get("type") or obj.get("Type")
    )
    params = (
        obj.get("parameters") or obj.get("params") or obj.get("Parameters")
        or obj.get("data") or obj.get("payload") or {}
    )
    if isinstance(action, str):
        action_u = action.strip().upper()
    else:
        action_u = ""

    if action_u not in VALID_ACTIONS:
        return "NONE", {}
    if not isinstance(params, dict):
        params = {}

    if action_u == ACTION_CLICK:
        # 支持 point: [[x, y]] 或 point: [x, y]
        raw_pt = params.get("point")
        if isinstance(raw_pt, list) and len(raw_pt) == 2 and isinstance(raw_pt[0], list):
            pt = _coerce_point_01(raw_pt[0])
        else:
            pt = _coerce_point_01(raw_pt) or _coerce_point_01(params.get("xy")) or _coerce_point_01(params.get("pos"))
        if pt:
            return ACTION_CLICK, {"point": pt}
        x = _clamp_int_0_1000(params.get("x"))
        y = _clamp_int_0_1000(params.get("y"))
        if x is not None and y is not None:
            return ACTION_CLICK, {"point": [x, y]}
        label = params.get("label") or params.get("text") or params.get("target")
        if label:
            return ACTION_CLICK, {"label": str(label)}
        return "NONE", {}

    if action_u == ACTION_SCROLL:
        raw_sp = params.get("start_point")
        if isinstance(raw_sp, list) and len(raw_sp) == 2 and isinstance(raw_sp[0], list):
            sp = _coerce_point_01(raw_sp[0])
        else:
            sp = _coerce_point_01(raw_sp) or _coerce_point_01(params.get("start"))
        raw_ep = params.get("end_point")
        if isinstance(raw_ep, list) and len(raw_ep) == 2 and isinstance(raw_ep[0], list):
            ep = _coerce_point_01(raw_ep[0])
        else:
            ep = _coerce_point_01(raw_ep) or _coerce_point_01(params.get("end"))
        if sp and ep:
            return ACTION_SCROLL, {"start_point": sp, "end_point": ep}
        return "NONE", {}

    if action_u == ACTION_TYPE:
        # 支持 text: ["内容"] / text: "内容" / content: ["内容"] / content: "内容"
        raw_txt = params.get("text") or params.get("content")
        if isinstance(raw_txt, list):
            txt = raw_txt[0] if len(raw_txt) == 1 else raw_txt
        else:
            txt = raw_txt or params.get("value") or params.get("input")
        if txt is None:
            return "NONE", {}
        return ACTION_TYPE, {"text": str(txt)}

    if action_u == ACTION_OPEN:
        raw_app = params.get("app_name")
        if isinstance(raw_app, list) and len(raw_app) == 1:
            app = raw_app[0]
        else:
            app = raw_app or params.get("app") or params.get("name") or params.get("target")
        if app is None:
            return "NONE", {}
        return ACTION_OPEN, {"app_name": str(app)}

    if action_u == ACTION_COMPLETE:
        return ACTION_COMPLETE, {}

    return "NONE", {}

def normalize_text(raw):
    """把各种脏格式统一变成干净字符串"""
    if raw is None:
        return None

    # 如果是 list
    if isinstance(raw, list):
        return str(raw[0]) if raw else None

    # 如果是字符串
    if isinstance(raw, str):
        s = raw.strip()

        # 尝试解析 ["xxx"] / ['xxx']
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list) and len(parsed) > 0:
                return str(parsed[0])
        except:
            pass

        # 去掉首尾引号
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1]

        # 再去一层 []（防止没被 eval 成功）
        s = re.sub(r"^[\[\]]+|[\[\]]+$", "", s).strip()

        return s

    # 兜底
    return str(raw)


# ======================================================================
# 正则解析
# ======================================================================

def parse_action(text: str) -> Tuple[str, Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return "NONE", {}

    # 去掉 "Action: " 前缀
    m = re.match(r"^(?:action|action\s*:)\s*", text, re.I)
    if m:
        text = text[m.end():].strip()

    # 预处理：去掉括号内的思考/说明文本（如 "...(But wait, ... returning COMPLETE.)"）
    # 处理嵌套括号，从内到外逐层清理
    original = text
    for _ in range(5):
        text = re.sub(r"\([^()]*\)", "", text)
        if text == original:
            break
        original = text
    text = text.strip()

    # 1) JSON 格式
    obj = _first_json_obj(text)
    if obj:
        action, params = _normalize_from_json(obj)
        if action != "NONE":
            return action, params

    # ================================================================
    # 2) 正则模式
    # ================================================================

    # -------- CLICK:[[x,y]] --------
    m = re.search(
        r"CLICK\s*:\s*\[\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]\]",
        text, re.I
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

    # -------- CLICK: [['label']] 或 CLICK: [["label"]] --------
    m = re.search(
        r"CLICK\s*:\s*\[\s*(['\"])(.*?)\1\s*\](?:\s*[:：]?\s*(.*))?$",
        text, re.DOTALL | re.I
    )
    if m:
        label = m.group(2).strip()
        if label:
            return ACTION_CLICK, {"label": label}

    # TYPE: ['内容']（单括号，引号包裹，支持单/双引号）
    m = re.search(
        r"TYPE\s*:\s*\[\s*(['\"])(.*?)\1\s*\](?:\s*[:：]?\s*(.*))?$",
        text, re.DOTALL | re.I
    )
    if m:
        return ACTION_TYPE, {"text": m.group(2)}
    # TYPE: [['内容']]（双括号，引号包裹，支持单/双引号）
    m = re.search(
        r"TYPE\s*:\s*\[\[\s*(['\"])(.*?)\1\s*\]\](?:\s*[:：]?\s*(.*))?$", text, re.I | re.DOTALL
    )
    if m:
        inner = m.group(2).strip()
        if inner:
            return ACTION_TYPE, {"text": inner}
    # TYPE: text（单引号包裹）
    m = re.search(r"TYPE\s*:\s*(['\"])(.*?)\1(?:\s*[:：]?\s*(.*))?$", text, re.I)
    if m:
        return ACTION_TYPE, {"text": m.group(2)}
    # TYPE: ['内容']（无引号，如 TYPE: 真是太好看）
    # 非贪婪，遇到 ( 或 return/returning/Done 时停止，避免吞掉思考文本
    m = re.search(r"TYPE\s*:\s*(.+?)(?:\s*\(|\s+[Rr]eturn|\s+[Rr]eturning|\s+[Dd]one|$)", text, re.I)
    if m:
        raw = m.group(1).strip()
        raw = re.sub(r"^[\[\]\'\"]+|[\[\]\'\"]+$", "", raw).strip()
        if raw:
            return ACTION_TYPE, {"text": raw}

    # -------- SCROLL --------
    m = re.search(
        r"SCROLL\s*:\s*\[\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]\s*,"
        r"\s*\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]\]",
        text, re.I
    )
    if m:
        coords = [_clamp_int_0_1000(m.group(i)) for i in range(1, 5)]
        if None not in coords:
            return ACTION_SCROLL, {
                "start_point": [coords[0], coords[1]],
                "end_point": [coords[2], coords[3]],
            }

    # -------- OPEN: [["APP"]]（最常见格式）--------
    m = re.search(
        r"OPEN\s*:\s*\[\s*(['\"])(.*?)\1\s*\](?:\s*[:：]?\s*(.*))?$",
        text, re.DOTALL | re.I
    )
    if m:
        return ACTION_OPEN, {"app_name": m.group(2).strip()}

    # OPEN: [["APP"]]（双括号+双引号）
    m = re.search(
        r"OPEN\s*:\s*\[\[\s*(['\"])(.*?)\1\s*\]\](?:\s*[:：]?\s*(.*))?$",
        text, re.DOTALL | re.I
    )
    if m:
        return ACTION_OPEN, {"app_name": m.group(2).strip()}

    # OPEN: [["APP"]]（双括号，无引号）
    m = re.search(
        r"OPEN\s*:\s*\[\[\s*([^\]]+?)\s*\]\](?:\s*[:：]?\s*(.*))?$",
        text, re.I
    )
    if m:
        app_name = m.group(1).strip()
        if app_name:
            return ACTION_OPEN, {"app_name": app_name}

    # OPEN: app_name
    m = re.search(r"OPEN\s*:\s*([^\s\[\]]+)(?:\s*[:：]?\s*(.*))?$", text, re.I)
    if m:
        return ACTION_OPEN, {"app_name": m.group(1).strip()}

    # -------- COMPLETE --------
    if re.search(r"\bCOMPLETE\b", text, re.I):
        return ACTION_COMPLETE, {}

    return "NONE", {}
