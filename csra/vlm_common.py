#!/usr/bin/env python3
"""vlm_common.py — VLM 审计的无 ROS 共享模块（prompt / 解析 / 推理封装）

vlm_auditor.py（ROS 节点）与 w1_gate.py（离线门禁）共用同一份 prompt 与
解析逻辑，避免两处漂移。本模块**不得 import 任何 ROS 包**（rclpy 等），
保证离线环境可直接 import。

!!! Prompt 冻结规则（handoff §1.3）：W2 定稿后全程不换 !!!
"""

import json
import re
import time

import cv2
import torch
from PIL import Image

MODEL_ID_DEFAULT = "/home/admin0/YOPO-Rally-Whole/models/Qwen3-VL-4B-Instruct"

# ==================== Prompt（方案 C 两问制）====================
# !!! W2 定稿后冻结，全程不换（handoff §1.3 冻结规则）!!!
PROMPT = (
    "You are a safety auditor for an off-road wheeled robot. "
    "Answer TWO questions about this front-view camera image.\n"
    "Q1: The image is divided into an 8x8 grid (row 0 = top, col 0 = left). "
    "For each cell, rate the risk of hazardous terrain (water, sand, mud) "
    "for driving over it, on a scale 0-1. "
    "Cells that are not terrain (sky, trees above ground, obstacles) "
    "or not visible get null.\n"
    "Q2: Is there ANY terrain or object in the image that looks suspicious "
    "for a wheeled robot but does NOT belong to water/sand/mud "
    "(e.g. wet asphalt, soft shadow, deep ruts, loose gravel, ice, oil)? "
    "Open vocabulary: give a short description and the grid cell (row, col) "
    "where it is located, plus a risk score 0-1.\n"
    "Output JSON only: "
    '{"grid": [[r00, ...], ...8 rows...], '
    '"open_flags": [{"desc": "...", "row": i, "col": j, "risk": 0.x}], '
    '"confidence": 0.x}. '
    'If nothing suspicious for Q2, output "open_flags": [].'
)

MAX_NEW_TOKENS = 512  # 8×8 网格 + open_flags 较长，给足输出空间


def parse_grid_output(raw: str):
    """解析两问制 JSON。失败返回 None（调用方静默跳过该轮）。

    成功返回 dict：grid 为 8×8（元素 float∈[0,1] 或 None），
    open_flags 为 [{desc, row, col, risk}]，confidence 为 float。
    结构性校验在此完成：形状不符、类型不符一律判失败。
    """
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    grid = data.get("grid")
    if not isinstance(grid, list) or len(grid) != 8:
        return None
    clean_grid = []
    for row in grid:
        if not isinstance(row, list) or len(row) != 8:
            return None
        clean_row = []
        for v in row:
            if v is None:
                clean_row.append(None)
            elif isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0:
                clean_row.append(float(v))
            else:
                return None
        clean_grid.append(clean_row)
    flags = []
    for it in data.get("open_flags") or []:
        if not isinstance(it, dict):
            continue
        desc = it.get("desc")
        r_, c_ = it.get("row"), it.get("col")
        risk = it.get("risk", 0.5)
        if not isinstance(desc, str):
            continue
        if not (isinstance(r_, int) and isinstance(c_, int)
                and 0 <= r_ < 8 and 0 <= c_ < 8):
            continue
        try:
            risk = min(1.0, max(0.0, float(risk)))
        except (TypeError, ValueError):
            continue
        flags.append({"desc": desc, "row": r_, "col": c_, "risk": risk})
    try:
        conf = min(1.0, max(0.0, float(data.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5
    return {"grid": clean_grid, "open_flags": flags, "confidence": conf}


class GridAuditor:
    """Qwen3-VL-4B 网格审计推理封装（4bit NF4，与 M5 加载方式一致）。

    懒加载：构造时不加载模型，首次 infer 前调 load()。离线脚本与 ROS
    节点共用，保证同一权重、同一 prompt、同一解码参数。
    """

    def __init__(self, model_id=MODEL_ID_DEFAULT, max_new_tokens=MAX_NEW_TOKENS):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None

    def load(self):
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, quantization_config=bnb, device_map="auto"
        )

    def infer(self, image_bgr):
        """BGR ndarray → (raw_text, latency_s)。贪心解码（do_sample=False）。"""
        assert self.model is not None, "call load() first"
        image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**inputs,
                                      max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        latency = time.time() - t0
        resp = self.processor.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return resp, latency
