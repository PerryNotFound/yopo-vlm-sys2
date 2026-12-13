#!/usr/bin/env python3
"""vlm_auditor.py — 异步 VLM 审计节点（CSRA W1 骨架）

对应 CSRA-handoff-v3 §1.1「异步语义层」与 §1.3 方案 C（8×8 网格逐格打分）：

- 订阅 RGB（/camera/color/image/compressed，与 M5 一致），后台线程跑
  Qwen3-VL-4B 推理（加载方式与 eval/vlm_semantic_avoid.py 相同：4bit NF4）；
- **两问制 prompt（一次推理同时问）**：
    Q1 = 8×8 网格逐格打 water/mud/sand 风险分 0–1，非地形/不可见格为 null；
    Q2 = 图中是否有任何对轮式机器人可疑的、不属于已知三类的地形/物体
         （开放词汇，输出描述 + 所在格行列）；
- JSON 解析失败时**静默跳过该轮，不发布**（不把脏数据放进 /vlm_grid）；
- 支持可配置注入延迟 inject_delay（秒，默认 0）：推理完成后延迟该时长
  才发布（W5 延迟实验用，handoff §2.2 S5 / §4 W5）。payload 里的 timestamp
  记的是**图像采集时刻**、vlm_ts 记的是推理完成时刻，注入延迟不篡改时间戳；
- 发布 /vlm_grid (std_msgs/String，JSON)：
    {"grid": [[r|null]×8×8], "open_flags": [{"desc","row","col","risk"}],
     "timestamp": <图像采集 wall time>, "vlm_ts": <推理完成 wall time>,
     "inject_delay": <s>, "confidence": 0.x}

W1 骨架说明：本节点只做「图像 → 网格风险分」，消费端（mask_to_disk →
sra_builder → risk_intersector）在后续决策节点里组合。
"""

import json
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

# prompt / 解析 / 推理封装统一放在 vlm_common（无 ROS 依赖），
# 与离线门禁 w1_gate.py 共用同一份，避免两处漂移（W2 定稿后冻结）
try:
    from csra.vlm_common import (
        GridAuditor, MAX_NEW_TOKENS, MODEL_ID_DEFAULT, parse_grid_output,
    )
except ImportError:  # 直接 python3 csra/vlm_auditor.py 运行时
    from vlm_common import (
        GridAuditor, MAX_NEW_TOKENS, MODEL_ID_DEFAULT, parse_grid_output,
    )

LOOP_SLEEP = 0.05


class VLMAuditorNode(Node):
    def __init__(self):
        super().__init__("vlm_auditor")

        # ---------- 参数 ----------
        self.declare_parameter("model_id", MODEL_ID_DEFAULT)
        self.declare_parameter("inject_delay", 0.0)   # s，W5 延迟实验注入用
        self.declare_parameter("max_new_tokens", MAX_NEW_TOKENS)
        self.declare_parameter("image_topic", "/camera/color/image/compressed")
        self._inject_delay = self.get_parameter("inject_delay").value
        self._max_new_tokens = self.get_parameter("max_new_tokens").value

        # ---------- VLM ----------
        self.get_logger().info("Loading VLM model...")
        self._auditor = GridAuditor(
            model_id=self.get_parameter("model_id").value,
            max_new_tokens=self._max_new_tokens,
        )
        self._auditor.load()
        self.get_logger().info("VLM model loaded!")

        # ---------- ROS ----------
        self.create_subscription(
            CompressedImage, self.get_parameter("image_topic").value,
            self._image_callback, 10,
        )
        self.pub_grid = self.create_publisher(String, "/vlm_grid", 10)

        # ---------- 状态 ----------
        self._lock = threading.Lock()
        self._latest_image = None       # BGR np.ndarray
        self._latest_image_ts = 0.0     # 图像采集 wall time
        self._image_seq = 0
        self._last_infer_seq = 0
        self._pending_timers = []       # inject_delay 用的 threading.Timer

        self._stop_event = threading.Event()
        self._infer_thread = threading.Thread(target=self._infer_loop, daemon=True)
        self._infer_thread.start()

        self.get_logger().info(
            f"vlm_auditor started, inject_delay={self._inject_delay}s"
        )

    # ---------- ROS 回调 ----------

    def _image_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            return
        with self._lock:
            self._latest_image = img
            self._latest_image_ts = time.time()
            self._image_seq += 1

    # ---------- VLM 推理 ----------

    def _infer_loop(self):
        while not self._stop_event.is_set() and rclpy.ok():
            with self._lock:
                img = self._latest_image
                img_ts = self._latest_image_ts
                seq = self._image_seq
            if img is None or seq == self._last_infer_seq:
                time.sleep(LOOP_SLEEP)
                continue
            self._last_infer_seq = seq

            try:
                raw, latency = self._auditor.infer(img)
            except Exception as e:
                self.get_logger().warn(f"VLM inference failed, skip this round: {e}")
                time.sleep(LOOP_SLEEP)
                continue

            parsed = parse_grid_output(raw)
            if parsed is None:
                # JSON 解析失败：静默跳过该轮，不发布（不进 /vlm_grid）
                self.get_logger().debug(f"unparseable VLM output, skipped: {raw[:120]}")
                continue

            payload = {
                "grid": parsed["grid"],
                "open_flags": parsed["open_flags"],
                "confidence": parsed["confidence"],
                "timestamp": img_ts,            # 图像采集时刻（时间锚定用）
                "vlm_ts": time.time(),          # 推理完成时刻
                "inject_delay": self._inject_delay,
            }
            n_risk = sum(1 for row in parsed["grid"] for v in row
                         if v is not None and v > 0.0)
            self.get_logger().info(
                f"VLM grid: {n_risk} risk cells, "
                f"open_flags={len(parsed['open_flags'])}, "
                f"conf={parsed['confidence']:.2f}, latency={latency:.2f}s"
            )
            delay = self._inject_delay
            if delay > 0.0:
                # 注入延迟（W5）：到点才发布；时间戳保持采集/推理时刻不动
                timer = threading.Timer(delay, self._publish, args=(payload,))
                timer.daemon = True
                timer.start()
                with self._lock:
                    self._pending_timers.append(timer)
            else:
                self._publish(payload)

    def _publish(self, payload):
        try:
            self.pub_grid.publish(String(data=json.dumps(payload)))
        except Exception:
            pass  # 节点正在关闭

    def destroy_node(self):
        self._stop_event.set()
        with self._lock:
            for t in self._pending_timers:
                t.cancel()
        self._infer_thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VLMAuditorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
