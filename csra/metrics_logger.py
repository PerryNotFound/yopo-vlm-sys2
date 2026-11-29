#!/usr/bin/env python3
"""metrics_logger.py — CSRA 决策帧数据记录节点（JSONL）

对应 CSRA-handoff-v3 §1.2 metrics_logger 与 §1.4.2 replay 校准的数据要求。

!!!! 关键数据要求（handoff F1 / §1.4.2，全项目最重要的一条） !!!!
**必须记录全部 5 条候选的 (R_i, c_i)，而不是只记执行的那条。**
离线 replay 校准要能对任意 ε 重算 argmin{c_i : R_i ≤ ε} 与是否回退——
少记任何一条候选，replay 就无法还原部署策略的选择，校准对象不再是
部署策略本身，命题 1b 的界不成立。chosen_idx 单独记，但绝不能替代
完整候选列表。
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

每决策帧一行 JSONL，字段：
    frame_id, timestamp, pose{x,y,yaw}, vlm_ts, inject_delay,
    candidates[[R_i, c_i], ...]（全部候选）, chosen_idx, retreat_flag,
    sra_list[...]（活跃 SRA 快照）

W1 骨架定位：决策闭环节点尚未实现，本节点提供
    update_decision(candidates, chosen_idx, retreat_flag, sra_list)
接口供决策层每帧调用，并自行订阅 /odom、/vlm_grid 补齐位姿与
VLM 时间戳；内部定时器按 record_hz 落盘。
JSONLWriter 为纯 Python 类（无 ROS 依赖），可离线单测。
"""

import json
import os
import threading
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import String

DEFAULT_OUTPUT_DIR = os.path.expanduser(
    "~/YOPO-Rally-Whole/yopo-vlm-sys2/data/csra_logs/")


class JSONLWriter:
    """纯 Python JSONL 落盘器（无 ROS 依赖，可离线单测）。每行即时 flush。"""

    def __init__(self, output_dir=DEFAULT_OUTPUT_DIR, run_name=None):
        os.makedirs(output_dir, exist_ok=True)
        run_name = run_name or time.strftime("csra_%Y%m%d_%H%M%S")
        self.path = os.path.join(output_dir, run_name + ".jsonl")
        self._fp = open(self.path, "a", encoding="utf-8")
        self._count = 0

    def write(self, record: dict):
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()
        self._count += 1

    @property
    def count(self):
        return self._count

    def close(self):
        self._fp.close()


class MetricsLoggerNode(Node):
    def __init__(self):
        super().__init__("csra_metrics_logger")

        self.declare_parameter("output_dir", DEFAULT_OUTPUT_DIR)
        self.declare_parameter("record_hz", 10.0)
        self.declare_parameter("run_name", "")

        self._writer = JSONLWriter(
            output_dir=self.get_parameter("output_dir").value,
            run_name=self.get_parameter("run_name").value or None,
        )

        # ---------- 缓存（由订阅回调与 update_decision 填充） ----------
        self._lock = threading.Lock()
        self._pose = None               # (x, y, yaw)
        self._vlm_ts = None             # 最近一帧 VLM 推理完成时刻
        self._inject_delay = 0.0
        # 决策层每帧调用 update_decision 填充：
        #   candidates = [(R_i, c_i), ...] —— 必须是全部候选，见文件头警告
        self._candidates = []
        self._chosen_idx = -1
        self._retreat_flag = False
        self._sra_list = []

        self.create_subscription(Odometry, "/odom", self._odom_callback, 10)
        self.create_subscription(String, "/vlm_grid", self._vlm_callback, 10)

        hz = self.get_parameter("record_hz").value
        self.create_timer(1.0 / hz, self._record_frame)

        self._frame_id = 0
        self.get_logger().info(f"metrics_logger writing to {self._writer.path}")

    # ---------- 决策层接口 ----------

    def update_decision(self, candidates, chosen_idx, retreat_flag, sra_list):
        """决策层每帧调用。candidates 必须包含全部候选 (R_i, c_i)——
        只传执行的那条会破坏 replay 校准（见文件头警告）。"""
        with self._lock:
            self._candidates = [list(map(float, rc)) for rc in candidates]
            self._chosen_idx = int(chosen_idx)
            self._retreat_flag = bool(retreat_flag)
            self._sra_list = [
                {k: (float(v) if isinstance(v, (int, float)) else v)
                 for k, v in (
                     s.items() if isinstance(s, dict) else vars(s).items())}
                for s in sra_list
            ]

    # ---------- ROS 回调 ----------

    def _odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = R.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        with self._lock:
            self._pose = (x, y, yaw)

    def _vlm_callback(self, msg):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self._lock:
            self._vlm_ts = payload.get("vlm_ts", payload.get("timestamp"))
            self._inject_delay = float(payload.get("inject_delay", 0.0))

    # ---------- 落盘 ----------

    def _record_frame(self):
        with self._lock:
            if self._pose is None:
                return
            record = {
                "frame_id": self._frame_id,
                "timestamp": time.time(),
                "pose": {"x": self._pose[0], "y": self._pose[1],
                         "yaw": self._pose[2]},
                "vlm_ts": self._vlm_ts,
                "inject_delay": self._inject_delay,
                # 全部候选，不只 chosen —— replay 校准（F1）的前提
                "candidates": self._candidates,
                "chosen_idx": self._chosen_idx,
                "retreat_flag": self._retreat_flag,
                "sra_list": self._sra_list,
            }
        self._writer.write(record)
        self._frame_id += 1

    def destroy_node(self):
        self._writer.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MetricsLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
