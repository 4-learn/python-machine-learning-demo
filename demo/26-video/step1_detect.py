"""15｜步驟 1：讀影片，每 3 格取 1 格，找沒戴安全帽的人。

執行（在 repo 根目錄）：
    python demo/26-video/step1_detect.py
"""
from ultralytics import YOLO

import video_tools as vt

model = YOLO(str(vt.MODEL))           # 綜合 Workshop 練的真實模型

total = 0
heads = []                            # 有 head 的格子：(秒, 信心值)
for sec, frame in vt.read_frames(vt.VIDEO, every=3):
    total = total + 1
    conf = vt.find_heads(model, frame)
    if conf > 0:
        heads.append((sec, conf))

print("取樣", total, "格，其中", len(heads), "格有人沒戴安全帽")
for sec, conf in heads:
    print("第", sec, "秒：head", conf)
