"""15｜步驟 3：事件送進平台，平台存進 SQLite 資料庫。

先開平台（另一個終端機，在 repo 根目錄）：
    cd demo/26-video
    uvicorn platform_db:app --port 8000

再送事件（在 repo 根目錄）：
    python demo/26-video/step3_send.py

平台關掉再開，資料還在：存在 story/my/video/events.db。
"""
import requests
from ultralytics import YOLO

import video_tools as vt

model = YOLO(str(vt.MODEL))
heads = []
for sec, frame in vt.read_frames(vt.VIDEO, every=3):
    conf = vt.find_heads(model, frame)
    if conf > 0:
        heads.append((sec, conf))

# 每一格 head 都送一筆，帶著「到這一格為止，已經持續幾秒」
for seg in vt.to_segments(heads):
    for sec, conf in heads:
        if seg["start"] <= sec <= seg["end"]:
            event = {"event_type": "no_helmet",
                     "location": "video_01",
                     "confidence": conf,
                     "detail": {"sec": sec, "duration": round(sec - seg["start"], 1)}}
            r = requests.post("http://localhost:8000/events", json=event,
                              headers={"X-API-Key": "dev-device"}, timeout=5)
            print(sec, "秒 →", r.status_code, r.json()["alert_status"])
