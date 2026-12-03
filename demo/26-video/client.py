"""15｜client 主程式（AI Camera）：讀影片 → 偵測 → 併成一段 → 送進平台。

先開平台（另一個終端機，在 demo/26-video 資料夾裡）：
    uvicorn platform_db:app --port 8000

再跑這支（在 repo 根目錄）：
    python demo/26-video/client.py

這支把 step1～step3 串起來；細節都在 video_tools.py，後面一步一步講。
"""
import requests
from ultralytics import YOLO

import video_tools as vt

model = YOLO(str(vt.MODEL))

# 1. 讀影片、取樣　2. YOLO 偵測
heads = []
for sec, frame in vt.read_frames(vt.VIDEO, every=3):
    conf = vt.find_heads(model, frame)
    if conf > 0:
        heads.append((sec, conf))

# 3. 連續的併成一段
segments = vt.to_segments(heads)
print("偵測到", len(heads), "格，併成", len(segments), "段")

# 4. 每一格送一筆事件給平台，帶著「已經持續幾秒」
for seg in segments:
    for sec, conf in heads:
        if seg["start"] <= sec <= seg["end"]:
            event = vt.make_event(sec, conf, sec - seg["start"])
            r = requests.post("http://localhost:8000/events", json=event,
                              headers={"X-API-Key": "dev-device"}, timeout=5)
            print(sec, "秒 →", r.json()["alert_status"])
