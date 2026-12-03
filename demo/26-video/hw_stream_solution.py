"""Homework｜改成串流：每 3 格偵測一次，偵測到就馬上送。

client.py 是「批次」：全部偵測完，才回頭算持續秒數、一次送出去。
真的攝影機不會等影片結束，所以要改成：偵測到一格，就馬上算持續秒數、馬上送。

（參考解答）

執行（先開平台，在 repo 根目錄）：
    python demo/26-video/hw_stream.py
"""
import requests
from ultralytics import YOLO

import video_tools as vt

model = YOLO(str(vt.MODEL))

start = None      # 這一段從第幾秒開始
last = None       # 上一次看到 head 是第幾秒

for sec, frame in vt.read_frames(vt.VIDEO, every=3):
    conf = vt.find_heads(model, frame)
    if conf > 0:
        # TODO 1：是新的一段嗎？（第一次看到，或和上一次相隔超過 0.5 秒）
        #         是的話，start 改成這一格的秒數
        if last is None or sec - last > 0.5:
            start = sec

        # TODO 2：記下這一次看到的秒數（下一格要拿來比）
        last = sec

        # TODO 3：已經持續幾秒 ＝ 這一格 － 這段的開始
        duration = sec - start

        event = vt.make_event(sec, conf, duration)
        r = requests.post("http://localhost:8000/events", json=event,
                          headers={"X-API-Key": "dev-device"}, timeout=5)
        print(sec, "秒，持續", round(duration, 1), "秒 →", r.json()["alert_status"])
