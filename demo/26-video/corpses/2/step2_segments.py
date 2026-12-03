"""15｜步驟 2：連續的格子併成一段，一段只送一次。

每格都送的話，同一個人會被叫很多次。
連續有 head 的格子併成「一段」，一段只算一筆事件，再記下它持續幾秒。

執行（在 repo 根目錄）：
    python demo/26-video/step2_segments.py
"""
from ultralytics import YOLO

import video_tools as vt

model = YOLO(str(vt.MODEL))
heads = []
for sec, frame in vt.read_frames(vt.VIDEO, every=3):
    conf = vt.find_heads(model, frame)
    if conf > 0:
        heads.append((sec, conf))

segments = vt.to_segments(heads)

print("每格都送：", len(heads), "筆")
print("一段送一次：", len(segments), "筆")
for seg in segments:
    print(seg["start"], "～", seg["end"], "秒，持續", seg["duration"], "秒，最高信心值", seg["conf"])
