"""15｜影片進場：共用的小工具。

每支步驟程式只要 import 這個檔，就能用下面幾個函式。
裡面的寫法比較難沒關係，上課只要會「怎麼呼叫」就好。

    read_frames(path, every)      讀影片，每 every 格取 1 格
    find_heads(model, frame)      一格畫面裡，沒戴安全帽（head）的最高信心值
    to_segments(rows)             連續有 head 的格子併成一段
    make_event(sec, conf, duration)     組成一筆要送給平台的事件（JSON）
    judge_score(judge, conf, duration)  判斷器的分數（0～1），和 predict_proba 一樣
"""
import math
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "1")   # 不上網檢查更新

import cv2

ROOT = Path(__file__).resolve().parent
while not (ROOT / "story").exists():      # 往上找到 repo 根目錄（corpses 裡也能用）
    ROOT = ROOT.parent
VIDEO = ROOT / "story" / "data" / "video" / "helmet.mp4"   # 原始影片：https://www.youtube.com/shorts/D5YCzjMCqyE
MODEL = ROOT / "models" / "real-teacher-yolo11n.pt"
DB = ROOT / "story" / "my" / "video" / "events.db"
DB.parent.mkdir(parents=True, exist_ok=True)


def read_frames(path, every):
    """讀影片，每 every 格取 1 格。每次給你 (第幾秒, 畫面)。"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield round(i / fps, 1), frame
        i = i + 1
    cap.release()


def find_heads(model, frame):
    """一格畫面裡，head（類別 1）的最高信心值；沒有 head 就回傳 0。"""
    r = model.predict(frame, conf=0.25, imgsz=640, verbose=False)[0]
    best = 0.0
    for c, k in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        if int(k) == 1 and c > best:
            best = round(c, 2)
    return best


def to_segments(rows, gap=0.05):
    """rows 是 [(秒, 信心值), ...]，只放有 head 的格子。
    兩格相隔不到 gap 秒就算同一段。回傳每一段：開始、結束、持續秒數、最高信心值。"""
    segments = []
    for sec, conf in rows:
        if segments and sec - segments[-1]["end"] <= gap:
            seg = segments[-1]                       # 拿出最後一段（[-1]：list 的最後一個）
            seg["end"] = sec                         # 這一段的結尾，往後延到這一格
            seg["conf"] = max(seg["conf"], conf)     # 信心值留比較高的那個
        else:
            segments.append({"start": sec, "end": sec, "conf": conf})
    for seg in segments:
        seg["duration"] = round(seg["end"] - seg["start"], 1)
    return segments


def make_event(sec, conf, duration):
    """組成一筆事件：和 12 的格式一樣，影片的秒數和持續秒數放在 detail。"""
    return {"event_type": "no_helmet",
            "location": "video_01",
            "confidence": conf,
            "detail": {"sec": sec, "duration": round(duration, 1)}}


def judge_score(judge, conf, duration):
    """用 judge.json 裡的數字算分數，結果和 LogisticRegression 的 predict_proba 一樣（0～1）。"""
    z = judge["w_conf"] * conf + judge["w_duration"] * duration + judge["b"]
    return 1 / (1 + math.exp(-z))
