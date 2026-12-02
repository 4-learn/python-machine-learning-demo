"""11｜步驟 3：工廠線 val 60 張，換不同門檻，看 TP、FP、FN 怎麼變。

執行（在 repo 根目錄）：
    python demo/21-iou/sweep.py

每個門檻都把 60 張重新偵測一次，大約要 30～60 秒。
"""
import os

os.environ.setdefault("YOLO_OFFLINE", "1")  # 不上網檢查更新

from pathlib import Path

from ultralytics import YOLO

from match import count_tp

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "story" / "data" / "factory" / "scenes"


def read_answer(label_file):
    """讀標註檔，拿出 head（類別 1）的框，換成像素座標。"""
    boxes = []
    for line in label_file.read_text().split("\n"):
        if line.strip() == "":
            continue
        parts = line.split()
        if parts[0] != "1":
            continue
        cx = float(parts[1]) * 320
        cy = float(parts[2]) * 320
        w = float(parts[3]) * 320
        h = float(parts[4]) * 320
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


model = YOLO(str(ROOT / "models" / "factory-yolo11n.pt"))
images = sorted((SCENES / "images" / "val").glob("*.jpg"))
print("門檻    TP  FP  FN  precision  recall")
for conf in [0.95, 0.9, 0.5, 0.05, 0.02, 0.01]:
    tp = 0
    fp = 0
    fn = 0
    for image in images:
        answers = read_answer(SCENES / "labels" / "val" / (image.stem + ".txt"))
        r = model.predict(str(image), conf=conf, imgsz=320, device="cpu", verbose=False)[0]
        classes = r.boxes.cls.tolist()
        xyxy = r.boxes.xyxy.tolist()
        boxes = []
        for i in range(len(xyxy)):
            if classes[i] == 1:                    # 只看 head
                boxes.append(xyxy[i])
        a, b, c = count_tp(boxes, answers)
        tp = tp + a
        fp = fp + b
        fn = fn + c
    print(conf, "  ", tp, fp, fn, "  ", round(tp / (tp + fp), 3), "  ", round(tp / (tp + fn), 3))
