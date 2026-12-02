"""總和 Workshop｜步驟 3：用同一份考卷（真實照片 40 張）考兩個模型。

執行（在 repo 根目錄，先跑過 train_full.py）：
    python demo/25-real/exam_real.py

考兩個模型：
  1. 你自己訓練的：story/my/real/run/weights/best.pt
  2. 教師原本的：models/factory-yolo11n.pt（用程式畫的合成照片訓練）
框和答案重疊（IoU）0.5 以上，才算抓到。

最後把你的模型畫的框，畫在 40 張考卷上，存到 story/my/real/pred/，打開就能看。
"""
import os

os.environ.setdefault("YOLO_OFFLINE", "1")  # 不上網檢查更新

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "story" / "data" / "real" / "test"


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def read_answer(label_file, cls):
    """讀標註檔，拿出某一類的框，換成像素座標。"""
    boxes = []
    for line in label_file.read_text().split("\n"):
        if line.strip() == "":
            continue
        parts = line.split()
        if int(parts[0]) != cls:
            continue
        cx = float(parts[1]) * 320
        cy = float(parts[2]) * 320
        w = float(parts[3]) * 320
        h = float(parts[4]) * 320
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


def exam(model, cls):
    """考一類：回傳 (答案幾個, 抓到幾個)。"""
    total = 0
    found = 0
    for image in sorted((TEST / "images").glob("*.jpg")):
        answer = read_answer(TEST / "labels" / (image.stem + ".txt"), cls)
        r = model.predict(str(image), conf=0.25, imgsz=320, verbose=False)[0]
        classes = r.boxes.cls.tolist()
        boxes = r.boxes.xyxy.tolist()
        used = []                                  # 已經被抓到的答案
        for i in range(len(boxes)):
            if int(classes[i]) != cls:
                continue
            for j in range(len(answer)):
                if j not in used and iou(boxes[i], answer[j]) >= 0.5:
                    used.append(j)
                    break
        total = total + len(answer)
        found = found + len(used)
    return total, found


models = [("你自己訓練的", ROOT / "story" / "my" / "real" / "run" / "weights" / "best.pt"),
          ("教師原本的（合成照片）", ROOT / "models" / "factory-yolo11n.pt")]
names = ["helmet（有戴）", "head（沒戴）"]

print("考卷：真實工地照片 40 張")
for title, path in models:
    model = YOLO(str(path))
    print("\n==", title, "==")
    for cls in [0, 1]:
        total, found = exam(model, cls)
        print(names[cls], "：", total, "個抓到", found, "個，", round(found / total * 100), "%")

# 最後：把你的模型畫的框畫在照片上，存起來看
model = YOLO(str(models[0][1]))
model.predict(str(TEST / "images"),
              conf=0.25,
              imgsz=320,
              save=True,            # 把框畫在照片上存檔
              project=str(ROOT / "story" / "my" / "real"),
              name="pred",
              exist_ok=True,
              verbose=False)
print("\n畫好框的照片在 story/my/real/pred/，打開來看看哪裡抓錯")
