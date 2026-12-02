"""21｜IoU 與偵測門檻：手寫 iou，數出 TP／FP／FN，再在 val 上掃門檻。"""
import os

os.environ.setdefault("YOLO_OFFLINE", "1")  # 不上網檢查更新

from pathlib import Path

import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "story" / "data" / "factory" / "scenes"


def iou(a, b):
    x1 = max(a[0], b[0])                       # 重疊區的左上角 x
    y1 = max(a[1], b[1])                       # 重疊區的左上角 y
    x2 = min(a[2], b[2])                       # 重疊區的右下角 x
    y2 = min(a[3], b[3])                       # 重疊區的右下角 y
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)  # 不重疊時寬或高是負的，取 0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter) # 重疊區面積 / (a 面積 + b 面積) - 重疊區面積


print("== 1. 手寫 iou：同一個 30×30 的框往右平移 ==")
truth = [100, 100, 130, 130]
for dx in [0, 5, 10, 15, 30]:
    moved = [100 + dx, 100, 130 + dx, 130]
    print("右移", dx, "像素：IoU", round(iou(truth, moved), 3))
print("大小差一倍（30×30 和 30×60）：IoU", round(iou(truth, [100, 100, 130, 160]), 3))


def match(pred, truth, iou_min=0.5):
    """預測框依信心值由高到低，各自找 IoU 最大、還沒被配過的標註框。回傳每個預測框的結果與 FN 數。"""
    pred = sorted(pred, reverse=True)      # (信心值, 框)：照信心值由高到低
    used = []                              # 已經被配過的標註框編號
    rows = []
    for score, box in pred:
        best = 0.0                         # 目前找到最大的 IoU
        best_j = None                      # 那是第幾個標註框
        for j in range(len(truth)):
            v = iou(box, truth[j])
            if j not in used and v > best:
                best = v
                best_j = j
        if best >= iou_min:                # 重疊夠多：TP，這個標註框配掉了
            used.append(best_j)
            rows.append({"conf": score, "最重疊": "標註" + str(best_j), "IoU": round(best, 3), "結果": "TP"})
        else:                              # 沒配上：FP
            top = 0.0                      # 和哪個標註框最重疊（不管有沒有配過）
            near = "-"
            for j in range(len(truth)):
                v = iou(box, truth[j])
                if v > top:
                    top = v
                    near = "標註" + str(j)
            if top >= iou_min:
                why = "FP（重複框）"         # 重疊夠多，但那個標註框已經被配過
            else:
                why = "FP（位置不對）"
            rows.append({"conf": score, "最重疊": near, "IoU": round(top, 3), "結果": why})
    return rows, len(truth) - len(used)    # 沒被配到的標註框，就是 FN


print("\n== 2. 對齊規則：IoU >= 0.5，一個標註框只配一次 ==")
truth = [[100.0, 100.0, 130.0, 130.0], [200.0, 100.0, 230.0, 130.0], [300.0, 100.0, 330.0, 130.0]]
pred = [(0.95, [101.0, 101.0, 131.0, 131.0]),   # 對準標註0
        (0.60, [103.0, 99.0, 133.0, 129.0]),    # 又框了一次標註0
        (0.90, [215.0, 100.0, 245.0, 130.0]),   # 偏了半個框
        (0.40, [50.0, 50.0, 70.0, 70.0])]       # 框在沒人的地方
rows, fn = match(pred, truth)
print(pd.DataFrame(rows).to_string(index=False))
tp = 0
for r in rows:
    if r["結果"] == "TP":
        tp += 1
fp = len(rows) - tp
print("TP", tp, "、FP", fp, "、FN", fn, "（標註1、標註2 沒被配到）")
print("precision", round(tp / len(rows), 3), "、recall", round(tp / len(truth), 3))

print("\n== 3. 工廠線 val 60 張：先用 conf=0.01 全部收下，再掃門檻 ==")
model = YOLO(str(ROOT / "models" / "factory-yolo11n.pt"))
images = sorted((SCENES / "images" / "val").glob("*.jpg"))
pred_by_image = {}                         # 每張照片：預測的 head 框
truth_by_image = {}                        # 每張照片：標註的 head 框
for path in images:
    name = path.stem
    r = model.predict(str(path), conf=0.01, imgsz=320, device="cpu", verbose=False)[0]
    classes = r.boxes.cls.tolist()
    scores = r.boxes.conf.tolist()
    boxes = r.boxes.xyxy.tolist()
    pred_by_image[name] = []
    for i in range(len(boxes)):
        if classes[i] == 1:                # 只看 head
            pred_by_image[name].append((round(scores[i], 3), boxes[i]))
    truth_by_image[name] = []
    for line in (SCENES / "labels" / "val" / (name + ".txt")).read_text().splitlines():
        parts = line.split()                # 類別 中心x 中心y 寬 高
        cls = float(parts[0])
        cx = float(parts[1])
        cy = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
        if cls == 1:
            truth_by_image[name].append([(cx - w / 2) * 320, (cy - h / 2) * 320, (cx + w / 2) * 320, (cy + h / 2) * 320])
n_truth = 0
n_pred = 0
for name in truth_by_image:
    n_truth += len(truth_by_image[name])
    n_pred += len(pred_by_image[name])
print("head 標註", n_truth, "個；head 預測框", n_pred, "個（conf >= 0.01）")

sweep = []
for conf in [0.95, 0.9, 0.5, 0.05, 0.02, 0.01]:
    tp = 0
    fp = 0
    fn = 0
    for name in truth_by_image:
        kept = []                          # 信心值 >= 門檻的框才留下
        for p in pred_by_image[name]:
            if p[0] >= conf:
                kept.append(p)
        rows, missed = match(kept, truth_by_image[name])
        for r in rows:
            if r["結果"] == "TP":
                tp += 1
            else:
                fp += 1
        fn += missed
    sweep.append({"conf": conf, "TP": tp, "FP": fp, "FN": fn,
                  "precision": round(tp / (tp + fp), 3), "recall": round(tp / (tp + fn), 3)})
print(pd.DataFrame(sweep).to_string(index=False))
