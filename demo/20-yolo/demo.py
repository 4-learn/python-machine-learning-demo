"""20｜ultralytics YOLO：載入教師訓練好的偵測器，對場景照片推論，拆開每一個偵測框。"""
import os

os.environ.setdefault("YOLO_OFFLINE", "1")  # 不上網檢查更新

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "story" / "data" / "factory" / "scenes"

print("== 1. 載入偵測器：認得哪些類別、從哪裡來 ==")
model = YOLO(str(ROOT / "models" / "factory-yolo11n.pt"))
print("類別：", model.names)
args = model.ckpt["train_args"]          # 權重檔裡記的訓練參數（dict）
print("起點：", args["model"])
print("訓練幾輪：", args["epochs"])
print("圖片大小：", args["imgsz"])
print("授權：", model.ckpt["license"])

print("\n== 2. predict：一個框一列 ==")
image = SCENES / "images" / "test" / "test_001.jpg"
results = model.predict(str(image), conf=0.25, imgsz=320, device="cpu", verbose=False)
r = results[0]                           # 一張照片，取第一個結果
print("框數：", len(r.boxes))
classes = r.boxes.cls.tolist()           # 每個框的類別
scores = r.boxes.conf.tolist()           # 每個框的信心值
boxes = r.boxes.xyxy.tolist()            # 每個框的左上、右下角（像素）
for i in range(len(boxes)):
    name = model.names[int(classes[i])]
    x1, y1, x2, y2 = boxes[i]
    print(name, round(scores[i], 3), "左上", (round(x1, 1), round(y1, 1)), "右下", (round(x2, 1), round(y2, 1)))

print("\n== 3. 標註檔（YOLO 格式：類別 中心x 中心y 寬 高，0–1 的比例）==")
label = SCENES / "labels" / "test" / "test_001.txt"
text = label.read_text()
print(text.strip())
first = text.splitlines()[0]             # 第一行
parts = first.split()                    # 用空白切開成 5 段
cx = float(parts[1])                     # 中心 x
cy = float(parts[2])                     # 中心 y
w = float(parts[3])                      # 寬
h = float(parts[4])                      # 高
x1 = (cx - w / 2) * 320                  # 乘回圖片大小 320，換成像素
y1 = (cy - h / 2) * 320
x2 = (cx + w / 2) * 320
y2 = (cy + h / 2) * 320
print("第一列換回像素：左上", (round(x1, 1), round(y1, 1)), "右下", (round(x2, 1), round(y2, 1)))
