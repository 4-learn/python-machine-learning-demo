"""總和 Workshop｜步驟 2：用 210 張真實照片訓練自己的偵測器。

執行（在 repo 根目錄，先跑過 prepare_real.py）：
    python demo/25-real/train_full.py

訓練 30 輪，CPU 大約要 15～20 分鐘。跑的時候終端機會一直印進度，不要關掉。
練好的模型存在：story/my/real/run/weights/best.pt
"""
import os

os.environ.setdefault("YOLO_OFFLINE", "1")  # 不上網檢查更新

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "story" / "my" / "real" / "data.yaml"

model = YOLO(str(ROOT / "models" / "yolo11n.pt"))   # 從官方模型開始
model.train(data=str(DATA),
            epochs=30,          # 看 30 輪
            imgsz=320,          # 照片大小 320
            batch=16,           # 一次看 16 張
            device="cpu",
            workers=0,
            plots=False,
            project=str(ROOT / "story" / "my" / "real"),
            name="run",
            exist_ok=True)

print("訓練完成，模型在 story/my/real/run/weights/best.pt")
print("下一步：python demo/25-real/exam_real.py")
