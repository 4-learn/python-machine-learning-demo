"""總和 Workshop｜步驟 1：整理 Label Studio 匯出的 zip，準備訓練。

執行（在 repo 根目錄）：
    python demo/25-real/prepare_real.py 你的zip檔

做三件事：
  1. 解開 zip，照片和標註放進 story/my/real/train/
  2. 類別編號換回課程的順序：0 helmet、1 head
     （Label Studio 會照字母排成 0 head、1 helmet，要換回來）
  3. 寫一份 data.yaml：train 用你匯出的 210 張，val 用 repo 裡老師切好的 30 張
"""
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "story" / "my" / "real"
VAL = ROOT / "story" / "data" / "real" / "val"

zip_path = Path(sys.argv[1])

# 1. 從乾淨的資料夾開始
if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "train" / "images").mkdir(parents=True)
(OUT / "train" / "labels").mkdir(parents=True)

# 2. 讀 Label Studio 的類別順序，例如 ['head', 'helmet']
z = zipfile.ZipFile(zip_path)
ls_names = z.read("classes.txt").decode().split()
print("Label Studio 的類別順序：", ls_names)

# 3. 照片和標註一張一張搬過去
count = 0
for name in z.namelist():
    if name.endswith("/"):
        continue                                   # 跳過資料夾
    short = name.split("/")[-1]                    # 例：8062bde5__teacher_068.jpg
    short = short.split("__")[-1]                  # 去掉前面的亂碼：teacher_068.jpg
    if name.startswith("images/"):
        (OUT / "train" / "images" / short).write_bytes(z.read(name))
        count = count + 1
    if name.startswith("labels/"):
        lines = []
        for line in z.read(name).decode().split("\n"):
            if line.strip() == "":
                continue
            parts = line.split()
            label = ls_names[int(parts[0])]        # 先查出名字，例如 'head'
            if label == "helmet":
                parts[0] = "0"
            else:
                parts[0] = "1"
            lines.append(" ".join(parts))
        (OUT / "train" / "labels" / short).write_text("\n".join(lines) + "\n")
print("train：", count, "張")

# 4. val 直接用 repo 裡老師切好的 30 張
shutil.copytree(VAL, OUT / "val")
print("val：", len(list((OUT / "val" / "images").glob("*.jpg"))), "張")

# 5. 寫 data.yaml，告訴 YOLO 照片在哪、類別叫什麼
yaml = "path: " + str(OUT) + "\n"
yaml = yaml + "train: train/images\n"
yaml = yaml + "val: val/images\n"
yaml = yaml + "names:\n  0: helmet\n  1: head\n"
(OUT / "data.yaml").write_text(yaml)
print("已整理到 story/my/real/，下一步：python demo/25-real/train_full.py")
