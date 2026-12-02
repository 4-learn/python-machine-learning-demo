# story/data/real：真實工地照片（安全帽）

給「總和 Workshop」用：學生在 Label Studio 標這 10 張；不會標的同學，可以直接匯入 `student_10.json`（照片和框都在裡面）。

## 直接匯入 Label Studio

1. Create 新專案 → Labeling Setup → Custom template → Code，貼上 `story/data/factory/label_me/label_config.xml`，Save。
2. Import → Dataset URL 貼上下面網址 → Add URL → 右上角 Import：

```
https://raw.githubusercontent.com/4-learn/python-machine-learning-demo/main/story/data/real/student_10.json
```

3. 專案會出現 10 張照片，每張 1 個 helmet、1 個 head，狀態是已完成。

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `images/real_000.jpg`～`real_009.jpg` | 10 張照片，320×320 |
| `labels/real_000.txt`～`real_009.txt` | YOLO 標註：`0` helmet（有戴）、`1` head（沒戴） |
| `student_10.json` | Label Studio 匯入檔：照片用 GitHub 網址，框直接算已完成 |

## 來源與授權

照片取自 **Ultralytics Construction-PPE Dataset**（Ultralytics team, November 2026），授權 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

- 資料集說明：https://docs.ultralytics.com/datasets/detect/construction-ppe
- 修改：從原圖裁成正方形（只保留畫面中的人），再縮成 320×320；標註只留兩類，原資料集的 `0`（helmet）→ `0`，`6`（沒戴安全帽的頭）→ `1`，座標換算到裁切後的照片。

| 檔案 | 原圖（資料集內路徑） | 修改 | 框 | 原圖 sha256 前 12 碼 |
| --- | --- | --- | --- | --- |
| `real_000.jpg` | `train/ultralytics-ppe-nov2026-013.jpg` | 從 (178, 169) 裁 1869×1869，縮成 320×320 | 1 helmet、1 head | `ad12c37b4e9c` |
| `real_001.jpg` | `train/ultralytics-ppe-nov2026-638.jpg` | 從 (0, 0) 裁 2048×2048，縮成 320×320 | 1 helmet、1 head | `ed6a9ab3ea4d` |
| `real_002.jpg` | `train/ultralytics-ppe-nov2026-009.jpg` | 從 (151, 314) 裁 1733×1733，縮成 320×320 | 1 helmet、1 head | `e48070b34308` |
| `real_003.jpg` | `train/ultralytics-ppe-nov2026-042.jpg` | 從 (7, 7) 裁 2040×2040，縮成 320×320 | 1 helmet、1 head | `a935aca79eaf` |
| `real_004.jpg` | `train/ultralytics-ppe-nov2026-438.jpg` | 從 (0, 0) 裁 2048×2048，縮成 320×320 | 1 helmet、1 head | `42239efbc044` |
| `real_005.jpg` | `train/ultralytics-ppe-nov2026-119.jpg` | 從 (212, 36) 裁 1074×1074，縮成 320×320 | 1 helmet、1 head | `f34dd9836f14` |
| `real_006.jpg` | `train/ultralytics-ppe-nov2026-238.jpg` | 從 (0, 0) 裁 2048×2048，縮成 320×320 | 1 helmet、1 head | `35af8d7c9503` |
| `real_007.jpg` | `train/ultralytics-ppe-nov2026-060.jpg` | 從 (454, 0) 裁 1360×1360，縮成 320×320 | 1 helmet、1 head | `138c82e26c46` |
| `real_008.jpg` | `train/ultralytics-ppe-nov2026-617.jpg` | 從 (0, 152) 裁 1895×1895，縮成 320×320 | 1 helmet、1 head | `652a40ec83b4` |
| `real_009.jpg` | `train/ultralytics-ppe-nov2026-515.jpg` | 從 (249, 0) 裁 1151×1151，縮成 320×320 | 1 helmet、1 head | `6715eafe95bc` |

注意：資料集附的 `construction-ppe.yaml` 寫 `7: no_helmet`，但實際標註裡「沒戴安全帽的頭」是 `6`（把框畫出來比對過）。

## 老師的 200 張、val、test

| 資料夾 | 張數 | helmet | head | 用途 |
| --- | ---: | ---: | ---: | --- |
| `teacher/` | 200 | 230 | 83 | 老師標好的訓練資料；學生用 `teacher_200.json` 匯入同一個專案，和自己的 10 張合成 210 張 |
| `val/` | 30 | 25 | 18 | 訓練時看分數用 |
| `test/` | 40 | 47 | 14 | 考卷：訓練完才打開，算抓到幾成 |

匯入老師的 200 張（在已經有自己 10 張的專案裡）：Import → Dataset URL 貼上下面網址 → Add URL → Import，專案會變成 210 張。

```
https://raw.githubusercontent.com/4-learn/python-machine-learning-demo/main/story/data/real/teacher_200.json
```

三份互不重複，也不和上面的 10 張重複。來源、修改方式、授權和上面相同（Construction-PPE，CC BY 4.0）：從原圖裁出畫面中的人、縮成 320×320，類別 `0` → helmet、`6` → head；train 取自資料集 train、val 和 test 取自資料集 val，用 `random.Random(0)` 打亂後依序取。
