# demo/25-real：總和 Workshop｜真實照片訓練自己的偵測器

前面的偵測器 `models/factory-yolo11n.pt` 是用程式畫的合成照片訓練的。這一段改用**真實工地照片**：自己標 10 張＋老師標好的 200 張，訓練自己的模型，再和老師原本的模型考同一份考卷。

## 步驟

先在 Label Studio 準備好 210 張（自己的 10 張＋匯入 `story/data/real/teacher_200.json`），Export →「YOLO with Images」，下載 zip（約 1 分半）。

接著在 repo 根目錄、課程環境（`.venv`）裡跑三支：

```bash
# 1. 整理：解開 zip、類別換回 0 helmet／1 head、寫 data.yaml
python demo/25-real/prepare_real.py 你下載的zip檔

# 2. 訓練：30 輪，CPU 約 15～20 分鐘，不要關掉終端機
python demo/25-real/train_full.py

# 3. 考試：同一份考卷（真實照片 40 張）考兩個模型
python demo/25-real/exam_real.py
```

## 資料怎麼分

| 份 | 從哪來 | 張數 |
| --- | --- | ---: |
| train | 你從 Label Studio 匯出的 zip | 210 |
| val | `story/data/real/val/`（老師切好，訓練時看分數） | 30 |
| test | `story/data/real/test/`（老師切好，考卷，從沒進過 Label Studio） | 40 |

train、val、test 不用自己切：val、test 老師已經切好放在 repo，考卷不會被拿去訓練。

## 實際結果（教師跑的一次）

```
考卷：真實工地照片 40 張

== 你自己訓練的 ==
helmet（有戴） ： 47 個抓到 44 個， 94 %
head（沒戴） ： 14 個抓到 11 個， 79 %

== 教師原本的（合成照片） ==
helmet（有戴） ： 47 個抓到 10 個， 21 %
head（沒戴） ： 14 個抓到 6 個， 43 %
```

訓練時間：817 秒（約 14 分鐘，8 核心 CPU）。每台電腦不同，你的數字可能差幾個百分點。

## 老師練好的模型（僅供參考）

`models/real-teacher-yolo11n.pt`：教師用同樣 210 張、30 輪練好的模型。**只拿來對照，請用你自己訓練的模型交作業。** 自己的模型練壞了、或時間來不及時，可以先用它看結果：把 `exam_real.py` 裡 `story/my/real/run/weights/best.pt` 換成 `models/real-teacher-yolo11n.pt`。
