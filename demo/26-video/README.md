# demo/26-video：影片進場（15）

YOLO 在 client 端偵測影片，只把「事件」送到 FastAPI 平台；平台把事件存進 SQLite，再用 conf＋持續秒數 fit 的判斷器決定要不要叫人。

```
【client 端】影片 → 每 3 格取 1 格 → YOLO → 事件 ──requests──▶ 【server 端】FastAPI → SQLite → 判斷要不要叫
```

## 影片

`story/data/video/helmet.mp4`（10.8 秒、720×1280、H.264）。

- 來源：YouTube Shorts「Helmet Dur Ho」，https://www.youtube.com/shorts/D5YCzjMCqyE
- 版權屬原作者，這裡只作課堂教學示範；原作者要求移除時會立即拿掉。
- 自己換影片時，請下載 H.264（`avc1`）格式：課程環境的 OpenCV 讀不了 AV1。

## 套件

平台用 SQLAlchemy 存資料庫（`requirements.txt` 已加上）：

```bash
pip install -r requirements.txt
```

## 主程式

| 端 | 檔案 | 做什麼 |
| --- | --- | --- |
| client（AI Camera） | `client.py` | 讀影片 → 偵測 → 併成一段 → 送進平台，一支從頭跑到尾 |
| server（告警平台） | `platform_db.py` | 收事件 → 判斷要不要叫 → 存進資料庫 |

先開平台，再跑 client：

```bash
# 終端機 1
cd demo/26-video
uvicorn platform_db:app --port 8000

# 終端機 2（在 repo 根目錄）
python demo/26-video/client.py
```

重跑前先清掉舊資料（資料庫、判斷器），再重開平台：

```bash
bash demo/26-video/reset.sh
```

下面的步驟是把主程式拆開，一步一步學。

## 步驟（都在 repo 根目錄執行）

| 步驟 | 指令 | 做什麼 |
| --- | --- | --- |
| 1 | `python demo/26-video/step1_detect.py` | 讀影片，每 3 格取 1 格，找沒戴安全帽的人 |
| 2 | `python demo/26-video/step2_segments.py` | 連續的格子併成一段，比較「每格都送」和「一段送一次」 |
| 3 | 終端機 1：`cd demo/26-video` 再 `uvicorn platform_db:app --port 8000`<br>終端機 2：`python demo/26-video/step3_send.py` | 事件送進平台，平台用 SQLAlchemy 存進 `story/my/video/events.db`（SQLite） |
| 4 | `python demo/26-video/step4_fit.py` | 從資料庫讀事件、標 label、fit 判斷器、選門檻，存成 `judge.joblib` |
| 5 | 刪掉 `story/my/video/events.db`，重開平台，再跑一次步驟 3 | 平台改用判斷器分流 |

共用的函式都在 `video_tools.py`，步驟程式只要 `import video_tools as vt`。

## Homework：改成串流

`hw_stream.py`：client.py 是批次（全部偵測完才一次送），作業要改成「偵測到一格就馬上算持續秒數、馬上送」。只要填 TODO 1～3。
參考解答：`hw_stream_solution.py`。

驗收：平台收到 24 筆，sec、duration 和 client.py 一模一樣；有 judge.joblib 時，open 16、pending_review 8。

## 屍體：workshop 要修的程式

`corpses/1`～`corpses/5`：每個資料夾都是 demo 的複製，**只壞一個地方**。修好後，輸出要和 demo 一模一樣；答案就是 demo 本身。

| 資料夾 | 段落 | 跑哪一支 | 症狀 |
| --- | --- | --- | --- |
| `corpses/1` | 偵測影片 | `step1_detect.py` | 108 格裡 75 格有人沒戴，第 0 秒就有（正確是 24 格，從 2.2 秒開始） |
| `corpses/2` | 一段只送一次 | `step2_segments.py` | 24 格併成 24 段，每段持續 0 秒（正確是 2 段） |
| `corpses/3` | 送進平台、存資料庫 | `platform_db.py`＋`step3_send.py` | 每筆都回 200，但 `GET /events` 是空的 |
| `corpses/4` | fit 判斷器 | `step4_fit.py` | 該叫 5 筆、不該叫 19 筆，門檻 0.7 一次都不叫（正確是 19／5、叫 16 次） |
| `corpses/5` | 平台改用判斷器 | `platform_db.py`＋`step3_send.py` | 24 筆全部 open，誤報也直接叫人 |

在 repo 根目錄跑，例如：`python demo/26-video/corpses/1/step1_detect.py`。
平台的屍體要在那個資料夾裡開：`cd demo/26-video/corpses/3` 再 `uvicorn platform_db:app --port 8000`。

## 實際結果（教師跑的一次）

| | 結果 |
| --- | --- |
| 步驟 1 | 取樣 108 格，24 格有人沒戴 |
| 步驟 2 | 每格都送 24 筆 → 一段送一次 2 筆（2.2～4.6 秒持續 2.4 秒；7.6～8.2 秒持續 0.6 秒） |
| 步驟 3（只看信心值 0.8／0.5） | 真的沒戴的那段，大部分只開 pending_review 或只記錄（信心值都不到 0.8） |
| 步驟 4 | 該叫 19 筆、不該叫 5 筆；門檻 0.7：叫 16 次、16 次都該叫 |
| 步驟 5（判斷器） | 真的沒戴那段大部分直接 open；7.6～8.2 秒的誤報全部降成 pending_review |

7.6～8.2 秒是模型把「戴著安全帽的人的臉」也框成 head 的誤報。

## 要老實說的

- label 是「造」的：看過影片後，用「第 2～5 秒是真的沒戴」這條規則標出來，之後再慢慢改。
- 只有一支 10 秒的影片、24 筆事件，fit 出來的判斷器只記得這段影片，**是示範流程，不是能上線的模型**。13 的判斷器用了 3,540 筆歷史事件。
- 用的是綜合 Workshop 練的真實模型 `models/real-teacher-yolo11n.pt`，偵測尺寸 640（影片解析度比照片高）。
