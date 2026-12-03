"""15｜平台（資料庫版）：和 12 的 FastAPI 平台一樣，但事件存進 SQLite。

啟動（在 demo/26-video 資料夾裡）：
    uvicorn platform_db:app --port 8000

和 12 不一樣的地方只有兩個：
  1. 收到的事件 INSERT 進資料庫，不是放在 list 裡
  2. 有 judge.json（步驟 4 做出來的）就用判斷器分流，沒有就看信心值
"""
import json

from fastapi import FastAPI, Header, HTTPException

import video_tools as vt

app = FastAPI(title="告警平台（資料庫版）")
JUDGE = vt.ROOT / "story" / "my" / "video" / "judge.json"


def decide(conf, duration):
    """有判斷器就聽判斷器，沒有就用 12 的規則（信心值 0.8／0.5）。"""
    if JUDGE.exists():
        j = json.loads(JUDGE.read_text())
        score = vt.judge_score(j, conf, duration)
        if score >= j["high"]:
            return "open"
        if score >= j["low"]:
            return "pending_review"
        return None
    if conf >= 0.8:
        return "open"
    if conf >= 0.5:
        return "pending_review"
    return None


@app.post("/events")
def receive_event(event: dict, x_api_key: str = Header(default="")):
    if x_api_key != "dev-device":
        raise HTTPException(status_code=401, detail="缺少或錯誤的 API Key")
    conf = event["confidence"]
    duration = event["detail"]["duration"]
    status = decide(conf, duration)
    db = vt.open_db()
    db.execute("INSERT INTO events (sec, conf, duration, alert_status) VALUES (?, ?, ?, ?)",
               (event["detail"]["sec"], conf, duration, status))
    db.commit()
    db.close()
    return {"status": "received", "alert_status": status}


@app.get("/events")
def list_events():
    db = vt.open_db()
    rows = db.execute("SELECT id, sec, conf, duration, alert_status FROM events").fetchall()
    db.close()
    return rows
