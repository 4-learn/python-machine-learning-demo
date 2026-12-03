"""15｜平台（資料庫版）：和 12 的 FastAPI 平台一樣，但事件用 SQLAlchemy 存進資料庫。

啟動（在 demo/26-video 資料夾裡）：
    uvicorn platform_db:app --port 8000

和 12 不一樣的地方只有兩個：
  1. 收到的事件存進資料庫（SQLAlchemy），不是放在 list 裡
  2. 有 judge.joblib（步驟 4 做出來的）就用判斷器分流，沒有就看信心值

資料庫用 SQLite（一個檔案，不用另外開伺服器）。
上線時把 DB_URL 換成 PostgreSQL 的網址就好，程式其他地方都不用改。
"""
import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base

import video_tools as vt

DB_URL = "sqlite:///" + str(vt.DB)      # 換成 postgresql://帳號:密碼@主機/資料庫 就是 PostgreSQL
engine = create_engine(DB_URL)
Base = declarative_base()


class Event(Base):
    """資料庫裡的 events 表格：一筆事件一列。"""
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    sec = Column(Float)                 # 影片第幾秒
    conf = Column(Float)                # 信心值
    duration = Column(Float)            # 已經持續幾秒
    alert_status = Column(String)       # open／pending_review／None


Base.metadata.create_all(engine)        # 第一次會自動建表格

app = FastAPI(title="告警平台（資料庫版）")


def decide(conf, duration):
    """有判斷器就聽判斷器，沒有就用 12 的規則（信心值 0.8／0.5）。"""
    if vt.JUDGE.exists():
        j = joblib.load(vt.JUDGE)                     # 09 教過：讀回存好的模型
        X = pd.DataFrame([[conf, duration]], columns=["conf", "duration"])
        score = j["model"].predict_proba(X)[0, 1]     # 08 教過：該叫的機率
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
    with Session(engine) as db:
        db.add(Event(sec=event["detail"]["sec"], conf=conf, duration=duration, alert_status=status))
        db.commit()
    return {"status": "received", "alert_status": status}


@app.get("/events")
def list_events():
    with Session(engine) as db:
        rows = db.query(Event).all()
        return [{"id": e.id, "sec": e.sec, "conf": e.conf, "duration": e.duration,
                 "alert_status": e.alert_status} for e in rows]
