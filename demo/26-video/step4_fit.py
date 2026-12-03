"""15｜步驟 4：從資料庫讀出事件，標答案，fit 判斷器，選告警門檻。

X 只用兩個：信心值、持續幾秒。
label 先用一條規則「造」出來（看過影片：持續超過 1 秒的才是真的沒戴），之後再慢慢改。

執行（在 repo 根目錄，先跑過步驟 3）：
    python demo/26-video/step4_fit.py
跑完會存 story/my/video/judge.json，平台重開就會改用判斷器。
"""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine

import video_tools as vt

# 1. 從資料庫讀出事件
engine = create_engine("sqlite:///" + str(vt.DB))     # 和平台同一個資料庫
df = pd.read_sql("SELECT sec, conf, duration FROM events", engine)
print("資料庫裡有", len(df), "筆事件")

# 2. 標答案：第 2～5 秒那段是真的沒戴（1），其他是誤報（0）
df["label"] = 0
df.loc[(df["sec"] >= 2) & (df["sec"] <= 5), "label"] = 1
print("該叫", int(df["label"].sum()), "筆，不該叫", int(len(df) - df["label"].sum()), "筆")

# 3. fit：和 07 一樣的 LogisticRegression
X = df[["conf", "duration"]]
y = df["label"]
model = LogisticRegression().fit(X, y)
df["score"] = model.predict_proba(X)[:, 1]

# 4. 選門檻：和 08 一樣，看每個門檻叫幾次、對幾次
for high in [0.9, 0.7, 0.5, 0.3]:
    called = df[df["score"] >= high]
    print("門檻", high, "：叫", len(called), "次，其中該叫", int(called["label"].sum()), "次")

# 5. 存成 judge.json，平台讀它來分流
w = model.coef_[0]
judge = {"w_conf": float(w[0]), "w_duration": float(w[1]), "b": float(model.intercept_[0]),
         "high": 0.7, "low": 0.3}
(vt.ROOT / "story" / "my" / "video" / "judge.json").write_text(json.dumps(judge, indent=1))
print("存好 judge.json：", judge)
