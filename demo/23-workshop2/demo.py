"""23｜Workshop 2：把判斷器的決定帶進事件的 detail，平台照它開告警；再和事後答案比一次。"""
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "story"))
import platform_mock  # noqa: E402  告警平台的替身：detail 裡有 judge.decision 時改聽判斷器的

profile = json.loads((ROOT / "story" / "profiles" / "factory.json").read_text(encoding="utf-8"))
KEY = {"X-API-Key": "dev-device"}

# 偵測器在 5 張照片上都看到「沒戴安全帽」，信心值都很高。should_alert 是事後答案，只拿來對照、不送出去。
photos = pd.DataFrame({
    "image": ["p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg", "p5.jpg"],
    "location": ["aisle_01", "rest_01", "dock_01", "aisle_02", "aisle_01"],
    "confidence": [0.968, 0.979, 0.964, 0.987, 0.969],
    "duration_seconds": [74.0, 28.2, 13.1, 96.7, 7.2],
    "should_alert": [1, 0, 0, 1, 0],
})
# 判斷器（09 的 Judge.decide）對這 5 筆的回答；這裡手打，Workshop 用真的 Judge
judged = [{"decision": "auto_alert", "score": 0.998, "model": "3b509d5e93ae"},
          {"decision": "require_review", "score": 0.547, "model": "3b509d5e93ae"},
          {"decision": "require_review", "score": 0.633, "model": "3b509d5e93ae"},
          {"decision": "auto_alert", "score": 0.997, "model": "3b509d5e93ae"},
          {"decision": "log_only", "score": 0.012, "model": "3b509d5e93ae"}]


def event_of(row):
    return {"event_type": "no_helmet", "location": row["location"], "source": "camera_01",
            "confidence": row["confidence"], "occurred_at": "2026-01-06T18:02:00",
            "detail": {"duration_seconds": row["duration_seconds"], "image": row["image"]}}


def post_all(events):
    url = platform_mock.start(profile)           # 每次開一個新的平台，告警從 0 開始
    statuses = []
    for e in events:
        answer = requests.post(url + "/events", json=e, headers=KEY, timeout=5).json()
        if answer["alert_status"] is None:       # 平台沒開告警
            statuses.append("（只記錄）")
        else:
            statuses.append(answer["alert_status"])
    return statuses


print("== 1. 只送偵測結果：平台照信心值 0.8／0.5 ==")
events = []
for i in range(len(photos)):
    events.append(event_of(photos.iloc[i]))
photos["平台規則"] = post_all(events)
print(photos[["image", "location", "confidence", "平台規則"]].to_string(index=False))

print("\n== 2. 判斷器的決定放進 detail.judge ==")
with_judge = []
for i in range(len(events)):
    e = copy.deepcopy(events[i])                 # 複製一份，原本的事件不動
    e["detail"]["judge"] = judged[i]             # 把判斷器的決定放進 detail
    with_judge.append(e)
photos["判斷器"] = post_all(with_judge)
print(json.dumps(with_judge[1], ensure_ascii=False))
print(photos[["image", "location", "duration_seconds", "平台規則", "判斷器"]].to_string(index=False))

print("\n== 3. 和事後答案比 ==")


def compare(status, should):
    called = 0      # 馬上通知幾次
    called_ok = 0   # 其中真的該叫
    review = 0      # 待確認幾次
    missed = 0      # 該叫卻只記錄
    for i in range(len(status)):
        if status.iloc[i] == "open":
            called += 1
            if should.iloc[i] == 1:
                called_ok += 1
        elif status.iloc[i] == "pending_review":
            review += 1
        elif should.iloc[i] == 1:
            missed += 1
    return {"馬上通知": called, "其中該叫": called_ok, "待確認": review, "漏掉": missed}


rule = compare(photos["平台規則"], photos["should_alert"])
judge = compare(photos["判斷器"], photos["should_alert"])
rule["方法"] = "平台規則"
judge["方法"] = "偵測器＋判斷器"
print(pd.DataFrame([rule, judge])[["方法", "馬上通知", "其中該叫", "待確認", "漏掉"]].to_string(index=False))

print("\n== 4. 判斷器改變了哪些決定 ==")
changed = photos[photos["平台規則"] != photos["判斷器"]]
print(changed[["image", "location", "duration_seconds", "平台規則", "判斷器", "should_alert"]].to_string(index=False))
