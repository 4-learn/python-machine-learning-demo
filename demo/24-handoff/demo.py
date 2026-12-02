"""24｜hashlib：替考卷算 sha256 指紋，寫成 manifest.json，收到的人重算一次就知道有沒有被動過。"""
import hashlib
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

# 一份 6 張照片的小考卷：照片、拍攝資訊、事後答案
exam = pd.DataFrame({
    "image": ["test_000.jpg", "test_001.jpg", "test_006.jpg", "test_014.jpg", "test_023.jpg", "test_026.jpg"],
    "location": ["rest_01", "dock_01", "rest_01", "dock_01", "aisle_01", "aisle_01"],
    "duration_seconds": [149.7, 77.8, 28.2, 13.1, 34.6, 7.2],
    "should_alert": [0, 1, 0, 0, 1, 0],
})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


print("== 1. 考卷存成 CSV，算指紋 ==")
path = OUT / "eval-set.csv"
exam.to_csv(path, index=False, lineterminator="\n")
first = sha256(path)
print(path.read_text(), end="")
print("sha256：" + first)

print("\n== 2. 同樣的內容再寫一次，指紋一樣 ==")
exam.to_csv(path, index=False, lineterminator="\n")
print("再寫一次：", sha256(path) == first)

print("\n== 3. 改一個答案，指紋整個不同 ==")
text = path.read_text()
changed = text[:-2] + "1\n"         # 最後一行的最後一個字（最後一張照片的 should_alert）：0 → 1
tampered = OUT / "eval-set-tampered.csv"
tampered.write_text(changed)
second = sha256(tampered)
print("原本：" + first[:16] + "…")
print("改後：" + second[:16] + "…")
same = 0
for i in range(64):
    if first[i] == second[i]:
        same += 1
print("64 個字元裡，相同位置一樣的有", same, "個")

print("\n== 4. json.dumps：把指紋寫成 manifest.json ==")
manifest = {
    "line": "factory",
    "images": len(exam),                              # 考卷幾張照片
    "should_alert": int(exam["should_alert"].sum()),  # 其中幾張該叫
    "eval_set_sha256": first,                         # 考卷的指紋
}
text = json.dumps(manifest, ensure_ascii=False, indent=1)
(OUT / "manifest.json").write_text(text, encoding="utf-8")
print(text)

print("\n== 5. 收到交接包的人：重算一次，和 manifest 比 ==")
received = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
for candidate in [path, tampered]:
    if sha256(candidate) == received["eval_set_sha256"]:
        print(candidate.name, "相符，可以用")
    else:
        print(candidate.name, "對不上，不要用")
