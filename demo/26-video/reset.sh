#!/usr/bin/env bash
# 15｜影片進場：清掉資料庫和判斷器，回到「什麼都還沒跑」的狀態。
#
# 在哪裡執行都可以：
#     bash demo/26-video/reset.sh
#
# 會刪掉（只有這兩個）：
#     story/my/video/events.db      平台存的事件（每跑一次 client 就多 24 筆）
#     story/my/video/judge.joblib   步驟 4 練好的判斷器（刪掉後平台回到 12 的規則）
#
# 刪完記得重開平台（Ctrl+C 再 uvicorn ...），平台會自動建新的空表格。

cd "$(dirname "$0")/../.." || exit 1      # 移到 repo 根目錄

for f in story/my/video/events.db story/my/video/judge.joblib; do
    if [ -f "$f" ]; then
        rm "$f"
        echo "刪掉 $f"
    else
        echo "沒有 $f（本來就是空的）"
    fi
done
echo "好了。重開平台再跑 client.py。"
