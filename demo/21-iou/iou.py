"""11｜步驟 1：手寫 iou，看兩個框重疊多少。

執行（在 repo 根目錄）：
    python demo/21-iou/iou.py
"""


def iou(a, b):
    x1 = max(a[0], b[0])                           # 重疊區的左上角 x
    y1 = max(a[1], b[1])                           # 重疊區的左上角 y
    x2 = min(a[2], b[2])                           # 重疊區的右下角 x
    y2 = min(a[3], b[3])                           # 重疊區的右下角 y
    inter = max(0, x2 - x1) * max(0, y2 - y1)      # 重疊的面積（沒碰到就是 0）
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)       # 重疊 ÷ 合起來的面積


if __name__ == "__main__":
    answer = [100, 100, 130, 130]                  # 答案的框：30×30
    print("同一個框往右移，IoU 怎麼變：")
    for dx in [0, 5, 10, 15, 30]:
        box = [100 + dx, 100, 130 + dx, 130]
        print("右移", dx, "像素：IoU", round(iou(answer, box), 3))
