"""11｜步驟 2：一張照片，數出 TP、FP、FN。

執行（在 repo 根目錄）：
    python demo/21-iou/match.py

規則：框和答案的 IoU 0.5 以上才算抓到；一個答案只能被抓一次。
"""
from iou import iou


def count_tp(boxes, answers):
    used = []                                      # 已經被抓到的答案
    for box in boxes:                              # 模型的框（信心值高的放前面）
        for j in range(len(answers)):
            if j not in used and iou(box, answers[j]) >= 0.5:
                used.append(j)                     # 抓到了，這個答案用掉
                break
    tp = len(used)                                 # 抓對幾個
    fp = len(boxes) - tp                           # 多畫、畫歪幾個
    fn = len(answers) - tp                         # 漏掉幾個
    return tp, fp, fn


if __name__ == "__main__":
    answers = [[100, 100, 130, 130],               # 標註0
               [200, 100, 230, 130],               # 標註1
               [300, 100, 330, 130]]               # 標註2
    boxes = [[101, 101, 131, 131],                 # 0.95：對準標註0
             [215, 100, 245, 130],                 # 0.90：偏了半個框
             [103, 99, 133, 129],                  # 0.60：又框了一次標註0
             [50, 50, 70, 70]]                     # 0.40：框在沒人的地方
    tp, fp, fn = count_tp(boxes, answers)
    print("TP", tp, "、FP", fp, "、FN", fn)
    print("precision", round(tp / (tp + fp), 3), "、recall", round(tp / (tp + fn), 3))
