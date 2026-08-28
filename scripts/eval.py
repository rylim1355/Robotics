"""Simple evaluation helper: compares predicted boxes to ground-truth CSV.
CSV format (no header): image_path,x1,y1,x2,y2,label
Predictions CSV same format.
"""
import csv
import sys
from pathlib import Path

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


def load_boxes(path):
    data = {}
    with open(path, newline='') as f:
        r = csv.reader(f)
        for row in r:
            img = row[0]
            box = tuple(map(float, row[1:5]))
            label = row[5] if len(row) > 5 else ''
            data.setdefault(img, []).append((box, label))
    return data


def main(gt_csv, pred_csv, iou_thr=0.5):
    gt = load_boxes(gt_csv)
    pred = load_boxes(pred_csv)
    tp = 0
    fp = 0
    fn = 0
    for img, gboxes in gt.items():
        pboxes = pred.get(img, [])
        matched = set()
        for gbox, glabel in gboxes:
            best_iou = 0
            best_j = -1
            for j, (pbox, plabel) in enumerate(pboxes):
                if j in matched:
                    continue
                val = iou(gbox, pbox)
                if val > best_iou:
                    best_iou = val
                    best_j = j
            if best_iou >= iou_thr:
                tp += 1
                matched.add(best_j)
            else:
                fn += 1
        fp += len(pboxes) - len(matched)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"TP={tp} FP={fp} FN={fn} Precision={prec:.3f} Recall={rec:.3f}")


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('usage: eval.py ground_truth.csv predictions.csv')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
