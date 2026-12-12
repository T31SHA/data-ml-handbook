"""Compute box IoU, greedy NMS and a simple mask-overlap comparison."""
import numpy as np


def iou(box_a, box_b):
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)


boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (12, 0, 18, 6)]
scores = [0.95, 0.80, 0.70]
kept = []
for index in np.argsort(scores)[::-1]:
    if all(iou(boxes[index], boxes[other]) <= 0.5 for other in kept):
        kept.append(index)
print(f"IoU(box 0, box 1): {iou(boxes[0], boxes[1]):.3f}")
print("NMS kept indices:", [int(index) for index in kept])

truth = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
prediction = np.array([1, 0, 0, 0, 1, 1], dtype=bool)
intersection = np.count_nonzero(truth & prediction)
union = np.count_nonzero(truth | prediction)
dice = 2 * intersection / (truth.sum() + prediction.sum())
print(f"mask Dice: {dice:.3f}")
print(f"mask IoU: {intersection / union:.3f}")
