#!/usr/bin/env python3
"""Чистый плейт (фон без человека) = временная медиана кадров. Статичная камера.
Запуск: clean_plate.py <video> [n_samples=80]
"""
import sys, os
import numpy as np, cv2
VID = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 80
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
cap = cv2.VideoCapture(VID)
tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx = np.linspace(0, tot - 1, N).astype(int)
stack = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
    if ok:
        stack.append(f)
cap.release()
plate = np.median(np.stack(stack, 0), 0).astype(np.uint8)
cv2.imwrite(os.path.join(OUT, "clean_plate.png"), plate)
print(f"clean_plate из {len(stack)} кадров")
