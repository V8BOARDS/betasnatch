#!/usr/bin/env python3
"""Экспорт кадров для ground-truth разметки агентами.

Кроп на область трассы (по bbox позы), апскейл, сетка координат в ОРИГИНАЛЬНЫХ
пикселях (агенты называют координаты в системе holds.json). Разбивка по сегментам.
Выход: outputs/gt/seg{k}/t_XX.X.jpg  + outputs/gt/manifest.json
"""
import sys, json, os
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
VID = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "input.mp4")
GT = os.path.join(OUT, "gt")
N_SEG = 5
DT = 0.8          # шаг выборки кадров, сек
GRID = 100        # шаг сетки в оригинальных пикселях

d = json.load(open(os.path.join(OUT, "pose_full.json")))
W, H, FPS = d["w"], d["h"], d["fps"]
lm = np.array([f["lm"] for f in d["frames"]])  # (F,33,3)
key = [0, 11, 12, 15, 16, 23, 24, 27, 28, 31, 32]  # нос, плечи, кисти, бёдра, стопы
P = lm[:, key, :2].reshape(-1, 2)
vis = lm[:, key, 2].reshape(-1)
P = P[vis > 0.3]
x0 = max(0, int(np.percentile(P[:, 0], 1)) - 60)
x1 = min(W, int(np.percentile(P[:, 0], 99)) + 60)
y0 = max(0, int(np.percentile(P[:, 1], 1)) - 60)
y1 = min(H, int(np.percentile(P[:, 1], 99)) + 60)
cw, ch = x1 - x0, y1 - y0
scale = 900.0 / ch          # апскейл по высоте до ~900px
print(f"crop=({x0},{y0})-({x1},{y1})  {cw}x{ch}  scale={scale:.2f}")

cap = cv2.VideoCapture(VID)
dur = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / FPS
seg_len = dur / N_SEG
manifest = {"crop": [x0, y0, x1, y1], "scale": round(scale, 3), "W": W, "H": H,
            "n_seg": N_SEG, "seg_len": round(seg_len, 1), "segments": {}}
for k in range(N_SEG):
    os.makedirs(os.path.join(GT, f"seg{k}"), exist_ok=True)
    manifest["segments"][k] = []

t = 0.0
while t < dur:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * FPS)))
    ok, frame = cap.read()
    if not ok:
        break
    crop = frame[y0:y1, x0:x1]
    img = cv2.resize(crop, (int(cw * scale), int(ch * scale)))
    # сетка в оригинальных координатах
    for X in range(((x0 // GRID) + 1) * GRID, x1, GRID):
        px = int((X - x0) * scale)
        cv2.line(img, (px, 0), (px, img.shape[0]), (0, 255, 255), 1)
        cv2.putText(img, str(X), (px + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    for Y in range(((y0 // GRID) + 1) * GRID, y1, GRID):
        py = int((Y - y0) * scale)
        cv2.line(img, (0, py), (img.shape[1], py), (0, 255, 255), 1)
        cv2.putText(img, str(Y), (2, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(img, f"t={t:4.1f}s", (img.shape[1] - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    k = min(N_SEG - 1, int(t / seg_len))
    fn = os.path.join(GT, f"seg{k}", f"t_{t:04.1f}.jpg")
    cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    manifest["segments"][k].append({"t": round(t, 1), "path": fn})
    t += DT
cap.release()
json.dump(manifest, open(os.path.join(GT, "manifest.json"), "w"), indent=1)
tot = sum(len(v) for v in manifest["segments"].values())
print(f"экспортировано {tot} кадров в {N_SEG} сегментов -> {GT}")
