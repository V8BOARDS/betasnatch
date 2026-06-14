#!/usr/bin/env python3
"""Дамп позы через RTMPose-Wholebody -> outputs/pose_rtm.json

Курируем нужные точки (COCO-WholeBody индексация), сохраняем [x,y,score].
Выбор лезущего среди нескольких людей: трекинг по близости к предыдущему центру,
иначе макс. суммарный скор.

Формат: {"w","h","fps","kpnames":[...],"frames":[{"i","t","kp":{name:[x,y,s]}}]}
"""
import sys, json, os, time
import numpy as np, cv2
from rtmlib import Wholebody

if len(sys.argv) < 2:
    sys.exit("usage: extract_pose_rtm.py <video> [step=1] [limit=0]")
VID = sys.argv[1]
STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 1
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # 0 = весь ролик (для таймингов)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

# COCO-WholeBody индексы нужных точек
NEED = {"nose":0,"sho_l":5,"sho_r":6,"elb_l":7,"elb_r":8,"wri_l":9,"wri_r":10,
        "hip_l":11,"hip_r":12,"knee_l":13,"knee_r":14,"ank_l":15,"ank_r":16,
        "toe_l":17,"toe_r":20,"heel_l":19,"heel_r":22,
        "idx_l":99,"idx_r":120,"mid_l":103,"mid_r":124}

wb = Wholebody(mode='performance', backend='onnxruntime', device='cpu')
cap = cv2.VideoCapture(VID)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

frames = []
prev_c = None
i = 0; t0 = time.time()
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if i % STEP == 0:
        kp, sc = wb(fr)
        if len(kp):
            # выбор лезущего
            if prev_c is not None:
                cents = kp[:, [5,6,11,12], :].mean(1)  # центр торса
                pick = int(np.argmin(np.linalg.norm(cents - prev_c, axis=1)))
            else:
                pick = int(np.argmax(sc.sum(1)))
            k, s = kp[pick], sc[pick]
            prev_c = k[[5,6,11,12]].mean(0)
            frames.append({"i": i, "t": round(i/FPS,3),
                           "kp": {n: [round(float(k[j][0]),1), round(float(k[j][1]),1),
                                      round(float(s[j]),2)] for n,j in NEED.items()}})
    i += 1
    if LIMIT and i >= LIMIT:
        break
cap.release()
dt = time.time() - t0
json.dump({"w":W,"h":H,"fps":FPS,"step":STEP,"kpnames":list(NEED),"frames":frames},
          open(os.path.join(OUT,"pose_rtm.json"),"w"))
proc = i // STEP
print(f"RTM: {len(frames)}/{proc} кадров с позой ({100*len(frames)/max(proc,1):.1f}%) "
      f"за {dt:.1f}с ({dt/max(proc,1)*1000:.0f} мс/кадр)")
