#!/usr/bin/env python3
"""Рендер размеченных холдов на чистом плейте с ПАРАМЕТРОМ ДЕТАЛИЗАЦИИ.

detail (0..1): сколько холдов показывать.
  0   — только самые явные (~N_MIN холдов)
  1   — вся найденная раскладка
Холды ранжируются по значимости = dwell * вес_типа (руки определяют линию -> весомее).
Руки и ноги нумеруются РАЗДЕЛЬНО; рядом код конечности (L/R/LF/RF); пути рук и ног
рисуются отдельными линиями.

Запуск: render_final.py [detail=0.35] [out=FINAL_key_holds.png]
"""
import sys, json, os
import numpy as np, cv2

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
DETAIL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "FINAL_key_holds.png"

N_MIN = 5                                   # сколько показывать при detail=0
TYPE_W = {"hand": 1.5, "both": 1.7, "foot": 1.0}   # вес значимости по типу
COL = {"hand": (60, 200, 60), "foot": (255, 170, 30), "both": (200, 60, 200)}
RU = {"hand": "рука", "foot": "нога", "both": "рука+нога"}
LIMB_CODE = {"hand_L": "L", "hand_R": "R", "foot_L": "LF", "foot_R": "RF"}
def code(limbs):
    o = {"L": 0, "R": 1, "LF": 2, "RF": 3}
    return "+".join(sorted((LIMB_CODE[l] for l in limbs), key=lambda c: o[c]))


def select(holds, detail):
    """Выбрать холды по уровню детализации (top-K по значимости)."""
    for h in holds:
        h["sig"] = h["dwell"] * TYPE_W[h["type"]]
    ranked = sorted(holds, key=lambda h: h["sig"], reverse=True)
    n_all = len(ranked)
    k = int(round(N_MIN + detail * (n_all - N_MIN)))
    k = max(min(N_MIN, n_all), min(k, n_all))
    return ranked[:k]


def main():
    h = json.load(open(os.path.join(OUT, "holds_v2.json")))
    sel = select(list(h["holds"]), DETAIL)

    hands = sorted([k for k in sel if k["type"] in ("hand", "both")], key=lambda x: x["first_t"])
    feet = sorted([k for k in sel if k["type"] == "foot"], key=lambda x: x["first_t"])
    for i, k in enumerate(hands, 1):
        k["_seq"] = i
    for i, k in enumerate(feet, 1):
        k["_seq"] = i

    plate = cv2.imread(os.path.join(OUT, "clean_plate.png"))
    overlay = plate.copy()

    def path(group, col):
        p = [(int(k["x"]), int(k["y"])) for k in group]
        for a, b in zip(p, p[1:]):
            cv2.line(overlay, a, b, col, 2, cv2.LINE_AA)
    path(hands, (120, 235, 120))
    path(feet, (255, 200, 120))

    for k in sel:
        x, y = int(k["x"]), int(k["y"])
        cv2.circle(overlay, (x, y), 18, COL[k["type"]], -1)
        cv2.circle(overlay, (x, y), 18, (255, 255, 255), 2, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, 0.55, plate, 0.45, 0)

    for k in sel:
        x, y = int(k["x"]), int(k["y"]); num = str(k["_seq"])
        (tw, th), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.putText(out, num, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)
        lab = code(k["limbs"])
        (lw, lh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        lx, ly = x + 20, y - 16
        cv2.rectangle(out, (lx - 3, ly - lh - 3), (lx + lw + 3, ly + 4), (0, 0, 0), -1)
        cv2.putText(out, lab, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL[k["type"]], 2, cv2.LINE_AA)

    # легенда + уровень детализации
    LEG = ["L - left hand", "R - right hand", "LF - left foot", "RF - right foot"]
    cv2.rectangle(out, (8, 8), (210, 150), (0, 0, 0), -1)
    cv2.putText(out, f"detail={DETAIL:.2f}  holds={len(sel)}/{len(h['holds'])}",
                (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    y0 = 56
    for i, line in enumerate(LEG):
        cv2.putText(out, line, (16, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COL["hand"] if i < 2 else COL["foot"], 1, cv2.LINE_AA)
        y0 += 24

    cv2.imwrite(os.path.join(OUT, OUTNAME), out)

    def dump(g):
        return [dict(seq=k["_seq"], limb_code=code(k["limbs"]), type=k["type"],
                     x=round(k["x"]), y=round(k["y"]), first_t=k["first_t"],
                     dwell=k["dwell"], sig=round(k["sig"], 1)) for k in g]
    json.dump(dict(detail=DETAIL, n_shown=len(sel), n_total=len(h["holds"]),
                   hands=dump(hands), feet=dump(feet)),
              open(os.path.join(OUT, OUTNAME.replace(".png", ".json")), "w"),
              ensure_ascii=False, indent=1)
    print(f"detail={DETAIL:.2f} -> показано {len(sel)}/{len(h['holds'])} "
          f"(рук {len(hands)}, ног {len(feet)}) -> {OUTNAME}")
    for k in sorted(sel, key=lambda x: -x["sig"]):
        print(f"  [{code(k['limbs']):5s}] {RU[k['type']]:9s} dwell={k['dwell']:5.1f} sig={k['sig']:5.1f}")


if __name__ == "__main__":
    main()
