#!/usr/bin/env python3
"""Фаза 4: классификация переходов статичный / динамичный.

Сегментирует пролаз на стойки (ЦМ покоится) и переходы (ЦМ движется).
Для каждого перехода считает кинематику и классифицирует:
  - динамичный: пик скорости ЦМ высок ИЛИ фаза полёта (контактов <= 1)
  - статичный: иначе
Переиспользует детекцию контактов из phase1_v2.

Вход:  outputs/pose_rtm.json, outputs/clean_plate.png, outputs/holds_v2.json
Выход: outputs/phase4_timeline.png, outputs/phase4_moves.json, outputs/phase4_route.png
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import phase1_v2 as p1

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

CFG = dict(
    grid_fps=30.0,
    com_smooth=9,
    rest_v=0.35,       # ЦМ "покоится" ниже этой скорости (длин торса/сек)
    min_stance_s=0.5,  # мин длительность стойки
    min_move_s=0.3,    # короче — не считаем переходом
    merge_gap_s=0.25,  # склеить переходы, разделённые крошечным покоем
    t_dyn=1.4,         # пик скорости ЦМ выше — динамика
    t_mid=0.9,         # средний пик + срыв опор -> динамика
    v_ceil=5.0,        # скорость ЦМ выше — глюк позы (человек так не движется)
    min_reliable_frac=0.6,  # доля надёжных кадров в переходе; иначе "unreliable"
)


def com_series(t, kp):
    mhip = (kp["hip_l"][:, :2] + kp["hip_r"][:, :2]) / 2
    msh = (kp["sho_l"][:, :2] + kp["sho_r"][:, :2]) / 2
    return 0.6 * mhip + 0.4 * msh  # ЦМ ~ низ торса


def main():
    d, t, kp = p1.load()
    W, H = d["w"], d["h"]
    scale = p1.torso_scale(kp)
    med = float(np.nanmedian(scale[scale > 1]))
    grid = np.arange(t[0], t[-1], 1.0 / CFG["grid_fps"])
    tol = 0.6 / CFG["grid_fps"]
    real_mask = np.array([np.min(np.abs(t - g)) < tol for g in grid])
    scale_g = np.clip(np.interp(grid, t, scale), 1e-3, None)

    # контакты конечностей (как в фазе 1) -> число контактов по времени
    contacts, _ = p1.detect_contacts(t, kp, scale, grid, real_mask, scale_g, med)
    cc = np.zeros(len(grid), int)
    for c in contacts:
        cc[(grid >= c["t0"]) & (grid <= c["t1"])] += 1

    # скорость ЦМ
    com = com_series(t, kp)
    cx = p1.roll_median(np.interp(grid, t, com[:, 0]), CFG["com_smooth"])
    cy = p1.roll_median(np.interp(grid, t, com[:, 1]), CFG["com_smooth"])
    com_v = np.sqrt((np.gradient(cx) * CFG["grid_fps"])**2 +
                    (np.gradient(cy) * CFG["grid_fps"])**2) / scale_g

    # сегментация: переход = ЦМ движется (com_v > rest_v)
    moving = com_v > CFG["rest_v"]
    moves = []
    i = 0
    while i < len(moving):
        if not moving[i]:
            i += 1; continue
        j = i
        while j < len(moving) and moving[j]:
            j += 1
        moves.append([i, j]); i = j
    # склейка близких + отброс коротких
    merged = []
    for m in moves:
        if merged and grid[m[0]] - grid[merged[-1][1] - 1] < CFG["merge_gap_s"]:
            merged[-1][1] = m[1]
        else:
            merged.append(m)
    moves = [m for m in merged if grid[m[1] - 1] - grid[m[0]] >= CFG["min_move_s"]]

    # классификация
    res = []
    for a, b in moves:
        sl = slice(a, b)
        seg = com_v[sl]
        reliable = seg <= CFG["v_ceil"]
        rfrac = float(reliable.mean())
        dur = float(grid[b - 1] - grid[a])
        minc = int(cc[sl].min())
        cut = minc <= 1   # отрыв опор (фаза полёта)
        if rfrac < CFG["min_reliable_frac"]:
            cls = "unreliable"     # поза недостоверна (топаут/уход за перегиб)
            peak = float(np.nanmax(seg[reliable])) if reliable.any() else float("nan")
        else:
            peak = float(np.nanmax(seg[reliable]))
            # динамика: пик скорости ЦМ + фаза полёта (срыв опор) ИЛИ явный выброс
            if (peak >= CFG["t_dyn"] and cut) or peak >= 2.0:
                cls = "dynamic"
            else:
                cls = "static"
        res.append(dict(t0=round(float(grid[a]), 2), t1=round(float(grid[b - 1]), 2),
                        dur=round(dur, 2), peak_com_v=round(peak, 2),
                        min_contacts=minc, feet_cut=cut, cls=cls,
                        com_xy=[round(float(cx[a]), 0), round(float(cy[a]), 0)],
                        com_xy_end=[round(float(cx[b - 1]), 0), round(float(cy[b - 1]), 0)]))

    json.dump(dict(cfg=CFG, med_torso=round(med, 1), n_moves=len(res), moves=res),
              open(os.path.join(OUT, "phase4_moves.json"), "w"), ensure_ascii=False, indent=1)

    # таймлайн
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
        ax1.plot(grid, com_v, lw=0.8, color="k")
        ax1.axhline(CFG["rest_v"], color="b", ls=":", lw=0.8, label="порог покоя ЦМ")
        ax1.axhline(CFG["t_dyn"], color="r", ls="--", lw=0.8, label="порог динамики")
        spanc = {"dynamic": "r", "static": "g", "unreliable": "gray"}
        for m in res:
            ax1.axvspan(m["t0"], m["t1"], color=spanc[m["cls"]], alpha=0.25)
        ax1.set_ylabel("скорость ЦМ\n(торс/с)"); ax1.set_ylim(0, 3); ax1.legend(loc="upper right", fontsize=8)
        ax2.plot(grid, cc, lw=0.9, color="purple", drawstyle="steps-post")
        ax2.set_ylabel("контактов\nконечностей"); ax2.set_xlabel("t, с"); ax2.set_ylim(-0.2, 4.2)
        fig.suptitle("Фаза 4: зелёное=статичный переход, красное=динамичный")
        fig.savefig(os.path.join(OUT, "phase4_timeline.png"), dpi=95, bbox_inches="tight")
    except Exception as e:
        print("plot skipped:", e)

    # рендер маршрута: сегменты ЦМ по переходам, цвет по классу
    plate = cv2.imread(os.path.join(OUT, "clean_plate.png"))
    RCOL = {"dynamic": (40, 40, 230), "static": (60, 200, 60), "unreliable": (150, 150, 150)}
    for m in res:
        p0 = tuple(int(v) for v in m["com_xy"]); p1e = tuple(int(v) for v in m["com_xy_end"])
        cv2.arrowedLine(plate, p0, p1e, RCOL[m["cls"]], 3, cv2.LINE_AA, tipLength=0.25)
    for i, (lab, c) in enumerate([("static", RCOL["static"]), ("dynamic", RCOL["dynamic"]),
                                  ("unreliable", RCOL["unreliable"])]):
        cv2.putText(plate, lab, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    cv2.imwrite(os.path.join(OUT, "phase4_route.png"), plate)

    nd = sum(1 for m in res if m["cls"] == "dynamic")
    nu = sum(1 for m in res if m["cls"] == "unreliable")
    print(f"переходов: {len(res)}  динамичных: {nd}  статичных: {len(res)-nd-nu}  ненадёжных: {nu}  торс~{med:.0f}px")
    for k, m in enumerate(res, 1):
        print(f"  {k:2d}. {m['t0']:5.1f}-{m['t1']:5.1f}с {m['cls']:8s} "
              f"peak_v={m['peak_com_v']:.2f} min_contacts={m['min_contacts']} dur={m['dur']}")


if __name__ == "__main__":
    main()
