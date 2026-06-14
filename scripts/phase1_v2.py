#!/usr/bin/env python3
"""Фаза 1 v2: детекция контактов на данных RTMPose + фиксы из состязательной проверки.

Изменения против v1 (по вердиктам судей):
- данные RTMPose-Wholebody (pose_rtm.json): носки стоп как точка ноги, кисть+смещение/палец для руки
- руки и ноги кластеризуются РАЗДЕЛЬНО; 'both' — только при ВРЕМЕННОМ пересечении руки и ноги
- фильтр фантомных стоп: стационарность (низкая дисперсия позиции) + маска земли/пада + видимость
- НЕ режем по короткому dwell вслепую
- слой выбора ключевых холдов (~7-10): руки и 'both' всегда, ноги — по значимости

Вход:  outputs/pose_rtm.json, outputs/clean_plate.png
Выход: outputs/holds_v2.json, outputs/phase1_v2_full.png, outputs/phase1_v2_key.png, outputs/phase1_v2_speed.png
"""
import json, os
import numpy as np, cv2

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

CFG = dict(
    grid_fps=30.0, max_gap_s=0.4, smooth_win=7,
    v_thresh=0.55,        # длин торса/сек — порог "стоит"
    dwell_min_s=0.4,
    min_real_frac=0.55,   # доля реальных (не интерполированных) сэмплов в окне
    pos_std_max=0.22,     # макс. разброс позиции в окне (долей торса) — стационарность
    vis_min_hand=0.3,     # RTM-скор; руки терпимо (важен топаут/старт)
    vis_min_foot=1.0,     # ноги строже — против фантомов
    ground_y=905,         # ниже этой y (пиксели) — земля/краш-пад, не зацепка
    eps_hand=0.40,        # диаметр кластера руки (долей торса)
    eps_foot=0.42,
    eps_both=0.45,        # макс. расстояние рука↔нога для слияния в 'both'
    hand_off=0.45,        # смещение от запястья к кисти вдоль предплечья
    fingertip_score=2.5,  # если скор кончика пальца выше — берём его как точку хвата
    key_min_dwell_foot=1.5,  # ноги короче этого dwell — не ключевые (смуары)
)

LIMBS = ["hand_L", "hand_R", "foot_L", "foot_R"]


def load():
    d = json.load(open(os.path.join(OUT, "pose_rtm.json")))
    fr = d["frames"]
    t = np.array([f["t"] for f in fr])
    kp = {n: np.array([f["kp"][n] for f in fr]) for n in fr[0]["kp"]}  # name->(F,3)
    return d, t, kp


def torso_scale(kp):
    msh = (kp["sho_l"][:, :2] + kp["sho_r"][:, :2]) / 2
    mhip = (kp["hip_l"][:, :2] + kp["hip_r"][:, :2]) / 2
    return np.linalg.norm(msh - mhip, axis=1)


def contact_point(kp, limb):
    """Точка контакта конечности + её видимость(score)."""
    if limb.startswith("hand"):
        s = "_" + limb.split("_")[1].lower()  # _l / _r
        wri, elb = kp["wri" + s], kp["elb" + s]
        tip = kp["mid" + s]
        p = wri[:, :2] + CFG["hand_off"] * (wri[:, :2] - elb[:, :2])
        # где кончик пальца уверенно — берём его
        use_tip = tip[:, 2] > CFG["fingertip_score"]
        p = np.where(use_tip[:, None], tip[:, :2], p)
        vis = wri[:, 2]
    else:
        s = "_" + limb.split("_")[1].lower()
        toe = kp["toe" + s]
        p = toe[:, :2]
        vis = toe[:, 2]
    return p, vis


def interp_gaps(tp, vp, grid, max_gap):
    v = np.interp(grid, tp, vp).astype(float)
    nan = (grid < tp[0]) | (grid > tp[-1])
    for k in np.where(np.diff(tp) > max_gap)[0]:
        nan |= (grid > tp[k]) & (grid < tp[k + 1])
    v[nan] = np.nan
    return v


def roll_median(a, win):
    n = len(a); h = win // 2; out = np.full(n, np.nan)
    for i in range(n):
        seg = a[max(0, i - h):min(n, i + h + 1)]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = np.median(seg)
    return out


def detect_contacts(t, kp, scale, grid, real_mask, scale_g, med_scale):
    contacts = []
    debug = {}
    for limb in LIMBS:
        p, vis = contact_point(kp, limb)
        gx = interp_gaps(t, p[:, 0], grid, CFG["max_gap_s"])
        gy = interp_gaps(t, p[:, 1], grid, CFG["max_gap_s"])
        gv = interp_gaps(t, vis, grid, CFG["max_gap_s"])
        sx, sy = roll_median(gx, CFG["smooth_win"]), roll_median(gy, CFG["smooth_win"])
        spd = np.sqrt((np.gradient(sx) * CFG["grid_fps"])**2 +
                      (np.gradient(sy) * CFG["grid_fps"])**2) / scale_g
        debug[limb] = (grid, spd)
        is_hand = limb.startswith("hand")
        vis_min = CFG["vis_min_hand"] if is_hand else CFG["vis_min_foot"]
        slow = (spd < CFG["v_thresh"]) & ~np.isnan(spd)
        i = 0
        while i < len(slow):
            if not slow[i]:
                i += 1; continue
            j = i
            while j < len(slow) and slow[j]:
                j += 1
            sl = slice(i, j); t0, t1 = grid[i], grid[j - 1]; dur = t1 - t0
            rm = real_mask[sl]
            xs, ys = sx[sl][rm], sy[sl][rm]
            mvis = np.nanmean(gv[sl])
            ok = (dur >= CFG["dwell_min_s"] and rm.mean() >= CFG["min_real_frac"]
                  and len(xs) >= 2 and not np.isnan(mvis) and mvis >= vis_min)
            if ok:
                pos_std = np.hypot(np.std(xs), np.std(ys)) / med_scale
                xm, ym = float(np.median(xs)), float(np.median(ys))
                stationary = pos_std <= CFG["pos_std_max"]
                on_rock = is_hand or ym < CFG["ground_y"]
                if stationary and on_rock:
                    contacts.append(dict(limb=limb, type=("hand" if is_hand else "foot"),
                        t0=round(float(t0), 2), t1=round(float(t1), 2), dur=round(float(dur), 2),
                        x=xm, y=ym, vis=round(float(mvis), 2), pos_std=round(float(pos_std), 3)))
            i = j
    return contacts, debug


def cluster(events, eps):
    """complete-linkage, диаметр <= eps; возвращает список списков индексов."""
    n = len(events)
    if n == 0:
        return []
    pts = np.array([[e["x"], e["y"]] for e in events])
    D = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
    cl = [[i] for i in range(n)]
    while len(cl) > 1:
        best, bd = None, eps + 1
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                d = max(D[i, j] for i in cl[a] for j in cl[b])
                if d < bd:
                    bd, best = d, (a, b)
        if best is None or bd > eps:
            break
        a, b = best; cl[a] += cl[b]; del cl[b]
    return cl


def make_hold(events, members, typ):
    m = [events[k] for k in members]
    return dict(type=typ, x=float(np.median([e["x"] for e in m])),
                y=float(np.median([e["y"] for e in m])),
                limbs=sorted({e["limb"] for e in m}),
                t0=min(e["t0"] for e in m), t1=max(e["t1"] for e in m),
                first_t=round(min(e["t0"] for e in m), 2),
                dwell=round(sum(e["dur"] for e in m), 2))


def overlap(a, b):
    return min(a["t1"], b["t1"]) - max(a["t0"], b["t0"])


def main():
    d, t, kp = load()
    W, H = d["w"], d["h"]
    scale = torso_scale(kp)
    med_scale = float(np.nanmedian(scale[scale > 1]))
    grid = np.arange(t[0], t[-1], 1.0 / CFG["grid_fps"])
    tol = 0.6 / CFG["grid_fps"]
    real_mask = np.array([np.min(np.abs(t - g)) < tol for g in grid])
    scale_g = np.clip(np.interp(grid, t, scale), 1e-3, None)

    contacts, debug = detect_contacts(t, kp, scale, grid, real_mask, scale_g, med_scale)
    hand_ev = [c for c in contacts if c["type"] == "hand"]
    foot_ev = [c for c in contacts if c["type"] == "foot"]

    hand_holds = [make_hold(hand_ev, m, "hand") for m in cluster(hand_ev, CFG["eps_hand"] * med_scale)]
    foot_holds = [make_hold(foot_ev, m, "foot") for m in cluster(foot_ev, CFG["eps_foot"] * med_scale)]

    # 'both' — рука и нога co-located И с временным пересечением
    eps_both = CFG["eps_both"] * med_scale
    used_f = set()
    both_holds = []
    for hh in hand_holds:
        for fi, fh in enumerate(foot_holds):
            if fi in used_f:
                continue
            dist = np.hypot(hh["x"] - fh["x"], hh["y"] - fh["y"])
            if dist <= eps_both and overlap(hh, fh) > 0:
                both_holds.append(dict(type="both",
                    x=(hh["x"] + fh["x"]) / 2, y=(hh["y"] + fh["y"]) / 2,
                    limbs=sorted(set(hh["limbs"]) | set(fh["limbs"])),
                    t0=min(hh["t0"], fh["t0"]), t1=max(hh["t1"], fh["t1"]),
                    first_t=round(min(hh["first_t"], fh["first_t"]), 2),
                    dwell=round(hh["dwell"] + fh["dwell"], 2)))
                hh["_merged"] = True; used_f.add(fi)
                break

    holds = ([h for h in hand_holds if not h.get("_merged")]
             + [f for i, f in enumerate(foot_holds) if i not in used_f]
             + both_holds)
    for h in holds:
        h.pop("_merged", None)
    holds.sort(key=lambda h: h["first_t"])
    for n, h in enumerate(holds, 1):
        h["order"] = n

    # ключевые холды: руки и both всегда; ноги — с достаточным dwell
    key = [h for h in holds if h["type"] != "foot" or h["dwell"] >= CFG["key_min_dwell_foot"]]
    for n, h in enumerate(key, 1):
        h["key_order"] = n

    json.dump(dict(cfg=CFG, med_torso=round(med_scale, 1),
                   n_contacts=len(contacts), n_holds=len(holds), n_key=len(key),
                   holds=holds, key=key),
              open(os.path.join(OUT, "holds_v2.json"), "w"), ensure_ascii=False, indent=1)

    COL = {"hand": (0, 200, 0), "foot": (255, 170, 0), "both": (200, 0, 200)}
    def render(hold_list, ordkey, fn):
        im = cv2.imread(os.path.join(OUT, "clean_plate.png"))
        for h in hold_list:
            x, y = int(h["x"]), int(h["y"]); c = COL[h["type"]]
            cv2.circle(im, (x, y), 16, c, 3)
            cv2.putText(im, str(h[ordkey]), (x + 17, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
        for i, (k, v) in enumerate(COL.items()):
            cv2.putText(im, k, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, v, 2)
        cv2.imwrite(os.path.join(OUT, fn), im)
    render(holds, "order", "phase1_v2_full.png")
    render(key, "key_order", "phase1_v2_key.png")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
        for ax, limb in zip(axs, LIMBS):
            g, spd = debug[limb]; ax.plot(g, spd, lw=0.7)
            ax.axhline(CFG["v_thresh"], color="r", ls="--", lw=0.8)
            for c in contacts:
                if c["limb"] == limb:
                    ax.axvspan(c["t0"], c["t1"], color="g", alpha=0.3)
            ax.set_ylabel(limb); ax.set_ylim(0, 3)
        axs[-1].set_xlabel("t, s"); fig.suptitle("v2: норм. скорость; зелёное = принятый контакт")
        fig.savefig(os.path.join(OUT, "phase1_v2_speed.png"), dpi=90, bbox_inches="tight")
    except Exception as e:
        print("plot skipped:", e)

    print(f"контактов:{len(contacts)}  холдов(полн):{len(holds)}  ключевых:{len(key)}  торс~{med_scale:.0f}px")
    print("--- ПОЛНЫЕ ---")
    for h in holds:
        print(f" #{h['order']:2d} {h['type']:4s} ({int(h['x'])},{int(h['y'])}) t={h['first_t']:5.1f} "
              f"limbs={','.join(h['limbs'])} dwell={h['dwell']}")
    print("--- КЛЮЧЕВЫЕ ---")
    for h in key:
        print(f" #{h['key_order']:2d} {h['type']:4s} ({int(h['x'])},{int(h['y'])}) t={h['first_t']:5.1f} dwell={h['dwell']}")


if __name__ == "__main__":
    main()
