#!/usr/bin/env python3
"""Нарезка и отбор кадров из видео под фотограмметрию (SfM/MVS: COLMAP, Metashape,
RealityScan, Meshroom).

Видео — плохой исходник под точную модель (компрессия, motion blur, rolling
shutter), поэтому задача скрипта — выжать из ролика максимум: взять кадры с нужным
шагом, выкинуть смазанные и почти одинаковые, оставить резкий равномерно
перекрывающийся набор. Дальше этот набор грузится в фотограмметрию на машине с GPU.

Запуск:
    python scripts/extract_frames_for_sfm.py <video...> [опции]

Примеры:
    python scripts/extract_frames_for_sfm.py data/boulder_*.mp4 --fps 3
    python scripts/extract_frames_for_sfm.py data/a.mov --fps 4 --blur-thresh 120 --max 800

Опции:
    --out DIR        куда писать кадры (по умолч. outputs/sfm_frames)
    --fps F          сколько кадров/сек брать из видео (по умолч. 3)
    --blur-thresh T  порог резкости (дисперсия Лапласиана); ниже — выбросить.
                     0 = не фильтровать. По умолч. 100. Подбирается по гистограмме
                     (печатается в конце) — см. подсказку в выводе.
    --sim-thresh S   порог «слишком похоже на предыдущий кадр» (средняя разница
                     по яркости 0..255 на 64x64). Ниже — выбросить дубль.
                     По умолч. 3.0. 0 = не отбрасывать дубли.
    --max N          верхний предел числа сохранённых кадров (равномерное
                     прореживание поверх отбора). 0 = без предела.
    --quality Q      JPEG quality 1..100 (по умолч. 98).

Зависимости: opencv-python, numpy (уже в requirements.txt).
"""
import sys
import os
import argparse
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sharpness(gray):
    """Резкость кадра = дисперсия Лапласиана. Чем выше, тем чётче."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def collect_candidates(video, fps, blur_thresh, sim_thresh):
    """Проходит видео, сэмплит с шагом под целевой fps, отбрасывает смазанные и
    почти идентичные предыдущему. Возвращает список (frame_bgr, sharp)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  !! не открыть: {video}")
        return [], {}
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / max(0.1, fps))))
    kept, sharps = [], []
    prev_small = None
    n_read = n_sampled = n_blur = n_dup = 0
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                n_sampled += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                s = sharpness(gray)
                if blur_thresh > 0 and s < blur_thresh:
                    n_blur += 1
                else:
                    small = cv2.resize(gray, (64, 64)).astype(np.float32)
                    if (sim_thresh > 0 and prev_small is not None
                            and float(np.mean(np.abs(small - prev_small))) < sim_thresh):
                        n_dup += 1
                    else:
                        kept.append((frame, s))
                        sharps.append(s)
                        prev_small = small
        i += 1
        n_read += 1
    cap.release()
    stats = dict(read=n_read, sampled=n_sampled, blur=n_blur, dup=n_dup,
                 kept=len(kept), sharps=sharps, step=step, src_fps=src_fps)
    return kept, stats


def main():
    ap = argparse.ArgumentParser(description="Отбор кадров под фотограмметрию")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "sfm_frames"))
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--blur-thresh", type=float, default=100.0)
    ap.add_argument("--sim-thresh", type=float, default=3.0)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--quality", type=int, default=98)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    all_kept, all_sharps = [], []
    for v in a.videos:
        if not os.path.isfile(v):
            print(f"  !! нет файла: {v}")
            continue
        print(f"\n=== {os.path.basename(v)} ===")
        kept, st = collect_candidates(v, a.fps, a.blur_thresh, a.sim_thresh)
        if not kept:
            continue
        print(f"  src_fps={st['src_fps']:.1f} step={st['step']} | "
              f"сэмплировано {st['sampled']} → смаз {st['blur']}, "
              f"дубли {st['dup']}, оставлено {st['kept']}")
        tag = os.path.splitext(os.path.basename(v))[0]
        all_kept.extend((tag, f, s) for f, s in kept)
        all_sharps.extend(st["sharps"])

    if not all_kept:
        print("\nНичего не отобрано.")
        return

    # верхний предел: равномерно проредить по всему набору
    if a.max > 0 and len(all_kept) > a.max:
        idx = np.linspace(0, len(all_kept) - 1, a.max).astype(int)
        all_kept = [all_kept[i] for i in idx]
        print(f"\nПрорежено до --max={a.max}")

    for n, (tag, frame, s) in enumerate(all_kept):
        fn = os.path.join(a.out, f"{tag}_{n:04d}.jpg")
        cv2.imwrite(fn, frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])

    sh = np.array(all_sharps)
    print(f"\nИтого сохранено {len(all_kept)} кадров → {a.out}")
    print(f"Резкость отобранных: min={sh.min():.0f} "
          f"p10={np.percentile(sh,10):.0f} med={np.median(sh):.0f} "
          f"max={sh.max():.0f}")
    print("Подсказка: если осталось мало кадров — снизь --blur-thresh; "
          "если много мути — подними его к p10..med.")
    print("Дальше: загрузить outputs/sfm_frames/ в RealityScan/Metashape/COLMAP, "
          "задать масштаб по маркеру, считать dense+mesh на GPU.")


if __name__ == "__main__":
    main()
