"""Проверка: насколько сегментация OpenCV совпадает с методом авторов (StarDist).

Необязательный шаг, нужны дополнительные пакеты (requirements-validation.txt).
Модель та же, что в макросе авторов: «Versatile (fluorescent nuclei)»,
probThresh=0.5, nmsThresh=0.4, нормализация по перцентилям 1 и 99.8.

Запуск:  python src/validate_stardist.py --data data
"""
import argparse
import os
import urllib.request
import zipfile

import cv2
import numpy as np
import pandas as pd
from csbdeep.utils import normalize
from stardist.models import StarDist2D

from io_utils import PIXEL_UM, list_pairs, read_gray
from segmentation import EDGE, MIN_AREA, segment

MODEL_URL = ("https://github.com/stardist/stardist-models/releases/download/"
             "v0.1/python_2D_versatile_fluo.zip")


def load_model():
    path = os.path.join("models", "2D_versatile_fluo")
    if not os.path.exists(os.path.join(path, "weights_best.h5")):
        os.makedirs(path, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path + ".zip")
        zipfile.ZipFile(path + ".zip").extractall(path)
    return StarDist2D(None, name="2D_versatile_fluo", basedir="models")


def clean(labels):
    """Те же правила отбора, что у нас: без краевых и слишком мелких объектов."""
    out = np.zeros_like(labels)
    h, w = labels.shape
    k = 0
    for i in range(1, labels.max() + 1):
        ys, xs = np.nonzero(labels == i)
        if len(ys) < MIN_AREA or xs.min() < EDGE or ys.min() < EDGE \
                or xs.max() >= w - EDGE or ys.max() >= h - EDGE:
            continue
        k += 1
        out[ys, xs] = k
    return out


def match(ref, pred, thr=0.5):
    """Сопоставляет объекты по IoU >= thr. Возвращает список пар (i, j, iou)."""
    pairs = []
    area_pred = np.bincount(pred.ravel())
    for i in range(1, ref.max() + 1):
        region = ref == i
        overlap = np.bincount(pred[region], minlength=len(area_pred))
        overlap[0] = 0
        j = int(overlap.argmax())
        if overlap[j] == 0:
            continue
        iou = overlap[j] / (region.sum() + area_pred[j] - overlap[j])
        if iou >= thr:
            pairs.append((i, j, iou))
    return pairs


def stardist_kinetics(model, data_dir, out_dir):
    """Та же кинетика I640, но на масках StarDist по всем снимкам.

    Позволяет понять, зависит ли результат от способа сегментации.
    """
    rows = []
    for p in list_pairs(data_dir):
        i640, i561 = read_gray(p["path640"]), read_gray(p["path561"])
        labels, _ = model.predict_instances(normalize(cv2.add(i640, i561), 1, 99.8),
                                            prob_thresh=0.5, nms_thresh=0.4, verbose=False)
        n = np.bincount(labels.ravel())[1:]
        total = np.bincount(labels.ravel(), i640.ravel().astype(float))[1:]
        if not (n > 0).any():
            continue
        rows.append({"emulsion": p["emulsion"], "series": p["series"], "day": p["day"],
                     "I640": np.mean(total[n > 0] / n[n > 0])})
    k = pd.DataFrame(rows).groupby(["emulsion", "series", "day"]).I640.mean()
    norm = k / k.xs(0, level="day")
    result = norm.groupby(["emulsion", "day"]).mean().rename("I640_norm_stardist")
    result.to_csv(os.path.join(out_dir, "kinetics_stardist.csv"))
    print("\nКинетика на масках StarDist:")
    print(result.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model = load_model()

    # По одному полю зрения на каждое сочетание эмульсия / серия / день
    sample = {}
    for p in list_pairs(args.data):
        sample.setdefault((p["emulsion"], p["series"], p["day"]), p)

    rows, radii = [], []
    for (em, series, day), p in sorted(sample.items()):
        img = cv2.add(read_gray(p["path640"]), read_gray(p["path561"]))
        sd, _ = model.predict_instances(normalize(img, 1, 99.8),
                                        prob_thresh=0.5, nms_thresh=0.4, verbose=False)
        sd, ours = clean(sd), segment(img)
        m = match(sd, ours)
        precision = len(m) / max(ours.max(), 1)
        recall = len(m) / max(sd.max(), 1)
        rows.append({"emulsion": em, "series": series, "day": day,
                     "n_stardist": int(sd.max()), "n_opencv": int(ours.max()),
                     "precision": precision, "recall": recall,
                     "f1": 2 * precision * recall / max(precision + recall, 1e-9),
                     "mean_iou": np.mean([x[2] for x in m]) if m else np.nan})
        for i, j, _ in m:
            radii.append((PIXEL_UM * np.sqrt((sd == i).sum() / np.pi),
                          PIXEL_UM * np.sqrt((ours == j).sum() / np.pi)))

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out, "validation_stardist.csv"), index=False)
    r = np.array(radii)
    print(table.round(3).to_string(index=False))
    print("\nСредние:", table[["precision", "recall", "f1", "mean_iou"]].mean().round(3).to_dict())
    print(f"Радиус: совпавших капель {len(r)}, корреляция {np.corrcoef(r.T)[0, 1]:.3f}, "
          f"средняя разница OpenCV-StarDist {np.mean(r[:, 1] - r[:, 0]):+.3f} мкм")
    stardist_kinetics(model, args.data, args.out)


if __name__ == "__main__":
    main()
