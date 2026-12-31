"""Повторение анализа изображений из статьи Yang et al., Food Res. Int. 2024, 188, 114341.

Запуск:  python src/analysis.py --data data
Результаты (таблицы и графики) сохраняются в папку results/.
"""
import argparse
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import tifffile
from scipy import stats

from io_utils import PIXEL_UM, list_pairs, read_gray
from segmentation import draw_overlay, segment

NAMES = {"MF": "Монодисперсная (микрофлюидика)", "CM": "Полидисперсная (коллоидная мельница)"}
COLORS = {"MF": "tab:blue", "CM": "tab:orange"}


# ---------------------------------------------------------------- 1. измерения
def measure_droplets(data_dir, out_dir):
    """Сегментирует все пары снимков и измеряет каждую каплю."""
    rows = []
    overlay_dir = os.path.join(out_dir, "overlays")
    os.makedirs(overlay_dir, exist_ok=True)
    kernel = np.ones((3, 3), np.uint8)
    for p in list_pairs(data_dir):
        i640, i561 = read_gray(p["path640"]), read_gray(p["path561"])
        summed = cv2.add(i640, i561)          # как rg_plus.m: маска по сумме каналов
        labels = segment(summed)
        tag = f'{p["emulsion"]}_s{p["series"]}_d{p["day"]}'
        preview = os.path.join(overlay_dir, tag + ".png")
        if not os.path.exists(preview) or p["field"] == 1:
            cv2.imwrite(preview, draw_overlay(summed, labels))
        for i in range(1, labels.max() + 1):
            mask = np.uint8(labels == i)
            area = int(mask.sum())
            core = cv2.erode(mask, kernel)    # без размытого края капли
            if core.sum() < 10:
                core = mask
            m640, m561 = cv2.mean(i640, core)[0], cv2.mean(i561, core)[0]
            # Вариант авторов (analyses.m): среднее только по ненулевым пикселям
            v640, v561 = i640[mask > 0], i561[mask > 0]
            mom = cv2.moments(mask, binaryImage=True)
            rows.append({
                "emulsion": p["emulsion"], "series": p["series"], "day": p["day"],
                "field": p["field"], "droplet": i,
                "x": mom["m10"] / mom["m00"], "y": mom["m01"] / mom["m00"],
                "radius_um": PIXEL_UM * np.sqrt(area / np.pi),
                "I640": m640, "I561": m561,
                "I640_authors": v640[v640 > 0].mean() if v640.any() else 0.0,
                "ox_fraction": m561 / max(m561 + m640, 1e-9),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "droplets.csv"), index=False)
    return df


# ---------------------------------------------------------------- 2. кинетика
def kinetics(df, data_dir, out_dir):
    """Падение красной флуоресценции BODIPY 665/676 со временем.

    Сначала усредняем по полю зрения, потом по полям, каждую серию делим на её
    день 0 (настройки микроскопа в сериях разные) и усредняем серии.
    """
    fields = df.groupby(["emulsion", "series", "day", "field"])[
        ["I640", "I640_authors", "ox_fraction"]].mean().reset_index()
    per_series = fields.groupby(["emulsion", "series", "day"])[
        ["I640", "I640_authors", "ox_fraction"]].mean().reset_index()
    for col in ("I640", "I640_authors"):
        d0 = per_series[per_series.day == 0].set_index(["emulsion", "series"])[col]
        per_series[col + "_norm"] = [
            row[col] / d0[(row.emulsion, row.series)] for _, row in per_series.iterrows()]
    mean = per_series.groupby(["emulsion", "day"])[
        ["I640_norm", "I640_authors_norm", "ox_fraction"]].mean().reset_index()
    per_series.to_csv(os.path.join(out_dir, "kinetics_by_series.csv"), index=False)
    mean.to_csv(os.path.join(out_dir, "kinetics_mean.csv"), index=False)

    # Значения авторов (FL_data.xlsx). Строки в файле не подписаны; по скорости
    # падения считаем первую полидисперсной (CM), вторую монодисперсной (MF).
    path = os.path.join(data_dir, "QuantitativeKinetcModel_Codes", "FL_data.xlsx")
    days, cm, mf = [list(r) for r in openpyxl.load_workbook(path).active.iter_rows(values_only=True)]
    authors = {"CM": pd.Series(cm, index=days), "MF": pd.Series(mf, index=days)}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cmp_rows = []
    for em in ("MF", "CM"):
        m = mean[mean.emulsion == em]
        ax[0].plot(m.day, m.I640_norm, "o-", color=COLORS[em], label=f"{em}: OpenCV")
        ax[0].plot(days, authors[em], "s--", color=COLORS[em], alpha=.6, label=f"{em}: авторы")
        ax[1].plot(m.day, m.ox_fraction, "o-", color=COLORS[em], label=NAMES[em])
        for _, row in m.iterrows():
            cmp_rows.append({"emulsion": em, "day": int(row.day), "opencv": row.I640_norm,
                             "opencv_authors_mean": row.I640_authors_norm,
                             "paper": authors[em][int(row.day)]})
    ax[0].set(xlabel="День", ylabel="I640 / I640(день 0)", title="Неокисленный BODIPY 665/676")
    ax[1].set(xlabel="День", ylabel="I561 / (I561 + I640)", title="Доля окисленного сигнала")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_kinetics.png"), dpi=150)
    plt.close(fig)
    table = pd.DataFrame(cmp_rows)
    table.to_csv(os.path.join(out_dir, "comparison_with_paper.csv"), index=False)
    return table


# ---------------------------------------------------------------- 3. размеры
def sizes(df, data_dir, out_dir):
    """Распределение капель по размерам в день 0 + прибор авторов для MF."""
    d0 = df[df.day == 0]
    rows = []
    for (em, s), g in d0.groupby(["emulsion", "series"]):
        d = 2 * g.radius_um
        rows.append({"emulsion": em, "series": s, "n": len(g), "mean_d_um": d.mean(),
                     "cv_percent": 100 * d.std() / d.mean(),
                     "d32_um": (d ** 3).sum() / (d ** 2).sum()})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "size_stats.csv"), index=False)

    ws = openpyxl.load_workbook(glob.glob(os.path.join(data_dir, "Figure 1*.xlsx"))[0],
                                data_only=True).active
    ref = np.array([(ws[f"X{r}"].value, ws[f"Z{r}"].value) for r in range(27, ws.max_row + 1)
                    if isinstance(ws[f"X{r}"].value, (int, float))], float)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    bins = np.arange(0.5, 10.1, 0.35)
    for a, em in zip(ax, ("MF", "CM")):
        for s, style in ((1, "stepfilled"), (2, "step")):
            d = 2 * d0[(d0.emulsion == em) & (d0.series == s)].radius_um
            # объёмное распределение, чтобы сравнивать с прибором
            a.hist(d, bins, weights=100 * d ** 3 / (d ** 3).sum(), histtype=style,
                   alpha=.6 if s == 1 else 1, label=f"серия {s}")
        a.set(title=NAMES[em], xlabel="Диаметр, мкм", ylabel="Объёмная доля, %")
    step = np.median(np.diff(ref[:, 0]))
    ax[0].plot(ref[:, 0], ref[:, 1] * (bins[1] - bins[0]) / step, "k--", label="прибор (авторы)")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_size_distribution.png"), dpi=150)
    plt.close(fig)
    return table


# ---------------------------------------------------------------- 4. размер и окисление
def size_dependency(df, out_dir):
    """Связь доли окисленного сигнала с 1/R (отношение поверхности к объёму)."""
    rows = []
    for (em, s, day), g in df.groupby(["emulsion", "series", "day"]):
        rho, _ = stats.spearmanr(1 / g.radius_um, g.ox_fraction)
        fit = stats.linregress(1 / g.radius_um, g.ox_fraction)
        rows.append({"emulsion": em, "series": s, "day": day, "n": len(g),
                     "spearman_rho": rho, "slope_um": fit.slope})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "size_dependency.csv"), index=False)

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for i, em in enumerate(("MF", "CM")):
        for j, s in enumerate((1, 2)):
            a = ax[i, j]
            sub = df[(df.emulsion == em) & (df.series == s)]
            for day, g in sub.groupby("day"):
                q = pd.qcut(g.radius_um, 6, duplicates="drop")
                b = g.groupby(q, observed=True)[["radius_um", "ox_fraction"]].mean()
                a.plot(b.radius_um, b.ox_fraction, "o-", label=f"день {day}")
            a.set(title=f"{em}, серия {s}", xlabel="Радиус, мкм", ylabel="Доля окисленного сигнала")
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_size_dependency.png"), dpi=150)
    plt.close(fig)
    return table


# ---------------------------------------------------------------- 5. гетерогенность
def heterogeneity(df, data_dir, out_dir):
    """Разброс между каплями: гистограммы и пространственные карты."""
    table = df.groupby(["emulsion", "series", "day"]).ox_fraction.agg(["mean", "std", "count"])
    table.to_csv(os.path.join(out_dir, "heterogeneity.csv"))

    pairs = list_pairs(data_dir)
    days = (0, 2, 6)
    fig, ax = plt.subplots(2, len(days), figsize=(11, 7.6))
    for i, em in enumerate(("MF", "CM")):
        for j, day in enumerate(days):
            p = next(q for q in pairs if (q["emulsion"], q["series"], q["day"], q["field"]) == (em, 1, day, 1))
            summed = cv2.add(read_gray(p["path640"]), read_gray(p["path561"]))
            labels = segment(summed)
            sub = df[(df.emulsion == em) & (df.series == 1) & (df.day == day) & (df.field == 1)]
            value = np.full(labels.shape, np.nan)
            for _, row in sub.iterrows():
                value[labels == row.droplet] = row.ox_fraction
            ax[i, j].imshow(np.zeros(labels.shape), cmap="gray")
            im = ax[i, j].imshow(value, cmap="turbo", vmin=0, vmax=1)
            ax[i, j].set_title(f"{em}, день {day}")
            ax[i, j].axis("off")
    fig.colorbar(im, ax=ax, label="Доля окисленного сигнала", shrink=.8)
    fig.savefig(os.path.join(out_dir, "fig_spatial_maps.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, em in zip(ax, ("MF", "CM")):
        for day in (0, 2, 6):
            a.hist(df[(df.emulsion == em) & (df.day == day)].ox_fraction, np.linspace(0, 1, 40),
                   density=True, alpha=.55, label=f"день {day}")
        a.set(title=NAMES[em], xlabel="Доля окисленного сигнала в капле", ylabel="Плотность")
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_heterogeneity.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 6. белок на поверхности
def campo_analysis(data_dir, out_dir):
    """CAMPO-AFDye 647 (маркер окисленного белка): накопление на поверхности капель.

    В канале 640 нм капли тёмные, водная фаза серая, а окисленный белок выглядит
    яркими наростами. Считаем, какая доля кольца вокруг капель (~0.5 мкм) заметно
    ярче обычной водной фазы. Порог проверяем в трёх вариантах (1.3, 1.5, 1.7).
    """
    root = os.path.join(data_dir, "FluorescenceData_Code", "C11BODIPY_CAMPO")
    files = {"CM": sorted(glob.glob(os.path.join(root, "Polydisperse", "*_640_*.tif")))}
    # У MF имена ImageNNN: канал 640 узнаём по красной палитре (BGR: только R)
    files["MF"] = [f for f in sorted(glob.glob(os.path.join(root, "Monodisperse", "*.tif")))
                   if np.argmax(cv2.imread(f, cv2.IMREAD_UNCHANGED).sum(axis=(0, 1))) == 2]
    rows, examples = [], {}
    for em, paths in files.items():
        for f in paths:
            img = read_gray(f)
            px = tiff_pixel_um(f)
            # капли (тёмные): инвертированный порог Otsu по сильно сглаженной картинке
            _, drops = cv2.threshold(cv2.GaussianBlur(img, (0, 0), 2), 0, 255,
                                     cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            size = int(round(1.0 / px)) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            drops = cv2.morphologyEx(drops, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            ring = (cv2.dilate(drops, kernel) > 0) & (drops == 0)
            smooth = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.float32)
            water = float(np.median(smooth[drops == 0]))
            row = {"emulsion": em, "file": os.path.basename(f)}
            for k in (1.3, 1.5, 1.7):
                row[f"interface_bright_percent_k{k}"] = 100 * float((smooth[ring] > k * water).mean())
            rows.append(row)
            if em not in examples:
                view = np.uint8(np.clip(img / max(np.percentile(img, 99.5), 1), 0, 1) * 255)
                vis = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
                vis[ring & (smooth > 1.3 * water)] = (0, 255, 0)
                examples[em] = vis
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "campo_interface.csv"), index=False)
    cv2.imwrite(os.path.join(out_dir, "fig_campo_examples.png"),
                np.hstack([examples["MF"], examples["CM"]]))
    return table.drop(columns="file").groupby("emulsion").agg(["mean", "std", "count"]).T


def tiff_pixel_um(path):
    """Размер пикселя из тега XResolution (в папке CAMPO есть два увеличения)."""
    num, den = tifffile.TiffFile(path).pages[0].tags["XResolution"].value
    return den / num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="папка с распакованным RawData_Codes.zip")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = measure_droplets(args.data, args.out)
    print("Всего измерено капель:", len(df))
    print("\n--- Сравнение кинетики со статьёй\n", kinetics(df, args.data, args.out).round(3).to_string(index=False))
    print("\n--- Размеры (день 0)\n", sizes(df, args.data, args.out).round(2).to_string(index=False))
    print("\n--- Зависимость от размера\n", size_dependency(df, args.out).round(3).to_string(index=False))
    heterogeneity(df, args.data, args.out)
    print(pd.read_csv(os.path.join(args.out, "heterogeneity.csv")).round(3).to_string(index=False))
    print("\n--- CAMPO\n", campo_analysis(args.data, args.out).round(3).to_string())


if __name__ == "__main__":
    main()
