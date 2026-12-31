"""Чтение изображений из датасета и разбор имён файлов."""
import glob
import os
import re

import cv2
import numpy as np

# Размер пикселя, мкм. Взят из метаданных TIFF (XResolution = 8.30787 пикс/мкм);
# авторы статьи в analyses.m используют округлённое значение 0.12.
PIXEL_UM = 1 / 8.30787


def read_gray(path):
    """Читает TIFF и возвращает исходные значения яркости (uint8, 0..255).

    Файлы сохранены из ImageJ с цветовой палитрой (LUT), поэтому OpenCV отдаёт
    трёхканальную картинку, где ненулевой только один цветовой канал.
    Максимум по каналам восстанавливает исходную яркость. Это работает для
    красной, зелёной и синей палитры.
    Обычный cvtColor(BGR2GRAY) здесь использовать НЕЛЬЗЯ: он умножает красный
    канал на 0.299 и искажает измерения.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img.max(axis=2) if img.ndim == 3 else img


def list_pairs(data_dir):
    """Находит все пары снимков BODIPY 665/676: 640 нм (неокисл.) и 561 нм (окисл.).

    Возвращает список словарей: эмульсия (MF/CM), номер серии, день, номер поля.
    """
    root = os.path.join(data_dir, "FluorescenceData_Code", "BODIPY66567")
    pairs = []
    for red in sorted(glob.glob(os.path.join(root, "*", "*", "* - 640_*.tif"))):
        ox = red.replace(" - 640_", " - 561_")
        if not os.path.exists(ox):
            continue
        folder, series = os.path.normpath(red).split(os.sep)[-3:-1]
        name = os.path.basename(red)
        pairs.append({
            "emulsion": "MF" if folder == "Monodisperse" else "CM",
            "series": int(series[0]),              # "1st_data_set" -> 1
            "day": int(re.match(r"(\d+)d", name).group(1)),
            "field": int(re.search(r"_(\d+)\.tif$", name).group(1)),
            "path640": red,
            "path561": ox,
        })
    return pairs
