"""Сегментация капель масла средствами OpenCV (замена нейросети StarDist).

Схема: сглаживание -> много порогов (глобальные и локальные) -> контуры-кандидаты
-> фильтрация по форме и контрасту -> выбор лучшего непересекающегося набора.
"""
import cv2
import numpy as np

MIN_AREA = 40          # пикс.; радиус около 0.43 мкм, меньше уже неотличимо от шума
MIN_SOLIDITY = 0.88    # площадь контура / площадь выпуклой оболочки
MAX_AREA = 8000        # пикс.; радиус около 6 мкм
MIN_CONTRAST = 0.03    # перепад яркости на границе (доля от 255)
EDGE = 2               # как excludeBoundary=2 в макросе StarDist


def enhance(img):
    """Шумоподавление и выравнивание яркости."""
    smooth = cv2.GaussianBlur(cv2.medianBlur(img, 3), (0, 0), 1.2).astype(np.float32)
    lo, hi = np.percentile(smooth, (1, 99))
    # Гамма 0.6 «подтягивает» тусклые (уже окисленные) капли.
    return np.uint8(np.clip((smooth - lo) / max(hi - lo, 1), 0, 1) ** 0.6 * 255)


def binary_masks(gray):
    """Набор масок при разных порогах (глобальных и локальных)."""
    for t in range(30, 246, 8):
        yield cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)[1]
    for block in (15, 25, 41, 71):
        for c in (0, -6, -14):
            m = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, block, c)
            m[gray < 30] = 0
            yield m


def watershed_masks(gray):
    """Маски из watershed: нужны для плотных полей, где капли касаются друг друга.

    Маркеры = локальные максимумы сглаженной яркости (центры капель), границы
    watershed проходят по «долинам» между соседними каплями.
    """
    for sigma, size in ((1.5, 7), (2.5, 11)):
        blur = cv2.GaussianBlur(gray, (0, 0), sigma)
        peaks = np.uint8((blur == cv2.dilate(blur, np.ones((size, size), np.uint8)))
                         & (blur > 60)) * 255
        _, markers = cv2.connectedComponents(cv2.dilate(peaks, np.ones((3, 3), np.uint8)))
        markers = markers + 1
        markers[(markers == 1) & (blur > 60)] = 0      # неизвестная область
        ws = cv2.watershed(cv2.cvtColor(255 - blur, cv2.COLOR_GRAY2BGR), markers)
        for t in (60, 100, 140):
            yield np.uint8((ws > 1) & (blur > t)) * 255


def candidates(gray):
    """Все компактные выпуклые объекты со всех масок: (оценка, контур)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    found = []
    for mask in (*binary_masks(gray), *watershed_masks(gray)):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_AREA or area > MAX_AREA:
                continue
            solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
            (_, _), (w, h), _ = cv2.minAreaRect(c)
            elongation = max(w, h) / max(min(w, h), 1)
            if solidity < MIN_SOLIDITY or elongation > 1.5:
                continue                      # слипшиеся или неправильные объекты
            # Контраст на границе: внутри капля должна быть ярче, чем снаружи
            x, y, bw, bh = cv2.boundingRect(c)
            x0, y0 = max(x - 3, 0), max(y - 3, 0)
            roi = gray[y0:y + bh + 3, x0:x + bw + 3]
            inside = np.zeros(roi.shape, np.uint8)
            cv2.drawContours(inside, [c - (x0, y0)], -1, 1, cv2.FILLED)
            ring = cv2.dilate(inside, np.ones((5, 5), np.uint8)) - inside
            contrast = (cv2.mean(roi, inside)[0] - cv2.mean(roi, ring)[0]) / 255
            if contrast < MIN_CONTRAST:
                continue
            score = np.sqrt(area) * ((solidity - MIN_SOLIDITY) + 0.02) * np.sqrt(contrast)
            found.append((score, c))
    return found


def segment(img):
    """Возвращает карту меток int32: 0 = фон, 1..N = отдельные капли.

    Кандидаты выбираются жадно: сначала лучшие по оценке, пересекающиеся с уже
    выбранными отбрасываются. Так для каждой капли «подбирается» свой порог.
    """
    gray = enhance(img)
    h, w = img.shape
    labels = np.zeros((h, w), np.int32)
    next_id = 1
    for _, c in sorted(candidates(gray), key=lambda item: -item[0]):
        x, y, bw, bh = cv2.boundingRect(c)
        region = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(region, [c - (x, y)], -1, 1, cv2.FILLED)
        view = labels[y:y + bh, x:x + bw]
        inside = region > 0
        if np.count_nonzero(view[inside]) > 0.15 * inside.sum():
            continue
        view[inside & (view == 0)] = next_id
        next_id += 1
    # Капли, обрезанные краем кадра, не измеряем (как excludeBoundary в StarDist).
    # Убираем их в конце, чтобы на их месте не появились ложные «обрезки».
    border = np.concatenate([labels[:EDGE].ravel(), labels[-EDGE:].ravel(),
                             labels[:, :EDGE].ravel(), labels[:, -EDGE:].ravel()])
    labels[np.isin(labels, border)] = 0
    out = np.zeros_like(labels)
    for k, i in enumerate(np.unique(labels[labels > 0]), 1):
        out[labels == i] = k
    return out


def draw_overlay(img, labels):
    """Картинка с контурами найденных капель (для визуальной проверки)."""
    vis = cv2.cvtColor(cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    for i in range(1, labels.max() + 1):
        cnt, _ = cv2.findContours(np.uint8(labels == i), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnt, -1, (0, 255, 255), 1)
    return vis
