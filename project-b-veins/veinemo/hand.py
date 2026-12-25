"""From a near-infrared picture of a fisted hand to an upright region of interest and its vein map."""
import cv2
import numpy as np

SIZE = 128


def hand_mask(grey):
    """The hand is bright and the background dark: Otsu threshold, then the largest blob."""
    blur = cv2.GaussianBlur(grey, (0, 0), 3)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise ValueError("No hand found: the picture has no bright region")
    return (parts == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def roi_transform(mask):
    """Rotation, zoom and shift that put the back of the hand upright in a SIZE x SIZE square."""
    rows, cols = np.nonzero(mask)
    h = rows.max() - rows.min()
    keep = rows > rows.max() - 0.75 * h  # ignore most of the forearm
    points = np.column_stack([cols[keep], rows[keep]]).astype(np.float64)
    # Direction of the hand: the line through the middle of each picture row
    levels = np.linspace(rows.max() - 0.7 * h, rows.max() - 0.25 * h, 25).astype(int)
    middles = [(cols[rows == r].min() + cols[rows == r].max()) / 2 for r in levels]
    slope = float(np.clip(np.polyfit(levels, middles, 1)[0], -0.6, 0.6))
    angle = np.arctan(slope)
    c, s = np.cos(angle), np.sin(angle)
    turned = points @ np.array([[c, s], [-s, c]])  # hand axis becomes vertical
    bottom = np.percentile(turned[:, 1], 99.5)
    band = turned[(turned[:, 1] < bottom - 0.2 * h) & (turned[:, 1] > bottom - 0.5 * h), 0]
    left, right = np.percentile(band, [1, 99])
    side = 0.84 * (right - left)  # stays inside the outline
    top = bottom - 0.16 * h - side
    z = SIZE / side
    x0, y0 = (left + right) / 2 - side / 2, top
    return np.float32([[c * z, -s * z, -x0 * z], [s * z, c * z, -y0 * z]])


def region(grey, transform=None):
    """The SIZE x SIZE region of interest of one picture."""
    transform = roi_transform(hand_mask(grey)) if transform is None else transform
    return cv2.warpAffine(grey, transform, (SIZE, SIZE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def enhance(roi):
    """Local contrast stretching (CLAHE), so faint veins become visible."""
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(roi)


def vein_map(roi, scales=(2.0, 3.0, 4.0)):
    """Strength of dark lines, 0..1: the larger Hessian eigenvalue, best over several vein widths."""
    x = enhance(roi).astype(np.float32) / 255
    best = np.zeros_like(x)
    for s in scales:
        g = cv2.GaussianBlur(x, (0, 0), s) * s * s
        xx, yy = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4, cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
        xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
        root = np.sqrt((xx - yy) ** 2 / 4 + xy ** 2)
        high, low = (xx + yy) / 2 + root, (xx + yy) / 2 - root
        best = np.maximum(best, np.maximum(high - np.abs(low), 0))
    return best / max(np.percentile(best, 99), 1e-6)
