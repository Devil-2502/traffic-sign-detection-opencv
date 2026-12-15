import sys
import os
import math
import cv2
import numpy as np

# Cấu hình
STUDENT_IDS = ["52400233", "52400207", "52400042", "52400246"]
ID_TEXT = " - ".join(STUDENT_IDS)
ID_SUFFIX = "_".join(STUDENT_IDS)

# Ngưỡng HSV (OpenCV: H nằm trong 0..180)
RED_LOW_1, RED_HIGH_1 = (0, 90, 60), (9, 255, 255)
RED_LOW_2, RED_HIGH_2 = (158, 90, 60), (180, 255, 255)
BLUE_LOW, BLUE_HIGH = (98, 120, 50), (130, 255, 255)
YELLOW_LOW, YELLOW_HIGH = (15, 90, 110), (35, 255, 255)
WHITE_LOW, WHITE_HIGH = (0, 0, 150), (180, 70, 255)

MIN_BOX = 9            # ứng viên nhỏ nhất (pixel)
MAX_BOX = 320          # ứng viên lớn nhất (pixel)
MAX_RECT = 420         # biển chữ nhật (biển chỉ dẫn treo cao) có thể rộng hơn
SEED_MIN_SIZE = 22     # phát hiện "chắc chắn" phải lớn ít nhất cỡ này
MAX_GAP = 8            # số frame tối đa track được phép mất dấu mà vẫn nối tiếp
MIN_TRACK_LEN = 12     # track ngắn hơn số frame này bị bỏ
MIN_SIGN_SIZE = 30     # biển thật phải to dần tới ít nhất cỡ này khi xe tiến lại gần
MIN_SEEDS = 3          # số frame phát hiện chắc chắn tối thiểu để nhận một track
SEED_MIN_CIRC = 0.63   # phát hiện chắc chắn thì phải thật tròn
MERGE_GAP = 40         # biển bị che tối đa chừng này frame vẫn được nối lại
CENTRE_MIN_X = 0.4     # biển phải xuất hiện đầu tiên ở giữa / bên phải khung hình
TOP_MAX_Y = 0.55       # biển treo cao nên lúc xuất hiện tâm biển nằm ở nửa trên khung hình
LABEL_MIN_SIZE = 26    # chỉ những frame biển đủ lớn mới được dùng để bỏ phiếu nội dung

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
RECT_KERNEL = np.ones((7, 7), np.uint8)    # nối các mảng xanh bị chữ / vạch trắng chia cắt
GRID_Y, GRID_X = np.mgrid[0:32, 0:32] + 0.5
NORM = 48                                   # kích thước ảnh biển chuẩn hóa khi nhận dạng
NY, NX = np.mgrid[0:NORM, 0:NORM] + 0.5

# Nhãn nội dung (chữ không dấu vì cv2.putText chỉ vẽ được ký tự ASCII)
NO_ENTRY = "No entry"
NO_LEFT = "No left turn"
NO_RIGHT = "No right turn"
PROHIBIT = "Prohibition sign"
NO_PARKING = "No parking"
NO_STOPPING = "No stopping"
KEEP_RIGHT = "Keep right"
KEEP_LEFT = "Keep left"
STRAIGHT = "Go straight"
TURN_RIGHT = "Turn right"
TURN_LEFT = "Turn left"
MANDATORY = "Mandatory direction"
SLOW = "Warning: Slow down"
CHILDREN = "Warning: Children"
PEDESTRIAN = "Warning: Pedestrians"
WARNING = "Warning sign"
LANES = "Lane direction sign"
DIRECTION = "Direction sign"
INFO = "Information sign"

# Bước 1 - Phân vùng màu
def colour_masks(frame):
    """Trả về ảnh HSV và các mặt nạ đỏ, xanh, vàng, trắng (sau phép đóng nhỏ)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, RED_LOW_1, RED_HIGH_1),
                         cv2.inRange(hsv, RED_LOW_2, RED_HIGH_2))
    blue = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    yellow = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH)
    white = cv2.inRange(hsv, WHITE_LOW, WHITE_HIGH)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, KERNEL)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, KERNEL)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, KERNEL)
    return hsv, red, blue, yellow, white

# Bước 2 - Vùng ứng viên theo hình dạng: tròn, tam giác, chữ nhật
def circle_candidates(mask, color, frame):
    """Contour có khung bao gần vuông và hình dạng gần tròn."""
    height, width = mask.shape[:2]
    found = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < MIN_BOX or h < MIN_BOX or w > MAX_BOX or h > MAX_BOX:
            continue
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < 0.55 and min(w, h) >= 30:
            # biển dính vào một vùng cùng màu phía sau: co mặt nạ để tách ra rồi xét lại
            found += split_touching(mask[y:y + h, x:x + w], x, y, color, frame)
            continue
        ratio = w / h
        if ratio < 0.7 or ratio > 1.43 or circularity < 0.55:
            continue
        found.append(circle_feature(mask, color, frame, x, y, w, h, circularity, area))
    return found

def split_touching(roi, ox, oy, color, frame):
    """Biển dính với một vùng cùng màu phía sau (kính, bảng hiệu): tìm lại đường tròn của biển
    bằng biến đổi Hough trên mặt nạ, rồi chỉ giữ phần mặt nạ nằm trong đường tròn đó."""
    h, w = roi.shape[:2]
    if not 0.6 < w / float(h) < 1.7 or max(w, h) > MAX_BOX:
        return []
    m = min(w, h)
    circles = cv2.HoughCircles(cv2.GaussianBlur(roi, (5, 5), 0), cv2.HOUGH_GRADIENT, dp=1, minDist=m,
                               param1=100, param2=12, minRadius=int(0.25 * m), maxRadius=int(0.55 * max(w, h)))
    if circles is None:
        return []
    cx, cy, r = circles[0][0]
    disc = np.zeros_like(roi)
    cv2.circle(disc, (int(cx), int(cy)), int(r), 255, -1)
    inside = cv2.bitwise_and(roi, disc)
    if r < 10 or cv2.countNonZero(inside) < 0.6 * cv2.countNonZero(disc):
        return []
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[oy:oy + h, ox:ox + w] = inside
    x, y, d = int(ox + cx - r), int(oy + cy - r), int(2 * r)
    c = circle_feature(mask, color, frame, x, y, d, d, 0.8, float(cv2.countNonZero(inside)))
    c["split"] = True                           # chỉ dùng để nối dài track, không làm điểm "chắc chắn"
    return [c]

def circle_feature(mask, color, frame, x, y, w, h, circularity, area):
    height, width = mask.shape[:2]
    x, y = max(x, 0), max(y, 0)
    m = int(0.15 * max(w, h)) + 1
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, width), min(y + h + m, height)
    patch = cv2.resize(frame[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_AREA)
    mpatch = cv2.resize(mask[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_AREA) > 127
    geo = (x - x0, y - y0, w, h, x1 - x0, y1 - y0)
    fill = area / (math.pi / 4.0 * w * h)
    return {"color": color, "x": x, "y": y, "w": w, "h": h, "circ": circularity, "fill": fill,
            "f": patch_features(patch, mpatch, geo)}

def triangle_candidates(yellow, red, hsv):
    """Vùng vàng hình tam giác, đỉnh hướng lên (biển cảnh báo nền vàng viền đỏ)."""
    height, width = yellow.shape[:2]
    found = []
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < MIN_BOX or h < MIN_BOX or w > MAX_BOX or h > MAX_BOX:
            continue
        if not 0.7 < w / float(h) < 1.6:
            continue
        area = cv2.contourArea(c)
        tri = cv2.minEnclosingTriangle(c)[1].reshape(-1, 2)
        trifill = area / max(abs(cv2.contourArea(tri.astype(np.float32))), 1.0)
        if trifill < 0.6:
            continue
        top = tri[np.argmin(tri[:, 1])]
        # vùng vàng chỉ là phần ruột: nới khung ra để bao luôn viền đỏ của biển
        m = int(0.3 * max(w, h)) + 2
        x0, y0 = max(x - m, 0), max(y - m, 0)
        x1, y1 = min(x + w + m, width), min(y + h + m, height)
        comp = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(comp, [c - [x0, y0]], -1, 255, -1)
        k = max(3, int(0.15 * max(w, h)))
        grown = cv2.dilate(comp, np.ones((k, k), np.uint8)) > 0
        sign = grown & ((red[y0:y1, x0:x1] > 0) | (comp > 0))
        ys, xs = np.nonzero(sign)
        bx, by = int(xs.min()) + x0, int(ys.min()) + y0
        bw, bh = int(xs.max()) + x0 - bx + 1, int(ys.max()) + y0 - by + 1
        found.append({"color": "T", "x": bx, "y": by, "w": bw, "h": bh,
                      "trifill": trifill, "apex": (top[0] - x) / float(w),
                      "bfill": area / float(w * h),
                      "symbol": symbol_parts(hsv[y0:y1, x0:x1], comp)})
    return found

def rect_candidates(blue, white, hsv):
    """Vùng xanh hình chữ nhật đứng (biển chỉ dẫn nền xanh, có viền trắng)."""
    height, width = blue.shape[:2]
    found = []
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, RECT_KERNEL)
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 16 or h < 12 or w > MAX_RECT or h > MAX_BOX:
            continue
        if not 0.8 < w / float(h) < 4.0:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
        hullfill = hull_area / max(rw * rh, 1.0)
        if hullfill < 0.85:
            continue
        # tỉ lệ điểm trắng trên dải bao quanh khung (viền trắng của biển)
        t = max(2, int(0.08 * min(w, h)))
        x0, y0 = max(x - t, 0), max(y - t, 0)
        x1, y1 = min(x + w + t, width), min(y + h + t, height)
        band = np.ones((y1 - y0, x1 - x0), bool)
        band[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
        rim = float((white[y0:y1, x0:x1] > 0)[band].mean()) if band.any() else 0.0
        blue_in, light = blue_content(hsv[y:y + h, x:x + w])
        found.append({"color": "Q", "x": x, "y": y, "w": w, "h": h,
                      "hullfill": hullfill, "solid": cv2.contourArea(c) / max(hull_area, 1.0),
                      "rim": rim, "blue_in": blue_in, "light": float(light.mean()),
                      "strokes": light_strokes(light), "stripes": full_height_lines(light),
                      "layout": light_layout(light)})
    return found

# Bước 3 - Kiểm tra cấu trúc bên trong patch (có đúng là biển báo không?)
def patch_features(patch, mpatch, geo):
    bx, by, bw, bh, cw, ch = geo
    sx, sy = 32.0 / cw, 32.0 / ch
    cx, cy = (bx + bw / 2.0) * sx, (by + bh / 2.0) * sy
    ax, ay = bw / 2.0 * sx, bh / 2.0 * sy
    r2 = ((GRID_X - cx) / ax) ** 2 + ((GRID_Y - cy) / ay) ** 2
    inside = r2 <= 1.0
    box = (np.abs(GRID_X - cx) <= ax) & (np.abs(GRID_Y - cy) <= ay)
    corner = box & ~inside
    centre = r2 <= 0.55 ** 2
    ring = inside & (r2 >= 0.6 ** 2)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (sat < 80) & (val > 140)
    blue = (hue >= 100) & (hue <= 130) & (sat > 100)
    band = (np.abs(GRID_Y - cy) <= 0.16 * ay) & (np.abs(GRID_X - cx) <= 0.7 * ax)
    above = (GRID_Y - cy < -0.3 * ay) & (GRID_Y - cy > -0.8 * ay) & (np.abs(GRID_X - cx) <= 0.5 * ax)
    below = (GRID_Y - cy > 0.3 * ay) & (GRID_Y - cy < 0.8 * ay) & (np.abs(GRID_X - cx) <= 0.5 * ax)
    sel = mpatch & inside

    def mean(a, region):
        return float(a[region].mean()) if region.any() else 0.0
    return {"out": mean(mpatch, corner), "in": mean(mpatch, inside),
            "cen_mask": mean(mpatch, centre), "ring_mask": mean(mpatch, ring),
            "cen_white": mean(white, centre), "blue_cen": mean(blue, centre),
            "bar": mean(white, band), "above": mean(mpatch, above), "below": mean(mpatch, below),
            "val": float(val[sel].mean()) if sel.any() else 0.0}

def is_loose(c):
    """Phép thử lỏng: đủ để nối tiếp một track đã có."""
    if c["color"] == "T":
        return 0.2 < c["apex"] < 0.8
    if c["color"] == "Q":
        return True
    f = c["f"]
    if f["out"] > 0.55:
        return False
    if c["color"] == "B":
        return f["val"] >= 110
    return True

def is_sign(c):
    """Phép thử chặt: vùng có cấu trúc của một biển báo thật."""
    if c["color"] == "T":
        # tam giác đều: lấp đầy tam giác bao, đỉnh nằm giữa cạnh trên, chiếm ~1/2 khung
        return (min(c["w"], c["h"]) >= SEED_MIN_SIZE and c["trifill"] >= 0.72 and
                0.38 <= c["apex"] <= 0.62 and 0.45 <= c["bfill"] <= 0.66)
    if c["color"] == "Q":
        # chữ nhật xanh gọn, đặc, có viền trắng bao quanh
        ratio = c["w"] / float(c["h"])
        return (c["w"] >= 40 and c["h"] >= 24 and 1.3 <= ratio <= 2.8 and c["hullfill"] >= 0.92 and
                c["solid"] >= 0.88 and c["blue_in"] >= 0.6 and 0.03 <= c["light"] <= 0.35 and
                c["stripes"] == 0)                  # nét sáng không chạm cả hai mép (khác mái sọc)
    f = c["f"]
    if c.get("split") or min(c["w"], c["h"]) < SEED_MIN_SIZE or f["out"] > 0.25:
        return False
    if c["circ"] < SEED_MIN_CIRC or c["fill"] > 1.12:
        return False
    if c["color"] == "B":
        # đĩa xanh có mũi tên sáng; cửa sổ / áo xanh thì tối hoặc hình chữ nhật
        return f["in"] >= 0.75 and f["val"] >= 125
    # đỏ: (a) biển cấm đi ngược chiều có vạch trắng, (b) viền đỏ, bên trong trắng / xanh
    no_entry = (f["in"] >= 0.6 and f["bar"] >= 0.5 and f["above"] >= 0.8 and f["below"] >= 0.8)
    ring = (f["cen_mask"] <= 0.45 and f["ring_mask"] >= 0.4 and
            (f["cen_white"] >= 0.25 or f["blue_cen"] >= 0.35))
    return no_entry or ring

def expand_core(red, c):
    """Đĩa xanh được bao bởi vòng đỏ là lõi của biển cấm đỗ / cấm dừng.
    Trả về khung của cả biển, hoặc None."""
    x, y, w, h = c["x"], c["y"], c["w"], c["h"]
    cx, cy, r = x + w / 2.0, y + h / 2.0, max(w, h) / 2.0
    x0, y0 = int(max(cx - 1.7 * r, 0)), int(max(cy - 1.7 * r, 0))
    x1, y1 = int(min(cx + 1.7 * r, red.shape[1])), int(min(cy + 1.7 * r, red.shape[0]))
    crop = red[y0:y1, x0:x1] > 0
    if crop.size == 0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) / r
    annulus = (dist >= 1.05) & (dist <= 1.45)
    if annulus.sum() == 0 or crop[annulus].mean() < 0.35:
        return None
    pts = crop & (dist <= 1.7)
    ys, xs = np.nonzero(pts)
    if len(xs) < 10:
        return None
    left, right = np.percentile(xs, [1, 99]) + x0
    top, bottom = np.percentile(ys, [1, 99]) + y0
    left, top = min(left, x), min(top, y)
    right, bottom = max(right, x + w), max(bottom, y + h)
    return int(left), int(top), int(right - left), int(bottom - top)

# Bước 4 - Đặc trưng nhận dạng nội dung biển (tính trên ảnh biển chuẩn hóa 48x48)
def norm_crop(hsv, box):
    x, y, w, h = box
    x0, y0 = max(int(x), 0), max(int(y), 0)
    x1, y1 = min(int(x + w), hsv.shape[1]), min(int(y + h), hsv.shape[0])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return cv2.resize(hsv[y0:y1, x0:x1], (NORM, NORM), interpolation=cv2.INTER_AREA)

def circle_content(hsv, box):
    """Đặc trưng nội dung của biển tròn: vạch trắng ngang, mũi tên trắng, vạch đỏ chéo,
    hình vẽ màu đen. Ngưỡng tính tương đối theo chính biển để chịu được thay đổi độ sáng."""
    n = norm_crop(hsv, box)
    if n is None:
        return None
    hue, sat, val = n[..., 0].astype(np.float32), n[..., 1].astype(np.float32), n[..., 2].astype(np.float32)
    dx, dy = NX - NORM / 2.0, NY - NORM / 2.0
    r = np.hypot(dx, dy) / (NORM / 2.0)
    disc = r <= 0.95
    s_ref = np.percentile(sat[disc], 75)
    neutral = sat < max(60.0, 0.45 * s_ref)                 # trắng / xám / đen
    red = ((hue <= 10) | (hue >= 155)) & (sat > 80)
    blue = (hue >= 95) & (hue <= 135) & (sat > 80)
    feat = {}
    # (a) vạch trắng nằm ngang giữa đĩa đỏ (biển cấm đi ngược chiều)
    R = NORM / 2.0
    band = (np.abs(dy) <= 0.15 * R) & (np.abs(dx) <= 0.55 * R)
    above = (dy < -0.3 * R) & (dy > -0.75 * R) & (np.abs(dx) <= 0.45 * R)
    below = (dy > 0.3 * R) & (dy < 0.75 * R) & (np.abs(dx) <= 0.45 * R)
    feat["bar"] = float(neutral[band].mean())
    feat["red_ab"] = float(min(red[above].mean(), red[below].mean()))
    feat["blue_cen"] = float(blue[r <= 0.6].mean())
    # (b) mũi tên trắng trên nền xanh: hướng trục chính và độ lệch trọng tâm
    inner = r <= 0.8
    bg = inner & blue
    arrow = np.zeros_like(inner)
    if bg.sum() >= 20:
        arrow = inner & (sat < 0.7 * np.median(sat[bg])) & (val > 1.1 * np.median(val[bg]))
    feat["arrow"] = float(arrow.mean())
    if arrow.sum() >= 15:
        ys, xs = np.nonzero(arrow)
        mu20, mu02 = np.mean((xs - xs.mean()) ** 2), np.mean((ys - ys.mean()) ** 2)
        mu11 = np.mean((xs - xs.mean()) * (ys - ys.mean()))
        root = math.hypot(mu20 - mu02, 2 * mu11)
        theta = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
        feat["axis"] = math.degrees(theta)
        # đầu mũi tên là nửa có bề ngang (độ trải vuông góc với trục) lớn hơn
        t = (xs - xs.mean()) * math.cos(theta) + (ys - ys.mean()) * math.sin(theta)
        p = -(xs - xs.mean()) * math.sin(theta) + (ys - ys.mean()) * math.cos(theta)
        front = p[t > 0].std() if (t > 0).sum() > 3 else 0.0
        back = p[t < 0].std() if (t < 0).sum() > 3 else 0.0
        hx, hy = math.cos(theta), math.sin(theta)
        if back > front:
            hx, hy = -hx, -hy
        feat["head"] = math.degrees(math.atan2(hy, hx))
        feat["elong"] = math.sqrt(max(mu20 + mu02 + root, 1e-6) / max(mu20 + mu02 - root, 1e-6))
    # (c) vạch đỏ theo hai đường chéo bên trong nền xanh (biển cấm đỗ / cấm dừng). Ở xa,
    # vạch đỏ mảnh trộn với nền xanh thành màu tím nên xét "điểm lệch khỏi màu nền xanh"
    ring_in = (r >= 0.15) & (r <= 0.7)
    core_blue = ring_in & (hue >= 95) & (hue <= 125) & (sat > 80)
    off = red
    if core_blue.sum() >= 10:
        off = (np.abs(hue - np.median(hue[core_blue])) > 12) | (sat < 0.6 * np.median(sat[core_blue]))
    feat["diag1"] = float(off[ring_in & (np.abs(dx - dy) < 0.24 * R)].mean())
    feat["diag2"] = float(off[ring_in & (np.abs(dx + dy) < 0.24 * R)].mean())
    # (d) hình vẽ màu đen trên nền trắng (mũi tên rẽ): so sánh độ vươn sang trái / phải
    core = r <= 0.62
    light = core & neutral
    feat["dark"], feat["reach"] = 0.0, 0.0
    if light.sum() >= 20:
        dark = light & (val < 0.6 * np.percentile(val[light], 85))
        feat["dark"] = float(dark[core].mean())
        ys, xs = np.nonzero(dark & (NY < NORM * 0.55))
        if len(xs) >= 5:
            feat["reach"] = float((R - np.percentile(xs, 5)) - (np.percentile(xs, 95) - R)) / R
    return feat

def symbol_parts(hsv, comp):
    """Các mảng màu tối (ký hiệu / chữ) trong lòng tam giác vàng: số mảng và
    tỉ lệ rộng / cao của mảng lớn nhất."""
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0, 0.0
    hull = np.zeros_like(comp)
    cv2.drawContours(hull, [cv2.convexHull(cs[0])], -1, 255, -1)
    k = max(1, int(0.04 * max(comp.shape)))
    inside = cv2.erode(hull, np.ones((k, k), np.uint8)) > 0
    yellow = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH) > 0      # mặt nạ vàng gốc, chưa đóng
    val = hsv[..., 2].astype(np.float32)
    ref = np.median(val[yellow & inside]) if (yellow & inside).any() else 255.0
    dark = inside & ~yellow & (val < 0.62 * ref)
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    stats = stats[1:]
    stats = stats[stats[:, cv2.CC_STAT_AREA] >= max(3, int(0.006 * inside.sum()))]
    if len(stats) == 0:
        return 0, 0.0
    big = stats[np.argmax(stats[:, cv2.CC_STAT_AREA])]
    return len(stats), big[cv2.CC_STAT_WIDTH] / float(big[cv2.CC_STAT_HEIGHT])

def blue_content(hsv):
    """Tỉ lệ nền xanh và mặt nạ các nét sáng (chữ, mũi tên, vạch) trong biển chữ nhật.
    Nét sáng được xác định tương đối so với màu nền xanh của chính biển."""
    hue, sat, val = hsv[..., 0], hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    blue = (hue >= 95) & (hue <= 135) & (sat > 80)
    if blue.sum() < 20:
        return float(blue.mean()), np.zeros(blue.shape, bool)
    light = (sat < 0.7 * np.median(sat[blue])) & (val > 1.1 * np.median(val[blue]))
    return float(blue.mean()), light

def light_strokes(light):
    """Số nét sáng thẳng đứng (thân mũi tên, vạch phân làn) trong biển chữ nhật."""
    h, w = light.shape[:2]
    if h < 12 or w < 12:
        return 0
    inner = light[int(0.1 * h):int(0.9 * h), int(0.08 * w):int(0.92 * w)]
    cols = inner.mean(axis=0) >= 0.55
    runs = np.diff(np.concatenate([[0], cols.astype(np.int8), [0]]))
    return int(np.sum(runs == 1))

def light_layout(light):
    """Bố cục nét sáng lớn trong biển chữ nhật:
    "panel" - ô sáng cao sát mép trái / phải (biển thông tin có ô hình minh họa),
    "arrow" - nét sáng lớn cao trên 40% và rộng trên 20% biển, không đặc (mũi tên chỉ hướng),
    ""      - chỉ có chữ nhỏ."""
    h, w = light.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8))
    layout = ""
    for x, y, cw, ch, area in stats[1:]:
        if ch >= 0.6 * h and cw >= 0.12 * w and (x == 0 or x + cw >= w):
            return "panel"
        if ch >= 0.4 * h and cw >= 0.2 * w and area <= 0.6 * cw * ch and x > 0 and x + cw < w:
            layout = "arrow"
    return layout

def full_height_lines(light):
    """Số cột sáng chạy liền từ mép trên xuống mép dưới (sọc của mái che, rèm...)."""
    h, w = light.shape[:2]
    if h < 12 or w < 12:
        return 0
    longest = np.zeros(w, int)
    run = np.zeros(w, int)
    for row in light:
        run = np.where(row, run + 1, 0)
        longest = np.maximum(longest, run)
    cols = longest >= 0.9 * h
    runs = np.diff(np.concatenate([[0], cols.astype(np.int8), [0]]))
    return int(np.sum(runs == 1))

def detect_frame(frame):
    hsv, red, blue, yellow, white = colour_masks(frame)
    # dải đỏ rộng hơn, chỉ dùng để tìm vòng viền quanh lõi xanh
    ring_red = cv2.bitwise_or(cv2.inRange(hsv, (150, 60, 50), (180, 255, 255)),
                              cv2.inRange(hsv, (0, 60, 50), (10, 255, 255)))
    out = circle_candidates(red, "R", frame) + circle_candidates(blue, "B", frame)
    out += triangle_candidates(yellow, red, hsv) + rect_candidates(blue, white, hsv)
    out = [c for c in out if is_loose(c)]
    for c in out:
        c["sign"] = is_sign(c)
        if c["color"] in ("R", "B"):
            c["content"] = circle_content(hsv, (c["x"], c["y"], c["w"], c["h"]))
        if c["color"] == "B":
            box = expand_core(ring_red, c)
            if box is not None and 0.7 < box[2] / float(box[3]) < 1.43:
                c["ring"] = box
                c["ring_content"] = circle_content(hsv, box)
    return out

# Bước 5 - Liên kết các phát hiện qua thời gian (tracking)
def build_tracks(per_frame):
    tracks, active = [], []
    for fi in sorted(per_frame):
        dets = per_frame[fi]
        used = set()
        for t in sorted(active, key=lambda t: -len(t["dets"])):
            lf, ld = t["dets"][-1]
            tx, ty = ld["x"] + ld["w"] / 2.0, ld["y"] + ld["h"] / 2.0
            best, best_d = None, 1e9
            for i, d in enumerate(dets):
                if i in used or d["color"] != t["color"]:
                    continue
                cx, cy = d["x"] + d["w"] / 2.0, d["y"] + d["h"] / 2.0
                dist = math.hypot(cx - tx, cy - ty)
                limit = 0.8 * max(ld["w"], ld["h"], d["w"], d["h"]) + 6 * (fi - lf)
                if dist < limit and dist < best_d:
                    best, best_d = i, dist
            if best is not None:
                used.add(best)
                t["dets"].append((fi, dets[best]))
        for i, d in enumerate(dets):
            if i not in used:
                t = {"color": d["color"], "dets": [(fi, d)]}
                tracks.append(t)
                active.append(t)
        active = [t for t in active if fi - t["dets"][-1][0] <= MAX_GAP]
    return tracks

def core_to_ring(t):
    """Nếu phần lớn phát hiện rõ của một track xanh có vòng đỏ bao quanh thì đó là
    lõi của biển cấm đỗ / cấm dừng: phóng mọi khung ra cả biển và coi là biển đỏ."""
    rings = [(d, d["ring"]) for _, d in t["dets"] if d.get("ring") and d["sign"]]
    seeds = [d for _, d in t["dets"] if d["sign"]]
    if t["color"] != "B" or not seeds or len(rings) < 0.25 * len(seeds):
        return t
    ratio = float(np.median([r[2] / float(d["w"]) for d, r in rings]))
    new = []
    for f, d in t["dets"]:
        cx, cy = d["x"] + d["w"] / 2.0, d["y"] + d["h"] / 2.0
        w, h = d["w"] * ratio, d["h"] * ratio
        e = dict(d)
        e.update(x=int(cx - w / 2), y=int(cy - h / 2), w=int(w), h=int(h))
        e["content"] = d.get("ring_content")
        new.append((f, e))
    return {"color": "R", "dets": new, "core": True}

def merge_tracks(tracks):
    """Nối các đoạn của cùng một biển (cùng màu, cách nhau ít frame, khung tiếp
    nối đúng vị trí đoạn trước và kích thước tăng đều)."""
    cand = [t for t in tracks if any(d["sign"] for _, d in t["dets"])]
    cand.sort(key=lambda t: t["dets"][0][0])
    merged = True
    while merged:
        merged = False
        for a in cand:
            ia = max(i for i, (_, d) in enumerate(a["dets"]) if d["sign"])
            fa, da = a["dets"][ia]
            for b in cand:
                if a is b or a["color"] != b["color"]:
                    continue
                ib = min(i for i, (_, d) in enumerate(b["dets"]) if d["sign"])
                fb, db = b["dets"][ib]
                gap = fb - fa
                if -60 <= gap <= 0:
                    # hai track trùng nhau về thời gian: cùng một biển nếu nằm cùng vị trí
                    near = [d for f, d in a["dets"] if f == fb]
                    if near and abs(near[0]["x"] - db["x"]) < 0.6 * max(db["w"], 1) and \
                            abs(near[0]["y"] - db["y"]) < 0.6 * max(db["h"], 1) and \
                            0.7 <= near[0]["w"] / float(db["w"]) <= 1.43:
                        a["dets"] = [(f, d) for f, d in a["dets"] if f < fb] + b["dets"][ib:]
                        a["core"] = a.get("core") or b.get("core")
                        cand.remove(b)
                        merged = True
                        break
                    continue
                if gap > MERGE_GAP:
                    continue
                ax, ay = da["x"] + da["w"] / 2.0, da["y"] + da["h"] / 2.0
                bx, by = db["x"] + db["w"] / 2.0, db["y"] + db["h"] / 2.0
                size = max(da["w"], da["h"], db["w"], db["h"])
                ratio = max(db["w"], db["h"]) / float(max(da["w"], da["h"]))
                if math.hypot(bx - ax, by - ay) <= 0.8 * size + 3 * gap and 0.75 <= ratio <= 2.2:
                    # giữ hai đầu chắc chắn, bỏ các phát hiện yếu nằm giữa
                    a["dets"] = a["dets"][:ia + 1] + b["dets"][ib:]
                    a["core"] = a.get("core") or b.get("core")
                    cand.remove(b)
                    merged = True
                    break
            if merged:
                break
    return cand

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)

def trim_track(t):
    """Giữ phần track gắn với các phát hiện chắc chắn và có kích thước thay đổi
    đều (biển to dần đều khi xe chạy lại gần)."""
    dets = t["dets"]
    seeds = [i for i, (_, d) in enumerate(dets) if d["sign"]]
    if len(seeds) < MIN_SEEDS:
        return None
    lo, hi = seeds[0], seeds[-1]
    i = lo
    while i > 0:
        w_now, w_prev = dets[i][1]["w"], dets[i - 1][1]["w"]
        if w_prev > 1.35 * w_now or w_prev < w_now / 1.35:
            break
        i -= 1
    lo = i
    i = hi
    while i < len(dets) - 1:
        w_now, w_next = dets[i][1]["w"], dets[i + 1][1]["w"]
        if w_next > 1.35 * w_now or w_next < w_now / 1.35:
            break
        i += 1
    hi = i
    kept = dets[lo:hi + 1]
    if len(kept) < MIN_TRACK_LEN:
        return None
    if t["color"] == "Q":
        # biển chữ nhật cần nhiều frame khẳng định hơn và không được nhỏ dần khi xe tiến tới
        ws = [d["w"] * d["h"] for _, d in kept]
        third = max(1, len(ws) // 3)
        if len(seeds) < 5 or len(seeds) < 0.15 * len(kept) or \
                np.median(ws[-third:]) < 0.85 * np.median(ws[:third]):
            return None
    return {"color": t["color"], "dets": kept, "core": t.get("core", False)}

def track_boxes(t):
    """Khung theo từng frame của một track: nội suy chỗ thiếu rồi làm mượt."""
    fr = [f for f, _ in t["dets"]]
    arr = np.array([[d["x"], d["y"], d["w"], d["h"]] for _, d in t["dets"]], dtype=np.float64)
    full = np.arange(fr[0], fr[-1] + 1)
    cols = [np.interp(full, fr, arr[:, k]) for k in range(4)]
    box = np.stack(cols, axis=1)
    k = 2                                       # trung bình trượt 5 frame
    pad = np.pad(box, ((k, k), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, j], np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
                   for j in range(4)], axis=1)
    return {int(f): tuple(int(round(v)) for v in b) for f, b in zip(full, sm)}

def overlap_inside(a, b):
    """Tỉ lệ diện tích khung a nằm trong khung b."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy / float(max(aw * ah, 1))

# Bước 6 - Nhận dạng nội dung: phân loại từng phát hiện rồi bỏ phiếu theo track
def classify(d, color, core):
    """Gán nội dung cho một phát hiện dựa trên các đặc trưng đã tính."""
    if color == "T":
        parts, aspect = d["symbol"]
        if parts >= 4:
            return SLOW                         # nhiều mảng nhỏ = chữ ("ĐI CHẬM")
        if parts >= 1:                          # hình người: hai người (rộng) hay một người (hẹp)
            return CHILDREN if aspect >= 0.8 else PEDESTRIAN
        return WARNING
    if color == "Q":
        if d["strokes"] >= 3:
            return LANES                        # nhiều nét dọc: mũi tên + vạch chia làn
        return DIRECTION if d["layout"] == "arrow" else INFO   # có mũi tên lớn hay chỉ có chữ
    c = d.get("content")
    if c is None:
        return None
    if color == "B" and not core:
        if "axis" not in c or c["elong"] < 1.6:
            return MANDATORY
        axis, head = c["axis"], c["head"]
        if 25 <= abs(axis) <= 65:               # mũi tên chéo luôn chỉ xuống: trục quyết định hướng
            return KEEP_RIGHT if axis > 0 else KEEP_LEFT
        if abs(axis) > 65:                      # mũi tên dọc
            return STRAIGHT
        return TURN_RIGHT if -90 < head < 90 else TURN_LEFT
    # biển viền đỏ
    if not core and c["bar"] >= 0.45 and c["red_ab"] >= 0.6:
        return NO_ENTRY                         # đĩa đỏ có vạch trắng nằm ngang
    if core or c["blue_cen"] >= 0.35:           # nền xanh: một vạch chéo hay hai vạch chéo
        if max(c["diag1"], c["diag2"]) < 0.3:
            return None                         # chưa thấy vạch chéo: không bỏ phiếu
        return NO_STOPPING if min(c["diag1"], c["diag2"]) >= 0.3 else NO_PARKING
    if c["dark"] >= 0.04:                       # nền trắng có mũi tên đen
        if c["reach"] > 0.06:
            return NO_LEFT
        if c["reach"] < -0.06:
            return NO_RIGHT
    return PROHIBIT

def track_label(t):
    """Bỏ phiếu nội dung trên các frame biển đủ lớn; cả track mang một nhãn."""
    big = [d for _, d in t["dets"] if min(d["w"], d["h"]) >= LABEL_MIN_SIZE]
    strict = [d for d in big if d["sign"]]
    if len(strict) >= 3:
        big = strict                            # ưu tiên các frame qua được phép thử chặt
    votes = {}
    for d in (big or [d for _, d in t["dets"]]):
        lab = classify(d, t["color"], t.get("core", False))
        if lab is not None:                     # frame càng gần (biển càng to) phiếu càng nặng
            weight = min(d["w"], d["h"]) ** 2
            if lab in (PROHIBIT, MANDATORY, WARNING, INFO):
                weight *= 0.2                   # nhãn chung chung chỉ thắng khi không có nhãn cụ thể
            votes[lab] = votes.get(lab, 0) + weight
    if not votes:
        return "Traffic sign"
    return max(votes, key=votes.get)

def select_tracks(per_frame, width, height=1080):
    tracks = [core_to_ring(t) for t in build_tracks(per_frame)]
    tracks = [trim_track(t) for t in merge_tracks(tracks)]
    tracks = [t for t in tracks if t is not None]
    keep = []
    for t in tracks:
        box = track_boxes(t)
        if max(max(b[2], b[3]) for b in box.values()) < MIN_SIGN_SIZE:
            continue
        first = [box[f] for f in sorted(box)[:5]]
        start_x = np.median([b[0] + b[2] / 2.0 for b in first])
        if start_x < CENTRE_MIN_X * width:      # bên trái đường: bỏ qua
            continue
        start_y = np.median([b[1] + b[3] / 2.0 for b in first])
        if start_y > TOP_MAX_Y * height:        # vật ở sát mặt đường (ô dù, áo mưa...): bỏ qua
            continue
        keep.append({"color": t["color"], "boxes": box, "label": track_label(t),
                     "start": min(box), "end": max(box), "dets": t["dets"],
                     "core": t.get("core", False)})
    # loại trùng: khung nhỏ nằm bên trong (vd. lõi xanh của biển có viền đỏ)
    # nằm trọn trong khung của track khác ở phần lớn các frame chung
    final = []
    for i, a in enumerate(keep):
        dup = False
        for j, b in enumerate(keep):
            if i == j:
                continue
            shared = [f for f in a["boxes"] if f in b["boxes"]]
            if not shared:
                continue
            inside = [overlap_inside(a["boxes"][f], b["boxes"][f]) > 0.7 and
                      b["boxes"][f][2] > 1.25 * a["boxes"][f][2] for f in shared]
            if sum(inside) >= 0.5 * len(shared):
                dup = True
                break
        if not dup:
            final.append(a)
    # loại các khung gần như trùng nhau (cùng một biển bị tìm hai lần): giữ track dài hơn
    final.sort(key=lambda t: -len(t["boxes"]))
    unique = []
    for a in final:
        same = False
        for b in unique:
            shared = [f for f in a["boxes"] if f in b["boxes"]]
            if shared and np.mean([iou(a["boxes"][f], b["boxes"][f]) > 0.5 for f in shared]) >= 0.5:
                same = True
                break
        if not same:
            unique.append(a)
    return sorted(unique, key=lambda t: t["start"])

# Bước 7 - Vẽ khung, nội dung biển, MSSV và ghi video đầu ra
def draw_ids(frame):
    (tw, th), base = cv2.getTextSize(ID_TEXT, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.rectangle(frame, (10, 10), (20 + tw, 20 + th + base), (0, 0, 0), -1)
    cv2.putText(frame, ID_TEXT, (15, 15 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                cv2.LINE_AA)


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

def draw_signs(frame, signs):
    """Vẽ khung các biển trong một frame và ghi nội dung phía trên (hoặc phía dưới) từng khung,
    tránh để chữ đè lên khung của biển khác (các biển thường gắn chồng nhau trên một cột)."""
    rects = []
    for (x, y, w, h), label in signs:
        pad = max(2, int(0.08 * max(w, h)))
        rects.append((x - pad, y - pad, x + w + pad, y + h + pad))
    for r in rects:
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 3)
    used = list(rects)
    for r, (_, label) in zip(rects, signs):
        scale = 0.6 if r[2] - r[0] < 70 else 0.8
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        tx = min(max(r[0], 0), frame.shape[1] - tw - 6)
        above = (tx, r[1] - th - base - 10, tx + tw + 6, r[1] - 2)
        below = (tx, r[3] + 2, tx + tw + 6, r[3] + th + base + 10)
        place = above
        if above[1] < 0 or any(overlaps(above, u) for u in used if u != r):
            if below[3] <= frame.shape[0] and not any(overlaps(below, u) for u in used if u != r):
                place = below
            elif above[1] < 0:
                place = below
        used.append(place)
        cv2.rectangle(frame, (place[0], place[1]), (place[2], place[3]), (0, 0, 0), -1)
        cv2.putText(frame, label, (place[0] + 3, place[3] - base - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 255, 255), 2, cv2.LINE_AA)

def process_video(path_in, path_out):
    cap = cv2.VideoCapture(path_in)
    if not cap.isOpened():
        print("Cannot open", path_in)
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(path_in, "->", path_out, "| size", (width, height), "| fps %.3f" % fps, "|", total, "frames")
    # lượt 1: tìm ứng viên ở mọi frame
    per_frame = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        per_frame[i] = detect_frame(frame)
        i += 1
        if i % 500 == 0:
            print("  analysed", i, "frames")
    cap.release()
    # nối theo thời gian, chọn ra các biển thật và nhận dạng nội dung
    tracks = select_tracks(per_frame, width, height)
    print("  traffic signs found:", len(tracks))
    for t in tracks:
        print("    %-22s %6.1fs - %6.1fs" % (t["label"], t["start"] / fps, t["end"] / fps))
    # lượt 2: vẽ khung và nội dung
    cap = cv2.VideoCapture(path_in)
    writer = cv2.VideoWriter(path_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        draw_signs(frame, [(t["boxes"][i], t["label"]) for t in tracks if i in t["boxes"]])
        draw_ids(frame)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
    return tracks

def main():
    inputs = sys.argv[1:] or ["video1.mp4", "video2.mp4"]
    for path in inputs:
        stem = os.path.splitext(os.path.basename(path))[0]
        out = "%s_%s.mp4" % (stem, ID_SUFFIX)
        process_video(path, out)

if __name__ == "__main__":
    main()