"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = (float(v) for v in box)
    sx, sy = img_w / 1000.0, img_h / 1000.0

    def clip(v: float, hi: int) -> int:
        return int(min(max(round(v), 0), hi))

    return [clip(xmin * sx, img_w), clip(ymin * sy, img_h), clip(xmax * sx, img_w), clip(ymax * sy, img_h)]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, box_px, text: str, color, font, img_h: int, top_reserved: int) -> None:
    """Nhãn chữ trắng trên nền màu box. Ưu tiên đặt ngay trên box; nếu đè vùng caption
    (top_reserved px đầu ảnh) thì đặt ngay dưới box; không đủ chỗ thì đặt bên trong box."""
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    pad = max(2, th // 4)
    lh = th + 2 * pad
    x0, y0, _, y1 = box_px
    if y0 - lh >= top_reserved:
        y = y0 - lh
    elif y1 + lh <= img_h:
        y = y1
    else:
        y = max(y0, top_reserved)
    draw.rectangle([x0, y, x0 + tw + 2 * pad, y + lh], fill=color)
    draw.text((x0 + pad - l, y + pad - t), text, fill=(255, 255, 255), font=font)


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    width = max(3, round(min(w, h) / 200))
    font = _font(max(12, round(min(w, h) / 35)))

    cap_h = 0
    if caption:
        l, t, r, b = draw.textbbox((0, 0), caption, font=font)
        pad = max(3, (b - t) // 3)
        cap_h = b - t + 2 * pad

    # Vẽ gold trước, pred sau để pred nằm trên khi hai box chồng nhau.
    for box, color, name in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        px = norm1000_to_pixels(box, w, h)
        draw.rectangle(px, outline=color, width=width)
        _label(draw, px, name, color, font, h, cap_h)

    if caption:  # vẽ sau cùng để caption luôn đọc được
        draw.rectangle([0, 0, r - l + 2 * pad, cap_h], fill=(0, 0, 0))
        draw.text((pad - l, pad - t), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path
