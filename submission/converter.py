"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
# Probe trên endpoint của nhóm: norm1000/xyxy mean IoU 0.5617, các giả thuyết khác <= 0.0685.
INFERRED_SCALE = "norm1000"  # "norm1000" | "relative01" | "absolute_pixels"
INFERRED_ORDER = "xyxy"  # "xyxy" | "yxyx"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise NotImplementedError("Chưa điền INFERRED_SCALE / INFERRED_ORDER từ convention_probe.json")
    a, b, c, d = map(float, raw_box)
    # Đổi thứ tự trục về x1, y1, x2, y2
    x1, y1, x2, y2 = (a, b, c, d) if INFERRED_ORDER == "xyxy" else (b, a, d, c)
    # Đổi thang đo về 0–1000
    if INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    elif INFERRED_SCALE == "absolute_pixels":
        x1, x2 = x1 / img_w * 1000, x2 / img_w * 1000
        y1, y2 = y1 / img_h * 1000, y2 / img_h * 1000
    # Sắp xếp góc đảo + clip vào [0, 1000]
    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))

    def clip(v):
        return round(min(1000.0, max(0.0, v)), 1)

    return [clip(xmin), clip(ymin), clip(xmax), clip(ymax)]
