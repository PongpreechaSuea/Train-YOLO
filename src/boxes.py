"""โหมดทั่วไป: ตีกรอบวัตถุอะไรก็ได้ (คลิก 2 มุม) บันทึกเป็น YOLO .txt ข้างรูป

จุดเก็บเป็น (x, y, class) พิกัด 0-1 สองจุดติดกันคือ 1 กรอบ
"""
import html
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from prepare import yolo_rows

COLORS = [(52, 211, 153), (251, 113, 133), (56, 189, 248), (250, 204, 21), (192, 132, 252), (251, 146, 60)]


# ฟอนต์ในตัวของ PIL ไม่มีภาษาไทย
THAI_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
)


def _font(size):
    for path in THAI_FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def read_boxes(txt_path, classes):
    path = Path(txt_path)
    if not path.exists():
        return []
    points = []
    for cls, x, y, w, h in yolo_rows(path, len(classes)):
        points += [(x - w / 2, y - h / 2, cls), (x + w / 2, y + h / 2, cls)]
    return points


def write_boxes(txt_path, points):
    if not points or len(points) % 2:
        raise ValueError("ต้องคลิกให้ครบกรอบละ 2 มุม")
    lines = []
    for (x1, y1, cls), (x2, y2, _) in zip(points[::2], points[1::2]):
        w, h = abs(x2 - x1), abs(y2 - y1)
        if not w or not h:
            raise ValueError("มีกรอบที่ไม่มีขนาด ลบแล้วคลิกใหม่")
        lines.append(f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}\n")
    path = Path(txt_path)
    backup = path.with_suffix(".txt.bak")
    if path.exists() and not backup.exists():
        shutil.copy(path, backup)
    path.write_text("".join(lines), encoding="utf-8")


def render_boxes(image, points, classes):
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    r = max(4, min(canvas.size) // 130)
    font = _font(max(13, min(canvas.size) // 34))
    px = [(x * canvas.width, y * canvas.height, c) for x, y, c in points]
    for (x1, y1, c), (x2, y2, _) in zip(px[::2], px[1::2]):
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        color = COLORS[c % len(COLORS)]
        draw.rectangle(box, outline=color, width=max(2, r // 2))
        draw.text((box[0] + 4, box[1] + 2), classes[c], fill=color, font=font)
    for x, y, c in px:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[c % len(COLORS)])
    return canvas


def box_guide(points, classes):
    counts = [sum(1 for p in points[1::2] if p[2] == i) for i in range(len(classes))]
    summary = " · ".join(f"{html.escape(n)}: {c}" for n, c in zip(classes, counts))
    step = "คลิกมุมตรงข้ามเพื่อปิดกรอบ" if len(points) % 2 else "เลือกชนิดด้านบน แล้วลากคลุมวัตถุ (หรือคลิก 2 มุม)"
    return (
        f'<div class="sp-card" role="status" aria-live="polite">'
        f'<p class="sp-guide-title">{step}</p>'
        f'<p class="sp-guide-sub">ตีแล้ว {len(points) // 2} กรอบ · {summary}</p></div>'
    )
