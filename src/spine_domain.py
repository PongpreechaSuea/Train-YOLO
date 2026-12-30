"""Domain Layer: Pure business logic, constants, validation, and X-ray annotation rendering."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from prepare import NAMES

VERTEBRA_NAMES: tuple[str, ...] = tuple(NAMES)
CORNER_LABELS: tuple[str, ...] = ("บนซ้าย", "บนขวา", "ล่างซ้าย", "ล่างขวา")
CORNER_EDGES: tuple[str, ...] = ("ขอบบน (เส้นแดง)", "ขอบบน (เส้นแดง)", "ขอบล่าง (เส้นฟ้า)", "ขอบล่าง (เส้นฟ้า)")
POINTS_PER_VERTEBRA = 4
MAX_POINTS = len(VERTEBRA_NAMES) * POINTS_PER_VERTEBRA
COORD_TOLERANCE = 1e-5

MODEL_FAMILIES: tuple[str, ...] = ("yolo26", "yolov10")
MODEL_SIZES: tuple[str, ...] = ("n", "s", "m", "l", "x")
BASE_MODELS: list[str] = [f"{family}{size}.pt" for family in MODEL_FAMILIES for size in MODEL_SIZES]

SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]+$")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
EPOCH_PROGRESS_RE = re.compile(r"^\s*(\d+)/(\d+)\s+\S+G?\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)")

# Radiograph high-contrast annotation palette (RGB)
COLOR_SUPERIOR_EDGE = (251, 113, 133)   # Rose-400 (ขอบบน)
COLOR_INFERIOR_EDGE = (56, 189, 248)    # Sky-400 (ขอบล่าง)
COLOR_BBOX_COMPLETE = (52, 211, 153)    # Emerald-400 (กรอบ YOLO)
COLOR_POINT_FILL = (250, 204, 21)       # Yellow-400
COLOR_POINT_ACTIVE = (45, 212, 191)     # Teal-400
COLOR_POINT_RING = (15, 23, 42)         # Slate-900
COLOR_BADGE_BG = (15, 23, 42)           # Slate-900
COLOR_BADGE_TEXT = (248, 250, 252)      # Slate-50


class SpineValidationError(ValueError):
    """Domain validation error with user-facing Thai message."""


@dataclass(frozen=True)
class AnnotationStatus:
    total_points: int
    completed_vertebrae: int
    active_vertebra_index: int | None
    active_vertebra_name: str | None
    active_corner_index: int | None
    active_corner_label: str | None
    active_edge_label: str | None
    is_dirty: bool
    has_saved: bool
    can_save: bool
    is_complete: bool
    state_code: str  # "empty" | "saved" | "dirty"
    state_text: str
    headline: str


@dataclass(frozen=True)
class DatasetReadiness:
    folder: str | None
    out_name: str
    total_images: int
    valid_pairs: int
    skipped_images: int
    train_count: int
    val_count: int
    target_exists: bool
    is_ready: bool
    reason: str


@dataclass(frozen=True)
class TrainingProgress:
    current_epoch: int | None
    total_epochs: int | None
    percent: int
    loss_summary: str | None
    tail_text: str


@dataclass(frozen=True)
class DetectionItem:
    vertebra: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class DetectionSummary:
    items: tuple[DetectionItem, ...]
    found_names: tuple[str, ...]
    missing_names: tuple[str, ...]
    duplicate_names: tuple[str, ...]
    is_complete_set: bool
    table_rows: list[list[str]]
    model_names: tuple[str, ...] = ()


def validate_identifier(value: str | None, label: str = "ชื่อ") -> str:
    cleaned = (value or "").strip()
    if not cleaned or not SAFE_IDENTIFIER_RE.fullmatch(cleaned):
        raise SpineValidationError(f"{label}ต้องประกอบด้วยตัวอักษรภาษาอังกฤษ ตัวเลข ขีดกลาง (-) หรือขีดล่าง (_) เท่านั้น")
    return cleaned


def points_differ(
    current: Sequence[tuple[float, float]],
    saved: Sequence[tuple[float, float]],
) -> bool:
    if len(current) != len(saved):
        return True
    return any(
        abs(u - v) > COORD_TOLERANCE
        for pt_a, pt_b in zip(current, saved)
        for u, v in zip(pt_a, pt_b)
    )


def apply_gesture(
    points: Sequence[tuple],
    gesture: dict,
    box_mode: bool,
    class_index: int = 0,
    max_points: int = MAX_POINTS,
) -> list[tuple]:
    """คลิก = เพิ่มจุด · ลากจุดเดิม = ย้าย · ลากที่ว่าง (โหมดกรอบ) = ตีกรอบ  พิกัด 0-1"""
    updated = list(points or [])
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(gesture[k]))) for k in ("x0", "y0", "x1", "y1"))
    if gesture.get("moved"):
        near = [
            (abs(p[0] - x0) + abs(p[1] - y0), i)
            for i, p in enumerate(updated)
            if abs(p[0] - x0) <= gesture["tx"] and abs(p[1] - y0) <= gesture["ty"]
        ]
        if near:
            i = min(near)[1]
            updated[i] = (x1, y1, *updated[i][2:])
            return updated
        if box_mode and len(updated) % 2 == 0:
            return updated + [(x0, y0, class_index), (x1, y1, class_index)]
    if box_mode:
        cls = updated[-1][2] if len(updated) % 2 else class_index
        return updated + [(x1, y1, cls)]
    return updated + [(x1, y1)] if len(updated) < max_points else updated


def evaluate_annotation(
    points: Sequence[tuple[float, float]],
    saved_points: Sequence[tuple[float, float]],
) -> AnnotationStatus:
    count = len(points)
    completed = count // POINTS_PER_VERTEBRA
    is_complete = count >= MAX_POINTS
    is_dirty = points_differ(points, saved_points)
    has_saved = bool(saved_points)
    can_save = count > 0 and (count % POINTS_PER_VERTEBRA == 0)

    if is_dirty:
        state_code, state_text = "dirty", "มีการแก้ไข (ยังไม่บันทึก)"
    elif has_saved:
        state_code, state_text = "saved", "บันทึกแล้ว"
    else:
        state_code, state_text = "empty", "ยังไม่ได้ทำ"

    if is_complete:
        return AnnotationStatus(
            total_points=count,
            completed_vertebrae=len(VERTEBRA_NAMES),
            active_vertebra_index=None,
            active_vertebra_name=None,
            active_corner_index=None,
            active_corner_label=None,
            active_edge_label=None,
            is_dirty=is_dirty,
            has_saved=has_saved,
            can_save=can_save,
            is_complete=True,
            state_code=state_code,
            state_text=state_text,
            headline="ครบทั้ง 5 ข้อ (L1–L5) แล้ว พร้อมบันทึก",
        )

    v_idx = count // POINTS_PER_VERTEBRA
    c_idx = count % POINTS_PER_VERTEBRA
    v_name = VERTEBRA_NAMES[v_idx]
    c_label = CORNER_LABELS[c_idx]
    edge_label = CORNER_EDGES[c_idx]

    return AnnotationStatus(
        total_points=count,
        completed_vertebrae=completed,
        active_vertebra_index=v_idx,
        active_vertebra_name=v_name,
        active_corner_index=c_idx,
        active_corner_label=c_label,
        active_edge_label=edge_label,
        is_dirty=is_dirty,
        has_saved=has_saved,
        can_save=can_save,
        is_complete=False,
        state_code=state_code,
        state_text=state_text,
        headline=f"คลิกจุดถัดไป: {v_name} · {c_label}",
    )


def render_annotated_xray(
    base_image: Image.Image,
    points: Sequence[tuple[float, float]],
) -> Image.Image:
    """Render high-contrast vertebra endplates, YOLO bounding boxes, and readable pill badges."""
    canvas = base_image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    short_side = min(canvas.width, canvas.height)
    radius = max(4, round(short_side / 130))
    line_width = max(2, round(short_side / 210))
    box_width = max(2, round(short_side / 260))
    font_size = max(13, round(short_side / 34))
    font = ImageFont.load_default(size=font_size)

    pixel_points = [(x * canvas.width, y * canvas.height) for x, y in points]
    active_group_start = (len(pixel_points) // POINTS_PER_VERTEBRA) * POINTS_PER_VERTEBRA

    for start in range(0, len(pixel_points), POINTS_PER_VERTEBRA):
        quad = pixel_points[start : start + POINTS_PER_VERTEBRA]
        vertebra_label = VERTEBRA_NAMES[start // POINTS_PER_VERTEBRA]
        is_complete_quad = len(quad) == POINTS_PER_VERTEBRA

        if len(quad) >= 2:
            draw.line(quad[:2], fill=COLOR_SUPERIOR_EDGE, width=line_width)
        if len(quad) == POINTS_PER_VERTEBRA:
            draw.line(quad[2:4], fill=COLOR_INFERIOR_EDGE, width=line_width)
            xs, ys = zip(*quad)
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            draw.rectangle(bbox, outline=COLOR_BBOX_COMPLETE, width=box_width)
            mid_y = (bbox[1] + bbox[3]) / 2 - font_size / 2
            right_x = bbox[2] + radius + 8
            badge_anchor = (
                (right_x, mid_y)
                if right_x + font_size * 3.5 < canvas.width
                else (max(6.0, bbox[0] - font_size * 3.2), mid_y)
            )
        else:
            xs, ys = zip(*quad)
            right_x = max(xs) + radius + 8
            mid_y = sum(ys) / len(ys) - font_size / 2
            badge_anchor = (
                (right_x, max(6.0, mid_y))
                if right_x + font_size * 4.5 < canvas.width
                else (max(6.0, min(xs)), max(6.0, min(ys) - font_size - 10))
            )

        _draw_label_pill(
            draw=draw,
            position=badge_anchor,
            text=vertebra_label if is_complete_quad else f"{vertebra_label} ({len(quad)}/4)",
            font=font,
            border_color=COLOR_BBOX_COMPLETE if is_complete_quad else COLOR_POINT_ACTIVE,
        )

    for idx, (px, py) in enumerate(pixel_points):
        is_active_quad = idx >= active_group_start
        fill = COLOR_POINT_ACTIVE if is_active_quad else COLOR_POINT_FILL
        outer = radius + 2
        draw.ellipse([px - outer, py - outer, px + outer, py + outer], fill=COLOR_POINT_RING)
        draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=fill)

    return canvas


def _draw_label_pill(
    draw: ImageDraw.ImageDraw,
    position: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    border_color: tuple[int, int, int],
) -> None:
    x, y = position
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    pad_x, pad_y = 6, 3
    pill_box = [left - pad_x, top - pad_y, right + pad_x, bottom + pad_y]
    draw.rounded_rectangle(pill_box, radius=5, fill=COLOR_BADGE_BG, outline=border_color, width=2)
    draw.text((x, y), text, fill=COLOR_BADGE_TEXT, font=font)


def calculate_split_counts(valid_pairs: int, val_ratio: float) -> tuple[int, int]:
    if valid_pairs < 2:
        return 0, 0
    val_count = max(1, round(valid_pairs * val_ratio))
    val_count = min(val_count, valid_pairs - 1)
    return valid_pairs - val_count, val_count


def parse_training_log(raw_text: str, max_lines: int = 32) -> TrainingProgress:
    clean = ANSI_ESCAPE_RE.sub("", raw_text or "")
    lines = clean.splitlines()
    tail = "\n".join(lines[-max_lines:])

    current_epoch: int | None = None
    total_epochs: int | None = None
    loss_summary: str | None = None

    for line in reversed(lines):
        match = EPOCH_PROGRESS_RE.match(line)
        if match:
            current_epoch = int(match.group(1))
            total_epochs = int(match.group(2))
            box_loss, cls_loss, dfl_loss = match.group(3), match.group(4), match.group(5)
            loss_summary = f"box {box_loss} · cls {cls_loss} · dfl {dfl_loss}"
            break

    percent = 0
    if current_epoch and total_epochs and total_epochs > 0:
        percent = min(100, max(1, round((current_epoch / total_epochs) * 100)))

    return TrainingProgress(
        current_epoch=current_epoch,
        total_epochs=total_epochs,
        percent=percent,
        loss_summary=loss_summary,
        tail_text=tail,
    )


def summarize_detections(items: Sequence[DetectionItem]) -> DetectionSummary:
    sorted_items = tuple(sorted(items, key=lambda item: item.y1))
    counts: dict[str, int] = {name: 0 for name in VERTEBRA_NAMES}
    for item in sorted_items:
        counts[item.vertebra] = counts.get(item.vertebra, 0) + 1

    found = tuple(name for name in VERTEBRA_NAMES if counts.get(name, 0) >= 1)
    missing = tuple(name for name in VERTEBRA_NAMES if counts.get(name, 0) == 0)
    duplicates = tuple(name for name in VERTEBRA_NAMES if counts.get(name, 0) > 1)
    is_complete_set = len(found) == len(VERTEBRA_NAMES) and not duplicates

    rows: list[list[str]] = []
    for idx, item in enumerate(sorted_items, start=1):
        width = max(0, item.x2 - item.x1)
        height = max(0, item.y2 - item.y1)
        rows.append([
            str(idx),
            item.vertebra,
            f"{item.confidence * 100:.1f}%",
            f"({item.x1}, {item.y1}) – ({item.x2}, {item.y2})",
            f"{width} × {height} px",
        ])

    return DetectionSummary(
        items=sorted_items,
        found_names=found,
        missing_names=missing,
        duplicate_names=duplicates,
        is_complete_set=is_complete_set,
        table_rows=rows,
    )
