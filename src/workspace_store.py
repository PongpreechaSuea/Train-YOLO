"""Data & Infrastructure Layer: Filesystem I/O, CSV persistence, subprocesses, and YOLO inference."""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from boxes import read_boxes, render_boxes, write_boxes
from prepare import NAMES, ROOT, labels_for, read_classes
from spine_domain import (
    BASE_MODELS,
    POINTS_PER_VERTEBRA,
    VERTEBRA_NAMES,
    DatasetReadiness,
    DetectionItem,
    DetectionSummary,
    SpineValidationError,
    calculate_split_counts,
    parse_training_log,
    render_annotated_xray,
    summarize_detections,
    validate_identifier,
)

DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
WEIGHTS_DIR = ROOT / "weights"
JPEG_QUALITY = 95

RUN_PLOT_FILES: tuple[tuple[str, str], ...] = (
    ("results.png", "กราฟความผิดพลาดและความแม่น"),
    ("val_batch0_pred.jpg", "ตัวอย่างคำตอบของโมเดล"),
    ("confusion_matrix.png", "ตารางทายถูกทายผิด"),
    ("BoxPR_curve.png", "กราฟความแม่นเทียบกับการหาครบ"),
    ("PR_curve.png", "กราฟความแม่นเทียบกับการหาครบ"),
)


def read_points(path: Path) -> list[tuple[float, float]]:
    """Read BUU-LSPINE CSV -> normalized points (0-1): TL, TR, BL, BR per vertebra."""
    csv_path = Path(path)
    if not csv_path.exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if row][: len(NAMES) * 2]
    rows = rows[: (len(rows) // 2) * 2]
    return [(float(row[col]), float(row[col + 1])) for row in rows for col in (0, 2)]


def write_points(path: Path, points: Sequence[tuple[float, float]]) -> None:
    """Persist normalized points back to BUU-LSPINE CSV, creating .csv.bak on first edit."""
    if not points or len(points) % POINTS_PER_VERTEBRA:
        raise ValueError("ต้องคลิกให้ครบข้อละ 4 จุด")

    csv_path = Path(path)
    existing_rows: list[list[str]] = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as handle:
            existing_rows = [row for row in csv.reader(handle) if row]
        backup_path = csv_path.with_suffix(".csv.bak")
        if not backup_path.exists():
            shutil.copy(csv_path, backup_path)

    output_rows: list[list[str]] = []
    for row_idx in range(len(points) // 2):
        (x1, y1), (x2, y2) = points[2 * row_idx : 2 * row_idx + 2]
        flag = (
            existing_rows[row_idx][4]
            if row_idx < len(existing_rows) and len(existing_rows[row_idx]) > 4
            else "0"
        )
        output_rows.append([f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}", flag])

    output_rows.extend(existing_rows[len(NAMES) * 2 :])
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(output_rows)


def _resolve_within_root(relative_path: str) -> Path:
    candidate = (ROOT / relative_path).resolve()
    if not candidate.is_relative_to(ROOT.resolve()):
        raise SpineValidationError("ไม่อนุญาตให้เข้าถึงไฟล์นอกโฟลเดอร์โครงการ")
    return candidate


def folder_classes(folder: str | None) -> list[str]:
    return read_classes(_resolve_within_root(folder)) if folder else []


def read_annotation(folder: str, name: str) -> list:
    path = _resolve_within_root(folder) / name
    classes = folder_classes(folder)
    return read_boxes(path.with_suffix(".txt"), classes) if classes else read_points(path.with_suffix(".csv"))


def write_annotation(folder: str, name: str, points: Sequence) -> str:
    path = _resolve_within_root(folder) / name
    if folder_classes(folder):
        write_boxes(path.with_suffix(".txt"), points)
        return f"{len(points) // 2} กรอบ"
    write_points(path.with_suffix(".csv"), points)
    return f"{len(points) // POINTS_PER_VERTEBRA} ข้อ"


def list_raw_folders() -> list[str]:
    if not DATA_DIR.exists():
        return []
    found = {p.parent for p in DATA_DIR.rglob("*.jpg") if "images" not in p.parts}
    return sorted(str(p.relative_to(ROOT)) for p in found)


def list_folder_images(folder: str | None) -> list[str]:
    if not folder:
        return []
    folder_path = _resolve_within_root(folder)
    if not folder_path.is_dir():
        return []
    return sorted(p.name for p in folder_path.glob("*.jpg"))


def count_labelled_vertebrae(image_path: Path) -> int:
    """จำนวนข้อ (กระดูกสันหลัง) หรือจำนวนกรอบ (โหมดทั่วไป) ที่บันทึกแล้ว"""
    classes = read_classes(image_path.parent)
    try:
        if classes:
            return len(read_boxes(image_path.with_suffix(".txt"), classes)) // 2
        pts = read_points(image_path.with_suffix(".csv"))
    except (ValueError, IndexError, OSError):
        return 0
    return len(pts) // POINTS_PER_VERTEBRA


def is_labelled(image_path: Path) -> bool:
    return count_labelled_vertebrae(image_path) > 0


def get_folder_progress_counts(folder: str | None) -> tuple[int, int]:
    names = list_folder_images(folder)
    if not folder or not names:
        return 0, 0
    folder_path = _resolve_within_root(folder)
    done = sum(1 for name in names if is_labelled(folder_path / name))
    return done, len(names)


def list_image_choices(folder: str | None) -> list[tuple[str, str]]:
    """Return Gradio dropdown (display_label, filename) tuples showing per-file annotation state."""
    names = list_folder_images(folder)
    if not folder or not names:
        return []
    folder_path = _resolve_within_root(folder)
    choices: list[tuple[str, str]] = []
    classes = folder_classes(folder)
    for name in names:
        n_vert = count_labelled_vertebrae(folder_path / name)
        if classes and n_vert:
            label = f"✅ {name}  ({n_vert} กรอบ)"
        elif not classes and n_vert >= len(VERTEBRA_NAMES):
            label = f"✅ {name}  ({n_vert}/{len(VERTEBRA_NAMES)} ข้อ)"
        elif not classes and n_vert > 0:
            label = f"◑ {name}  ({n_vert}/{len(VERTEBRA_NAMES)} ข้อ)"
        else:
            label = f"⚪ {name}  (ยังไม่ได้ทำ)"
        choices.append((label, name))
    return choices


def pick_initial_image(folder: str | None) -> str | None:
    names = list_folder_images(folder)
    if not folder or not names:
        return None
    folder_path = _resolve_within_root(folder)
    unlabelled = [name for name in names if not is_labelled(folder_path / name)]
    return unlabelled[0] if unlabelled else names[0]


def find_next_unlabelled(folder: str | None, current_name: str | None) -> str | None:
    names = list_folder_images(folder)
    if not folder or not names:
        return None
    folder_path = _resolve_within_root(folder)
    start_idx = (names.index(current_name) + 1) if current_name in names else 0
    ordered = names[start_idx:] + names[:start_idx]
    for candidate in ordered:
        if not is_labelled(folder_path / candidate):
            return candidate
    return current_name if current_name in names else names[0]


def get_image_dimensions(folder: str, name: str) -> tuple[int, int]:
    image_path = _resolve_within_root(folder) / name
    with Image.open(image_path) as im:
        return im.width, im.height


def load_and_render_xray(
    folder: str,
    name: str,
    points: Sequence[tuple[float, float]],
) -> Image.Image:
    image_path = _resolve_within_root(folder) / name
    with Image.open(image_path) as src:
        rgb = src.convert("RGB")
    classes = folder_classes(folder)
    return render_boxes(rgb, points, classes) if classes else render_annotated_xray(rgb, points)


def import_images_to_raw(
    files: Sequence[str | Path] | None,
    target_subfolder: str | None,
    class_text: str | None = None,
) -> tuple[str, int, int]:
    classes = [c.strip() for c in (class_text or "").split(",") if c.strip()]
    if not files and not classes:
        raise SpineValidationError("กรุณาเลือกไฟล์รูปภาพอย่างน้อย 1 รูปก่อนกดเพิ่มรูป")
    clean_folder = validate_identifier(target_subfolder, "ชื่อโฟลเดอร์")
    dest = (DATA_DIR / "raw" / clean_folder).resolve()
    if not dest.is_relative_to(DATA_DIR.resolve()):
        raise SpineValidationError("ตำแหน่งโฟลเดอร์ปลายทางไม่ถูกต้อง")

    if classes:
        names_file = dest / "classes.txt"
        old = read_classes(dest) if names_file.is_file() else []
        if old and classes[: len(old)] != old:
            raise SpineValidationError(f"โฟลเดอร์นี้ใช้ชื่อ {', '.join(old)} อยู่ เพิ่มชื่อใหม่ได้แค่ต่อท้าย")
        if len(set(classes)) != len(classes):
            raise SpineValidationError("ชื่อสิ่งที่จะหาซ้ำกัน")
        if dest.is_dir() and any(dest.glob("*.csv")):
            raise SpineValidationError("โฟลเดอร์นี้เป็นงานกระดูกสันหลัง ใช้ชื่อโฟลเดอร์ใหม่")

    dest.mkdir(parents=True, exist_ok=True)
    if classes:
        (dest / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    added, skipped = 0, 0
    for raw_file in files or []:
        src_path = Path(raw_file)
        target = dest / f"{src_path.stem}.jpg"
        if target.exists():
            skipped += 1
            continue
        if src_path.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy(src_path, target)
        else:
            with Image.open(src_path) as im:
                im.convert("RGB").save(target, quality=JPEG_QUALITY)
        added += 1

    return str(dest.relative_to(ROOT)), added, skipped


def inspect_folder_readiness(
    folder: str | None,
    out_name: str | None,
    val_ratio: float,
    allow_overwrite: bool = False,
) -> DatasetReadiness:
    cleaned_out = (out_name or "").strip()
    if not folder:
        return DatasetReadiness(
            folder=None,
            out_name=cleaned_out,
            total_images=0,
            valid_pairs=0,
            skipped_images=0,
            train_count=0,
            val_count=0,
            target_exists=False,
            is_ready=False,
            reason="เลือกโฟลเดอร์รูปที่ Label แล้วก่อน",
        )

    try:
        valid_out = validate_identifier(cleaned_out, "ชื่อชุดข้อมูล")
    except SpineValidationError as err:
        return DatasetReadiness(
            folder=folder,
            out_name=cleaned_out,
            total_images=0,
            valid_pairs=0,
            skipped_images=0,
            train_count=0,
            val_count=0,
            target_exists=False,
            is_ready=False,
            reason=str(err),
        )

    raw_dir = _resolve_within_root(folder)
    jpg_files = sorted(raw_dir.glob("*.jpg")) if raw_dir.is_dir() else []
    valid_pairs = 0
    classes = read_classes(raw_dir)
    for img_path in jpg_files:
        try:
            labels_for(img_path, classes)
            valid_pairs += 1
        except (OSError, ValueError):
            continue

    skipped = len(jpg_files) - valid_pairs
    train_count, val_count = calculate_split_counts(valid_pairs, val_ratio)
    out_dir = (DATA_DIR / valid_out).resolve()
    target_exists = out_dir.exists()

    if valid_pairs < 2:
        return DatasetReadiness(
            folder=folder,
            out_name=valid_out,
            total_images=len(jpg_files),
            valid_pairs=valid_pairs,
            skipped_images=skipped,
            train_count=0,
            val_count=0,
            target_exists=target_exists,
            is_ready=False,
            reason=f"ต้อง Label แล้วอย่างน้อย 2 รูป (ปัจจุบันพร้อมใช้ {valid_pairs} รูป)",
        )

    if target_exists and not allow_overwrite:
        return DatasetReadiness(
            folder=folder,
            out_name=valid_out,
            total_images=len(jpg_files),
            valid_pairs=valid_pairs,
            skipped_images=skipped,
            train_count=train_count,
            val_count=val_count,
            target_exists=True,
            is_ready=False,
            reason=f"มีโฟลเดอร์ data/{valid_out} อยู่แล้ว เปลี่ยนชื่อใหม่ หรือติ๊กช่องสร้างทับด้านซ้าย",
        )

    return DatasetReadiness(
        folder=folder,
        out_name=valid_out,
        total_images=len(jpg_files),
        valid_pairs=valid_pairs,
        skipped_images=skipped,
        train_count=train_count,
        val_count=val_count,
        target_exists=target_exists,
        is_ready=True,
        reason="พร้อมสร้างชุดข้อมูล",
    )


def execute_prepare_dataset(
    folder: str | None,
    out_name: str | None,
    val_ratio: float,
    allow_overwrite: bool = False,
) -> tuple[bool, str]:
    if not folder:
        return False, "กรุณาเลือกโฟลเดอร์ต้นฉบับก่อน"
    try:
        valid_out = validate_identifier(out_name, "ชื่อชุดข้อมูล")
    except SpineValidationError as err:
        return False, str(err)

    raw_dir = _resolve_within_root(folder)
    out_dir = (DATA_DIR / valid_out).resolve()
    if not out_dir.is_relative_to(DATA_DIR.resolve()) or out_dir == DATA_DIR.resolve():
        return False, "ชื่อชุดข้อมูลปลายทางไม่ถูกต้อง"
    if valid_out == "raw" or raw_dir == out_dir or raw_dir.is_relative_to(out_dir):
        return False, "ห้ามตั้งชื่อชุดข้อมูลทับโฟลเดอร์ต้นฉบับ (raw)"

    if out_dir.exists() and allow_overwrite:
        shutil.rmtree(out_dir)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "src/prepare.py"),
            "--raw",
            str(raw_dir),
            "--out",
            str(out_dir),
            "--val-ratio",
            str(val_ratio),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output or "ดำเนินการเสร็จสิ้น"


def list_datasets() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted(str(p.relative_to(ROOT)) for p in DATA_DIR.glob("*/data.yaml"))


def list_trained_weights() -> list[str]:
    if not RUNS_DIR.exists():
        return []
    weights = list(RUNS_DIR.glob("*/weights/best.pt"))
    weights.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p.relative_to(ROOT)) for p in weights]


def list_model_choices() -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for trained_rel in list_trained_weights():
        choices.append((f"★ โมเดลที่เทรนแล้ว · {trained_rel}", trained_rel))
    for model_name in BASE_MODELS:
        is_cached = (WEIGHTS_DIR / model_name).is_file() or (ROOT / model_name).is_file()
        tag = "มีในเครื่อง" if is_cached else "ดาวน์โหลดอัตโนมัติ"
        choices.append((f"{model_name}  ({tag})", model_name))
    return choices


def list_sample_images() -> list[tuple[str, str]]:
    """List sample .jpg images in data/ so users can test inference in one click."""
    if not DATA_DIR.exists():
        return []
    samples: list[tuple[str, str]] = []
    for jpg in sorted(DATA_DIR.rglob("*.jpg"))[:60]:
        rel = str(jpg.relative_to(ROOT))
        samples.append((rel, rel))
    return samples


def list_run_plots(run_name: str | None) -> list[tuple[str, str]]:
    cleaned = (run_name or "").strip()
    if not cleaned or not RUNS_DIR.exists():
        return []
    candidates = sorted(
        [d for d in RUNS_DIR.iterdir() if d.is_dir() and d.name.startswith(cleaned)],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return []
    latest_dir = candidates[0]
    gallery_items: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for filename, caption in RUN_PLOT_FILES:
        file_path = latest_dir / filename
        if file_path.is_file() and file_path not in seen:
            seen.add(file_path)
            gallery_items.append((str(file_path), f"{latest_dir.name} · {caption}"))
    return gallery_items


class TrainingProcessManager:
    """Encapsulates background training subprocess lifecycle and log streaming safely."""

    def __init__(self, runs_dir: Path = RUNS_DIR) -> None:
        self._runs_dir = runs_dir
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_path = runs_dir / "ui_train.log"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(
        self,
        data_rel: str,
        model_choice: str,
        epochs: int,
        imgsz: int,
        batch: int,
        device: str,
        run_name: str,
    ) -> None:
        if self.is_running:
            raise SpineValidationError("กำลังเทรนอยู่ในขณะนี้ กรุณารอให้จบหรือกดปุ่มหยุดก่อน")
        if not data_rel or not model_choice:
            raise SpineValidationError("กรุณาเลือกชุดข้อมูลและโมเดลก่อนเริ่มเทรน")
        valid_run = validate_identifier(run_name, "ชื่อรอบการเทรน")

        data_path = _resolve_within_root(data_rel)
        weights_path = (
            _resolve_within_root(model_choice)
            if "/" in model_choice
            else (WEIGHTS_DIR / model_choice)
        )

        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "src/train.py"),
            "--data",
            str(data_path),
            "--weights",
            str(weights_path),
            "--epochs",
            str(max(1, int(epochs))),
            "--imgsz",
            str(max(32, int(imgsz))),
            "--batch",
            str(max(1, int(batch))),
            "--name",
            valid_run,
        ]
        if device and device != "auto":
            cmd.extend(["--device", device])

        self._runs_dir.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "wb") as log_handle:
            self._proc = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )

    def read_progress(self) -> tuple[bool, int | None, Any]:
        raw = (
            self._log_path.read_text(encoding="utf-8", errors="replace")
            if self._log_path.exists()
            else ""
        )
        progress = parse_training_log(raw)
        if self._proc is None:
            return True, None, progress
        retcode = self._proc.poll()
        return retcode is not None, retcode, progress

    def stop(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            return True
        return False


def run_yolo_inference(
    image: Image.Image | None,
    weights_rel: str | None,
    conf: float,
) -> tuple[Any, DetectionSummary]:
    if image is None:
        raise SpineValidationError("กรุณาอัปโหลดรูป หรือเลือกรูปตัวอย่างก่อนตรวจจับ")
    if not weights_rel:
        raise SpineValidationError("กรุณาเลือกโมเดลที่เทรนแล้ว (ต้องเทรนอย่างน้อย 1 รอบก่อน)")

    weights_path = _resolve_within_root(weights_rel)
    if not weights_path.is_file():
        raise SpineValidationError(f"ไม่พบไฟล์โมเดล {weights_rel}")

    from ultralytics import YOLO

    result = YOLO(str(weights_path)).predict(image, conf=float(conf), verbose=False)[0]
    plotted_rgb = result.plot()[..., ::-1]

    names_map = result.names or {idx: name for idx, name in enumerate(VERTEBRA_NAMES)}
    detections: list[DetectionItem] = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy_list = result.boxes.xyxy.cpu().tolist()
        conf_list = result.boxes.conf.cpu().tolist()
        cls_list = result.boxes.cls.cpu().tolist()
        for coords, score, cls_id in zip(xyxy_list, conf_list, cls_list):
            cls_int = int(cls_id)
            label = str(names_map.get(cls_int, f"class_{cls_int}"))
            detections.append(
                DetectionItem(
                    vertebra=label,
                    confidence=float(score),
                    x1=round(coords[0]),
                    y1=round(coords[1]),
                    x2=round(coords[2]),
                    y2=round(coords[3]),
                )
            )

    summary = summarize_detections(detections)
    model_names = [str(v) for v in names_map.values()]
    return plotted_rgb, replace(summary, model_names=tuple(model_names))
