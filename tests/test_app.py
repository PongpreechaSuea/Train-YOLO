"""Unit and integration tests for domain logic, workspace persistence, and UI builders."""
from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app import (
    build,
    on_clear_points,
    on_undo_point,
    read_points,
    write_points,
)
from prepare import to_labels
from spine_domain import (
    DetectionItem,
    SpineValidationError,
    calculate_split_counts,
    evaluate_annotation,
    parse_training_log,
    render_annotated_xray,
    summarize_detections,
    validate_identifier,
)
from ui_components import (
    create_clinical_theme,
    render_dataset_readiness_card,
    render_detection_summary_card,
    render_training_monitor_card,
    render_viewport_header,
)
from workspace_store import execute_prepare_dataset, inspect_folder_readiness


def test_csv_read_write_and_backup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "a.csv"
        original = (
            "".join(f"0.1,0.{i},0.5,0.{i},{i}\n" for i in range(1, 10))
            + "0.1,0.9,0.5,0.9,1\n0.2,0.95,0.6,0.95,7\n"
        )
        csv_path.write_text(original, encoding="utf-8")
        points = read_points(csv_path)
        assert len(points) == 20

        write_points(csv_path, points)
        rows = csv_path.read_text(encoding="utf-8").splitlines()
        assert len(rows) == 11
        assert rows[0].endswith(",1")
        assert rows[-1] == "0.2,0.95,0.6,0.95,7"
        assert csv_path.with_suffix(".csv.bak").read_text(encoding="utf-8") == original
        assert len(to_labels(csv_path).splitlines()) == 5

        try:
            write_points(csv_path, points[:3])
            raise AssertionError("ต้องไม่รับจุดไม่ครบข้อละ 4 จุด")
        except ValueError:
            pass


def test_domain_annotation_states_and_rendering() -> None:
    empty = evaluate_annotation([], [])
    assert empty.state_code == "empty"
    assert not empty.can_save
    assert empty.active_vertebra_name == "L1"
    assert empty.active_corner_label == "บนซ้าย"

    partial = evaluate_annotation([(0.2, 0.1), (0.6, 0.1)], [])
    assert partial.state_code == "dirty"
    assert not partial.can_save
    assert partial.active_vertebra_name == "L1"
    assert partial.active_corner_label == "ล่างซ้าย"

    one_vert = [(0.2, 0.1), (0.6, 0.1), (0.2, 0.2), (0.6, 0.2)]
    saved_one = evaluate_annotation(one_vert, one_vert)
    assert saved_one.state_code == "saved"
    assert saved_one.can_save
    assert saved_one.completed_vertebrae == 1
    assert saved_one.active_vertebra_name == "L2"

    full_pts = [(0.2, 0.1 + 0.03 * i) for i in range(20)]
    complete = evaluate_annotation([(x, y) for i, (x, y) in enumerate([(0.2, 0.1)] * 20)], [(0.2, 0.1)] * 20)
    assert complete.is_complete
    assert complete.completed_vertebrae == 5
    assert complete.active_vertebra_name is None
    assert len(full_pts) == 20

    base = Image.new("L", (480, 640), color=30)
    rendered = render_annotated_xray(base, one_vert + [(0.25, 0.35)])
    assert rendered.mode == "RGB"
    assert rendered.size == (480, 640)


def test_identifier_validation_and_split_math() -> None:
    assert validate_identifier("dataset_LA-01") == "dataset_LA-01"
    for bad in ("", "   ", "../outside", "a/b", "ชื่อไทย", "a b"):
        try:
            validate_identifier(bad)
            raise AssertionError(f"ต้องปฏิเสธชื่อที่ไม่ปลอดภัย: {bad!r}")
        except SpineValidationError:
            pass

    assert calculate_split_counts(0, 0.2) == (0, 0)
    assert calculate_split_counts(1, 0.2) == (0, 0)
    assert calculate_split_counts(2, 0.2) == (1, 1)
    assert calculate_split_counts(10, 0.2) == (8, 2)


def test_training_log_parser_and_detection_summary() -> None:
    raw_log = "\x1b[32mStarting...\x1b[0m\n      7/20      2.14G      1.234      0.876      1.012         16        736\n"
    parsed = parse_training_log(raw_log)
    assert parsed.current_epoch == 7
    assert parsed.total_epochs == 20
    assert parsed.percent == 35
    assert parsed.loss_summary == "box 1.234 · cls 0.876 · dfl 1.012"
    assert "\x1b" not in parsed.tail_text

    items = [
        DetectionItem("L2", 0.88, 100, 180, 220, 250),
        DetectionItem("L1", 0.94, 100, 80, 220, 150),
        DetectionItem("L2", 0.51, 105, 185, 215, 248),
    ]
    summary = summarize_detections(items)
    assert not summary.is_complete_set
    assert summary.table_rows[0][1] == "L1"  # Sorted top-to-bottom by y1
    assert "L3" in summary.missing_names
    assert summary.duplicate_names == ("L2",)

    complete_items = [
        DetectionItem(f"L{idx}", 0.9, 100, idx * 90, 220, idx * 90 + 60)
        for idx in range(1, 6)
    ]
    full_summary = summarize_detections(complete_items)
    assert full_summary.is_complete_set
    assert not full_summary.missing_names
    assert not full_summary.duplicate_names


def test_presenters_escape_untrusted_html_and_build_blocks() -> None:
    status = evaluate_annotation([], [])
    header_html = render_viewport_header("data/raw", "<script>alert(1)</script>.jpg", status)
    assert "<script>" not in header_html
    assert "&lt;script&gt;" in header_html

    monitor_html = render_training_monitor_card("idle", "<img onerror=1>")
    assert "<img onerror=1>" not in monitor_html

    readiness = inspect_folder_readiness(None, "dataset_new", 0.2)
    assert not readiness.is_ready
    assert "ยังไม่พร้อมสร้าง" in render_dataset_readiness_card(readiness)
    assert "รอตรวจจับ" in render_detection_summary_card(None)

    ok, msg = execute_prepare_dataset("data/raw", "raw", 0.2, allow_overwrite=True)
    assert not ok and "raw" in msg

    undone, _, _, _ = on_undo_point(None, None, [(0.1, 0.1), (0.2, 0.2)])
    assert len(undone) == 1
    cleared, _, _, _ = on_clear_points(None, None)
    assert cleared == []

    theme_css = create_clinical_theme()._get_theme_css()
    assert "--primary-600" in theme_css

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        demo = build()
        config = demo.get_config_file()
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert not user_warnings, f"Unexpected Gradio UserWarnings: {user_warnings}"
    assert len(config["components"]) > 40


def test_drag_gestures() -> None:
    from spine_domain import apply_gesture

    def g(x0, y0, x1, y1, moved=True):
        return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "moved": moved, "tx": 0.02, "ty": 0.02}

    box = apply_gesture([], g(0.1, 0.1, 0.5, 0.5), True, 1)
    assert box == [(0.1, 0.1, 1), (0.5, 0.5, 1)]
    assert apply_gesture(box, g(0.51, 0.5, 0.7, 0.8), True)[1] == (0.7, 0.8, 1)  # ย้ายมุมเดิม
    assert len(apply_gesture(box, g(0.6, 0.6, 0.6, 0.6, False), True)) == 3
    one = apply_gesture([], g(0.2, 0.2, 0.2, 0.2, False), False)
    assert apply_gesture(one, g(0.2, 0.2, 0.3, 1.5), False) == [(0.3, 1.0)]
    full = [(0.5, 0.5)] * 20
    assert apply_gesture(full, g(0.1, 0.1, 0.1, 0.1, False), False) == full


def test_general_box_mode() -> None:
    from boxes import read_boxes, render_boxes, write_boxes
    from prepare import prepare, read_classes

    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp) / "raw", Path(tmp) / "out"
        raw.mkdir()
        assert read_classes(raw) == ["object"]  # ค่าเริ่มต้น = ทั่วไป
        classes = ["แมว", "หมา"]
        (raw / "classes.txt").write_text("แมว\nหมา\n", encoding="utf-8")
        points = [(0.5, 0.6, 1), (0.1, 0.2, 1)]  # คลิกมุมล่างขวาก่อนก็ได้
        for i in range(3):
            Image.new("RGB", (64, 64)).save(raw / f"{i}.jpg")
        for i in range(2):
            write_boxes(raw / f"{i}.txt", points)
        assert (raw / "0.txt").read_text() == "1 0.300000 0.400000 0.400000 0.400000\n"
        assert len(read_boxes(raw / "0.txt", classes)) == 2
        assert render_boxes(Image.new("RGB", (64, 64)), points, classes).size == (64, 64)
        for bad in (points[:1], [(0.1, 0.1, 0), (0.1, 0.5, 0)]):
            try:
                write_boxes(raw / "2.txt", bad)
                raise AssertionError("ต้องไม่รับกรอบไม่ครบหรือไม่มีขนาด")
            except ValueError:
                pass
        prepare(raw, out)
        assert 'names: ["แมว", "หมา"]' in (out / "data.yaml").read_text(encoding="utf-8")
        assert len(list(out.glob("labels/*/*.txt"))) == 2  # รูปที่ไม่มี label ถูกข้าม


if __name__ == "__main__":
    test_csv_read_write_and_backup()
    test_domain_annotation_states_and_rendering()
    test_identifier_validation_and_split_math()
    test_training_log_parser_and_detection_summary()
    test_presenters_escape_untrusted_html_and_build_blocks()
    test_general_box_mode()
    test_drag_gestures()
    print("OK")
