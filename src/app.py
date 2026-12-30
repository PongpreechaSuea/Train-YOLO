"""Interface Layer: Local Gradio web workstation for labeling, dataset prep, training, and inference."""
from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Sequence

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # ภาพผู้ป่วย: ไม่ส่งสถิติออกนอกเครื่อง
import gradio as gr
from PIL import Image

from boxes import box_guide
from prepare import ROOT
from spine_domain import (
    BASE_MODELS,
    POINTS_PER_VERTEBRA,
    SpineValidationError,
    apply_gesture,
    evaluate_annotation,
)
from ui_components import (
    CLINICAL_CSS,
    KEYBOARD_HEAD,
    create_clinical_theme,
    render_dataset_readiness_card,
    render_detection_summary_card,
    render_folder_progress,
    render_topbar,
    render_training_monitor_card,
    render_viewport_header,
)
from workspace_store import (
    DATA_DIR,
    RUNS_DIR,
    TrainingProcessManager,
    execute_prepare_dataset,
    find_next_unlabelled,
    folder_classes,
    get_folder_progress_counts,
    import_images_to_raw,
    inspect_folder_readiness,
    list_datasets,
    list_folder_images,
    list_image_choices,
    list_model_choices,
    list_raw_folders,
    list_run_plots,
    list_sample_images,
    list_trained_weights,
    load_and_render_xray,
    pick_initial_image,
    read_annotation,
    read_points,
    run_yolo_inference,
    write_annotation,
    write_points,
)

__all__ = ["build", "read_points", "write_points"]

TRAINING_MANAGER = TrainingProcessManager()
CLINICAL_THEME = create_clinical_theme()
DEFAULT_MODEL = "yolo26n.pt" if (ROOT / "weights/yolo26n.pt").is_file() else "yolo26m.pt"
DEFAULT_DEVICE = "mps" if sys.platform == "darwin" else "auto"
DETECTION_HEADERS = ["ลำดับ", "สิ่งที่พบ", "ความมั่นใจ", "ตำแหน่งบนภาพ", "ขนาด"]


def _build_topbar_html() -> str:
    return render_topbar()


def _read_saved_safely(folder: str | None, name: str | None, warn_on_corrupt: bool = False) -> list[tuple[float, float]]:
    if not folder or not name:
        return []
    try:
        return read_annotation(folder, name)
    except (ValueError, IndexError, OSError):
        if warn_on_corrupt:
            gr.Warning("อ่านผลเดิมของรูปนี้ไม่ได้ ถ้าบันทึกใหม่ ของเดิมจะถูกสำรองไว้")
        return []


def _render_canvas_bundle(
    folder: str | None,
    name: str | None,
    points: Sequence[tuple[float, float]],
) -> tuple[Image.Image | None, str, str]:
    if not folder or not name:
        empty_status = evaluate_annotation([], [])
        return (
            None,
            render_viewport_header(folder, None, empty_status),
            "",
        )
    saved = _read_saved_safely(folder, name, warn_on_corrupt=False)
    status = evaluate_annotation(points, saved)
    rendered = load_and_render_xray(folder, name, points)
    classes = folder_classes(folder)
    return (
        rendered,
        render_viewport_header(folder, name, status, box_mode=bool(classes)),
        box_guide(points, classes) if classes else "",
    )


def _load_folder_bundle(folder: str | None):
    choices = list_image_choices(folder)
    first_name = pick_initial_image(folder)
    done, total = get_folder_progress_counts(folder)
    progress_html = render_folder_progress(done, total)
    pts = _read_saved_safely(folder, first_name, warn_on_corrupt=True)
    canvas_img, header_html, stepper_html = _render_canvas_bundle(folder, first_name, pts)
    return (
        gr.Dropdown(choices=choices, value=first_name),
        progress_html,
        pts,
        canvas_img,
        header_html,
        stepper_html,
    )


def on_open_image(folder: str | None, name: str | None):
    pts = _read_saved_safely(folder, name, warn_on_corrupt=True)
    canvas_img, header_html, stepper_html = _render_canvas_bundle(folder, name, pts)
    return pts, canvas_img, header_html, stepper_html


def on_gesture(
    folder: str | None,
    name: str | None,
    points: list[tuple],
    class_name: str | None,
    gesture_json: str,
):
    updated = list(points or [])
    if folder and name and gesture_json:
        classes = folder_classes(folder)
        cls = classes.index(class_name) if class_name in classes else 0
        updated = apply_gesture(updated, json.loads(gesture_json), bool(classes), cls)
    canvas_img, header_html, stepper_html = _render_canvas_bundle(folder, name, updated)
    return updated, canvas_img, header_html, stepper_html


def on_undo_point(folder: str | None, name: str | None, points: list[tuple[float, float]]):
    updated = list(points or [])[:-1]
    canvas_img, header_html, stepper_html = _render_canvas_bundle(folder, name, updated)
    return updated, canvas_img, header_html, stepper_html


def on_clear_points(folder: str | None, name: str | None):
    canvas_img, header_html, stepper_html = _render_canvas_bundle(folder, name, [])
    return [], canvas_img, header_html, stepper_html


def on_navigate(folder: str | None, current_name: str | None, step: int):
    names = list_folder_images(folder)
    if not names:
        return gr.Dropdown(choices=[], value=None), [], *(_render_canvas_bundle(folder, None, []))
    target = names[(names.index(current_name) + step) % len(names)] if current_name in names else names[0]
    pts, canvas_img, header_html, stepper_html = on_open_image(folder, target)
    return gr.Dropdown(choices=list_image_choices(folder), value=target), pts, canvas_img, header_html, stepper_html


def on_save_and_next(folder: str | None, name: str | None, points: list[tuple[float, float]]):
    if not folder or not name:
        gr.Warning("กรุณาเลือกรูปภาพก่อนบันทึก")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        saved_text = write_annotation(folder, name, points)
    except (ValueError, TypeError) as err:
        gr.Warning(str(err))
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    done, total = get_folder_progress_counts(folder)
    next_target = find_next_unlabelled(folder, name)
    if next_target == name:
        names = list_folder_images(folder)
        if name in names and len(names) > 1:
            next_target = names[(names.index(name) + 1) % len(names)]

    gr.Info(f"บันทึก {name} ({saved_text}) แล้วเปิดรูปถัดไป")
    pts, canvas_img, header_html, stepper_html = on_open_image(folder, next_target)
    return (
        gr.Dropdown(choices=list_image_choices(folder), value=next_target),
        render_folder_progress(done, total),
        pts,
        canvas_img,
        header_html,
        stepper_html,
    )


def on_import_images(files: Sequence[str] | None, target_subfolder: str | None, class_text: str | None = None):
    try:
        rel_folder, added, skipped = import_images_to_raw(files, target_subfolder, class_text)
    except SpineValidationError as err:
        raise gr.Error(str(err)) from err

    if skipped:
        gr.Warning(f"เพิ่ม {added} รูป (ข้ามไฟล์ชื่อซ้ำ {skipped} รูป)")
    else:
        gr.Info(f"เพิ่มรูปใหม่ {added} รูป ไปที่ {rel_folder}")

    all_folders = list_raw_folders()
    selected = rel_folder if rel_folder in all_folders else (all_folders[0] if all_folders else None)
    return (
        gr.Dropdown(choices=all_folders, value=selected),
        *(_load_folder_bundle(selected)),
        _build_topbar_html(),
    )


def on_folder_classes(folder: str | None):
    classes = folder_classes(folder)
    return gr.Dropdown(choices=classes, value=classes[0] if classes else None, visible=bool(classes))


def on_preview_readiness(folder: str | None, out_name: str | None, ratio: float, allow_overwrite: bool):
    info = inspect_folder_readiness(folder, out_name, ratio, allow_overwrite=allow_overwrite)
    return render_dataset_readiness_card(info)


def _format_existing_datasets_md() -> str:
    found = list_datasets()
    if not found:
        return "ยังไม่มีชุดข้อมูลที่สร้างไว้"
    items = " · ".join(f"`{d}`" for d in found)
    return f"**ชุดข้อมูลที่มีอยู่ในเครื่อง ({len(found)}):** {items}"


def on_run_prepare(folder: str | None, out_name: str | None, ratio: float, allow_overwrite: bool):
    ok, log_text = execute_prepare_dataset(folder, out_name, ratio, allow_overwrite=allow_overwrite)
    if ok:
        gr.Info("สร้างชุดข้อมูลสำเร็จ พร้อมนำไปเทรนในแท็บ เทรนโมเดล")
    else:
        gr.Warning("ไม่สามารถสร้างชุดข้อมูลได้ กรุณาตรวจสอบข้อความแจ้งเตือน")
    updated_info = inspect_folder_readiness(folder, out_name, ratio, allow_overwrite=allow_overwrite)
    return (
        log_text,
        render_dataset_readiness_card(updated_info),
        _format_existing_datasets_md(),
        _build_topbar_html(),
    )


def on_start_train(
    data_rel: str | None,
    model_choice: str | None,
    epochs: float,
    imgsz: float,
    batch: float,
    device: str,
    run_name: str | None,
):
    try:
        TRAINING_MANAGER.start(
            data_rel=data_rel or "",
            model_choice=model_choice or "",
            epochs=int(epochs),
            imgsz=int(imgsz),
            batch=int(batch),
            device=device,
            run_name=run_name or "",
        )
    except SpineValidationError as err:
        gr.Warning(str(err))
        yield (
            render_training_monitor_card("idle", run_name),
            str(err),
            list_run_plots(run_name),
            _build_topbar_html(),
        )
        return

    while True:
        done, exit_code, progress = TRAINING_MANAGER.read_progress()
        if done:
            summary_line = f"\n\n=== การเทรนสิ้นสุด (exit code: {exit_code}) ==="
            yield (
                render_training_monitor_card("done", run_name, progress=progress, exit_code=exit_code),
                (progress.tail_text + summary_line).strip(),
                list_run_plots(run_name),
                _build_topbar_html(),
            )
            return
        yield (
            render_training_monitor_card("running", run_name, progress=progress),
            progress.tail_text or "กำลังเริ่มเทรน...",
            gr.skip(),
            gr.skip(),
        )
        time.sleep(2)


def on_stop_train(run_name: str | None):
    if TRAINING_MANAGER.stop():
        gr.Info("ส่งคำสั่งหยุดการเทรนแล้ว")
        _, _, progress = TRAINING_MANAGER.read_progress()
        return render_training_monitor_card("stopped", run_name, progress=progress)
    gr.Info("ไม่มีงานเทรนที่กำลังทำงานอยู่")
    return gr.skip()


def on_pick_sample_image(sample_rel: str | None):
    if not sample_rel:
        return None
    sample_path = (ROOT / sample_rel).resolve()
    if not sample_path.is_file():
        return None
    with Image.open(sample_path) as src:
        return src.convert("RGB")


def on_predict(image: Image.Image | None, weights_rel: str | None, conf: float):
    try:
        plotted_rgb, summary = run_yolo_inference(image, weights_rel, conf)
    except SpineValidationError as err:
        raise gr.Error(str(err)) from err
    return plotted_rgb, render_detection_summary_card(summary), summary.table_rows


def build() -> gr.Blocks:
    with gr.Blocks(title="Train-YOLO", fill_width=True) as app:
        topbar_html = gr.HTML(_build_topbar_html, elem_classes=["sp-clean-html", "sp-topbar-host"])

        with gr.Tabs():
            # =========================================================
            # TAB 1: LABEL WORKSTATION
            # =========================================================
            with gr.Tab("Label"):
                points = gr.State([])
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7, min_width=420):
                        viewport_header = gr.HTML(
                            render_viewport_header(None, None, evaluate_annotation([], [])),
                            elem_classes=["sp-clean-html"],
                        )
                        canvas = gr.Image(
                            type="pil",
                            format="jpeg",
                            interactive=False,
                            show_label=False,
                            height="74vh",
                            buttons=["fullscreen"],
                            elem_id="xray-canvas",
                            elem_classes=["sp-xray-frame"],
                        )

                        gesture_box = gr.Textbox(visible="hidden")
                        gesture_btn = gr.Button(visible="hidden", elem_id="sp-gesture")

                    with gr.Column(scale=4, min_width=340):
                        with gr.Group():
                            folder = gr.Dropdown(
                                choices=list_raw_folders(),
                                value=None,
                                label="โฟลเดอร์รูป",
                            )
                            name = gr.Dropdown(
                                choices=[],
                                value=None,
                                label="รูป",
                            )
                        class_dd = gr.Dropdown(choices=[], label="กำลังตีกรอบ", visible=False, elem_id="class-dd")
                        progress_html = gr.HTML(
                            render_folder_progress(0, 0),
                            elem_classes=["sp-clean-html"],
                        )

                        with gr.Row():
                            prev_btn = gr.Button("← ก่อนหน้า", size="sm", elem_id="btn-prev")
                            next_btn = gr.Button("ถัดไป →", size="sm", elem_id="btn-next")

                        stepper_html = gr.HTML(
                            "",
                            elem_classes=["sp-clean-html"],
                            elem_id="sp-guide",
                        )

                        with gr.Row():
                            save_next_btn = gr.Button(
                                "บันทึก & ถัดไป (S)",
                                variant="primary",
                                scale=2,
                                elem_id="btn-save-next",
                            )

                        with gr.Row():
                            undo_btn = gr.Button("↩ ย้อนจุด (Z)", size="sm", elem_id="btn-undo")
                            clear_btn = gr.Button("ล้างรูปนี้", size="sm", variant="stop")

                        with gr.Accordion("เริ่มงานใหม่ / เพิ่มรูป", open=False):
                            class_text = gr.Textbox(
                                label="สิ่งที่อยากให้หา (คั่นด้วย ,)",
                                placeholder="เช่น แมว, หมา  (เว้นว่าง = กระดูกสันหลัง L1–L5)",
                            )
                            new_folder = gr.Textbox(
                                "my_objects",
                                label="ตั้งชื่อโฟลเดอร์ (ภาษาอังกฤษ)",
                                placeholder="เช่น my_objects หรือ LA",
                            )
                            upload = gr.File(
                                file_count="multiple",
                                file_types=["image"],
                                label="ลากไฟล์ภาพ (.jpg, .png) มาวางที่นี่",
                            )
                            add_btn = gr.Button("เพิ่มรูป", variant="secondary")


                canvas_outputs = [points, canvas, viewport_header, stepper_html]
                folder_outputs = [name, progress_html, points, canvas, viewport_header, stepper_html]

                folder.input(_load_folder_bundle, folder, folder_outputs, show_progress="hidden")
                name.input(on_open_image, [folder, name], canvas_outputs, show_progress="hidden")
                # การคลิก/ลากบนรูปส่งมาจาก JS ใน KEYBOARD_HEAD ผ่านปุ่มซ่อนนี้
                gesture_btn.click(
                    on_gesture,
                    [folder, name, points, class_dd, gesture_box],
                    canvas_outputs,
                    js="(f, n, p, c, g) => [f, n, p, c, window.spGestures.shift() || '']",
                    trigger_mode="multiple",
                    show_progress="hidden",
                )
                undo_btn.click(on_undo_point, [folder, name, points], canvas_outputs, show_progress="hidden")
                clear_btn.click(on_clear_points, [folder, name], canvas_outputs, show_progress="hidden")
                save_next_btn.click(
                    on_save_and_next,
                    [folder, name, points],
                    folder_outputs, show_progress="hidden")
                prev_btn.click(lambda f, n: on_navigate(f, n, -1), [folder, name], [name, *canvas_outputs], show_progress="hidden")
                next_btn.click(lambda f, n: on_navigate(f, n, 1), [folder, name], [name, *canvas_outputs], show_progress="hidden")
                add_btn.click(
                    on_import_images, [upload, new_folder, class_text], [folder, *folder_outputs, topbar_html]
                ).then(on_folder_classes, folder, class_dd)
                folder.change(on_folder_classes, folder, class_dd, show_progress="hidden")

            # =========================================================
            # TAB 2: DATASET PREPARATION
            # =========================================================
            with gr.Tab("เตรียมข้อมูล") as prep_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=340):
                        raw_folder = gr.Dropdown(
                            choices=list_raw_folders(),
                            value=None,
                            label="โฟลเดอร์รูปที่ Label แล้ว",
                        )
                        out_name = gr.Textbox(
                            "dataset_new",
                            label="ตั้งชื่อชุดข้อมูล (ภาษาอังกฤษ)",
                            placeholder="เช่น dataset_la",
                        )
                        val_ratio = gr.Slider(
                            0.05,
                            0.50,
                            value=0.20,
                            step=0.05,
                            label="แบ่งรูปไว้สอบโมเดล (0.2 = 20%)",
                        )
                        allow_overwrite = gr.Checkbox(
                            False,
                            label="ถ้ามีชื่อนี้อยู่แล้ว ให้ลบของเก่าและสร้างใหม่",
                        )
                        prep_btn = gr.Button("สร้างชุดข้อมูล", variant="primary")

                    with gr.Column(scale=6, min_width=360):
                        readiness_html = gr.HTML(
                            render_dataset_readiness_card(inspect_folder_readiness(None, "dataset_new", 0.2)),
                            elem_classes=["sp-clean-html"],
                        )
                        existing_datasets_md = gr.Markdown(_format_existing_datasets_md)
                        prep_log = gr.Textbox(
                            label="รายละเอียดการทำงาน",
                            lines=7,
                            interactive=False,
                            elem_classes=["sp-terminal"],
                            placeholder="บันทึกการทำงานจะแสดงที่นี่เมื่อกดสร้างชุดข้อมูล...",
                        )

                prep_inputs = [raw_folder, out_name, val_ratio, allow_overwrite]
                raw_folder.input(on_preview_readiness, prep_inputs, readiness_html, show_progress="hidden")
                out_name.change(on_preview_readiness, prep_inputs, readiness_html, show_progress="hidden")
                val_ratio.change(on_preview_readiness, prep_inputs, readiness_html, show_progress="hidden")
                allow_overwrite.change(on_preview_readiness, prep_inputs, readiness_html, show_progress="hidden")
                prep_btn.click(
                    on_run_prepare,
                    prep_inputs,
                    [prep_log, readiness_html, existing_datasets_md, topbar_html],
                )

            # =========================================================
            # TAB 3: MODEL TRAINING
            # =========================================================
            with gr.Tab("เทรนโมเดล") as train_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=340):
                        train_data = gr.Dropdown(
                            choices=list_datasets(),
                            value=None,
                            label="ชุดข้อมูล",
                        )
                        train_model = gr.Dropdown(
                            choices=list_model_choices(),
                            value=DEFAULT_MODEL,
                            label="โมเดลเริ่มต้น (n เร็ว → x แม่นกว่าแต่ช้า)",
                        )
                        run_name = gr.Textbox(
                            "run1",
                            label="ตั้งชื่อรอบนี้ (ภาษาอังกฤษ)",
                        )
                        with gr.Row():
                            epochs = gr.Number(20, label="จำนวนรอบที่เรียน", precision=0, minimum=1)
                            imgsz = gr.Number(736, label="ขนาดภาพ (ใหญ่ = ละเอียด แต่ช้า)", precision=0, minimum=32, step=32)
                        with gr.Row():
                            batch = gr.Number(8, label="จำนวนรูปต่อครั้ง (ลดถ้าเครื่องค้าง)", precision=0, minimum=1)
                            device = gr.Dropdown(
                                choices=[
                                    ("การ์ดจอของ Mac", "mps"),
                                    ("เลือกให้อัตโนมัติ", "auto"),
                                    ("การ์ดจอ NVIDIA", "0"),
                                    ("ซีพียู (ช้า)", "cpu"),
                                ],
                                value=DEFAULT_DEVICE,
                                label="ใช้อะไรประมวลผล",
                            )
                        with gr.Row():
                            start_btn = gr.Button("▶ เริ่มเทรนโมเดล", variant="primary", scale=2)
                            stop_btn = gr.Button("■ หยุดเทรน", variant="stop", scale=1)

                    with gr.Column(scale=7, min_width=420):
                        train_monitor_html = gr.HTML(
                            render_training_monitor_card("idle", "run1"),
                            elem_classes=["sp-clean-html"],
                        )
                        train_log = gr.Textbox(
                            label="ข้อความจากระบบ",
                            lines=15,
                            max_lines=20,
                            autoscroll=True,
                            interactive=False,
                            elem_classes=["sp-terminal"],
                            placeholder="ข้อความระหว่างเทรนจะขึ้นที่นี่",
                        )
                        with gr.Accordion("กราฟและภาพผลการเทรน", open=True):
                            refresh_plots_btn = gr.Button("↻ โหลดกราฟล่าสุดของรอบการเทรนนี้", size="sm")
                            train_gallery = gr.Gallery(
                                value=list_run_plots("run1"),
                                label="กราฟผลคะแนนและตัวอย่างคำตอบของโมเดล",
                                columns=2,
                                height=280,
                                object_fit="contain",
                                buttons=["fullscreen", "download"],
                            )

                start_btn.click(
                    on_start_train,
                    [train_data, train_model, epochs, imgsz, batch, device, run_name],
                    [train_monitor_html, train_log, train_gallery, topbar_html], show_progress="hidden")
                stop_btn.click(on_stop_train, run_name, train_monitor_html, show_progress="hidden")
                refresh_plots_btn.click(list_run_plots, run_name, train_gallery, show_progress="hidden")
                run_name.change(list_run_plots, run_name, train_gallery, show_progress="hidden")

            # =========================================================
            # TAB 4: INFERENCE & DIAGNOSTICS
            # =========================================================
            with gr.Tab("ลองใช้งาน") as test_tab:
                with gr.Row(equal_height=True):
                    test_weights = gr.Dropdown(
                        choices=list_trained_weights(),
                        value=None,
                        label="โมเดลที่เทรนแล้ว (ใหม่สุดอยู่บน)",
                        scale=3,
                    )
                    test_conf = gr.Slider(
                        0.05,
                        0.95,
                        value=0.25,
                        step=0.05,
                        label="ความมั่นใจขั้นต่ำ",
                        scale=2,
                    )
                    sample_picker = gr.Dropdown(
                        choices=list_sample_images(),
                        value=None,
                        label="หรือเลือกรูปตัวอย่างในเครื่อง",
                        scale=3,
                    )
                    detect_btn = gr.Button("ตรวจจับ", variant="primary", scale=2)

                with gr.Row(equal_height=True):
                    test_source = gr.Image(
                        type="pil",
                        label="ลากรูปมาวางที่นี่",
                        height=460,
                        buttons=["fullscreen"],
                        elem_classes=["sp-xray-frame"],
                    )
                    test_result = gr.Image(
                        label="ผลการตรวจจับ",
                        interactive=False,
                        height=460,
                        buttons=["fullscreen", "download"],
                        elem_classes=["sp-xray-frame"],
                    )

                detection_summary_html = gr.HTML(
                    render_detection_summary_card(None),
                    elem_classes=["sp-clean-html"],
                )
                detection_table = gr.Dataframe(
                    value=[],
                    headers=DETECTION_HEADERS,
                    type="array",
                    interactive=False,
                    label="สิ่งที่พบ (เรียงจากบนลงล่าง)",
                )

                sample_picker.input(on_pick_sample_image, sample_picker, test_source, show_progress="hidden")
                detect_btn.click(
                    on_predict,
                    [test_source, test_weights, test_conf],
                    [test_result, detection_summary_html, detection_table],
                )

        # =========================================================
        # CROSS-TAB REFRESH & INITIAL WORKSPACE LOAD
        # =========================================================
        def refresh_prep_tab(current_raw: str | None, current_out: str | None, ratio: float, overwrite: bool):
            found = list_raw_folders()
            selected = current_raw if current_raw in found else (found[0] if found else None)
            readiness = inspect_folder_readiness(selected, current_out, ratio, allow_overwrite=overwrite)
            return (
                gr.Dropdown(choices=found, value=selected),
                render_dataset_readiness_card(readiness),
                _format_existing_datasets_md(),
                _build_topbar_html(),
            )

        def refresh_train_tab(current_data: str | None, current_model: str | None, current_run: str | None):
            found_data = list_datasets()
            data_val = current_data if current_data in found_data else (found_data[0] if found_data else None)
            model_choices = list_model_choices()
            valid_model_values = {val for _, val in model_choices} | set(BASE_MODELS)
            model_val = current_model if current_model in valid_model_values else DEFAULT_MODEL
            return (
                gr.Dropdown(choices=found_data, value=data_val),
                gr.Dropdown(choices=model_choices, value=model_val),
                list_run_plots(current_run),
                _build_topbar_html(),
            )

        def refresh_test_tab(current_weights: str | None):
            found_weights = list_trained_weights()
            weight_val = (
                current_weights
                if current_weights in found_weights
                else (found_weights[0] if found_weights else None)
            )
            return (
                gr.Dropdown(choices=found_weights, value=weight_val),
                gr.Dropdown(choices=list_sample_images(), value=None),
                _build_topbar_html(),
            )

        def initialize_workspace():
            found_folders = list_raw_folders()
            initial_folder = found_folders[0] if found_folders else None
            folder_dd = gr.Dropdown(choices=found_folders, value=initial_folder)
            raw_dd = gr.Dropdown(choices=found_folders, value=initial_folder)
            readiness = inspect_folder_readiness(initial_folder, "dataset_new", 0.20, allow_overwrite=False)

            found_datasets = list_datasets()
            data_dd = gr.Dropdown(choices=found_datasets, value=found_datasets[0] if found_datasets else None)

            found_weights = list_trained_weights()
            weights_dd = gr.Dropdown(choices=found_weights, value=found_weights[0] if found_weights else None)

            return (
                _build_topbar_html(),
                folder_dd,
                *(_load_folder_bundle(initial_folder)),
                raw_dd,
                render_dataset_readiness_card(readiness),
                _format_existing_datasets_md(),
                data_dd,
                weights_dd,
            )

        prep_tab.select(
            refresh_prep_tab,
            [raw_folder, out_name, val_ratio, allow_overwrite],
            [raw_folder, readiness_html, existing_datasets_md, topbar_html], show_progress="hidden")
        train_tab.select(
            refresh_train_tab,
            [train_data, train_model, run_name],
            [train_data, train_model, train_gallery, topbar_html], show_progress="hidden")
        test_tab.select(
            refresh_test_tab,
            test_weights,
            [test_weights, sample_picker, topbar_html], show_progress="hidden")
        app.load(
            initialize_workspace,
            None,
            [
                topbar_html,
                folder,
                *folder_outputs,
                raw_folder,
                readiness_html,
                existing_datasets_md,
                train_data,
                test_weights,
            ], show_progress="hidden")

    return app


BANNER = r"""
 _____          _           __   _____  _      ___
|_   _| __ __ _(_)_ __      \ \ / / _ \| |    / _ \
  | || '__/ _` | | '_ \      \ V / | | | |   | | | |
  | || | | (_| | | | | |      | || |_| | |___| |_| |
  |_||_|  \__,_|_|_| |_|      |_| \___/|_____|\___/
"""


def print_banner() -> None:
    on, off = ("\033[96;1m", "\033[0m") if sys.stdout.isatty() else ("", "")
    print(f"{on}{BANNER}{off}")
    print("  Detect anything : Label > Prepare > Train > Test")
    print("  เบราว์เซอร์จะเปิดเอง / กด Ctrl+C เพื่อปิดแอป\n", flush=True)


if __name__ == "__main__":
    print_banner()
    build().queue().launch(
        inbrowser=True,
        head=KEYBOARD_HEAD,
        theme=CLINICAL_THEME,
        css=CLINICAL_CSS,
        footer_links=[],
        allowed_paths=[str(DATA_DIR), str(RUNS_DIR)],
    )
