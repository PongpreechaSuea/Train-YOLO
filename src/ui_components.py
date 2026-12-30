"""Interface Presentation Layer: Clinical theme, semantic CSS tokens, keyboard shortcuts, and HTML presenters."""
from __future__ import annotations

import html

import gradio as gr
from gradio.themes.utils import colors, sizes

from spine_domain import (
    CORNER_LABELS,
    POINTS_PER_VERTEBRA,
    VERTEBRA_NAMES,
    AnnotationStatus,
    DatasetReadiness,
    DetectionSummary,
    TrainingProgress,
)


def create_clinical_theme() -> gr.themes.Base:
    """Offline-safe clinical radiology + ML workstation theme (zero external CDN requests)."""
    theme = gr.themes.Base(
        primary_hue=colors.teal,
        secondary_hue=colors.cyan,
        neutral_hue=colors.slate,
        spacing_size=sizes.spacing_md,
        radius_size=sizes.radius_md,
        text_size=sizes.text_md,
        font=(
            "IBM Plex Sans Thai",
            "Sarabun",
            "Noto Sans Thai",
            "-apple-system",
            "BlinkMacSystemFont",
            "Thonburi",
            "Segoe UI",
            "sans-serif",
        ),
        font_mono=(
            "SF Mono",
            "IBM Plex Mono",
            "Menlo",
            "Monaco",
            "Consolas",
            "monospace",
        ),
    )
    return theme.set(
        background_fill_primary="*neutral_50",
        background_fill_primary_dark="*neutral_950",
        background_fill_secondary="white",
        background_fill_secondary_dark="*neutral_900",
        block_background_fill="white",
        block_background_fill_dark="*neutral_900",
        block_border_width="1px",
        block_border_color="*neutral_200",
        block_border_color_dark="*neutral_800",
        block_shadow="none",
        block_shadow_dark="none",
        block_label_background_fill="*neutral_100",
        block_label_background_fill_dark="*neutral_800",
        block_label_text_color="*neutral_700",
        block_label_text_color_dark="*neutral_200",
        block_label_text_weight="600",
        block_title_text_weight="600",
        block_title_text_color="*neutral_800",
        block_title_text_color_dark="*neutral_100",
        input_background_fill="white",
        input_background_fill_dark="*neutral_950",
        input_border_color="*neutral_300",
        input_border_color_dark="*neutral_700",
        input_border_width="1px",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
        button_primary_background_fill_dark="*primary_600",
        button_primary_background_fill_hover_dark="*primary_500",
        button_primary_text_color="white",
        button_secondary_background_fill="white",
        button_secondary_background_fill_hover="*neutral_100",
        button_secondary_background_fill_dark="*neutral_800",
        button_secondary_background_fill_hover_dark="*neutral_700",
        button_secondary_border_color="*neutral_300",
        button_secondary_border_color_dark="*neutral_700",
        button_secondary_text_color="*neutral_800",
        button_secondary_text_color_dark="*neutral_100",
        slider_color="*primary_600",
        slider_color_dark="*primary_500",
    )


KEYBOARD_HEAD = """<script>
document.addEventListener("keydown", (e) => {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target && e.target.closest("input, textarea, select, [contenteditable], [role='listbox']")) return;
  const map = {
    KeyZ: "btn-undo",
    KeyS: "btn-save-next",
    KeyE: "btn-save-next",
    ArrowLeft: "btn-prev",
    ArrowRight: "btn-next"
  };
  const id = map[e.code];
  if (!id) return;
  const wrapper = document.getElementById(id);
  const button = wrapper ? (wrapper.tagName === "BUTTON" ? wrapper : wrapper.querySelector("button")) : null;
  if (button && !button.disabled && button.offsetParent !== null) {
    e.preventDefault();
    button.click();
  }
});

// คลิก/ลากบนรูป Label
(() => {
  window.spGestures = [];
  let start = null, box = null;
  const locate = (img, e) => {
    // ตำแหน่งภาพจริงภายใน <img> แบบ object-fit: contain
    const r = img.getBoundingClientRect();
    const k = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
    const w = img.naturalWidth * k, h = img.naturalHeight * k;
    return { x: (e.clientX - r.left - (r.width - w) / 2) / w, y: (e.clientY - r.top - (r.height - h) / 2) / h, w, h };
  };
  document.addEventListener("pointerdown", (e) => {
    const img = e.target.closest && e.target.closest("#xray-canvas img");
    if (!img || e.button !== 0) return;
    const p = locate(img, e);
    if (p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1) return;
    e.preventDefault();
    start = { img, p, cx: e.clientX, cy: e.clientY };
    box = document.createElement("div");
    box.className = "sp-drag";
    document.body.appendChild(box);
  });
  document.addEventListener("pointermove", (e) => {
    if (!start) return;
    const dx = e.clientX - start.cx, dy = e.clientY - start.cy;
    const rect = document.getElementById("class-dd") && Math.hypot(dx, dy) > 4;
    box.classList.toggle("sp-drag-rect", !!rect);
    Object.assign(box.style, rect
      ? { left: Math.min(e.clientX, start.cx) + "px", top: Math.min(e.clientY, start.cy) + "px", width: Math.abs(dx) + "px", height: Math.abs(dy) + "px" }
      : { left: e.clientX - 6 + "px", top: e.clientY - 6 + "px", width: "12px", height: "12px" });
  });
  const stop = () => { if (box) box.remove(); box = null; start = null; };
  document.addEventListener("pointercancel", stop);
  document.addEventListener("pointerup", (e) => {
    if (!start) return;
    const { img, p, cx, cy } = start, q = locate(img, e);
    stop();
    window.spGestures.push(JSON.stringify({
      x0: p.x, y0: p.y, x1: q.x, y1: q.y,
      moved: Math.hypot(e.clientX - cx, e.clientY - cy) > 4,
      tx: 12 / p.w, ty: 12 / p.h,
    }));
    document.getElementById("sp-gesture").click();
  });
  document.addEventListener("dragstart", (e) => {
    if (e.target.closest && e.target.closest("#xray-canvas")) e.preventDefault();
  });
})();
</script>"""


CLINICAL_CSS = """
:root {
  --sp-surface: #ffffff;
  --sp-surface-subtle: #f8fafc;
  --sp-surface-muted: #f1f5f9;
  --sp-xray-bg: #0b1120;
  --sp-xray-border: #1e293b;
  --sp-border: #e2e8f0;
  --sp-border-strong: #cbd5e1;
  --sp-text-primary: #0f172a;
  --sp-text-secondary: #334155;
  --sp-text-muted: #64748b;
  --sp-accent: #0f766e;
  --sp-accent-strong: #115e59;
  --sp-accent-soft: #f0fdfa;
  --sp-accent-border: #99f6e4;
  --sp-ok-text: #065f46;
  --sp-ok-bg: #ecfdf5;
  --sp-ok-border: #a7f3d0;
  --sp-warn-text: #92400e;
  --sp-warn-bg: #fffbeb;
  --sp-warn-border: #fde68a;
  --sp-danger-text: #991b1b;
  --sp-danger-bg: #fef2f2;
  --sp-danger-border: #fecaca;
  --sp-edge-top: #e11d48;
  --sp-edge-bottom: #0284c7;
}

:root.dark, .dark {
  --sp-surface: #0f172a;
  --sp-surface-subtle: #1e293b;
  --sp-surface-muted: #1e293b;
  --sp-xray-bg: #060a13;
  --sp-xray-border: #1e293b;
  --sp-border: #1e293b;
  --sp-border-strong: #334155;
  --sp-text-primary: #f8fafc;
  --sp-text-secondary: #cbd5e1;
  --sp-text-muted: #94a3b8;
  --sp-accent: #2dd4bf;
  --sp-accent-strong: #5eead4;
  --sp-accent-soft: rgba(20, 184, 166, 0.14);
  --sp-accent-border: rgba(45, 212, 191, 0.38);
  --sp-ok-text: #6ee7b7;
  --sp-ok-bg: rgba(16, 185, 129, 0.14);
  --sp-ok-border: rgba(52, 211, 153, 0.35);
  --sp-warn-text: #fcd34d;
  --sp-warn-bg: rgba(245, 158, 11, 0.14);
  --sp-warn-border: rgba(251, 191, 36, 0.35);
  --sp-danger-text: #fca5a5;
  --sp-danger-bg: rgba(239, 68, 68, 0.14);
  --sp-danger-border: rgba(248, 113, 113, 0.35);
  --sp-edge-top: #fb7185;
  --sp-edge-bottom: #38bdf8;
}

/* กว้างเท่ากันทุกแท็บ: ไม่ให้ยืดหดตามเนื้อหา */
.gradio-container {
  width: 100% !important;
  max-width: 1280px !important;
  margin: 0 auto !important;
  padding: 0.75rem 1.25rem 1.5rem !important;
}
.gradio-container main,
.gradio-container [role="tabpanel"] {
  width: 100% !important;
  max-width: 100% !important;
}

/* Remove extra padding inside HTML status blocks */
.sp-clean-html {
  padding: 0 !important;
  margin: 0 !important;
}
.sp-clean-html .html-container,
.sp-clean-html .prose {
  padding: 0 !important;
  margin: 0 !important;
}

/* Top Workstation Header */
.sp-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
  padding: 0.875rem 1.125rem;
  background: var(--sp-surface);
  border: 1px solid var(--sp-border);
  border-radius: 10px;
  margin-bottom: 0.5rem;
}
.sp-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}
.sp-brand-mark {
  width: 2.25rem;
  height: 2.25rem;
  border-radius: 8px;
  background: var(--sp-accent-soft);
  border: 1px solid var(--sp-accent-border);
  color: var(--sp-accent);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.sp-brand-title {
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--sp-text-primary);
  line-height: 1.25;
  margin: 0;
}
.sp-brand-sub {
  font-size: 0.8125rem;
  color: var(--sp-text-muted);
  margin: 0.125rem 0 0;
}
.sp-meta-pills {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
}
.sp-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.375rem;
  padding: 0.25rem 0.625rem;
  border-radius: 6px;
  font-size: 0.78rem;
  font-weight: 500;
  background: var(--sp-surface-subtle);
  border: 1px solid var(--sp-border);
  color: var(--sp-text-secondary);
  font-variant-numeric: tabular-nums;
}
.sp-pill strong {
  color: var(--sp-text-primary);
  font-weight: 600;
}
.sp-pill-privacy {
  background: var(--sp-ok-bg);
  border-color: var(--sp-ok-border);
  color: var(--sp-ok-text);
}

/* Radiograph PACS Dark Viewport */
.sp-xray-frame {
  background: var(--sp-xray-bg) !important;
  border: 1px solid var(--sp-xray-border) !important;
  border-radius: 10px !important;
  overflow: hidden;
}
#xray-canvas {
  background: var(--sp-xray-bg) !important;
  border: none !important;
}
#xray-canvas img {
  cursor: crosshair !important;
  object-fit: contain !important;
  touch-action: none;
  user-select: none;
}
.sp-drag {
  position: fixed;
  z-index: 9999;
  pointer-events: none;
  border-radius: 50%;
  background: #2dd4bf;
}
.sp-drag-rect {
  border-radius: 0;
  background: rgba(45, 212, 191, 0.15);
  border: 2px dashed #2dd4bf;
}
.sp-info { position: relative; }
.sp-info summary { cursor: pointer; list-style: none; }
.sp-info summary::-webkit-details-marker { display: none; }
.sp-info-panel {
  position: absolute;
  right: 0;
  top: calc(100% + 0.4rem);
  z-index: 1000;
  width: min(22rem, 90vw);
  padding: 0.75rem;
  border-radius: 8px;
  background: var(--sp-surface);
  border: 1px solid var(--sp-border-strong);
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
  font-size: 0.8rem;
  color: var(--sp-text-secondary);
}
.sp-info-panel p { margin: 0 0 0.5rem; }
.sp-topbar-host, .sp-topbar-host * { overflow: visible !important; }
/* ไม่มีการ์ดแนะนำ = ไม่กินที่ */
#sp-guide:not(:has(.sp-card)) { display: none !important; }
.sp-viewport-bar {
  min-height: 3.25rem;
  white-space: nowrap;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
  padding: 0.625rem 0.875rem;
  background: #0f172a;
  border: 1px solid #1e293b;
  border-radius: 8px;
  color: #e2e8f0;
  font-size: 0.8125rem;
}
.sp-viewport-file {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.8125rem;
  color: #f8fafc;
}
.sp-legend {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
  font-size: 0.75rem;
  color: #cbd5e1;
}
.sp-dot {
  display: inline-block;
  width: 0.55rem;
  height: 0.55rem;
  border-radius: 99px;
  margin-right: 0.25rem;
}

/* Reusable Cards */
.sp-card {
  background: var(--sp-surface);
  border: 1px solid var(--sp-border);
  border-radius: 8px;
  padding: 0.875rem 1rem;
}
.sp-card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.625rem;
}
.sp-card-title {
  font-size: 0.8125rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--sp-text-muted);
  margin: 0;
}

/* Status Badges */
.sp-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.2rem 0.55rem;
  border-radius: 6px;
  font-size: 0.75rem;
  font-weight: 600;
  border: 1px solid transparent;
}
.sp-badge-saved {
  background: var(--sp-ok-bg);
  color: var(--sp-ok-text);
  border-color: var(--sp-ok-border);
}
.sp-badge-dirty {
  background: var(--sp-warn-bg);
  color: var(--sp-warn-text);
  border-color: var(--sp-warn-border);
}
.sp-badge-empty {
  background: var(--sp-surface-muted);
  color: var(--sp-text-muted);
  border-color: var(--sp-border-strong);
}
.sp-badge-danger {
  background: var(--sp-danger-bg);
  color: var(--sp-danger-text);
  border-color: var(--sp-danger-border);
}

/* Progress Bar */
.sp-progress-wrap {
  margin-top: 0.25rem;
}
.sp-progress-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.8125rem;
  color: var(--sp-text-secondary);
  margin-bottom: 0.375rem;
  font-variant-numeric: tabular-nums;
}
.sp-progress-track {
  width: 100%;
  height: 0.5rem;
  background: var(--sp-surface-muted);
  border-radius: 99px;
  overflow: hidden;
}
.sp-progress-fill {
  height: 100%;
  background: var(--sp-accent);
  border-radius: 99px;
  transition: width 0.2s ease;
}

/* L1-L5 Vertebra Stepper */
.sp-vert-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.375rem;
  margin-bottom: 0.75rem;
}
.sp-vert-chip {
  text-align: center;
  padding: 0.375rem 0.25rem;
  border-radius: 6px;
  border: 1px solid var(--sp-border);
  background: var(--sp-surface-subtle);
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--sp-text-muted);
  font-variant-numeric: tabular-nums;
}
.sp-vert-chip small {
  display: block;
  font-size: 0.68rem;
  font-weight: 500;
  margin-top: 0.1rem;
}
.sp-vert-done {
  background: var(--sp-ok-bg);
  border-color: var(--sp-ok-border);
  color: var(--sp-ok-text);
}
.sp-vert-active {
  background: var(--sp-accent-soft);
  border-color: var(--sp-accent);
  color: var(--sp-accent);
  box-shadow: 0 0 0 1px var(--sp-accent);
}

/* Corner Guide Box */
.sp-guide-box {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.625rem 0.75rem;
  border-radius: 8px;
  background: var(--sp-surface-subtle);
  border: 1px solid var(--sp-border);
}
.sp-guide-title {
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--sp-text-primary);
  margin: 0;
}
.sp-guide-sub {
  font-size: 0.78rem;
  color: var(--sp-text-secondary);
  margin: 0.15rem 0 0;
}

/* Keyboard Shortcut Strip */
.sp-kbd-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem 0.75rem;
  padding: 0.5rem 0.75rem;
  border-radius: 8px;
  background: var(--sp-surface-subtle);
  border: 1px solid var(--sp-border);
  font-size: 0.75rem;
  color: var(--sp-text-secondary);
}
.sp-kbd {
  display: inline-block;
  padding: 0.1rem 0.4rem;
  border-radius: 4px;
  background: var(--sp-surface);
  border: 1px solid var(--sp-border-strong);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--sp-text-primary);
  margin-right: 0.25rem;
}

/* Metric Grid (Tab 2, 3, 4) */
.sp-stat-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.625rem;
  margin: 0.625rem 0;
}
.sp-stat-item {
  padding: 0.625rem 0.75rem;
  border-radius: 8px;
  background: var(--sp-surface-subtle);
  border: 1px solid var(--sp-border);
}
.sp-stat-label {
  font-size: 0.75rem;
  color: var(--sp-text-muted);
}
.sp-stat-val {
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--sp-text-primary);
  font-variant-numeric: tabular-nums;
  margin-top: 0.125rem;
}

/* Monospace Log Console */
.sp-terminal textarea {
  background: #0b1120 !important;
  color: #e2e8f0 !important;
  font-family: "SF Mono", "IBM Plex Mono", Menlo, Consolas, monospace !important;
  font-size: 0.8rem !important;
  line-height: 1.5 !important;
  border: 1px solid #1e293b !important;
}

@media (max-width: 768px) {
  .gradio-container {
    padding: 0.5rem 0.75rem 1rem !important;
  }
  .sp-stat-grid {
    grid-template-columns: 1fr;
  }
  .sp-topbar {
    padding: 0.75rem;
  }
}
"""


def render_topbar() -> str:
    return f"""
<header class="sp-topbar" aria-label="สถานะภาพรวมของระบบ">
  <div class="sp-brand">
    <div class="sp-brand-mark" aria-hidden="true">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <rect x="6" y="3" width="12" height="4" rx="1"></rect>
        <rect x="5" y="10" width="14" height="4" rx="1"></rect>
        <rect x="6" y="17" width="12" height="4" rx="1"></rect>
      </svg>
    </div>
    <div>
      <h1 class="sp-brand-title">Train-YOLO · สอนคอมพิวเตอร์ให้หาสิ่งที่ต้องการในรูป</h1>
      <p class="sp-brand-sub">Label บนภาพ → เตรียมข้อมูล → ให้คอมพิวเตอร์เรียนรู้ → ลองใช้กับภาพใหม่</p>
    </div>
  </div>
  <div class="sp-meta-pills">
    <details class="sp-info">
      <summary class="sp-pill" aria-label="วิธีใช้และคีย์ลัด">ⓘ วิธีใช้</summary>
      <div class="sp-info-panel">
        <p>คลิกเพื่อเพิ่มจุด · ลากจุดเดิมเพื่อย้าย · งานตีกรอบลากคลุมวัตถุได้เลย</p>
        <p>กระดูกสันหลัง: ไล่จาก L1 ถึง L5 ข้อละ 4 จุด บนซ้าย → บนขวา → ล่างซ้าย → ล่างขวา</p>
        {render_shortcut_bar()}
      </div>
    </details>
  </div>
</header>
"""


def render_viewport_header(
    folder: str | None,
    filename: str | None,
    status: AnnotationStatus,
    box_mode: bool = False,
) -> str:
    legend = "" if box_mode else """<div class="sp-legend" aria-label="คำอธิบายสัญลักษณ์สีบนภาพ">
    <span><span class="sp-dot" style="background:#fb7185"></span>ขอบบน (1→2)</span>
    <span><span class="sp-dot" style="background:#38bdf8"></span>ขอบล่าง (3→4)</span>
    <span><span class="sp-dot" style="background:#34d399"></span>กรอบกระดูก</span>
  </div>"""
    if not filename:
        file_text = "ยังไม่ได้เลือกรูปภาพ"
    else:
        prefix = f"{folder}/" if folder else ""
        file_text = html.escape(f"{prefix}{filename}")

    badge_cls = {
        "saved": "sp-badge-saved",
        "dirty": "sp-badge-dirty",
        "empty": "sp-badge-empty",
    }.get(status.state_code, "sp-badge-empty")
    badge_icon = {"saved": "✓", "dirty": "●", "empty": "○"}.get(status.state_code, "○")

    return f"""
<div class="sp-viewport-bar" role="status" aria-live="polite">
  <div class="sp-viewport-file">
    <span>ภาพปัจจุบัน: <strong>{file_text}</strong></span>
    <span class="sp-badge {badge_cls}">{badge_icon} {html.escape(status.state_text)}</span>
  </div>
  {legend}
</div>
"""


def render_folder_progress(done: int, total: int) -> str:
    pct = round(done / total * 100) if total else 0
    return f"""
<div class="sp-progress-wrap" role="status" aria-label="ความคืบหน้าในโฟลเดอร์">
  <div class="sp-progress-row"><span>ทำแล้ว <strong>{done} / {total}</strong> รูป</span></div>
  <div class="sp-progress-track" role="progressbar" aria-valuenow="{done}" aria-valuemin="0" aria-valuemax="{total}">
    <div class="sp-progress-fill" style="width:{pct}%"></div>
  </div>
</div>
"""


def render_shortcut_bar() -> str:
    return """
<div class="sp-kbd-bar" aria-label="คีย์ลัดแป้นพิมพ์">
  <span><kbd class="sp-kbd">Z</kbd>ย้อนจุด</span>
  <span><kbd class="sp-kbd">S</kbd>บันทึกและถัดไป</span>
  <span><kbd class="sp-kbd">←</kbd><kbd class="sp-kbd">→</kbd>เปลี่ยนรูป</span>
</div>
"""


def render_dataset_readiness_card(info: DatasetReadiness) -> str:
    if info.is_ready:
        badge = '<span class="sp-badge sp-badge-saved">✓ พร้อมสร้างชุดข้อมูล</span>'
    elif info.target_exists and info.valid_pairs >= 2:
        badge = '<span class="sp-badge sp-badge-dirty">! มีโฟลเดอร์ปลายทางอยู่แล้ว</span>'
    else:
        badge = '<span class="sp-badge sp-badge-danger">✕ ยังไม่พร้อมสร้าง</span>'

    train_pct = round((info.train_count / info.valid_pairs) * 100) if info.valid_pairs >= 2 else 0
    val_pct = (100 - train_pct) if info.valid_pairs >= 2 else 0
    target_path = html.escape(f"data/{info.out_name}" if info.out_name else "data/...")

    return f"""
<div class="sp-card" role="status" aria-live="polite">
  <div class="sp-card-header">
    <span class="sp-card-title">ตรวจสอบความพร้อมของข้อมูล</span>
    {badge}
  </div>
  <p style="margin:0 0 0.5rem;font-size:0.875rem;color:var(--sp-text-primary);font-weight:500">
    {html.escape(info.reason)}
  </p>
  <div class="sp-stat-grid">
    <div class="sp-stat-item">
      <div class="sp-stat-label">รูปทั้งหมด</div>
      <div class="sp-stat-val">{info.total_images}</div>
    </div>
    <div class="sp-stat-item">
      <div class="sp-stat-label">Label แล้ว</div>
      <div class="sp-stat-val" style="color:var(--sp-accent)">{info.valid_pairs}</div>
    </div>
    <div class="sp-stat-item">
      <div class="sp-stat-label">ยังไม่ได้ทำ (จะไม่ถูกใช้)</div>
      <div class="sp-stat-val">{info.skipped_images}</div>
    </div>
  </div>
  <div style="padding-top:0.375rem;border-top:1px solid var(--sp-border);font-size:0.8125rem;color:var(--sp-text-secondary);display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem">
    <span>แบ่งเป็น: <strong>ใช้เรียน {info.train_count} รูป ({train_pct}%)</strong> · <strong>ใช้สอบ {info.val_count} รูป ({val_pct}%)</strong></span>
    <span>บันทึกที่: <code>{target_path}/data.yaml</code></span>
  </div>
</div>
"""


def render_training_monitor_card(
    state: str,
    run_name: str | None,
    progress: TrainingProgress | None = None,
    exit_code: int | None = None,
) -> str:
    safe_run = html.escape((run_name or "LA").strip() or "LA")
    if state == "running":
        badge = '<span class="sp-badge sp-badge-dirty">● กำลังเทรนโมเดล...</span>'
        if progress and progress.current_epoch and progress.total_epochs:
            headline = f"รอบที่ {progress.current_epoch} จาก {progress.total_epochs} ({progress.percent}%)"
            sub = progress.loss_summary or "กำลังเรียนรู้..."
            pct = progress.percent
        else:
            headline = "กำลังเตรียมโมเดลและโหลดชุดข้อมูล..."
            sub = "รอผลรอบแรก"
            pct = 6
    elif state == "done":
        if exit_code == 0:
            badge = '<span class="sp-badge sp-badge-saved">✓ เทรนเสร็จสมบูรณ์</span>'
            headline = f"บันทึกโมเดลไว้ที่ runs/{safe_run}/weights/best.pt"
            sub = "นำไปทดสอบตรวจจับในแท็บ ลองใช้งาน หรือดูกราฟผลการเทรนด้านล่างได้เลย"
            pct = 100
        else:
            badge = f'<span class="sp-badge sp-badge-danger">✕ ไม่สำเร็จ (รหัส {exit_code})</span>'
            headline = "การเทรนหยุดลงก่อนครบกำหนด หรือพบข้อผิดพลาด"
            sub = "ดูสาเหตุในช่องข้อความจากระบบด้านล่าง"
            pct = progress.percent if progress else 0
    elif state == "stopped":
        badge = '<span class="sp-badge sp-badge-dirty">■ สั่งหยุดการเทรนแล้ว</span>'
        headline = "หยุดการเทรนแล้ว"
        sub = f"ถ้ามีโมเดลที่บันทึกไว้จะอยู่ใน runs/{safe_run}/weights/"
        pct = progress.percent if progress else 0
    else:
        badge = '<span class="sp-badge sp-badge-empty">○ พร้อมเริ่มเทรน</span>'
        headline = "เลือกชุดข้อมูลและโมเดลทางซ้าย แล้วกด “เริ่มเทรนโมเดล”"
        sub = f"ผลลัพธ์จะถูกบันทึกไว้ในโฟลเดอร์ runs/{safe_run}/"
        pct = 0

    return f"""
<div class="sp-card" role="status" aria-live="polite">
  <div class="sp-card-header">
    <span class="sp-card-title">สถานะการเทรน</span>
    {badge}
  </div>
  <p style="margin:0;font-size:0.92rem;font-weight:600;color:var(--sp-text-primary)">{html.escape(headline)}</p>
  <p style="margin:0.2rem 0 0.625rem;font-size:0.8rem;color:var(--sp-text-secondary)">{html.escape(sub)}</p>
  <div class="sp-progress-track"><div class="sp-progress-fill" style="width:{pct}%"></div></div>
</div>
"""


def render_detection_summary_card(summary: DetectionSummary | None) -> str:
    if summary is None:
        return """
<div class="sp-card" role="status">
  <div class="sp-card-header">
    <span class="sp-card-title">สรุปผลการตรวจจับ</span>
    <span class="sp-badge sp-badge-empty">○ รอตรวจจับ</span>
  </div>
  <p style="margin:0;font-size:0.85rem;color:var(--sp-text-secondary)">
    เลือกโมเดลและรูป แล้วกด “ตรวจจับ” เพื่อดูสิ่งที่พบ ความมั่นใจ และตำแหน่ง
  </p>
</div>
"""

    if summary.model_names and not set(summary.model_names) <= set(VERTEBRA_NAMES):
        found: dict[str, int] = {}
        for item in summary.items:
            found[item.vertebra] = found.get(item.vertebra, 0) + 1
        text = " · ".join(f"{n} × {c}" for n, c in found.items()) or "ไม่พบ ลองลดความมั่นใจขั้นต่ำ"
        return (
            '<div class="sp-card" role="status"><span class="sp-card-title">สรุปผลการตรวจจับ: '
            f'พบ {len(summary.items)} กรอบ</span><p class="sp-guide-sub">{html.escape(text)}</p></div>'
        )

    if summary.is_complete_set:
        badge = '<span class="sp-badge sp-badge-saved">✓ พบครบทั้ง 5 ข้อ (L1–L5)</span>'
    elif not summary.items:
        badge = '<span class="sp-badge sp-badge-danger">✕ ไม่พบข้อกระดูกในความมั่นใจที่ตั้งไว้</span>'
    else:
        badge = f'<span class="sp-badge sp-badge-dirty">! พบ {len(summary.items)} กรอบ ({len(summary.found_names)}/5 ข้อ)</span>'

    counts: dict[str, int] = {name: 0 for name in VERTEBRA_NAMES}
    best_conf: dict[str, float] = {}
    for item in summary.items:
        counts[item.vertebra] = counts.get(item.vertebra, 0) + 1
        best_conf[item.vertebra] = max(best_conf.get(item.vertebra, 0.0), item.confidence)

    chips: list[str] = []
    for name in VERTEBRA_NAMES:
        cnt = counts.get(name, 0)
        if cnt == 1:
            cls = "sp-vert-chip sp-vert-done"
            sub = f"✓ {best_conf[name] * 100:.0f}%"
        elif cnt > 1:
            cls = "sp-vert-chip sp-vert-active"
            sub = f"! ซ้ำ ({cnt})"
        else:
            cls = "sp-vert-chip"
            sub = "ไม่พบ"
        chips.append(f'<div class="{cls}">{name}<small>{sub}</small></div>')

    notes: list[str] = []
    if summary.missing_names:
        notes.append(f"ไม่พบ: {', '.join(summary.missing_names)} (ลองลดค่าความมั่นใจขั้นต่ำ)")
    if summary.duplicate_names:
        notes.append(f"ตรวจพบซ้ำ: {', '.join(summary.duplicate_names)} (ลองเพิ่มค่าความมั่นใจขั้นต่ำ)")
    if not notes:
        notes.append("ตรวจพบครบทุกข้อโดยไม่มีกรอบซ้ำ เรียงตามตำแหน่งบนลงล่างในตารางด้านล่าง")

    return f"""
<div class="sp-card" role="status" aria-live="polite">
  <div class="sp-card-header">
    <span class="sp-card-title">สรุปผลการตรวจจับกระดูกสันหลัง (L1–L5)</span>
    {badge}
  </div>
  <div class="sp-vert-grid">{"".join(chips)}</div>
  <p style="margin:0;font-size:0.8125rem;color:var(--sp-text-secondary)">{html.escape(' · '.join(notes))}</p>
</div>
"""
