"""แปลง BUU-LSPINE (.jpg + .csv) เป็นชุดข้อมูล YOLO แบ่ง train/val"""
import argparse
import csv
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["L1", "L2", "L3", "L4", "L5"]


def to_labels(csv_path):
    """ทุก 2 แถว (ขอบบน, ขอบล่าง: x1,y1,x2,y2,flag พิกัด 0-1) = กระดูก 1 ข้อ"""
    with open(csv_path, newline="") as f:
        rows = [[float(v) for v in r[:4]] for r in csv.reader(f) if r]
    if any(len(r) != 4 for r in rows):
        raise ValueError("แต่ละแถวต้องมี x1,y1,x2,y2")
    lines = []
    # แถวคี่ที่เหลือท้ายไฟล์ถูกข้าม เหมือน notebook
    for cls in range(min(len(rows) // 2, len(NAMES))):
        pts = rows[cls * 2] + rows[cls * 2 + 1]
        xs, ys = pts[0::2], pts[1::2]
        if not all(0 <= v <= 1 for v in pts):
            raise ValueError("พิกัดอยู่นอกช่วง 0-1")
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        lines.append(f"{cls} {min(xs) + w / 2:.6f} {min(ys) + h / 2:.6f} {w:.6f} {h:.6f}")
    if not lines:
        raise ValueError("ไม่มีข้อมูลกรอบ")
    return "\n".join(lines) + "\n"


def prepare(raw, out, val_ratio=0.2, seed=42):
    raw, out = Path(raw), Path(out).resolve()
    if out.exists():
        raise SystemExit(f"{out} มีอยู่แล้ว ลบก่อนหรือใช้ --out อื่น (กัน train/val ปนกัน)")

    samples = []
    for img in sorted(raw.glob("*.jpg")):
        try:
            samples.append((img, to_labels(img.with_suffix(".csv"))))
        except (OSError, ValueError) as e:
            print(f"ข้าม {img.name}: {e}")
    if len(samples) < 2:
        raise SystemExit(f"พบคู่ .jpg/.csv ที่ใช้ได้ไม่ถึง 2 คู่ใน {raw}")

    random.Random(seed).shuffle(samples)
    n_val = max(1, round(len(samples) * val_ratio))
    for split, items in (("val", samples[:n_val]), ("train", samples[n_val:])):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for img, labels in items:
            shutil.copy(img, out / "images" / split / img.name)
            (out / "labels" / split / f"{img.stem}.txt").write_text(labels)

    (out / "data.yaml").write_text(
        f"path: '{out.as_posix()}'\ntrain: images/train\nval: images/val\n"
        f"nc: {len(NAMES)}\nnames: {NAMES}\n",
        encoding="utf-8",
    )
    print(f"train {len(samples) - n_val} / val {n_val} -> {out / 'data.yaml'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default=ROOT / "data/raw/train/LA")
    p.add_argument("--out", default=ROOT / "data/dataset")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    prepare(**vars(p.parse_args()))
