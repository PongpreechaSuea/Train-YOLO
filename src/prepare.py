"""สร้างชุดข้อมูล YOLO แบ่ง train/val จาก .jpg + .csv (กระดูกสันหลัง)
หรือ .jpg + .txt แบบ YOLO (ชื่อชนิดอยู่ใน classes.txt)"""
import argparse
import csv
import json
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


DEFAULT_CLASSES = ["object"]


def read_classes(folder):
    """ชื่อวัตถุจาก classes.txt (บรรทัดละชื่อ) · [] = งานกระดูกสันหลัง (มีแต่ .csv)"""
    path = Path(folder) / "classes.txt"
    if not path.is_file():
        return [] if any(Path(folder).glob("*.csv")) else list(DEFAULT_CLASSES)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def yolo_rows(txt_path, class_count):
    rows = []
    for line in Path(txt_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError("แต่ละบรรทัดต้องมี class x y w h")
        cls, values = int(parts[0]), [float(v) for v in parts[1:]]
        if not 0 <= cls < class_count or not all(0 <= v <= 1 for v in values):
            raise ValueError("class หรือพิกัดอยู่นอกช่วง")
        rows.append((cls, *values))
    return rows


def labels_for(image_path, classes):
    """ข้อความ label แบบ YOLO ของรูปหนึ่งใบ"""
    image_path = Path(image_path)
    if not classes:
        return to_labels(image_path.with_suffix(".csv"))
    rows = yolo_rows(image_path.with_suffix(".txt"), len(classes))
    if not rows:
        raise ValueError("ไม่มีข้อมูลกรอบ")
    return "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows)


def prepare(raw, out, val_ratio=0.2, seed=42):
    raw, out = Path(raw), Path(out).resolve()
    if out.exists():
        raise SystemExit(f"{out} มีอยู่แล้ว ลบก่อนหรือใช้ --out อื่น (กัน train/val ปนกัน)")

    classes = read_classes(raw)
    names = classes or NAMES
    samples = []
    for img in sorted(raw.glob("*.jpg")):
        try:
            samples.append((img, labels_for(img, classes)))
        except (OSError, ValueError) as e:
            print(f"ข้าม {img.name}: {e}")
    if len(samples) < 2:
        raise SystemExit(f"พบรูปที่มี label ใช้ได้ไม่ถึง 2 รูปใน {raw}")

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
        f"nc: {len(names)}\nnames: {json.dumps(names, ensure_ascii=False)}\n",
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
