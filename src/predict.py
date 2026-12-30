"""ใช้โมเดลที่เทรนแล้วตรวจจับ L1-L5 รับรูป โฟลเดอร์ หรือวิดีโอ บันทึกผลและ .txt ไว้ใน runs/predict*"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", help="ไฟล์รูป โฟลเดอร์ หรือไฟล์วิดีโอ")
p.add_argument("--weights", default=str(ROOT / "runs/LA/weights/best.pt"))
p.add_argument("--conf", type=float, default=0.25)
a = p.parse_args()

if not Path(a.weights).is_file():
    raise SystemExit(f"ไม่พบโมเดล {a.weights} (เทรนก่อน หรือระบุ --weights)")
# stream=True: ทีละภาพ/เฟรม วิดีโอยาวจะไม่กิน RAM จนเต็ม
for _ in YOLO(a.weights).predict(
    a.source, conf=a.conf, save=True, save_txt=True, save_conf=True,
    project=str(ROOT / "runs"), name="predict", stream=True,
):
    pass
