"""เทรน YOLO26 (ค่าเริ่มต้นตาม notebook)"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", default=str(ROOT / "data/dataset/data.yaml"))
p.add_argument("--weights", default=str(ROOT / "weights/yolo26m.pt"), help="ไม่มีไฟล์จะดาวน์โหลดให้")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--imgsz", type=int, default=736)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--device", help="0, cpu, mps (ไม่ระบุ = เลือกให้: GPU NVIDIA หรือ CPU)")
p.add_argument("--name", default="LA")
p.add_argument("--resume", action="store_true", help="เทรนต่อ ใช้คู่กับ --weights .../last.pt")
a = p.parse_args()

YOLO(a.weights).train(
    data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
    optimizer="SGD", lr0=0.01, lrf=0.01, cache=True, resume=a.resume,
    project=str(ROOT / "runs"), name=a.name, plots=True,
)
