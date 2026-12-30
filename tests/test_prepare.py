import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare import prepare, to_labels

with tempfile.TemporaryDirectory() as d:
    raw, out = Path(d) / "raw", Path(d) / "out"
    raw.mkdir()
    # จุดซ้ายสุด/ขวาสุดสลับกันระหว่างเส้นบนกับล่าง
    text = "0.2,0.1,0.8,0.15,0\n0.3,0.3,0.7,0.35,0\n0.5,0.9,0.6,0.9,0\n"
    for i in range(5):
        (raw / f"{i}.jpg").write_bytes(b"x")
        (raw / f"{i}.csv").write_text(text)
    (raw / "nocsv.jpg").write_bytes(b"x")

    assert to_labels(raw / "0.csv") == "0 0.500000 0.225000 0.600000 0.250000\n"
    (raw / "short.csv").write_text("0.1,0.2\n0.3,0.4,0.5,0.6,0\n")
    try:
        to_labels(raw / "short.csv")
        raise AssertionError("ต้องไม่รับแถวที่ค่าไม่ครบ")
    except ValueError:
        pass
    prepare(raw, out)
    assert len(list(out.glob("images/train/*.jpg"))) == 4
    assert len(list(out.glob("images/val/*.jpg"))) == 1
    assert len(list(out.glob("labels/*/*.txt"))) == 5
    try:
        prepare(raw, out)
        raise AssertionError("ต้องไม่เขียนทับ")
    except SystemExit:
        pass
print("OK")
