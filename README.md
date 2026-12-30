# YOLO26 ตรวจจับกระดูกสันหลังส่วนเอว L1-L5 (BUU-LSPINE)

รับภาพเอกซเรย์กระดูกสันหลังส่วนเอว แล้วตีกรอบพร้อมบอกว่าเป็นข้อ L1 ถึง L5
โครงการนี้ดัดแปลงจาก `yoloV10_Train_model.ipynb`

## สารบัญ
1. [เริ่มใช้งานแบบย่อ](#เริ่มใช้งานแบบย่อ)
2. [โครงสร้างโครงการ](#โครงสร้างโครงการ)
3. [ติดตั้ง](#ติดตั้ง)
4. [ข้อมูล: raw และ dataset](#ข้อมูล-raw-และ-dataset)
5. [การ label](#การ-label)
6. [เตรียมข้อมูล](#เตรียมข้อมูล)
7. [เทรน](#เทรน)
8. [อ่านผลการเทรน](#อ่านผลการเทรน)
9. [ใช้โมเดล](#ใช้โมเดล)
10. [เทรนบน Colab](#เทรนบน-colab)
11. [แก้ปัญหา](#แก้ปัญหา)
12. [ข้อจำกัด](#ข้อจำกัด)

**จะเทรนข้อมูลอื่นที่ไม่ใช่ LA:** ดู [docs/TRAIN_OTHER_DATA.md](docs/TRAIN_OTHER_DATA.md)

## เริ่มใช้งานแบบย่อ
รันทุกคำสั่งจากโฟลเดอร์หลักของโครงการ
```bash
source .venv/bin/activate              # ยังไม่มี .venv ดูหัวข้อ "ติดตั้ง"
rm -r data/raw/train/LA/example_* data/dataset    # ลบตัวอย่าง (ครั้งแรกครั้งเดียว)
# วางไฟล์ .jpg + .csv ลงใน data/raw/train/LA/
python src/prepare.py
python src/train.py --device mps       # Mac; เครื่องอื่นไม่ต้องใส่ --device
python src/predict.py path/to/image.jpg
```

## โครงสร้างโครงการ
```
├── src/
│   ├── prepare.py        แปลง raw -> dataset
│   ├── train.py          เทรน
│   └── predict.py        ใช้โมเดลตรวจจับ
├── docs/TRAIN_OTHER_DATA.md  คู่มือเทรนข้อมูลอื่น
├── tests/test_prepare.py ทดสอบการแปลงข้อมูล
├── data/
│   ├── label_preview.png จุดที่ต้อง label
│   ├── raw/              ต้นฉบับ (คุณวางเอง)
│   └── dataset/          พร้อมเทรน (prepare.py สร้าง)
├── weights/              โมเดลตั้งต้น (ดาวน์โหลดอัตโนมัติ)
├── runs/                 ผลเทรนและผลทำนาย
├── requirements.txt
└── yoloV10_Train_model.ipynb   ต้นฉบับอ้างอิง
```
`data/`, `weights/`, `runs/`, `*.pt` และ `kaggle.json` อยู่ใน `.gitignore`

## ติดตั้ง
ทดสอบกับ Python 3.12 และ ultralytics 8.4
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## ข้อมูล: raw และ dataset
| | `data/raw/` | `data/dataset/` |
|---|---|---|
| ใครสร้าง | คุณ | `prepare.py` |
| label | `.csv` จุดปลายเส้น | `.txt` กรอบแบบ YOLO |
| การจัดไฟล์ | รูปกับ label อยู่รวมกัน | แยก `images/` และ `labels/` |
| แบ่งชุด | ยังไม่แบ่ง | `train` / `val` |

```
data/
├── raw/train/LA/
│   ├── 216_LA.jpg
│   └── 216_LA.csv          ชื่อต้องตรงกับรูป
└── dataset/
    ├── data.yaml
    ├── images/{train,val}/216_LA.jpg
    └── labels/{train,val}/216_LA.txt
```
- รูปต้องเป็น `.jpg` (ตัวพิมพ์เล็ก) และอยู่ในโฟลเดอร์ที่ระบุโดยตรง โฟลเดอร์ย่อยจะไม่ถูกอ่าน
- `raw/` คือต้นฉบับ ควรสำรองไว้ ส่วน `dataset/` ลบแล้วสร้างใหม่ได้ (ยกเว้นกรณี label แบบวิธีที่ 2)
- ไฟล์ `example_*` เป็นภาพจำลอง ใช้ดูรูปแบบเท่านั้น **ต้องลบก่อนใส่ข้อมูลจริง**

## การ label
![label](data/label_preview.png)

| class | ข้อ |
|---|---|
| 0 | L1 |
| 1 | L2 |
| 2 | L3 |
| 3 | L4 |
| 4 | L5 |

### วิธีที่ 1: CSV (แบบ BUU-LSPINE)
ไม่มีหัวตาราง ไล่จาก L1 ถึง L5 ข้อละ 2 แถว รวม 10 แถว
```
x1,y1,x2,y2,0    <- ขอบบน (เส้นแดง): จุดซ้าย, จุดขวา
x1,y1,x2,y2,0    <- ขอบล่าง (เส้นน้ำเงิน): จุดซ้าย, จุดขวา
```
- พิกัดอยู่ในช่วง 0-1: `x = พิกเซล x / ความกว้างรูป`, `y = พิกเซล y / ความสูงรูป`
- ตัวอย่าง: รูปกว้าง 480 จุดอยู่ที่พิกเซล x=120 จะได้ 0.25
- คอลัมน์ที่ 5 สคริปต์ไม่ได้ใช้
- ต้องเริ่มจาก L1 และเรียงลำดับ ถ้าข้ามข้อ เลข class จะเลื่อน
- แถวที่เกิน 10 หรือแถวเดี่ยวท้ายไฟล์จะถูกข้าม

`prepare.py` สร้างกรอบที่ครอบจุดทั้ง 4 ของแต่ละข้อ

### วิธีที่ 2: ตีกรอบเอง
ใช้ CVAT, Label Studio หรือ labelImg แล้ว export แบบ YOLO 1 บรรทัดต่อ 1 กรอบ
```
class x_center y_center width height
0 0.487812 0.146054 0.335978 0.159171
```
วางรูปและ `.txt` ลง `data/dataset/` ตามโครงสร้างข้างบน แบ่ง train/val เอง แล้วเขียน `data/dataset/data.yaml`
```yaml
train: images/train
val: images/val
nc: 5
names: ['L1', 'L2', 'L3', 'L4', 'L5']
```
ไม่ต้องรัน `prepare.py` และกรณีนี้ `dataset/` คือต้นฉบับ **ห้ามลบ**

## เตรียมข้อมูล
### ดาวน์โหลด BUU-LSPINE (แบบเดียวกับ notebook)
ต้องมี `~/.kaggle/kaggle.json` และ `pip install kaggle`
```bash
kaggle competitions download lumbar -p data
unzip data/lumbar.zip -d data
rm data/raw/train/LA/example_*
rmdir data/raw/train/LA data/raw/train    # ลบโฟลเดอร์เปล่า เพื่อให้ mv วางทับได้
mv "data/BUU-LSPINE (Vertebral position)"/* data/raw/
```
ถ้า `rmdir` แจ้งว่าโฟลเดอร์ไม่ว่าง แปลว่ามีข้อมูลอยู่แล้ว อย่าเพิ่งรัน `mv`

### แปลงเป็น dataset
```bash
python src/prepare.py
```
| ตัวเลือก | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `--raw` | `data/raw/train/LA` | โฟลเดอร์รูปและ CSV |
| `--out` | `data/dataset` | ปลายทาง (ต้องยังไม่มี) |
| `--val-ratio` | `0.2` | สัดส่วนชุด val |
| `--seed` | `42` | ค่าสุ่ม ใช้ค่าเดิมกับไฟล์เดิมจะได้การแบ่งเดิม |

ไฟล์ที่ไม่มี CSV หรือ CSV ผิดรูปแบบจะถูกข้ามพร้อมข้อความ `ข้าม ...` ควรอ่านก่อนเทรน
ถ้าเพิ่มหรือแก้ข้อมูลใน `raw/` ให้ลบ `data/dataset` แล้วรันใหม่

## เทรน
```bash
python src/train.py
```
| ตัวเลือก | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `--data` | `data/dataset/data.yaml` | ชุดข้อมูล |
| `--weights` | `weights/yolo26m.pt` | โมเดลตั้งต้น |
| `--epochs` | `20` | จำนวนรอบ |
| `--imgsz` | `736` | ขนาดภาพ (พหุคูณของ 32) |
| `--batch` | `8` | จำนวนภาพต่อครั้ง หน่วยความจำไม่พอให้ลด |
| `--device` | อัตโนมัติ (GPU NVIDIA หรือ CPU) | `0`, `cpu`, `mps` |
| `--name` | `LA` | ชื่อโฟลเดอร์ใน `runs/` |
| `--resume` | ปิด | เทรนต่อจากที่ค้าง |

ค่าที่กำหนดไว้ในโค้ด: optimizer SGD, `lr0=0.01`, `lrf=0.01`, `cache=True` (เก็บภาพใน RAM)

ขนาดโมเดลจากเล็กไปใหญ่: `n`, `s`, `m`, `l`, `x` ยิ่งใหญ่ยิ่งช้าและใช้หน่วยความจำมาก
```bash
python src/train.py --weights weights/yolo26n.pt --name LA-n     # เล็ก เทรนเร็ว
python src/train.py --weights weights/yolov10m.pt --name LA-v10  # เทียบกับ v10
python src/train.py --weights runs/LA/weights/last.pt --resume   # เทรนต่อ
```
ชื่อซ้ำจะได้โฟลเดอร์ใหม่ (`LA-2`, `LA-3`) ไม่เขียนทับของเดิม

## อ่านผลการเทรน
ไฟล์ใน `runs/LA/`
| ไฟล์ | คืออะไร |
|---|---|
| `weights/best.pt` | โมเดลที่คะแนน val ดีที่สุด ใช้ตัวนี้ |
| `weights/last.pt` | โมเดลรอบล่าสุด ใช้เทรนต่อ |
| `results.svg`, `results.csv` | กราฟและตัวเลขแต่ละ epoch |
| `confusion_matrix.svg` | ข้อไหนถูกทายสลับกับข้อไหน |
| `labels.jpg` | การกระจายของกรอบในชุดเทรน |

| ค่า | ความหมาย |
|---|---|
| Precision (P) | กรอบที่โมเดลตอบ ถูกกี่ส่วน |
| Recall (R) | กระดูกที่มีจริง เจอกี่ส่วน |
| mAP50 | ความแม่นเมื่อกรอบซ้อนกับของจริงอย่างน้อย 50% |
| mAP50-95 | เฉลี่ยที่เกณฑ์ 50-95% เข้มกว่า เหมาะใช้เทียบโมเดล |

ค่าอ้างอิงจาก notebook (yolov10n, 20 epochs, val 82 รูป): mAP50 0.904, mAP50-95 0.765
เทียบตรง ๆ ไม่ได้ เพราะ `prepare.py` ใช้จุดครบทั้ง 4 จุดในการสร้างกรอบ (notebook ใช้ไม่ครบ) และแบ่งชุดต่างกัน

## ใช้โมเดล
ต้องเทรนก่อนจนมี `runs/LA/weights/best.pt`
```bash
python src/predict.py path/to/image.jpg          # รูปเดียว
python src/predict.py path/to/video.mp4          # วิดีโอ
python src/predict.py path/to/folder --weights runs/LA-2/weights/best.pt --conf 0.5
```
| ตัวเลือก | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `source` | (ต้องระบุ) | รูป โฟลเดอร์ หรือวิดีโอ (`.mp4`, `.avi`, `.mov`) |
| `--weights` | `runs/LA/weights/best.pt` | โมเดลที่เทรนแล้ว |
| `--conf` | `0.25` | ความมั่นใจขั้นต่ำ สูงขึ้นจะได้กรอบน้อยลง |

ผลอยู่ใน `runs/predict/` (ครั้งต่อไป `predict-2`): รูปหรือวิดีโอที่ตีกรอบแล้ว (วิดีโอบน Mac ได้ `.mp4` ระบบอื่นได้ `.avi`) และ `labels/*.txt` รูปแบบ
`class x_center y_center width height confidence`

วิดีโอจะได้ `.txt` แยกทีละเฟรม และเฟรมที่ไม่เจออะไรจะไม่มีไฟล์
โมเดลเรียนจากภาพเอกซเรย์นิ่ง ความแม่นบนวิดีโอ (เช่น fluoroscopy) ต้องทดสอบเอง

## เทรนบน Colab
1. บีบอัด `src/`, `requirements.txt`, `data/raw/` เป็น `project.zip`
2. เปิด Colab เลือก Runtime > Change runtime type > GPU แล้วอัปโหลด zip
3. รัน
```
!unzip -q project.zip
!pip install -r requirements.txt
!python src/prepare.py
!python src/train.py
```
4. ดาวน์โหลด `runs/LA/weights/best.pt` หรือคัดลอกไป Google Drive ก่อน session หมด

ภาพเอกซเรย์เป็นข้อมูลผู้ป่วย ตรวจเงื่อนไขของชุดข้อมูลก่อนอัปโหลดขึ้นบริการภายนอก

## แก้ปัญหา
| อาการ | วิธีแก้ |
|---|---|
| `... มีอยู่แล้ว ลบก่อนหรือใช้ --out อื่น` | ลบ `data/dataset` แล้วรันใหม่ |
| `พบคู่ .jpg/.csv ที่ใช้ได้ไม่ถึง 2 คู่` | ตรวจตำแหน่งและชื่อไฟล์ |
| `ข้าม ...: พิกัดอยู่นอกช่วง 0-1` | CSV ยังเป็นพิกเซล ให้หารด้วยขนาดรูป |
| `ไม่พบโมเดล` ตอนทำนาย | เทรนก่อน หรือระบุ `--weights` ให้ตรงโฟลเดอร์ |
| `No module named 'ultralytics'` | `source .venv/bin/activate` |
| หน่วยความจำไม่พอ | ลด `--batch` หรือ `--imgsz` หรือใช้โมเดลเล็กลง |

ทดสอบการแปลงข้อมูล:
```bash
python tests/test_prepare.py     # ต้องลงท้ายด้วย OK
```

## ข้อจำกัด
- มีแค่ train/val และ `best.pt` เลือกจาก val คะแนนจึงอาจสูงกว่าความจริง ก่อนรายงานผลควรกันชุด test แยกไว้
- ค่าเริ่มต้นใช้ภาพด้านข้าง (LA) อย่างเดียว
- ยังไม่ได้ทดสอบความแม่นยำกับข้อมูลจริง และไม่ใช่เครื่องมือสำหรับวินิจฉัยโรค
