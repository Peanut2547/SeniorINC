# Phase 4 — คู่มือเตรียมและแปลง YOLO11n-seg สำหรับ OAK-D + Raspberry Pi 5 + Hailo-8

อัปเดต: 11 ธันวาคม 2026  
สถานะเอกสาร: แผนและคู่มือก่อนเริ่มแปลงโมเดล — ยังไม่มีการแปลงหรือแก้ integration code

## 1. สรุปคำตอบและข้อสรุปหลัก

ระบบเป้าหมายควรแบ่งหน้าที่ดังนี้:

```text
OAK-D (RVC2)
  ├─ RGB
  ├─ Stereo depth
  └─ RGB-depth synchronization
          ↓
Raspberry Pi 5
  ├─ Preprocessing
  ├─ จับ sequence/timestamp
  ├─ Post-processing
  ├─ Depth features / tracking / fusion
  └─ ส่งภาพเข้า Hailo-8
          ↓
Hailo-8
  └─ รัน YOLO inference จากไฟล์ HEF
```

ข้อสรุปที่ต้องจำ:

1. Hailo-8 เป็น inference accelerator ไม่ใช่อุปกรณ์สำหรับ Train โมเดล
2. Raspberry Pi 5 สามารถรัน ONNX ด้วย CPU เพื่อทดสอบได้ แต่ไม่ใช้ Hailo-8 และอาจทำให้ FPS ลดลง
3. HailoRT ไม่สามารถโหลด `.pt` หรือ `.onnx` โดยตรง ต้องใช้ `.hef`
4. Hailo Dataflow Compiler (DFC) ไม่รองรับ ARM64 ของ Raspberry Pi ต้องแปลงบน Linux `x86_64` หรือใช้ managed export
5. สำหรับ Ultralytics `YOLO11n-seg` แนะนำให้เริ่มจาก `.pt → Hailo export → HEF` เพราะง่ายกว่า manual `.onnx → HEF`
6. Ultralytics จะสร้าง ONNX เป็น intermediate ภายใน workflow แล้วส่งต่อให้ DFC จัดการ
7. ถ้ามีเฉพาะ ONNX ยังสามารถแปลงได้ แต่ต้องจัดการ graph, calibration, model script และ post-processing มากขึ้น
8. ต้องระบุ target เป็น `hailo8` โดยตรง ห้ามปล่อยค่า default เป็น `hailo8l`
9. ต้องใช้ calibration images จาก OAK-D และสภาพแวดล้อมใกล้เคียงการใช้งานจริง
10. ก่อนแปลงต้องยืนยันว่าโมเดลเป็น segmentation จริง ไม่ใช่ detection ที่ถูกตั้งชื่อคล้าย segmentation

---

## 2. สถานะระบบที่ทราบในปัจจุบัน

### Hardware

- Raspberry Pi 5
- Ubuntu 24.04 LTS, ARM64 (`aarch64`)
- OAK-D / DepthAI platform RVC2
- Hailo-8, 26 TOPS
- OAK-D ส่ง RGB + aligned depth เข้าสู่ Pi

### Software ที่เคยตรวจพบ

- HailoRT CLI: `4.24.0`
- Hailo-8 ปรากฏใน PCIe enumeration
- Conda environment `seniorinc` ใช้ Python 3.12
- ใน environment ดังกล่าวยังไม่พบ `hailo_platform`, `ultralytics`, `onnx` และ `onnxruntime` ตอนที่ตรวจครั้งก่อน

### Model artifacts

- มีไฟล์ `.pt`
- มีไฟล์ `.onnx`
- ผู้ใช้ระบุว่า architecture คือ `YOLO11n-seg`
- ก่อนหน้านี้ผลที่เห็นมีเพียง object detection ดังนั้น task และ mask output ยังต้องตรวจยืนยัน

ข้อควรระวัง: ชื่อไฟล์หรือชื่อ architecture ไม่เพียงพอที่จะยืนยันว่า checkpoint ให้ segmentation mask จริง ต้องตรวจ `model.task` และ `result.masks`

---

## 3. หน้าที่ของไฟล์แต่ละชนิด

| ไฟล์ | ใช้ทำอะไร | ใช้ที่ไหน |
|---|---|---|
| `.pt` | PyTorch/Ultralytics checkpoint มี weights, task, classes และ metadata | Training PC / validation / จุดเริ่มต้น export |
| `.onnx` | Graph กลางที่ย้ายข้าม runtime ได้ | ONNX Runtime, DFC input, model inspection |
| `.har` | Hailo Archive ระหว่าง parse/optimize | เครื่อง x86 ที่ติดตั้ง DFC |
| `.hef` | Hailo Executable Format ที่ compile สำหรับชิปเป้าหมาย | Raspberry Pi + Hailo-8 |
| `.blob` / NNArchive | รูปแบบโมเดลสำหรับชิปภายใน OAK-D/RVC | OAK-D; ไม่ใช่เส้นทางหลักของระบบนี้ |

HEF เป็น hardware-specific artifact:

- HEF สำหรับ `hailo8` ใช้กับ Hailo-8
- HEF สำหรับ `hailo8l` ใช้กับ Hailo-8L
- ไม่ควรใช้ข้ามรุ่น แม้ชื่อรุ่นใกล้กัน

---

## 4. ตรวจว่าโมเดลเป็น YOLO11n-seg จริงหรือไม่

ทำขั้นตอนนี้บนเครื่องที่เปิด `.pt` ด้วย Ultralytics ได้ ก่อนเริ่ม export:

```python
from ultralytics import YOLO

model = YOLO("best.pt")

print("Task:", model.task)
print("Classes:", model.names)

result = model.predict(
    source="oakd_test.jpg",
    imgsz=640,
    conf=0.25,
    save=True,
)[0]

print("Boxes:", result.boxes is not None)
print("Masks:", result.masks is not None)
```

ผลที่ต้องการ:

```text
Task: segment
Boxes: True
Masks: True
```

ถ้าได้ `Task: detect`:

- ไฟล์นั้นเป็น object detection checkpoint
- สามารถใช้เป็น Phase 4A detection baseline ได้
- ไม่สามารถสร้าง segmentation mask ได้
- ควรกำหนด `mask=None` ใน `DetectionPacket`

ถ้าได้ `Task: segment` แต่ `Masks: False`:

- ภาพอาจไม่มี detection ที่ผ่าน threshold
- ขั้นแสดงผลอาจอ่านเฉพาะ box
- dataset หรือ class mapping อาจผิด
- ควรลด threshold เพื่อวิเคราะห์เท่านั้น แล้วตรวจภาพที่รู้ว่ามีวัตถุจริง
- อย่า compile จนกว่าจะยืนยัน mask output ได้

ควรตรวจ class order ให้ตรงกับระบบ เช่น:

```yaml
0: flame
1: smoke
2: dust
```

`normal`, `background` และ `unknown` ไม่ควรเป็น segmentation class แต่ควรใช้ภาพไม่มี annotation เป็น negative samples

---

## 5. ตรวจไฟล์ ONNX ก่อนใช้

### 5.1 ตรวจโครงสร้างด้วย ONNX checker

```python
import onnx

model = onnx.load("best.onnx")
onnx.checker.check_model(model)
print("ONNX checker: OK")

for tensor in model.graph.input:
    print("INPUT :", tensor.name, tensor.type)

for tensor in model.graph.output:
    print("OUTPUT:", tensor.name, tensor.type)
```

### 5.2 ตรวจด้วย ONNX Runtime

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "best.onnx",
    providers=["CPUExecutionProvider"],
)

for item in session.get_inputs():
    print("INPUT", item.name, item.shape, item.type)

for item in session.get_outputs():
    print("OUTPUT", item.name, item.shape, item.type)
```

ต้องบันทึกข้อมูลเหล่านี้:

- Input tensor name
- Input shape เช่น `1×3×640×640`
- Input dtype
- RGB หรือ BGR
- Normalize เป็น `0–1` หรือรูปแบบอื่น
- Static หรือ dynamic axes
- Output tensor names และ shapes
- มี NMS ฝังอยู่หรือไม่
- Mask coefficients และ mask prototype อยู่ output ใด

การรัน ONNX บน Pi CPU ใช้เป็น functional baseline ได้ แต่ไม่ใช่ final deployment เพราะไม่ได้ใช้ Hailo-8

---

## 6. Workflow ที่แนะนำ: `.pt → HEF` ผ่าน Ultralytics

นี่เป็นเส้นทางที่แนะนำสำหรับ custom-trained `YOLO11n-seg`

### 6.1 เหตุผลที่แนะนำ

- `.pt` ยังเก็บ task information
- เก็บ class names และจำนวน classes
- เก็บ image size และ model family
- Ultralytics จัดการ intermediate ONNX
- สร้าง metadata สำหรับ runtime
- ลดโอกาสเลือก output nodes ผิด
- ลดงาน model script และ post-processing configuration

### 6.2 เครื่องที่ต้องใช้

- Linux `x86_64`
- RAM อย่างน้อย 16 GB; 32 GB เหมาะกว่า
- Hailo DFC `3.x` สำหรับ Hailo-8/Hailo-8L
- Ultralytics รุ่นที่รองรับ Hailo export
- GPU มีประโยชน์ต่อ optimization แต่ไม่ใช่ Hailo-8

ไม่สามารถทำขั้นนี้บน Raspberry Pi ARM64 ได้

### 6.3 Environment แนะนำ

สร้าง environment แยกจาก environment บน Pi:

```bash
python3 -m venv .venv-hailo-export
source .venv-hailo-export/bin/activate
python -m pip install --upgrade pip
python -m pip install ultralytics
python -m pip install /path/to/hailo_dataflow_compiler-3.x.x.whl
```

หมายเหตุ:

- DFC wheel ต้องดาวน์โหลดจาก Hailo Developer Zone
- เวอร์ชัน Python ต้องตรงกับ wheel
- อย่า upgrade dependency แบบสุ่มหลัง export สำเร็จ
- บันทึก `pip freeze` และ DFC version ทุกครั้ง

### 6.4 คำสั่ง export

```bash
yolo export \
  model=/path/to/best.pt \
  format=hailo \
  name=hailo8 \
  imgsz=640 \
  data=/path/to/data.yaml
```

ความหมาย:

- `format=hailo`: ขอ output เป็น HEF
- `name=hailo8`: ระบุ target เป็น Hailo-8 โดยตรง
- `imgsz=640`: HEF มี fixed input shape
- `data=data.yaml`: ใช้ dataset ของโครงการสำหรับ INT8 calibration

ข้อห้าม:

- ห้ามละ `name=hailo8` เพราะค่า default อาจเป็น `hailo8l`
- ห้ามใช้ calibration dataset ที่ไม่ใกล้เคียงภาพ OAK-D
- ห้ามใช้ dynamic input หรือ batch มากกว่า 1 สำหรับ workflow นี้
- ห้ามเปลี่ยน preprocessing หลัง calibration โดยไม่ export ใหม่

### 6.5 Output ที่คาดหวัง

ชื่อโฟลเดอร์ขึ้นกับชื่อโมเดลและ Ultralytics version แต่ควรมีอย่างน้อย:

```text
best_hailo_model/
├── best.hef
└── metadata.yaml
```

ควรคัดลอกทั้งโฟลเดอร์ไป Pi เพราะ metadata อาจเก็บ:

- Class names
- Task
- Input size
- Batch size
- Stride
- Target Hailo architecture
- Export arguments

### 6.6 สิ่งที่เกิดภายใน

```text
best.pt
  ↓ Ultralytics export
Intermediate ONNX
  ↓ Hailo DFC parse
HAR
  ↓ INT8 optimization + calibration
Optimized HAR
  ↓ compile target=hailo8
HEF + metadata
```

จากมุมมองผู้ใช้เป็น `.pt → HEF` แต่ภายในยังมี ONNX/HAR เป็น intermediate

---

## 7. Workflow สำรอง: Manual `.onnx → HEF`

ใช้เมื่อ:

- ไม่มีไฟล์ `.pt`
- `.pt` เปิดไม่ได้
- Direct Hailo export ไม่รองรับ custom layer
- ต้องควบคุม graph และ quantization เอง
- ต้องใช้ ONNX ที่ถูกแก้ graph มาแล้ว

### 7.1 ขั้นตอนหลัก

```text
best.onnx
  ↓ Parse
Parsed HAR
  ↓ Model script / ALLS
  ↓ Optimize + INT8 calibration
Optimized HAR
  ↓ Compile target=hailo8
best.hef
```

### 7.2 สิ่งที่ต้องจัดการเอง

- Start node names
- End node names
- Unsupported operators
- Input normalization
- RGB/BGR conversion
- Letterbox/resize
- Quantization parameters
- Calibration loader
- YOLO output tensor order
- Box decoding
- NMS configuration
- Mask coefficients
- Mask prototypes
- Host-side segmentation decoding
- Class names และ metadata

### 7.3 Hailo Model Zoo

ถ้าใช้ Hailo Model Zoo ต้องเลือก branch/config สำหรับ Hailo-8:

- Hailo-8/8L ใช้ Model Zoo `v2.x`
- Hailo-8/8L ใช้ DFC `v3.x`
- ห้ามใช้ master configuration ที่ตั้งเป้า Hailo-10/Hailo-15 โดยไม่ตรวจ

คำสั่งจริงขึ้นกับเวอร์ชัน Model Zoo และ YAML ของโมเดล จึงไม่ควรคัดลอกคำสั่งจากคนละ release โดยตรง ต้องตรวจ:

```bash
hailomz info yolov11n_seg
hailomz parse yolov11n_seg --hw-arch hailo8
```

สำหรับ custom ONNX อาจต้องระบุ checkpoint, calibration path, YAML และจำนวน classes เพิ่มเติมตาม DFC/Model Zoo release ที่ติดตั้ง

### 7.4 ความยากเทียบกับ direct export

| หัวข้อ | `.pt → Hailo export` | Manual `.onnx → HEF` |
|---|---:|---:|
| เก็บ class metadata | อัตโนมัติ | ทำเอง |
| รู้ task/model family | อัตโนมัติ | ต้องระบุ |
| Output nodes | จัดการให้ | ต้องตรวจเอง |
| Calibration | ส่ง `data.yaml` | ทำ loader/config เอง |
| Segmentation decode | มี metadata ช่วย | ต้องจับ tensor เอง |
| Debug difficulty | ปานกลาง | สูง |
| เหมาะกับกรณีนี้ | ใช่ | fallback |

---

## 8. Calibration dataset

Hailo-8 รันโมเดล INT8 จึงต้องมีภาพสำหรับ calibration

### 8.1 ภาพที่ควรมี

- ภาพจาก OAK-D จริง
- Flame ขนาดเล็กและใหญ่
- Smoke บางและหนา
- Dust หลายระดับ
- ระยะใกล้/กลาง/ไกล
- กลางวัน/กลางคืน
- แสงสะท้อน
- ไอน้ำ/หมอก
- วัตถุสีแดงหรือสีส้ม
- ฉากปกติที่ไม่มีเหตุการณ์

ควรใช้หลายร้อยภาพ และประมาณ 1,024 ภาพเมื่อเตรียม production-quality calibration ได้

### 8.2 สิ่งที่ calibration images ไม่จำเป็นต้องมี

- ไม่จำเป็นต้องมี labels สำหรับ quantization ทุกภาพ
- ไม่จำเป็นต้องเป็น train split เท่านั้น

แต่ต้องเป็นตัวแทน distribution จริง และควรแยก validation set สำหรับเปรียบเทียบ accuracy

### 8.3 ความผิดพลาดที่พบบ่อย

- ใช้ COCO calibration กับโมเดล Fire/Smoke/Dust
- ใช้ภาพจากอินเทอร์เน็ตล้วน แต่ deploy กับ OAK-D
- ภาพ calibration มีแต่ positive ไม่มีฉากปกติ
- preprocessing calibration ไม่ตรง runtime
- normalize ซ้ำทั้งใน graph และ host

---

## 9. Preprocessing สำหรับ OAK-D

ภาพปัจจุบันจาก OAK-D มีขนาดประมาณ `640×360` แต่ YOLO11n-seg มักใช้ input `640×640`

แนะนำ letterbox:

```text
640×360 RGB frame
    ↓ preserve aspect ratio
640×360 content
    ↓ add top/bottom padding
640×640 model input
```

ห้ามยืด `640×360 → 640×640` โดยตรง เพราะ:

- รูปร่าง flame/smoke ผิดสัดส่วน
- Bounding box และ mask ผิดรูป
- Mapping กลับไป depth frame ยากขึ้น

ต้องเก็บ transform metadata ต่อเฟรม:

```python
PreprocessTransform(
    scale,
    pad_x,
    pad_y,
    source_width,
    source_height,
    model_width,
    model_height,
)
```

หลัง inference ต้อง:

1. Decode boxes/masks ในพิกัดโมเดล
2. ลบ padding
3. หารด้วย scale
4. Clamp ให้อยู่ใน `640×360`
5. ใช้ mask ที่แปลงแล้วกับ aligned depth

### Color order

ต้องตรวจ pipeline จริง:

- DepthAI อาจ transport เป็น NV12
- `packet.rgb` ที่ผ่าน OpenCV อาจเป็น BGR
- YOLO export โดยทั่วไปคาดหวัง RGB

จึงต้องกำหนดจุดแปลงสีเพียงครั้งเดียว และบันทึกใน metadata

---

## 10. Segmentation post-processing

YOLO11n-seg ให้ข้อมูลมากกว่า bounding box:

- Box distributions
- Class scores
- Mask coefficients
- Mask prototypes

บน Hailo-8 network inference ทำบน NPU แต่การ decode segmentation บางส่วนทำบน host CPU

ต้องวัดสองค่าแยกกัน:

```text
NPU inference latency
End-to-end latency = preprocess + NPU + decode + resize mask + visualization
```

อย่าวัดเฉพาะเวลา Hailo inference แล้วสรุปว่า pipeline ทำได้ 30 FPS เพราะ mask decoding และการวาดผลอาจเป็น bottleneck บน Pi

---

## 11. Runtime บน Raspberry Pi 5

### 11.1 ตรวจ Hailo device

รันใน Terminal ปกติของ Pi:

```bash
lspci -nn | grep -i hailo
ls -l /dev/hailo*
hailortcli --version
hailortcli fw-control identify
```

ต้องตรวจว่า:

- PCIe เห็น Hailo-8
- มี device node
- Driver โหลดแล้ว
- Firmware/HailoRT สื่อสารได้

### 11.2 Python compatibility

PyHailoRT wheel ต้องตรงกับ:

- HailoRT version
- Python major/minor version
- ARM64 architecture

อย่าติดตั้ง wheel แบบสุ่มลง Conda Python 3.12 หากไม่มี wheel ที่ตรงกัน ควรสร้าง Hailo runtime environment แยกและทดสอบ official example ก่อน

### 11.3 Artifact deployment

แนะนำโครงสร้าง:

```text
models/fire_smoke_dust_v1/
├── best.pt
├── best.onnx
├── best.hef
├── metadata.yaml
├── data.yaml
├── classes.json
├── preprocessing.json
├── build_manifest.json
├── metrics.json
└── hashes.sha256
```

บน Pi ต้องใช้เฉพาะ artifact ที่จำเป็นต่อ runtime แต่ควรเก็บชุดเต็มใน model registry หรือที่จัดเก็บของโปรเจกต์

---

## 12. การเชื่อมกับ OAK-D pipeline

โครงสร้างข้อมูลที่แนะนำ:

```python
Detection(
    class_id: int,
    class_name: str,
    score: float,
    bbox_xyxy: tuple[float, float, float, float],
    mask: object | None,
)

DetectionPacket(
    seq: int,
    timestamp: float,
    inference_ms: float,
    detections: list[Detection],
)
```

Workflow:

```text
FramePacket(seq, timestamp, rgb, depth_mm, depth_coverage)
    ↓ copy seq/timestamp before enqueue
Preprocess RGB
    ↓
Hailo inference
    ↓
Decode detection + mask
    ↓ restore 640×360 coordinates
DetectionPacket(seq, timestamp, ...)
    ↓
Match with buffered FramePacket
    ↓
Use mask on aligned depth
```

ข้อกำหนด:

- ห้ามใช้ “latest depth” กับ detection เก่าโดยไม่ตรวจ timestamp
- Queue ต้องมีขนาดจำกัด
- เมื่อ AI ช้ากว่ากล้องควร drop frame เก่า ไม่สะสม latency
- ต้องเก็บ `seq` และ device timestamp ตลอดทาง
- ถ้า mask quality ต่ำ ให้ depth result เป็น `UNKNOWN` ไม่ใช่ระยะ 0 หรือระยะไกล

---

## 13. Validation หลังแปลง

สร้าง golden validation set จาก OAK-D ประมาณ 50–100 ภาพ แล้วรันลำดับเดียวกัน:

```text
PyTorch .pt
    ↓ compare
ONNX
    ↓ compare
Hailo HEF
```

### 13.1 ตรวจผลลัพธ์

- Class ID และ class name
- Detection count
- Confidence score
- Bounding-box position
- Mask alignment
- Mask area
- False positive/false negative
- ผลบน hard negatives

### 13.2 Metrics

- Box precision/recall
- Box mAP50 และ mAP50-95
- Mask precision/recall
- Mask mAP50 และ mAP50-95
- Per-class metrics
- Quantization accuracy drop
- NPU inference latency
- End-to-end latency
- AI FPS
- Display FPS
- CPU/RAM/temperature
- Dropped frames
- Queue depth/data age

### 13.3 Acceptance criteria เบื้องต้น

- HEF โหลดบน Hailo-8 ได้
- Classes ตรงกับ `.pt`
- Mask อยู่ตรงตำแหน่ง RGB หลังนำ padding ออก
- Detection ใช้ depth จากเฟรมเดียวกัน
- Queue ไม่สะสม latency
- End-to-end FPS ไม่น้อยกว่า 15 FPS อย่างเสถียร
- Quantized HEF ไม่สูญเสีย accuracy จนกระทบ use case

---

## 14. Failure modes และแนวทางแก้

### 14.1 พยายาม export บน Pi

อาการ:

```text
Hailo export is only supported on Linux x86_64
```

แนวทาง:

- ใช้ Linux x86_64 workstation
- ใช้ VM/WSL2 เฉพาะเมื่อ DFC release รองรับ
- ใช้ managed Hailo export

### 14.2 HEF compile สำหรับ Hailo-8L

สาเหตุ: ไม่ได้กำหนด `name=hailo8`

แนวทาง: export ใหม่โดยระบุ target ให้ถูก

### 14.3 โมเดลไม่มี mask

ตรวจ:

```python
print(model.task)
print(result.masks is not None)
```

ถ้า task เป็น detect ให้ใช้เป็น detection baseline หรือหา/train segmentation checkpoint ใหม่

### 14.4 Accuracy ลดหลัง INT8

ตรวจ:

- Calibration distribution
- Input normalization
- RGB/BGR
- Letterbox
- จำนวน calibration images
- Quantization log/SNR

### 14.5 Mask ไม่ตรงกับภาพ/depth

สาเหตุที่พบบ่อย:

- ไม่ลบ padding
- Scale width/height ผิด
- RGB กับ depth คนละ timestamp
- ใช้ภาพ resize แบบยืด
- Output mask ถูก transpose

### 14.6 CPU สูงแม้ใช้ Hailo

สาเหตุ:

- Segmentation decode อยู่บน CPU
- Resize mask ทุก detection ที่ full resolution
- วาด transparency ทุกเฟรม
- บันทึกภาพพร้อม inference
- Queue สะสม

แนวทาง:

- วัด preprocess/NPU/postprocess แยกกัน
- Decode เฉพาะ detection ที่ผ่าน threshold
- ลดงาน visualization
- ใช้ latest-frame queue
- หลีกเลี่ยงการเขียนไฟล์ใน fast loop

### 14.7 PyHailoRT import ไม่ได้

สาเหตุ:

- Wheel ไม่ตรง Python version
- Wheel เป็น x86 แต่เครื่องเป็น ARM64
- HailoRT runtime กับ Python wheel คนละรุ่น
- Conda library path ชนกับ system library

แนวทาง:

- ตรวจชื่อ wheel
- ใช้ environment แยก
- จับคู่ HailoRT/PyHailoRT version
- ทดสอบ official Hailo example ก่อนรวมกับ DepthAI

### 14.8 ONNX มี dynamic axes หรือ batch ไม่ใช่ 1

HEF ใช้ fixed input shape จึงควร export ด้วย batch 1 และขนาดคงที่ เช่น `640×640`

---

## 15. Build manifest ที่ควรบันทึก

ตัวอย่าง `build_manifest.json`:

```json
{
  "project": "SeniorINC",
  "model_name": "yolo11n-seg",
  "model_version": "fire_smoke_dust_v1",
  "task": "segment",
  "classes": ["flame", "smoke", "dust"],
  "input_shape": [1, 3, 640, 640],
  "source_frame": [640, 360],
  "preprocess": {
    "resize": "letterbox",
    "color": "RGB",
    "normalization": "0-1"
  },
  "target": "hailo8",
  "hailort_version": "4.24.0",
  "dataflow_compiler": "3.x",
  "model_zoo": "2.x",
  "calibration_dataset": "oakd_calibration_v1",
  "calibration_image_count": 0,
  "source_pt_sha256": "TO_BE_FILLED",
  "source_onnx_sha256": "TO_BE_FILLED",
  "hef_sha256": "TO_BE_FILLED"
}
```

หลัง build จริงต้องแทน `3.x`, `2.x` และค่า hash ด้วยเวอร์ชันที่ใช้จริง

---

## 16. ลำดับงานที่แนะนำสำหรับโครงการนี้

### Phase 4.0 — Model preflight

- [ ] ยืนยัน `.pt` เป็น `task=segment`
- [ ] ยืนยัน `result.masks` มีข้อมูล
- [ ] ตรวจ classes และ class order
- [ ] ตรวจ `.onnx` ด้วย ONNX checker
- [ ] ตรวจ ONNX input/output shapes
- [ ] รัน `.pt` และ `.onnx` ด้วยภาพ OAK-D ชุดเดียวกัน

### Phase 4.1 — Calibration preparation

- [ ] เลือกภาพ OAK-D ที่หลากหลาย
- [ ] รวม positive และ hard-negative scenes
- [ ] ตรวจ preprocessing ให้ตรง runtime
- [ ] สร้าง golden validation set แยกออกมา

### Phase 4.2 — Export environment

- [ ] เตรียม Linux x86_64
- [ ] Pin Python/Ultralytics/DFC versions
- [ ] ตรวจ RAM และพื้นที่ดิสก์
- [ ] บันทึก `pip freeze`

### Phase 4.3 — Preferred export

- [ ] Export `.pt → HEF` ด้วย `format=hailo`
- [ ] ระบุ `name=hailo8`
- [ ] ระบุ `data=data.yaml`
- [ ] เก็บ HEF, metadata และ build logs
- [ ] คำนวณ SHA-256 artifacts

### Phase 4.4 — Accuracy comparison

- [ ] เปรียบเทียบ `.pt`, `.onnx`, `.hef`
- [ ] ตรวจ box/mask alignment
- [ ] วัด quantization accuracy drop
- [ ] อนุมัติหรือแก้ calibration/export

### Phase 4.5 — Pi deployment

- [ ] ตรวจ Hailo device/driver/runtime
- [ ] ติดตั้ง PyHailoRT ที่ตรงเวอร์ชัน
- [ ] ทดสอบ HEF กับภาพนิ่ง
- [ ] วัด inference/postprocess latency

### Phase 4.6 — OAK-D integration

- [ ] เพิ่ม bounded AI queue
- [ ] ส่ง `seq/timestamp` ไปกับ inference job
- [ ] สร้าง `DetectionPacket`
- [ ] แปลง mask กลับเป็น `640×360`
- [ ] ใช้ mask กับ aligned depth
- [ ] Benchmark end-to-end

---

## 17. คำแนะนำสุดท้าย

สำหรับสถานะปัจจุบัน:

1. อย่าเริ่มจาก manual ONNX conversion ถ้ายังมี `.pt` ที่เปิดได้
2. ยืนยันก่อนว่า `.pt` ให้ segmentation mask จริง
3. ใช้ `.pt → Hailo export → HEF` บน Linux x86_64
4. ใช้ ONNX เป็น validation artifact และ manual fallback
5. ใช้ OAK-D เป็นแหล่ง RGB/depth ไม่จำเป็นต้องย้าย AI inference เข้า OAK-D
6. ใช้ Hailo-8 สำหรับ AI inference และให้ Pi ทำ orchestration/post-processing
7. อย่ารวม live camera ก่อน HEF ผ่านการทดสอบด้วยภาพนิ่ง
8. อย่าตัดสินความสำเร็จจาก Hailo inference latency เพียงค่าเดียว ต้องวัด end-to-end รวม mask decoding

เส้นทางสั้นที่สุดที่ยังปลอดภัย:

```text
Verify PT segmentation
  → Validate ONNX
  → Prepare OAK-D calibration set
  → Direct Hailo export on x86_64
  → Compare PT/ONNX/HEF
  → Static-image test on Pi
  → Live OAK-D integration
```

---

## 18. เอกสารอ้างอิงทางการ

- Ultralytics — Hailo export integration: https://github.com/ultralytics/ultralytics/blob/main/docs/en/integrations/hailo.md
- Ultralytics — Model export: https://docs.ultralytics.com/modes/export/
- Hailo Model Zoo: https://github.com/hailo-ai/hailo_model_zoo
- Hailo-8 instance-segmentation models: https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_instance_segmentation.rst
- Hailo Apps configuration/version mapping: https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/config/config.yaml
- Hailo instance-segmentation example: https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/standalone_apps/instance_segmentation
- Luxonis model conversion for RVC platforms: https://docs.luxonis.com/software-v3/ai-inference/conversion/
- Luxonis NeuralNetwork node: https://docs.luxonis.com/software-v3/depthai/depthai-components/nodes/neural_network/

