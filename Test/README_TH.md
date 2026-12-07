# Spatio Sensor Project — VS Code + PlatformIO + Live Server

โปรเจกต์นี้ยึดโค้ด Sensor Controller ที่ผู้ใช้แนบมาเป็นหลัก โดยรักษาชื่อตัวแปร โครงสร้างการอ่าน Sensor, UART pins, baud rates, payload order และการคำนวณเดิมไว้ แล้วเพิ่มตัวเลือกการส่งข้อมูล 2 แบบ:

- **USB Serial:** ส่ง TLM1 binary ผ่าน USB-C ไปยัง Python Backend
- **Wi-Fi/TCP:** ส่ง TLM1 binary ผ่าน Hotspot/Wi-Fi ไปยัง Python Backend

หน้า Dashboard เป็น HTML/CSS/JavaScript เปิดด้วย VS Code Live Server ส่วน Python Backend ทำหน้าที่อ่าน COM Port หรือเปิด TCP Server แล้วส่งค่าที่ decode แล้วให้หน้าเว็บผ่าน HTTP API

## โครงสร้างโปรเจกต์

```text
Spatio_Sensor_Project_VSCode/
├── platformio.ini
├── src/
│   └── main.cpp
├── include/
│   └── telemetry_protocol.h
├── backend/
│   └── dashboard_server.py
├── frontend/
│   └── index.html
├── requirements.txt
├── run_backend.bat
├── .vscode/
│   ├── tasks.json
│   └── extensions.json
└── tests/
```

## 1. VS Code Extensions

ติดตั้ง Extensions:
1. **PlatformIO IDE** — สำหรับ Build/Upload Firmware ESP32
2. **Live Server** (Ritwick Dey) — สำหรับเปิดหน้า Dashboard

เปิด VS Code โดยเลือก `File > Open Folder...` แล้วเลือกโฟลเดอร์ `Spatio_Sensor_Project_VSCode` ทั้งโฟลเดอร์ ไม่ใช่เลือกเฉพาะ `src` หรือ `frontend`

## 2. Firmware: เลือก USB หรือ Wi-Fi

เปิด `src/main.cpp` แล้วแก้บรรทัด:

```cpp
#define SPATIO_TRANSPORT_MODE SPATIO_MODE_USB
```

เลือกอย่างใดอย่างหนึ่ง:

### USB mode

```cpp
#define SPATIO_TRANSPORT_MODE SPATIO_MODE_USB
```

- เสียบ USB-C ระหว่าง ESP32 กับคอมพิวเตอร์
- Firmware ส่ง TLM1 binary ที่ 115200 baud ผ่าน Serial
- Dashboard เลือก USB Serial และ COM Port
- ปิด Arduino Serial Monitor/Serial Plotter ก่อนเชื่อม Dashboard เพราะ COM Port ใช้ได้ครั้งละหนึ่งโปรแกรม

### Wi-Fi / Hotspot mode

เปลี่ยนเป็น:

```cpp
#define SPATIO_TRANSPORT_MODE SPATIO_MODE_WIFI
```

แล้วกรอกค่าของเครือข่ายของคุณในบล็อก Wi-Fi:

```cpp
#define WIFI_SSID       "YOUR_HOTSPOT_NAME"
#define WIFI_PASSWORD   "YOUR_HOTSPOT_PASSWORD"
#define TCP_SERVER_IP   "YOUR_PC_IPV4"
#define TCP_SERVER_PORT 5000
```

- `WIFI_SSID` / `WIFI_PASSWORD` คือ Hotspot ที่ ESP32 จะเข้าใช้งาน
- `TCP_SERVER_IP` คือ IPv4 ของคอมพิวเตอร์ที่เปิด Backend (ดูจาก `ipconfig` ใน adapter Wi-Fi)
- คอมพิวเตอร์และ ESP32 ต้องอยู่ในเครือข่ายเดียวกัน
- กด Start TCP Server จาก Dashboard ก่อน จากนั้นจึงเปิด/รีเซ็ต ESP32
- อนุญาต Python ผ่าน Windows Firewall บน Private network หาก Windows ถาม

**หมายเหตุ:** เปลี่ยนโหมดใน Firmware แล้วต้อง Build และ Upload ใหม่ทุกครั้ง

## 3. Build / Upload ESP32 ด้วย PlatformIO

`platformio.ini` ตั้งค่า:
- Board: `esp32dev` (ESP32 DevKit V1 / ESP-WROOM-32)
- Framework: Arduino
- Sensor library: Adafruit MLX90640

หลังติดตั้ง PlatformIO IDE:
- กดเครื่องหมาย Build (✓) เพื่อ Compile
- กด Upload (→) เพื่อ Upload
- หรือใช้ Terminal:
  - `pio run`
  - `pio run --target upload`

หาก PlatformIO ยังไม่รู้จักคำสั่ง `pio` ให้ใช้ปุ่ม Build/Upload ของ PlatformIO IDE ใน VS Code แทน

## 4. เปิด Python Backend

เปิด Terminal ที่โฟลเดอร์โปรเจกต์หลัก แล้วรัน:

```powershell
.\run_backend.bat
```

ครั้งแรกจะสร้าง `.venv` และติดตั้ง `pyserial` ให้อัตโนมัติ จากนั้นเปิด API ที่:

`http://127.0.0.1:8765`

ต้องเปิดหน้าต่าง Backend ค้างไว้ขณะใช้ Dashboard

## 5. เปิด Dashboard ผ่าน Live Server

1. เปิด `frontend/index.html` ใน VS Code
2. คลิกขวา แล้วเลือก `Open with Live Server`
3. Browser จะเปิดหน้าเว็บที่ URL คล้าย `http://127.0.0.1:5500/frontend/`
4. หน้าเว็บจะเชื่อมกับ Python Backend ที่ `http://127.0.0.1:8765` โดยอัตโนมัติ

Live Server เป็นตัวเสิร์ฟหน้าเว็บเท่านั้น จึงต้องเปิด Python Backend ควบคู่กันเสมอ

## 6. ตัวแปร Sensor ที่ Dashboard ใช้

Dashboard decode จาก TLM1 payload ตามลำดับและชนิดข้อมูลใน Firmware ที่แนบมา

### PMS5003ST — `PmsValues latestPMS`

Firmware:
- `latestPMS.pm1`
- `latestPMS.pm25`
- `latestPMS.pm10`
- `latestPMS.pc03`
- `latestPMS.pc05`
- `latestPMS.pc10`
- `latestPMS.pc25`
- `latestPMS.pc50`
- `latestPMS.pc100`
- `latestPMS.hcho_raw`
- `latestPMS.temperature_raw`
- `latestPMS.humidity_raw`

Dashboard/API fields:
- `pm1`, `pm25`, `pm10`
- `pc03`, `pc05`, `pc10`, `pc25`, `pc50`, `pc100`
- `hcho_raw`
- `temperature` = `temperature_raw / 10`
- `humidity` = `humidity_raw / 10`

ลำดับ payload คือ `<10HhH` (Little Endian): ค่า PM/PC 9 ค่า, HCHO raw, signed temperature raw, humidity raw

**HCHO:** แสดงเป็น raw count ตาม Firmware ที่แนบมา ไม่ได้แปลงเป็น ppm หรือ mg/m³

### ZE07-CO — `coRxFrame`, `coSequenceNumber`

- Firmware รับ frame 9 bytes และตรวจ checksum / command / register / full-scale ก่อนกำหนด status
- Dashboard fields: `co_ppm`, `co_raw`, `co_full_scale`, `sensor_checksum_ok`
- `co_ppm` คำนวณจาก raw concentration × 0.1 ตาม decoder
- packet `sequence` มาจาก `coSequenceNumber`

### MLX90640 — `mlxFrame`, `mlxPayload`, `mlxSequenceNumber`

- ขนาด 32 × 24 = 768 pixels
- ส่ง int16 little-endian ต่อ pixel หน่วย 0.1 °C
- Dashboard fields: `pixels`, `pixel_count_valid`, `thermal_min`, `thermal_mean`, `thermal_max`
- ค่า `-32768` แสดงเป็น pixel invalid

**สำคัญ:** คง `ENABLE_MLX90640 0` ตามไฟล์ต้นฉบับไว้ก่อน จนกว่าจะยืนยันการต่อ I2C และ Logic Level Shifter ว่าปลอดภัยแล้ว หากเปิดใช้งานภายหลังให้เปลี่ยนเป็น `1` และ Build/Upload ใหม่

## 7. Pin และ Serial Configuration ที่คงจากต้นฉบับ

| Sensor | ESP32 interface | RX / SDA | TX / SCL | Baud |
|---|---|---:|---:|---:|
| PMS5003ST | UART2 | GPIO 16 | GPIO 17 | 9600 |
| ZE07-CO | UART1 | GPIO 26 | GPIO 27 | 9600 |
| MLX90640 | I2C | GPIO 21 | GPIO 22 | 400 kHz |

## 8. TLM1 protocol

- Magic: `TLM1`
- Header: 17 bytes
- Payload สูงสุด: 1536 bytes
- CRC: CRC-16/CCITT-FALSE
- CRC ครอบคลุมตั้งแต่ Version (offset 4) จนถึงท้าย Payload ไม่รวม Magic
- Sensor IDs: PMS5003ST `0x01`, ZE07-CO `0x02`, MLX90640 `0x03`

## 9. ลำดับทดสอบที่แนะนำ

1. เลือก USB mode แล้ว Build/Upload Firmware
2. เปิด `run_backend.bat`
3. เปิด `frontend/index.html` ด้วย Live Server
4. เลือก USB Serial, เลือก COM Port และกดเริ่มเชื่อมต่อ
5. ตรวจว่า Packet count เพิ่ม และค่าของ PMS5003ST / ZE07-CO ปรากฏ
6. เมื่อ USB ผ่านแล้วจึงเปลี่ยน Firmware เป็น Wi-Fi mode
7. ตั้ง SSID, Password และ PC IPv4 ให้ถูกต้อง แล้ว Upload
8. เลือก Wi-Fi / Hotspot ใน Dashboard เพื่อเปิด TCP Server port 5000
9. รีเซ็ต ESP32 และตรวจสถานะ Connected / Packet count

## Troubleshooting

- **Backend Offline:** ตรวจว่าหน้าต่าง `run_backend.bat` ยังเปิดอยู่และไม่มี error
- **USB ไม่พบ COM:** ตรวจสาย USB data, driver และ Device Manager
- **เปิด COM ไม่ได้:** ปิด Arduino Serial Monitor/Plotter หรือโปรแกรมอื่นที่ใช้ COM เดียวกัน
- **Wi-Fi ไม่เชื่อม:** ตรวจ SSID/Password, PC IPv4, Hotspot isolation และ Firewall
- **Connected แต่ packet = 0:** ตรวจ Firmware mode ให้ตรงกับ Dashboard mode และตรวจว่า Firmware เรียก `sendTelemetryPacketSelected()` ในทุก sensor sender
- **CRC errors:** ใช้ `telemetry_protocol.h` ที่อยู่ในโปรเจกต์นี้คู่กับ Backend ชุดนี้ ไม่ใช้ Header/Decoder คนละเวอร์ชัน
- **MLX90640 ไม่มีข้อมูล:** ค่าเริ่มต้นถูกปิดไว้ (`ENABLE_MLX90640 0`) ตามต้นฉบับ
