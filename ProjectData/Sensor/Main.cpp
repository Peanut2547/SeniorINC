/*
  SPATIO MULTI-SENSOR TELEMETRY CONTROLLER
  ESP32 DevKit V1 (ESP-WROOM-32)

  Sensors:
    PMS5003ST = Sensor ID 0x01 (UART2)
    ZE07-CO   = Sensor ID 0x02 (UART1)
    MLX90640  = Sensor ID 0x03 (I2C)

  Transport selection:
    SPATIO_MODE_USB  = TLM1 binary packets over USB Serial
    SPATIO_MODE_WIFI = TLM1 binary packets over Wi-Fi/TCP
    SPATIO_MODE_ETHERNET = TLM1 binary packets over W5500 Ethernet/TCP

  Sensor parsing and variable names are retained from the user's
  supplied sensor-controller source code.

  IMPORTANT:
    Keep ENABLE_MLX90640 = 0 until the MLX90640 I2C voltage
    level shifting / safe wiring is completed.
    Set it to 1 only after the MLX90640 is safely connected.

  Required local header: include/telemetry_protocol.h (PlatformIO)
*/

#include <Arduino.h>
#include <string.h>
#include <math.h>
#include "telemetry_protocol.h"

// =====================================================
// TRANSPORT MODE: select USB, Wi-Fi or Ethernet before upload
// =====================================================
#define SPATIO_MODE_USB   1
#define SPATIO_MODE_WIFI      2
#define SPATIO_MODE_ETHERNET  3

// Select one mode before building. Ethernet is the default for this test.
#define SPATIO_TRANSPORT_MODE SPATIO_MODE_ETHERNET

#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_WIFI
  #include <WiFi.h>
  #include <WebServer.h>
  // Fill in your own hotspot credentials before selecting Wi-Fi mode.
  #define WIFI_SSID       "Kiwi 's iPhone"
  #define WIFI_PASSWORD   "rh0st38it8h3w"
  // This is the PC IPv4 address on the same Wi-Fi/hotspot network.
  #define TCP_SERVER_IP   "172.20.10.14"
  #define TCP_SERVER_PORT 5000
#elif SPATIO_TRANSPORT_MODE == SPATIO_MODE_ETHERNET
  #include <SPI.h>
  #include <Ethernet.h>
  #define TCP_SERVER_PORT 5000
  static const int ETH_SCLK = 18;
  static const int ETH_MISO = 19;
  static const int ETH_MOSI = 23;
  static const int ETH_CS = 25;
  static const int ETH_RST = 13;
  static byte ethMac[] = {0x02, 0x53, 0x50, 0x41, 0x54, 0x01};
  static IPAddress ethIP(192, 168, 50, 2);
  static IPAddress ethServerIP(192, 168, 50, 1);
  static IPAddress ethSubnet(255, 255, 255, 0);
  static IPAddress ethGateway(0, 0, 0, 0);
  static IPAddress ethDNS(0, 0, 0, 0);
#elif SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
  #error "Select SPATIO_MODE_USB, SPATIO_MODE_WIFI or SPATIO_MODE_ETHERNET"
#endif

#include <Wire.h>
#include <Adafruit_MLX90640.h>


// =====================================================
// 1. SENSOR CONFIGURATION
// =====================================================

#define ENABLE_MLX90640 1

// PMS5003ST - UART2
HardwareSerial PMS(2);
static const int PMS_RX_PIN = 16;
static const int PMS_TX_PIN = 17;
static const uint32_t PMS_BAUD = 9600;

// ZE07-CO - UART1
HardwareSerial coSerial(1);
static const int CO_RX_PIN = 26;
static const int CO_TX_PIN = 27;
static const uint32_t CO_BAUD = 9600;

// MLX90640 - I2C
static const int MLX_SDA_PIN = 32;
static const int MLX_SCL_PIN = 33;
static const uint16_t MLX_PIXEL_COUNT = 768;
static const uint16_t MLX_PAYLOAD_SIZE = MLX_PIXEL_COUNT * 2;

Adafruit_MLX90640 mlx;
float mlxFrame[MLX_PIXEL_COUNT];
uint8_t mlxPayload[MLX_PAYLOAD_SIZE];

bool mlxReady = false;
uint32_t mlxSequenceNumber = 0;
int mlxProbeStatus = -1;
bool mlxInitAttempted = false;
int mlxLastFrameStatus = -999;
uint32_t mlxFramesOK = 0;
uint32_t mlxFrameErrors = 0;
uint32_t mlxSendErrors = 0;
uint16_t mlxValidPixels = 0;
// Full I2C scan results from the latest boot (7-bit addresses).
String mlxScanAddresses;
uint16_t mlxScanCount = 0;
uint16_t mlxScanNackCount = 0;
uint16_t mlxScanOtherErrors = 0;
bool mlxScanDone = false;
bool mlxWireStarted = false;
int mlxSdaIdle = -1;
int mlxSclIdle = -1;

// USB mode: Serial carries TLM1 binary packets.
// Wi-Fi/Ethernet modes: Serial is diagnostics only; TLM1 goes through TCP.
static const uint32_t TELEMETRY_BAUD = 115200;

#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_WIFI
WiFiClient telemetryClient;
WebServer diagServer(80);
bool diagStarted = false;

void handleMLXDiagnostics() {
    String report;
    report.reserve(512);
    report += "SPATIO MLX90640 Diagnostics - Full I2C Scan\n";
    report += "SDA GPIO: " + String(MLX_SDA_PIN) + "\n";
    report += "SCL GPIO: " + String(MLX_SCL_PIN) + "\n";
    report += "Wire.begin: ";
    report += mlxWireStarted ? "OK\n" : "FAILED / NOT STARTED\n";
    report += "SDA idle: " + String(mlxSdaIdle) + "\n";
    report += "SCL idle: " + String(mlxSclIdle) + "\n";
    report += "I2C scan: ";
    report += !mlxScanDone ? "NOT RUN\n" : "COMPLETE\n";
    report += "Devices found: " + String(mlxScanCount) + "\n";
    report += "Addresses: ";
    report += mlxScanCount ? mlxScanAddresses : "NONE";
    report += "\nNACK count: " + String(mlxScanNackCount) + "\n";
    report += "Other I2C errors: " + String(mlxScanOtherErrors) + "\n";
    report += "I2C 0x33 probe (0=ACK, -1=not tested): " + String(mlxProbeStatus) + "\n";
    report += "Initialization: ";
    report += !mlxInitAttempted ? "NOT ATTEMPTED" : (mlxReady ? "OK" : "FAILED");
    report += "\nI2C scan target: 100 kHz; frame target: 400 kHz; refresh target: 4 Hz (subpage)\n";
    report += "Last getFrame status (0=OK, -999=not called): " + String(mlxLastFrameStatus) + "\n";
    report += "Frames OK: " + String(mlxFramesOK) + "\n";
    report += "Frame errors: " + String(mlxFrameErrors) + "\n";
    report += "Valid pixels (last frame): " + String(mlxValidPixels) + "/768\n";
    report += "MLX packets sent: " + String(mlxSequenceNumber) + "\n";
    report += "MLX send failures: " + String(mlxSendErrors) + "\n";
    report += "TCP connected: ";
    report += telemetryClient.connected() ? "YES" : "NO";
    report += "\n";
    diagServer.sendHeader("Cache-Control", "no-store");
    diagServer.send(200, "text/plain", report);
}
static const uint32_t WIFI_RETRY_INTERVAL_MS = 10000;
static const uint32_t TCP_RETRY_INTERVAL_MS = 5000;
static uint32_t lastWiFiAttemptMs = 0;
static uint32_t lastTCPAttemptMs = 0;
static bool wifiWasConnected = false;
#elif SPATIO_TRANSPORT_MODE == SPATIO_MODE_ETHERNET
EthernetClient telemetryClient;
static bool ethernetReady = false;
static bool ethLinkWasUp = false;
static bool ethTCPAttempted = false;
static uint32_t ethLastTCPAttemptMs = 0;
static const uint32_t ETH_TCP_RETRY_INTERVAL_MS = 5000;
#endif

// Timing
static const uint32_t PMS_SEND_INTERVAL = 2000;
static const uint32_t CO_FRAME_TIMEOUT_MS = 150;


// =====================================================
// 1A. SELECTED TELEMETRY TRANSPORT
// =====================================================

void beginTransport() {
#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_WIFI
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.setAutoReconnect(true);

    Serial.print("Connecting to Wi-Fi SSID: ");
    Serial.println(WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    lastWiFiAttemptMs = millis();
#elif SPATIO_TRANSPORT_MODE == SPATIO_MODE_ETHERNET
    // Same pinout and static IP as the successful standalone W5500 test.
    pinMode(ETH_CS, OUTPUT);
    digitalWrite(ETH_CS, HIGH);
    pinMode(ETH_RST, OUTPUT);
    digitalWrite(ETH_RST, LOW);
    delay(100);
    digitalWrite(ETH_RST, HIGH);
    delay(500);
    SPI.begin(ETH_SCLK, ETH_MISO, ETH_MOSI, ETH_CS);
    Ethernet.init(ETH_CS);
    Ethernet.begin(ethMac, ethIP, ethDNS, ethGateway, ethSubnet);
    ethernetReady = (Ethernet.hardwareStatus() == EthernetW5500);
    if (!ethernetReady) {
        Serial.println("[ETH] W5500 NOT FOUND; check wiring and reset ESP32.");
        return;
    }
    // Bound connect/stop waits where supported by Arduino Ethernet 2.0.2.
    telemetryClient.setConnectionTimeout(500);
    Serial.println("[ETH] W5500 detected.");
    Serial.print("[ETH] IP: ");
    Serial.println(Ethernet.localIP());
    Serial.print("[ETH] Dashboard TCP server: ");
    Serial.print(ethServerIP);
    Serial.print(":");
    Serial.println(TCP_SERVER_PORT);
#else
    // USB mode: Serial is reserved for binary TLM1 packets.
#endif
}

void maintainTransport() {
#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_WIFI
    const uint32_t now = millis();

    if (WiFi.status() != WL_CONNECTED) {
        if (telemetryClient.connected()) {
            telemetryClient.stop();
        }
        wifiWasConnected = false;

        if (now - lastWiFiAttemptMs >= WIFI_RETRY_INTERVAL_MS) {
            Serial.println("Wi-Fi disconnected; retrying...");
            WiFi.disconnect();
            WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
            lastWiFiAttemptMs = now;
        }
        return;
    }

    if (!wifiWasConnected) {
        wifiWasConnected = true;
        Serial.print("Wi-Fi connected. ESP32 IP: ");
        Serial.println(WiFi.localIP());
        Serial.print("RSSI: ");
        Serial.println(WiFi.RSSI());
    }

    if (!telemetryClient.connected()) {
        telemetryClient.stop();
        if (lastTCPAttemptMs == 0 ||
            now - lastTCPAttemptMs >= TCP_RETRY_INTERVAL_MS) {
            lastTCPAttemptMs = now;
            Serial.print("Connecting to Dashboard TCP server ");
            Serial.print(TCP_SERVER_IP);
            Serial.print(":");
            Serial.println(TCP_SERVER_PORT);

            if (telemetryClient.connect(TCP_SERVER_IP, TCP_SERVER_PORT)) {
                telemetryClient.setNoDelay(true);
                Serial.println("TCP telemetry connected.");
            } else {
                Serial.println("TCP connection failed; will retry.");
            }
        }
    }
#elif SPATIO_TRANSPORT_MODE == SPATIO_MODE_ETHERNET
    if (!ethernetReady) return;
    if (Ethernet.linkStatus() != LinkON) {
        if (ethLinkWasUp) {
            telemetryClient.stop();
            Serial.println("[ETH] LAN disconnected.");
        }
        ethLinkWasUp = false;
        ethTCPAttempted = false;
        return;
    }
    if (!ethLinkWasUp) {
        ethLinkWasUp = true;
        ethTCPAttempted = false;
        Serial.println("[ETH] LAN connected.");
    }
    if (telemetryClient.connected()) return;
    const uint32_t now = millis();
    if (ethTCPAttempted && now - ethLastTCPAttemptMs < ETH_TCP_RETRY_INTERVAL_MS) return;
    ethTCPAttempted = true;
    ethLastTCPAttemptMs = now;
    telemetryClient.stop();
    if (telemetryClient.connect(ethServerIP, TCP_SERVER_PORT)) {
        Serial.println("[ETH] TCP telemetry connected.");
    } else {
        Serial.println("[ETH] TCP connection failed; will retry.");
    }
#endif
}

// Send the same TLM1 packet over whichever transport was selected above.
bool sendTelemetryPacketSelected(
    uint8_t sensorID,
    uint8_t status,
    uint32_t sequence,
    uint32_t uptime,
    const uint8_t* payload,
    uint16_t payloadLength
) {
#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_USB
    return sendTelemetryPacket(
        Serial, sensorID, status, sequence, uptime, payload, payloadLength
    );
#else
    if (!telemetryClient.connected()) {
        return false;
    }
#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_ETHERNET
    if (!ethernetReady || Ethernet.linkStatus() != LinkON) return false;
#endif
    const bool sent = sendTelemetryPacket(
        telemetryClient, sensorID, status, sequence, uptime, payload, payloadLength
    );
#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_ETHERNET
    // A failed/partial packet must not be followed by more packets on the same stream.
    if (!sent) telemetryClient.stop();
#endif
    return sent;
#endif
}


// =====================================================
// 2. PMS5003ST DATA STRUCTURE
// =====================================================

struct PmsValues {
    uint16_t pm1;
    uint16_t pm25;
    uint16_t pm10;
    uint16_t pc03;
    uint16_t pc05;
    uint16_t pc10;
    uint16_t pc25;
    uint16_t pc50;
    uint16_t pc100;
    uint16_t hcho_raw;
    int16_t temperature_raw;
    uint16_t humidity_raw;
};

PmsValues latestPMS;
uint32_t pmsSequenceNumber = 0;
uint32_t pmsLastSendTime = 0;
bool pmsPendingNewData = false;


// =====================================================
// 3. ZE07-CO DATA STRUCTURE
// =====================================================

static uint8_t coRxFrame[9];
static uint8_t coFrameIndex = 0;
static uint32_t coLastByteAtMs = 0;
uint32_t coSequenceNumber = 0;


// =====================================================
// 4. COMMON UINT16 READER - BIG ENDIAN
// =====================================================

uint16_t readU16BE(const uint8_t* data) {
    return ((uint16_t)data[0] << 8) | data[1];
}


// =====================================================
// 5. PMS5003ST CHECKSUM
// =====================================================

bool checkPMSChecksum(const uint8_t frame[40]) {
    uint16_t sum = 0;
    for (int i = 0; i < 38; i++) {
        sum += frame[i];
    }

    uint16_t received =
        ((uint16_t)frame[38] << 8) | frame[39];

    return sum == received;
}


// =====================================================
// 6. READ PMS5003ST 40-BYTE FRAME
// =====================================================

bool readPMSFrame(uint8_t output[40]) {
    static uint8_t buffer[40];
    static uint8_t index = 0;

    while (PMS.available() > 0) {
        uint8_t b = (uint8_t)PMS.read();

        if (index == 0) {
            if (b == 0x42) {
                buffer[index++] = b;
            }
            continue;
        }

        if (index == 1) {
            if (b == 0x4D) {
                buffer[index++] = b;
            }
            else if (b == 0x42) {
                buffer[0] = b;
                index = 1;
            }
            else {
                index = 0;
            }
            continue;
        }

        buffer[index++] = b;

        if (index == 40) {
            index = 0;

            uint16_t frameLength = readU16BE(&buffer[2]);
            if (frameLength != 36) {
                continue;
            }

            if (!checkPMSChecksum(buffer)) {
                continue;
            }

            memcpy(output, buffer, 40);
            return true;
        }
    }

    return false;
}


// =====================================================
// 7. DECODE PMS5003ST
// =====================================================

void decodePMS(const uint8_t frame[40]) {
    latestPMS.pm1 = readU16BE(&frame[10]);
    latestPMS.pm25 = readU16BE(&frame[12]);
    latestPMS.pm10 = readU16BE(&frame[14]);

    latestPMS.pc03 = readU16BE(&frame[16]);
    latestPMS.pc05 = readU16BE(&frame[18]);
    latestPMS.pc10 = readU16BE(&frame[20]);
    latestPMS.pc25 = readU16BE(&frame[22]);
    latestPMS.pc50 = readU16BE(&frame[24]);
    latestPMS.pc100 = readU16BE(&frame[26]);

    latestPMS.hcho_raw = readU16BE(&frame[28]);
    latestPMS.temperature_raw = (int16_t)readU16BE(&frame[30]);
    latestPMS.humidity_raw = readU16BE(&frame[32]);
}


// =====================================================
// 8. BUILD PMS TELEMETRY PAYLOAD
// =====================================================

void buildPMSPayload(uint8_t payload[24]) {
    int offset = 0;

    tlmPutU16(&payload[offset], latestPMS.pm1); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pm25); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pm10); offset += 2;

    tlmPutU16(&payload[offset], latestPMS.pc03); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pc05); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pc10); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pc25); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pc50); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.pc100); offset += 2;

    tlmPutU16(&payload[offset], latestPMS.hcho_raw); offset += 2;
    tlmPutU16(&payload[offset], (uint16_t)latestPMS.temperature_raw); offset += 2;
    tlmPutU16(&payload[offset], latestPMS.humidity_raw);
}


// =====================================================
// 9. SEND PMS TELEMETRY - SENSOR ID 0x01
// =====================================================

void sendPMSTelemetry() {
    uint8_t payload[24];
    buildPMSPayload(payload);

    uint32_t nextSequence = pmsSequenceNumber + 1;

    bool sent = sendTelemetryPacketSelected(
        SENSOR_PMS5003ST,
        STATUS_VALID,
        nextSequence,
        millis(),
        payload,
        sizeof(payload)
    );

    if (sent) {
        pmsSequenceNumber = nextSequence;
        pmsPendingNewData = false;
        pmsLastSendTime = millis();
    }
}


// =====================================================
// 10. READ ZE07-CO 9-BYTE FRAME
// =====================================================

bool readZE07Frame(uint8_t output[9]) {
    while (coSerial.available() > 0) {
        uint8_t incoming = (uint8_t)coSerial.read();

        if (coFrameIndex == 0) {
            if (incoming == 0xFF) {
                coRxFrame[0] = incoming;
                coFrameIndex = 1;
                coLastByteAtMs = millis();
            }
            continue;
        }

        if (millis() - coLastByteAtMs > CO_FRAME_TIMEOUT_MS) {
            coFrameIndex = 0;

            if (incoming == 0xFF) {
                coRxFrame[0] = incoming;
                coFrameIndex = 1;
                coLastByteAtMs = millis();
            }
            continue;
        }

        coRxFrame[coFrameIndex++] = incoming;
        coLastByteAtMs = millis();

        if (coFrameIndex >= 9) {
            memcpy(output, coRxFrame, 9);
            coFrameIndex = 0;
            return true;
        }
    }

    if (
        coFrameIndex > 0 &&
        millis() - coLastByteAtMs > CO_FRAME_TIMEOUT_MS
    ) {
        coFrameIndex = 0;
    }

    return false;
}


// =====================================================
// 11. ZE07-CO CHECKSUM
// =====================================================

bool checkCOChecksum(const uint8_t frame[9]) {
    uint8_t sum = 0;

    for (int i = 1; i <= 7; i++) {
        sum = (uint8_t)(sum + frame[i]);
    }

    uint8_t expected = (uint8_t)(~sum + 1);
    return expected == frame[8];
}


// =====================================================
// 12. VALIDATE ZE07-CO FRAME
// =====================================================

uint8_t validateCOFrame(const uint8_t frame[9]) {
    if (!checkCOChecksum(frame)) {
        return STATUS_INVALID;
    }

    if (frame[1] != 0x04) {
        return STATUS_INVALID;
    }

    if (frame[2] != 0x03) {
        return STATUS_INVALID;
    }

    if (frame[3] != 0x01) {
        return STATUS_INVALID;
    }

    uint16_t rawConcentration = readU16BE(&frame[4]);
    uint16_t rawFullScale = readU16BE(&frame[6]);

    if (rawConcentration > rawFullScale) {
        return STATUS_INVALID;
    }

    return STATUS_VALID;
}


// =====================================================
// 13. SEND ZE07-CO TELEMETRY - SENSOR ID 0x02
// =====================================================

void sendCOTelemetry(const uint8_t frame[9]) {
    uint8_t status = validateCOFrame(frame);
    uint32_t nextSequence = coSequenceNumber + 1;

    bool sent = sendTelemetryPacketSelected(
        SENSOR_ZE07_CO,
        status,
        nextSequence,
        millis(),
        frame,
        9
    );

    if (sent) {
        coSequenceNumber = nextSequence;
    }
}


// =====================================================
// 14. MLX90640 TELEMETRY - SENSOR ID 0x03
// 768 pixels x int16 = 1536 bytes
// Temperature unit = 0.1 degree C
// =====================================================

void sendMLXTelemetry(const float temperatures[MLX_PIXEL_COUNT]) {
    uint16_t invalidCount = 0;

    for (uint16_t i = 0; i < MLX_PIXEL_COUNT; i++) {
        int16_t temp10;

        if (!isfinite(temperatures[i])) {
            temp10 = INT16_MIN;
            invalidCount++;
        }
        else {
            float scaled = temperatures[i] * 10.0f;

            if (scaled > 32767.0f) scaled = 32767.0f;
            if (scaled < -32767.0f) scaled = -32767.0f;

            temp10 = (int16_t)lroundf(scaled);
        }

        tlmPutU16(&mlxPayload[i * 2], (uint16_t)temp10);
    }

    uint8_t sensorStatus =
        (invalidCount > 0) ? STATUS_DEGRADED : STATUS_VALID;

    uint32_t nextSequence = mlxSequenceNumber + 1;

    bool sent = sendTelemetryPacketSelected(
        SENSOR_MLX90640,
        sensorStatus,
        nextSequence,
        millis(),
        mlxPayload,
        sizeof(mlxPayload)
    );

    mlxValidPixels = MLX_PIXEL_COUNT - invalidCount;
    if (sent) {
        mlxSequenceNumber = nextSequence;
    } else {
        ++mlxSendErrors;
    }

#if SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
    static uint32_t lastLogMs = 0;
    static bool logged = false;
    if (!logged || millis() - lastLogMs >= 2000) {
        logged = true;
        lastLogMs = millis();
        float minTemp = INFINITY, maxTemp = -INFINITY;
        float sum = 0.0f;
        uint16_t validCount = 0;
        for (uint16_t i = 0; i < MLX_PIXEL_COUNT; i++) {
            const float t = temperatures[i];
            if (!isfinite(t)) continue;
            if (t < minTemp) minTemp = t;
            if (t > maxTemp) maxTemp = t;
            sum += t;
            validCount++;
        }
        Serial.printf("[MLX] Frame OK; valid=%u/%u; TCP=%s; seq=%lu\n",
                      (unsigned)validCount, (unsigned)MLX_PIXEL_COUNT,
                      sent ? "SENT" : "NOT SENT", (unsigned long)mlxSequenceNumber);
        if (validCount > 0) {
            Serial.printf("[MLX] Min=%.2f Mean=%.2f Max=%.2f C\n",
                          minTemp, sum / validCount, maxTemp);
        }
    }
#endif
}


// =====================================================
// 15. INITIALIZE MLX90640
// =====================================================

void initializeMLX90640() {
#if ENABLE_MLX90640
    mlxReady = false;
    mlxInitAttempted = true;
    mlxWireStarted = Wire.begin(MLX_SDA_PIN, MLX_SCL_PIN);
    if (!mlxWireStarted) return;
    Wire.setClock(100000);
    delay(1000); // Allow sensor power to settle before scanning.
    mlxSdaIdle = digitalRead(MLX_SDA_PIN);
    mlxSclIdle = digitalRead(MLX_SCL_PIN);

    // Scan standard non-reserved 7-bit I2C addresses; no register writes.
    mlxScanAddresses = "";
    mlxScanCount = mlxScanNackCount = mlxScanOtherErrors = 0;
    for (uint8_t address = 0x08; address <= 0x77; ++address) {
        Wire.beginTransmission(address);
        uint8_t error = Wire.endTransmission();
        if (error == 0) {
            char hexAddress[8];
            snprintf(hexAddress, sizeof(hexAddress), "0x%02X", (unsigned)address);
            if (mlxScanCount) mlxScanAddresses += ", ";
            mlxScanAddresses += hexAddress;
            ++mlxScanCount;
        } else if (error == 2) {
            ++mlxScanNackCount;
        } else {
            ++mlxScanOtherErrors;
        }
        delay(1);
    }
    mlxScanDone = true;

    // Targeted I2C probe at the MLX90640 address.
    Wire.beginTransmission(MLX90640_I2CADDR_DEFAULT);
    uint8_t probeStatus = Wire.endTransmission();
    mlxProbeStatus = probeStatus;
#if SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
    Serial.printf("[MLX] I2C probe 0x33 at 100 kHz: %u\n", (unsigned)probeStatus);
#endif
    if (probeStatus != 0) {
#if SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
        Serial.println("[MLX] No ACK. Check power, GND, SDA/SCL and BSS138.");
#endif
        return;
    }

    mlxReady = mlx.begin(MLX90640_I2CADDR_DEFAULT, &Wire);
    if (!mlxReady) {
#if SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
        Serial.println("[MLX] Initialization FAILED after I2C ACK.");
#endif
        return;
    }

    mlx.setMode(MLX90640_CHESS);
    mlx.setResolution(MLX90640_ADC_18BIT);
    mlx.setRefreshRate(MLX90640_4_HZ);
    Wire.setClock(400000);
#if SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
    Serial.println("[MLX] Initialization OK. Reading frames at 400 kHz, 4 Hz subpage rate.");
#endif
#endif
}


// =====================================================
// 16. SETUP
// =====================================================

void setup() {
    // USB mode: Serial carries binary TLM1 at 115200 baud.
    // Wi-Fi/Ethernet modes: Serial carries human-readable diagnostics only.
    Serial.begin(TELEMETRY_BAUD);
    delay(500);

    beginTransport();

    // PMS5003ST UART2
    PMS.begin(
        PMS_BAUD,
        SERIAL_8N1,
        PMS_RX_PIN,
        PMS_TX_PIN
    );

    // ZE07-CO UART1
    coSerial.begin(
        CO_BAUD,
        SERIAL_8N1,
        CO_RX_PIN,
        CO_TX_PIN
    );

    // MLX90640 I2C
    initializeMLX90640();
}


// =====================================================
// 17. MAIN LOOP
// =====================================================

void loop() {

    maintainTransport();
#if SPATIO_TRANSPORT_MODE == SPATIO_MODE_WIFI
    if (WiFi.status() == WL_CONNECTED) {
        if (!diagStarted) {
            diagServer.on("/", HTTP_GET, handleMLXDiagnostics);
            diagServer.on("/mlx", HTTP_GET, handleMLXDiagnostics);
            diagServer.begin();
            diagStarted = true;
        }
        diagServer.handleClient();
    }
#endif

    // READ PMS5003ST
    uint8_t pmsFrame[40];

    while (readPMSFrame(pmsFrame)) {
        decodePMS(pmsFrame);
        pmsPendingNewData = true;
    }

    // READ ZE07-CO
    uint8_t coFrame[9];

    while (readZE07Frame(coFrame)) {
        sendCOTelemetry(coFrame);
    }

    // SEND PMS EVERY 2 SECONDS
    uint32_t now = millis();

    if (
        pmsPendingNewData &&
        now - pmsLastSendTime >= PMS_SEND_INTERVAL
    ) {
        sendPMSTelemetry();
    }

    // READ AND SEND MLX90640
#if ENABLE_MLX90640

    if (mlxReady) {
        int mlxStatus = mlx.getFrame(mlxFrame);
        mlxLastFrameStatus = mlxStatus;
        if (mlxStatus == 0) {
            ++mlxFramesOK;
            sendMLXTelemetry(mlxFrame);
        } else {
            ++mlxFrameErrors;
#if SPATIO_TRANSPORT_MODE != SPATIO_MODE_USB
            static uint32_t lastErrorMs = 0;
            static bool errorLogged = false;
            if (!errorLogged || millis() - lastErrorMs >= 2000) {
                errorLogged = true;
                lastErrorMs = millis();
                Serial.printf("[MLX] getFrame FAILED: %d\n", mlxStatus);
            }
#endif
            delay(10);
        }
    }

#endif
}
