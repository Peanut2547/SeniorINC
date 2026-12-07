#ifndef TELEMETRY_PROTOCOL_H
#define TELEMETRY_PROTOCOL_H

#include <Arduino.h>
#include <stdint.h>
#include <string.h>

// TLM1 protocol shared by ESP32 firmware and Python Dashboard.
#define TLM_VERSION       1
#define TLM_MAX_PAYLOAD   1536
#define TLM_MAGIC_SIZE    4
#define TLM_HEADER_SIZE   17
#define TLM_CRC_SIZE      2

#define SENSOR_PMS5003ST  0x01
#define SENSOR_ZE07_CO    0x02
#define SENSOR_MLX90640   0x03

#define STATUS_VALID        0x00
#define STATUS_DEGRADED     0x01
#define STATUS_INVALID      0x02
#define STATUS_WARMING_UP   0x03
#define STATUS_SENSOR_ERROR 0x04

#define OFFSET_VERSION       4
#define OFFSET_SENSOR_ID     5
#define OFFSET_STATUS        6
#define OFFSET_SEQUENCE      7
#define OFFSET_UPTIME       11
#define OFFSET_LENGTH       15
#define OFFSET_PAYLOAD      17

inline void tlmPutU16(uint8_t* buffer, uint16_t value) {
    buffer[0] = (uint8_t)(value & 0xFF);
    buffer[1] = (uint8_t)((value >> 8) & 0xFF);
}

inline void tlmPutU32(uint8_t* buffer, uint32_t value) {
    buffer[0] = (uint8_t)(value & 0xFF);
    buffer[1] = (uint8_t)((value >> 8) & 0xFF);
    buffer[2] = (uint8_t)((value >> 16) & 0xFF);
    buffer[3] = (uint8_t)((value >> 24) & 0xFF);
}

// CRC-16/CCITT-FALSE: polynomial 0x1021, initial value 0xFFFF.
inline uint16_t tlmCRC16(const uint8_t* data, size_t length) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < length; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (uint8_t bit = 0; bit < 8; bit++) {
            if (crc & 0x8000) {
                crc = (uint16_t)((crc << 1) ^ 0x1021);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

// Main sender: the caller selects Serial (USB) or WiFiClient (TCP).
// CRC covers bytes from VERSION through the end of PAYLOAD, not MAGIC.
inline bool sendTelemetryPacket(
    Print& output,
    uint8_t sensorID,
    uint8_t status,
    uint32_t sequence,
    uint32_t uptime,
    const uint8_t* payload,
    uint16_t payloadLength
) {
    if (payloadLength > TLM_MAX_PAYLOAD) return false;
    if (payloadLength > 0 && payload == nullptr) return false;

    static uint8_t frame[TLM_HEADER_SIZE + TLM_MAX_PAYLOAD + TLM_CRC_SIZE];

    frame[0] = 'T';
    frame[1] = 'L';
    frame[2] = 'M';
    frame[3] = '1';

    frame[OFFSET_VERSION] = TLM_VERSION;
    frame[OFFSET_SENSOR_ID] = sensorID;
    frame[OFFSET_STATUS] = status;
    tlmPutU32(&frame[OFFSET_SEQUENCE], sequence);
    tlmPutU32(&frame[OFFSET_UPTIME], uptime);
    tlmPutU16(&frame[OFFSET_LENGTH], payloadLength);

    if (payloadLength > 0) {
        memcpy(&frame[OFFSET_PAYLOAD], payload, payloadLength);
    }

    const uint16_t crc = tlmCRC16(
        &frame[OFFSET_VERSION], 13 + payloadLength
    );
    const size_t crcOffset = OFFSET_PAYLOAD + payloadLength;
    frame[crcOffset] = (uint8_t)(crc & 0xFF);
    frame[crcOffset + 1] = (uint8_t)((crc >> 8) & 0xFF);

    const size_t totalLength = crcOffset + TLM_CRC_SIZE;
    return output.write(frame, totalLength) == totalLength;
}

// Backward-compatible default: old USB-only code can still call this overload.
inline bool sendTelemetryPacket(
    uint8_t sensorID,
    uint8_t status,
    uint32_t sequence,
    uint32_t uptime,
    const uint8_t* payload,
    uint16_t payloadLength
) {
    return sendTelemetryPacket(
        Serial, sensorID, status, sequence, uptime, payload, payloadLength
    );
}

#endif // TELEMETRY_PROTOCOL_H
