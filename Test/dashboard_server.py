"""Spatio dashboard bridge: USB Serial or ESP32 Wi-Fi/TCP -> local HTTP API.

Payload mapping follows the attached ESP32 source: latestPMS fields (pm1, pm25, pm10,
pc03..pc100, hcho_raw, temperature_raw/10, humidity_raw/10), ZE07-CO 9-byte
coRxFrame, and 768 MLX90640 int16 pixels in tenths of degrees C.

Run this backend locally, then open frontend/index.html with VS Code Live Server.
The browser never opens COM ports or TCP sockets directly; this Python bridge does.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import serial
from serial.tools import list_ports


API_HOST = "127.0.0.1"
API_PORT = 8765
MAGIC = b"TLM1"
HEADER_SIZE = 17
CRC_SIZE = 2
MAX_PAYLOAD = 1536

SENSOR_NAMES = {0x01: "PMS5003ST", 0x02: "ZE07-CO", 0x03: "MLX90640"}
STATUS_NAMES = {
    0x00: "VALID",
    0x01: "DEGRADED",
    0x02: "INVALID",
    0x03: "WARMING_UP",
    0x04: "SENSOR_ERROR",
}


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def decode_packet(packet: bytes) -> dict:
    if len(packet) < HEADER_SIZE + CRC_SIZE or packet[:4] != MAGIC:
        raise ValueError("Invalid TLM1 packet framing")

    version, sensor_id, status = packet[4], packet[5], packet[6]
    sequence = struct.unpack_from("<I", packet, 7)[0]
    uptime_ms = struct.unpack_from("<I", packet, 11)[0]
    payload_len = struct.unpack_from("<H", packet, 15)[0]
    if payload_len > MAX_PAYLOAD:
        raise ValueError(f"Payload too large: {payload_len}")

    expected = HEADER_SIZE + payload_len + CRC_SIZE
    if len(packet) != expected:
        raise ValueError(f"Packet length mismatch: expected {expected}, got {len(packet)}")

    payload = packet[HEADER_SIZE:HEADER_SIZE + payload_len]
    received_crc = struct.unpack_from("<H", packet, HEADER_SIZE + payload_len)[0]
    calculated_crc = crc16_ccitt_false(packet[4:HEADER_SIZE + payload_len])

    result = {
        "version": version,
        "sensor_id": sensor_id,
        "sensor": SENSOR_NAMES.get(sensor_id, f"UNKNOWN 0x{sensor_id:02X}"),
        "status": STATUS_NAMES.get(status, f"UNKNOWN {status}"),
        "sequence": sequence,
        "uptime_ms": uptime_ms,
        "payload_len": payload_len,
        "crc_ok": received_crc == calculated_crc,
        "received_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data": {},
    }

    if not result["crc_ok"] or version != 1:
        return result

    if sensor_id == 0x01:
        if len(payload) != 24:
            raise ValueError(f"PMS payload must be 24 bytes; received {len(payload)}")
        v = struct.unpack("<10HhH", payload)
        result["data"] = {
            "pm1": v[0], "pm25": v[1], "pm10": v[2],
            "pc03": v[3], "pc05": v[4], "pc10": v[5],
            "pc25": v[6], "pc50": v[7], "pc100": v[8],
            "hcho_raw": v[9], "temperature": v[10] / 10.0,
            "humidity": v[11] / 10.0,
        }
    elif sensor_id == 0x02:
        if len(payload) != 9:
            raise ValueError(f"ZE07-CO payload must be 9 bytes; received {len(payload)}")
        raw = (payload[4] << 8) | payload[5]
        full_scale = (payload[6] << 8) | payload[7]
        result["data"] = {
            "co_ppm": raw * 0.1,
            "co_raw": raw,
            "co_full_scale": full_scale,
            "sensor_checksum_ok": (sum(payload[1:9]) & 0xFF) == 0,
        }
    elif sensor_id == 0x03:
        if len(payload) != 1536:
            raise ValueError(f"MLX90640 payload must be 1536 bytes; received {len(payload)}")
        raw_pixels = struct.unpack("<768h", payload)
        pixels = [None if x == -32768 else x / 10.0 for x in raw_pixels]
        valid = [x for x in pixels if x is not None]
        result["data"] = {
            "pixels": pixels,
            "pixel_count_valid": len(valid),
            "thermal_min": min(valid) if valid else None,
            "thermal_mean": sum(valid) / len(valid) if valid else None,
            "thermal_max": max(valid) if valid else None,
        }
    return result


class TLM1Parser:
    """Reassemble packets from arbitrary Serial/TCP byte chunks."""
    def __init__(self):
        self.buffer = bytearray()
        self.crc_errors = 0
        self.malformed = 0

    def feed(self, chunk: bytes) -> list[dict]:
        if chunk:
            self.buffer.extend(chunk)
        packets = []
        while True:
            start = self.buffer.find(MAGIC)
            if start < 0:
                if len(self.buffer) > 3:
                    del self.buffer[:-3]
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < HEADER_SIZE:
                break
            payload_len = struct.unpack_from("<H", self.buffer, 15)[0]
            if payload_len > MAX_PAYLOAD:
                self.malformed += 1
                del self.buffer[0]
                continue
            packet_len = HEADER_SIZE + payload_len + CRC_SIZE
            if len(self.buffer) < packet_len:
                break
            raw = bytes(self.buffer[:packet_len])
            del self.buffer[:packet_len]
            try:
                decoded = decode_packet(raw)
            except (ValueError, struct.error):
                self.malformed += 1
                continue
            if not decoded["crc_ok"]:
                self.crc_errors += 1
            elif decoded["version"] != 1:
                self.malformed += 1
            else:
                packets.append(decoded)
        return packets


class SharedState:
    def __init__(self):
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with getattr(self, "lock", threading.RLock()):
            self.connected = False
            self.server_running = False
            self.mode = None
            self.connection_message = "ยังไม่ได้เชื่อมต่อ"
            self.last_error = ""
            self.latest = {"1": None, "2": None, "3": None}
            self.history = deque(maxlen=300)
            self.packet_count = 0
            self.crc_errors = 0
            self.malformed = 0

    def set_status(self, **kwargs):
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def add_packet(self, packet: dict):
        with self.lock:
            self.packet_count += 1
            sid = str(packet["sensor_id"])
            if sid in self.latest:
                self.latest[sid] = packet
            if packet["data"]:
                row_data = {k: v for k, v in packet["data"].items() if k != "pixels"}
                self.history.append({
                    "time": packet["received_at"],
                    "sensor_id": packet["sensor_id"],
                    "sensor": packet["sensor"],
                    "data": row_data,
                })

    def snapshot(self):
        with self.lock:
            return {
                "connected": self.connected,
                "server_running": self.server_running,
                "mode": self.mode,
                "connection_message": self.connection_message,
                "last_error": self.last_error,
                "latest": self.latest.copy(),
                "history": list(self.history),
                "packet_count": self.packet_count,
                "crc_errors": self.crc_errors,
                "malformed": self.malformed,
            }


STATE = SharedState()


class BaseReceiver:
    def __init__(self):
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def update_parser_stats(self, parser):
        STATE.set_status(crc_errors=parser.crc_errors, malformed=parser.malformed)


class USBReceiver(BaseReceiver):
    def __init__(self, port: str, baud: int):
        super().__init__()
        self.port = port
        self.baud = baud
        self.serial_port = None

    def stop(self):
        super().stop()
        try:
            if self.serial_port and self.serial_port.is_open:
                self.serial_port.close()
        except Exception:
            pass

    def run(self):
        parser = TLM1Parser()
        try:
            self.serial_port = serial.Serial(self.port, self.baud, timeout=0.2)
            # ESP32 DevKit may reboot when the COM port opens.
            time.sleep(2.0)
            if self.stop_event.is_set():
                return
            self.serial_port.reset_input_buffer()
            STATE.set_status(connected=True, server_running=True, mode="usb",
                             connection_message=f"USB Connected: {self.port} @ {self.baud}", last_error="")
            while not self.stop_event.is_set():
                chunk = self.serial_port.read(4096)
                if not chunk:
                    continue
                for packet in parser.feed(chunk):
                    STATE.add_packet(packet)
                self.update_parser_stats(parser)
        except Exception as exc:
            if not self.stop_event.is_set():
                STATE.set_status(connected=False, server_running=False,
                                 connection_message="เปิด USB Serial ไม่สำเร็จ", last_error=str(exc))
        finally:
            try:
                if self.serial_port and self.serial_port.is_open:
                    self.serial_port.close()
            except Exception:
                pass
            if self.stop_event.is_set():
                STATE.set_status(connected=False, server_running=False,
                                 connection_message="หยุด USB Receiver แล้ว")


class TCPReceiver(BaseReceiver):
    def __init__(self, port: int):
        super().__init__()
        self.port = port
        self.server = None
        self.client = None

    def stop(self):
        super().stop()
        for sock in (self.client, self.server):
            try:
                if sock:
                    sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                if sock:
                    sock.close()
            except OSError:
                pass

    def run(self):
        try:
            self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server.bind(("0.0.0.0", self.port))
            self.server.listen(1)
            self.server.settimeout(1.0)
            STATE.set_status(server_running=True, connected=False, mode="wifi",
                             connection_message=f"TCP Server รอ ESP32 ที่ Port {self.port}", last_error="")

            while not self.stop_event.is_set():
                try:
                    conn, address = self.server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self.stop_event.is_set():
                        break
                    raise
                self.client = conn
                conn.settimeout(1.0)
                parser = TLM1Parser()
                STATE.set_status(connected=True,
                                 connection_message=f"ESP32 Connected: {address[0]}:{address[1]}")
                while not self.stop_event.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except socket.timeout:
                        self.update_parser_stats(parser)
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    for packet in parser.feed(chunk):
                        STATE.add_packet(packet)
                    self.update_parser_stats(parser)
                try:
                    conn.close()
                except OSError:
                    pass
                self.client = None
                if not self.stop_event.is_set():
                    STATE.set_status(connected=False,
                                     connection_message="ESP32 หลุดการเชื่อมต่อ กำลังรอใหม่")
        except Exception as exc:
            if not self.stop_event.is_set():
                STATE.set_status(connected=False, server_running=False,
                                 connection_message="เริ่ม TCP Server ไม่สำเร็จ", last_error=str(exc))
        finally:
            for sock in (self.client, self.server):
                try:
                    if sock:
                        sock.close()
                except OSError:
                    pass
            if self.stop_event.is_set():
                STATE.set_status(connected=False, server_running=False,
                                 connection_message="หยุด TCP Server แล้ว")


class ReceiverManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.receiver = None

    def stop(self):
        with self.lock:
            receiver = self.receiver
            self.receiver = None
        if receiver:
            receiver.stop()

    def start_usb(self, port: str, baud: int):
        self.stop()
        receiver = USBReceiver(port, baud)
        with self.lock:
            self.receiver = receiver
        STATE.set_status(connected=False, server_running=False, mode="usb",
                         connection_message=f"กำลังเปิด USB {port}...", last_error="")
        receiver.start()

    def start_wifi(self, port: int):
        self.stop()
        receiver = TCPReceiver(port)
        with self.lock:
            self.receiver = receiver
        STATE.set_status(connected=False, server_running=False, mode="wifi",
                         connection_message=f"กำลังเริ่ม TCP Port {port}...", last_error="")
        receiver.start()


MANAGER = ReceiverManager()


class APIHandler(BaseHTTPRequestHandler):
    server_version = "SpatioBridge/1.0"

    def log_message(self, fmt, *args):
        print("[API] " + fmt % args)

    def _headers(self, status=200, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._headers(status)
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):
        self._headers(204)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            self._json(STATE.snapshot())
        elif path == "/api/ports":
            ports = [{"device": p.device, "description": p.description} for p in list_ports.comports()]
            self._json({"ports": ports})
        elif path == "/api/health":
            self._json({"ok": True, "service": "Spatio Dashboard Bridge", "api": f"http://{API_HOST}:{API_PORT}"})
        else:
            self._json({"ok": False, "error": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/connect":
                mode = payload.get("mode")
                if mode == "usb":
                    port = str(payload.get("port", "")).strip()
                    baud = int(payload.get("baud", 115200))
                    if not port:
                        raise ValueError("กรุณาเลือก COM Port")
                    MANAGER.start_usb(port, baud)
                    self._json({"ok": True, "message": f"กำลังเชื่อมต่อ USB {port}"})
                elif mode == "wifi":
                    tcp_port = int(payload.get("tcp_port", 5000))
                    if not 1024 <= tcp_port <= 65535:
                        raise ValueError("TCP Port ต้องอยู่ระหว่าง 1024–65535")
                    MANAGER.start_wifi(tcp_port)
                    self._json({"ok": True, "message": f"กำลังเปิด TCP Server Port {tcp_port}"})
                else:
                    raise ValueError("mode ต้องเป็น usb หรือ wifi")
            elif path == "/api/disconnect":
                MANAGER.stop()
                STATE.set_status(connected=False, server_running=False,
                                 connection_message="หยุดการเชื่อมต่อแล้ว", last_error="")
                self._json({"ok": True, "message": "Disconnected"})
            elif path == "/api/clear":
                with STATE.lock:
                    STATE.latest = {"1": None, "2": None, "3": None}
                    STATE.history.clear()
                    STATE.packet_count = 0
                    STATE.crc_errors = 0
                    STATE.malformed = 0
                self._json({"ok": True, "message": "Cleared"})
            else:
                self._json({"ok": False, "error": "Not found"}, 404)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
        except Exception as exc:
            self._json({"ok": False, "error": str(exc)}, 500)


def main():
    print("=" * 62)
    print("Spatio Dashboard Bridge")
    print(f"API: http://{API_HOST}:{API_PORT}")
    print("Open frontend/index.html with VS Code Live Server.")
    print("Press Ctrl+C to stop.")
    print("=" * 62)
    server = ThreadingHTTPServer((API_HOST, API_PORT), APIHandler)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopping Spatio Dashboard Bridge...")
    finally:
        MANAGER.stop()
        server.server_close()


if __name__ == "__main__":
    main()
