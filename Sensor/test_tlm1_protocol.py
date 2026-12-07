import importlib.util
import struct
import sys
import types
from pathlib import Path

# Stub pyserial modules so protocol functions can be tested without opening COM ports.
serial_mod = types.ModuleType("serial")
serial_mod.Serial = object
tools_mod = types.ModuleType("serial.tools")
list_ports_mod = types.ModuleType("serial.tools.list_ports")
list_ports_mod.comports = lambda: []
tools_mod.list_ports = list_ports_mod
serial_mod.tools = tools_mod
sys.modules.setdefault("serial", serial_mod)
sys.modules.setdefault("serial.tools", tools_mod)
sys.modules.setdefault("serial.tools.list_ports", list_ports_mod)

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dashboard_server", root / "backend" / "dashboard_server.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_packet(sensor_id, payload, status=0, sequence=1, uptime=1234):
    header = bytearray(17)
    header[:4] = b"TLM1"
    header[4] = 1
    header[5] = sensor_id
    header[6] = status
    struct.pack_into("<I", header, 7, sequence)
    struct.pack_into("<I", header, 11, uptime)
    struct.pack_into("<H", header, 15, len(payload))
    body = bytes(header) + payload
    crc = module.crc16_ccitt_false(body[4:])
    return body + struct.pack("<H", crc)


def test_pms_payload_matches_latest_pms_fields():
    # pm1, pm25, pm10, pc03..pc100, hcho_raw, signed temperature x10, humidity x10
    values = [10, 20, 30, 1, 2, 3, 4, 5, 6, 7]
    payload = struct.pack("<10HhH", *values, 251, 456)
    decoded = module.decode_packet(make_packet(1, payload))
    assert decoded["data"]["pm1"] == 10
    assert decoded["data"]["pm25"] == 20
    assert decoded["data"]["pm10"] == 30
    assert decoded["data"]["pc03"] == 1
    assert decoded["data"]["pc100"] == 6
    assert decoded["data"]["hcho_raw"] == 7
    assert decoded["data"]["temperature"] == 25.1
    assert decoded["data"]["humidity"] == 45.6


def test_ze07_co_payload_matches_co_frame():
    frame = bytes([0xFF, 0x04, 0x03, 0x01, 0x00, 0x64, 0x01, 0xF4, 0x00])
    # checksum is computed as two's complement of bytes 1..7
    checksum = (-sum(frame[1:8])) & 0xFF
    frame = frame[:8] + bytes([checksum])
    decoded = module.decode_packet(make_packet(2, frame))
    assert decoded["data"]["co_raw"] == 100
    assert decoded["data"]["co_ppm"] == 10.0
    assert decoded["data"]["co_full_scale"] == 500
    assert decoded["data"]["sensor_checksum_ok"] is True


def test_mlx_payload_is_768_signed_tenths_celsius():
    pixels = [250] * 768
    pixels[0] = -32768
    payload = struct.pack("<768h", *pixels)
    decoded = module.decode_packet(make_packet(3, payload))
    assert decoded["data"]["pixel_count_valid"] == 767
    assert decoded["data"]["pixels"][0] is None
    assert decoded["data"]["thermal_mean"] == 25.0


def test_parser_reassembles_split_packet_and_crc():
    payload = struct.pack("<10HhH", *([1] * 10), 250, 500)
    packet = make_packet(1, payload)
    parser = module.TLM1Parser()
    assert parser.feed(packet[:7]) == []
    out = parser.feed(packet[7:])
    assert len(out) == 1
    assert out[0]["sensor"] == "PMS5003ST"
    assert out[0]["crc_ok"] is True


if __name__ == "__main__":
    test_pms_payload_matches_latest_pms_fields()
    test_ze07_co_payload_matches_co_frame()
    test_mlx_payload_is_768_signed_tenths_celsius()
    test_parser_reassembles_split_packet_and_crc()
    print("All TLM1 decoder tests passed.")
