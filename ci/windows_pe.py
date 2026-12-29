"""Check packaged Windows executables without loading them."""

import re
import struct


VC_RUNTIME = re.compile(r"^(?:vcruntime|msvcp|msvcr|concrt|vcomp)\d+[^/\\]*\.dll$", re.IGNORECASE)
MACHINES = {"x64": 0x8664, "arm64": 0xAA64}


def imports(data, platform):
    def unpack(fmt, offset):
        size = struct.calcsize(fmt)
        if offset < 0 or offset + size > len(data):
            raise ValueError("Truncated PE structure")
        return struct.unpack_from(fmt, data, offset)

    if data[:2] != b"MZ":
        raise ValueError("Missing DOS header")
    pe, = unpack("<I", 60)
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("Missing PE signature")
    machine, sections = unpack("<HH", pe + 4)
    if machine != MACHINES[platform]:
        raise ValueError("Wrong Windows executable architecture")
    optional_size, = unpack("<H", pe + 20)
    optional = pe + 24
    if optional + optional_size > len(data) or optional_size < 112:
        raise ValueError("Truncated PE optional header")
    magic, = unpack("<H", optional)
    if magic != 0x20B:
        raise ValueError("Expected PE32+ executable")
    image_base, = unpack("<Q", optional + 24)
    count, = unpack("<I", optional + 108)
    if count > (optional_size - 112) // 8:
        raise ValueError("Truncated PE data directories")
    section_start = optional + optional_size
    mappings = []
    for index in range(sections):
        section = section_start + index * 40
        virtual_size, address, raw_size, raw = unpack("<IIII", section + 8)
        if raw + raw_size > len(data):
            raise ValueError("Truncated PE section")
        mappings.append((address, raw_size, raw))

    def resolve(rva, size):
        for address, raw_size, raw in mappings:
            if address <= rva and rva - address + size <= raw_size:
                return raw + rva - address, raw + raw_size
        raise ValueError("PE RVA is outside file-backed sections")

    def dll_name(rva):
        start, end = resolve(rva, 1)
        stop = data.find(b"\0", start, end)
        if stop < 0:
            raise ValueError("Unterminated PE import name")
        try:
            name = data[start:stop].decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid PE import name") from exc
        if not name or "/" in name or "\\" in name:
            raise ValueError("Invalid PE import name")
        return name

    result = []
    for directory, descriptor_size, name_index in ((1, 20, 3), (13, 32, 1)):
        if count <= directory:
            continue
        rva, size = unpack("<II", optional + 112 + directory * 8)
        if not rva and not size:
            continue
        if not rva or size < descriptor_size:
            raise ValueError("Invalid PE import directory")
        offset, end = resolve(rva, size)
        for pos in range(offset, offset + size - descriptor_size + 1, descriptor_size):
            values = unpack("<" + "I" * (descriptor_size // 4), pos)
            if not any(values):
                break
            name = values[name_index]
            if directory == 13 and not values[0] & 1:
                if name < image_base:
                    raise ValueError("Invalid delayed import address")
                name -= image_base
            result.append(dll_name(name))
        else:
            raise ValueError("Unterminated PE import directory")
    return result


def verify_executable(data, platform):
    blocked = [name for name in imports(data, platform) if VC_RUNTIME.fullmatch(name)]
    if blocked:
        raise ValueError("Windows executable requires a Visual C++ runtime DLL: " + ", ".join(blocked))
