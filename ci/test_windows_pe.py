import struct
import unittest

from ci.windows_pe import imports, verify_executable


def fixture(machine=0x8664, direct="KERNEL32.dll", delayed="api-ms-win-crt-runtime-l1-1-0.dll"):
    data = bytearray(0x600)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HH", data, 0x84, machine, 1)
    struct.pack_into("<H", data, 0x94, 240)
    optional = 0x98
    struct.pack_into("<H", data, optional, 0x20B)
    struct.pack_into("<Q", data, optional + 24, 0x140000000)
    struct.pack_into("<I", data, optional + 108, 16)
    struct.pack_into("<II", data, optional + 112 + 8, 0x1000, 40)
    struct.pack_into("<II", data, optional + 112 + 13 * 8, 0x1040, 64)
    section = optional + 240
    struct.pack_into("<IIII", data, section + 8, 0x400, 0x1000, 0x400, 0x200)
    struct.pack_into("<IIIII", data, 0x200, 0, 0, 0, 0x1100, 0)
    struct.pack_into("<IIIIIIII", data, 0x240, 1, 0x1180, 0, 0, 0, 0, 0, 0)
    data[0x300:0x300 + len(direct) + 1] = direct.encode("ascii") + b"\0"
    data[0x380:0x380 + len(delayed) + 1] = delayed.encode("ascii") + b"\0"
    return bytes(data)


class WindowsPeTest(unittest.TestCase):
    def test_system_imports_and_both_architectures(self):
        for platform, machine in (("x64", 0x8664), ("arm64", 0xAA64)):
            binary = fixture(machine) + b"installer payload"
            self.assertEqual(imports(binary, platform), ["KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll"])
            verify_executable(binary, platform)

    def test_direct_and_delay_runtime_imports_rejected(self):
        for name in ("VCRUNTIME140.dll", "vCrUnTiMe140_1.DLL", "MSVCP140.dll", "concrt140.dll", "vcomp140.dll"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Visual C\\+\\+ runtime"):
                    verify_executable(fixture(direct=name), "x64")
                with self.assertRaisesRegex(ValueError, "Visual C\\+\\+ runtime"):
                    verify_executable(fixture(delayed=name), "x64")

    def test_wrong_architecture_and_truncated_binary_rejected(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            verify_executable(fixture(), "arm64")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            verify_executable(fixture()[:0x300], "x64")
