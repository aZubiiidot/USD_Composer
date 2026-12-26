"""Phase 4D tests: Native C++ UTF-8 paths, DDS mip clamp, deferred sRGB EOTF, and OptiX VRAM accounting."""
from __future__ import annotations

import os
import struct
import tempfile
import unittest

import numpy as np

from usd_composer.renderer import usd_composer_native as ucn
from usd_composer.renderer.shaders.deferred_gbuffer import _build_gbuffer_fs


class TestPhase4DNativeAndShadersP2(unittest.TestCase):
    def test_dds_accented_utf8_path_bake_and_read(self):
        with tempfile.TemporaryDirectory() as td:
            sub = os.path.join(td, "árvíztűrő_tükörfúrógép")
            os.makedirs(sub, exist_ok=True)
            dds_path = os.path.join(sub, "teszt_áéíóöőúüű.dds")
            rgba = np.full((4, 4, 4), 200, dtype=np.uint8)
            ok = ucn.dds_encode_to_file(dds_path, rgba, "bc7", True, True)
            self.assertTrue(ok)
            info = ucn.dds_probe_header(dds_path)
            self.assertTrue(info["valid"])
            self.assertEqual(info["width"], 4)
            self.assertEqual(info["height"], 4)
            payload = ucn.dds_read_mip_payloads(dds_path, 0)
            self.assertTrue(payload["valid"])
            self.assertGreaterEqual(len(payload["mips"]), 1)

    def test_dds_corrupt_mipmap_count_clamped(self):
        with tempfile.TemporaryDirectory() as td:
            dds_path = os.path.join(td, "corrupt_mips.dds")
            rgba = np.full((4, 4, 4), 128, dtype=np.uint8)
            ok = ucn.dds_encode_to_file(dds_path, rgba, "bc7", False, True)
            self.assertTrue(ok)
            # Patch dwMipMapCount (byte offset 28 in DDS file: 4 magic + 24 into DDS_HEADER) to 0x7FFFFFFF
            with open(dds_path, "rb") as f:
                data = bytearray(f.read())
            struct.pack_into("<I", data, 28, 0x7FFFFFFF)
            with open(dds_path, "wb") as f:
                f.write(data)
            info = ucn.dds_probe_header(dds_path)
            self.assertTrue(info["valid"])
            self.assertLessEqual(info["mip_count"], 16)
            self.assertEqual(info["mip_count"], 3)  # 4x4 -> 4, 2, 1

    def test_deferred_gbuffer_uses_iec_srgb_and_emissive_decode(self):
        src = _build_gbuffer_fs(False)
        self.assertIn("srgb_to_lin_vec3(", src)
        self.assertNotIn("cs_idx == 0 || (cs_idx == 0", src)
        self.assertIn("emissive *= srgb_to_lin_vec3(", src)

    def test_optix_context_and_scene_vram_usage(self):
        if not ucn.has_optix_support():
            self.skipTest("OptiX not supported in current environment")
        mgr = ucn.OptixSceneManager()
        usage = mgr.get_vram_usage()
        self.assertIn("mdl_bytes", usage)
        self.assertEqual(usage["mdl_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
