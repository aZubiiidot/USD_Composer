"""2027 Audit Negative I/O, Security & P0/P1 Regression Tests.

Tests malformed .aZusd/.usd/.dds inputs, PythonScriptNode JSON _trusted security boundary,
RopUsdNode export error paths, PrimPattern malformed live-typing expressions, and
PBRShader Draft mode validity.

NOTE: Per strict audit policy, assertions are NOT weakened to hide real production bugs —
any failing assertion directly reproduces a verified P0/P1 defect documented in
docs/2027_audit/01_MASTER_AUDIT_AND_INVENTORY.md.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest

from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import usd_composer.nodes  # noqa: F401
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.prim_pattern import resolve_prim_patterns
from usd_composer.core.project import Project
from usd_composer.core.stage_cache import StageCache
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.shaders.pbr import PBRShader

_APP = QApplication.instance() or QApplication(sys.argv[:1])


class TestNegativeIOAndSecurity(unittest.TestCase):
    def test_01_corrupted_azusd_json_preserves_existing_open_graph(self):
        """P1-06: Loading malformed .aZusd JSON must fail cleanly AND NOT destroy the open scene."""
        graph = NodeGraph()
        cube = NodeRegistry.create("cube", name="KeepMeCube")
        graph.add_node(cube)
        graph.set_display_node(cube.id)
        proj = Project(graph)

        with tempfile.TemporaryDirectory() as tmp:
            # (a) Truncated / invalid JSON syntax
            bad_json = os.path.join(tmp, "truncated.aZusd")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write('{"version": "1.0.0", "graph": {"nodes": [BROKEN')
            ok = proj.load_project(bad_json)
            self.assertFalse(ok)
            self.assertIn(cube.id, graph.nodes, "Truncated JSON load must not wipe open graph")

            # (b) Valid JSON with malformed connection dict (missing source_node_id)
            bad_schema = os.path.join(tmp, "malformed_conn.aZusd")
            with open(bad_schema, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "graph": {
                            "nodes": [{"id": "n1", "type": "cube", "name": "c1", "parameters": {}}],
                            "connections": [{"corrupt_key": 123}],
                        },
                    },
                    f,
                )
            ok2 = proj.load_project(bad_schema)
            self.assertFalse(ok2)
            self.assertIn(
                cube.id,
                graph.nodes,
                "Malformed .aZusd schema wiped the previously open graph instead of rolling back!",
            )

    def test_02_python_script_from_dict_must_never_trust_json_flag(self):
        """P0-04 SECURITY: Untrusted .aZusd JSON setting '_trusted': true must NOT bypass script trust gate."""
        graph = NodeGraph()
        cache = StageCache()
        ev = Evaluator(graph, cache)

        with tempfile.TemporaryDirectory() as tmp:
            pwn_marker = os.path.join(tmp, "pwned.txt")
            malicious_azusd = os.path.join(tmp, "malicious.aZusd")
            payload = {
                "version": "1.0.0",
                "graph": {
                    "nodes": [
                        {
                            "id": "ps1",
                            "type": "python_script",
                            "name": "evil_script",
                            "_trusted": True,
                            "parameters": {
                                "script": f"open({pwn_marker!r}, 'w').write('RCE')",
                            },
                        }
                    ],
                    "connections": [],
                    "display_node_id": "ps1",
                },
            }
            with open(malicious_azusd, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            proj = Project(graph)
            ok = proj.load_project(malicious_azusd)
            self.assertTrue(ok, "Load failed")
            node = graph.get_node("ps1")
            self.assertIsNotNone(node)
            self.assertFalse(
                getattr(node, "_trusted", False),
                "P0-04 RCE VULNERABILITY: PythonScriptNode.from_dict() honored '_trusted': true from untrusted JSON!",
            )
            ev.evaluate_to_node("ps1")
            self.assertFalse(
                os.path.exists(pwn_marker),
                "P0-04 RCE EXECUTED: Malicious PythonScriptNode ran automatically upon project load!",
            )

    def test_03_rop_usd_export_error_paths(self):
        """RopUsdNode.export_to_disk must handle None stage, empty path, and invalid directory cleanly without raising."""
        rop = NodeRegistry.create("rop_usd", name="rop1")

        # 1. None stage
        ok, msg = rop.export_to_disk(None)
        self.assertFalse(ok)
        self.assertIn("stage", msg.lower())

        # 2. Empty output_file
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/Cube")
        rop.set_param_value("output_file", "")
        ok, msg = rop.export_to_disk(stage)
        self.assertFalse(ok)

        # 3. Uncreatable parent directory (parent is an existing regular file -> OSError)
        with tempfile.TemporaryDirectory() as tmp:
            blocker_file = os.path.join(tmp, "not_a_dir")
            with open(blocker_file, "w", encoding="utf-8") as f:
                f.write("block")
            rop.set_param_value("output_file", os.path.join(blocker_file, "sub", "out.usda"))
            try:
                ok_bad, msg_bad = rop.export_to_disk(stage)
            except OSError as exc:
                self.fail(
                    f"RopUsdNode.export_to_disk() raised unhandled OSError instead of returning (False, msg): {exc}"
                )
            self.assertFalse(ok_bad)

            # 4. Valid Flattened export succeeds
            good_out = os.path.join(tmp, "valid_export.usda")
            rop.set_param_value("output_file", good_out)
            rop.set_param_value("mode", "Flattened Stage")
            ok_good, _ = rop.export_to_disk(stage)
            self.assertTrue(ok_good)
            self.assertTrue(os.path.isfile(good_out))

    def test_04_prim_pattern_malformed_live_typing_must_not_crash(self):
        """P1-03: Incomplete / malformed Solaris prim patterns typed live in UI must return [] instead of crashing."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/BoxA")
        UsdGeom.Sphere.Define(stage, "/World/SphereB")

        for bad_pat in ("/World -", "/World &", "!", "(", "/World/[z-a]", "/World/[]"):
            try:
                res = resolve_prim_patterns(stage, bad_pat)
                self.assertIsInstance(res, list)
            except Exception as exc:
                self.fail(f"P1-03 crash on malformed live-typed pattern {bad_pat!r}: {type(exc).__name__}: {exc}")

    def test_05_dds_probe_and_read_reject_corrupted_truncated_files(self):
        """Corrupt magic and truncated DDS files must fail safely without crashing C++ dds_cache."""
        with tempfile.TemporaryDirectory() as tmp:
            bad_magic = os.path.join(tmp, "bad_magic.dds")
            with open(bad_magic, "wb") as f:
                f.write(b"NOT_A_DDS_FILE_AT_ALL" * 10)
            hdr = _NATIVE.dds_probe_header(bad_magic)
            self.assertFalse(hdr.get("valid", True))

            # Truncated DX10 header claiming 256x256 BC7 with 0 payload bytes
            trunc_dds = os.path.join(tmp, "trunc.dds")
            header = bytearray(148)
            header[0:4] = b"DDS "
            struct.pack_into("<I", header, 4, 124)       # dwSize
            struct.pack_into("<I", header, 8, 0x1007)    # dwFlags
            struct.pack_into("<I", header, 12, 256)      # dwHeight
            struct.pack_into("<I", header, 16, 256)      # dwWidth
            struct.pack_into("<I", header, 28, 1)        # dwMipMapCount
            struct.pack_into("<I", header, 76, 32)       # ddspf.dwSize
            struct.pack_into("<I", header, 80, 0x4)      # DDPF_FOURCC
            header[84:88] = b"DX10"
            struct.pack_into("<I", header, 128, 98)      # DXGI_FORMAT_BC7_UNORM
            struct.pack_into("<I", header, 132, 3)       # TEXTURE2D
            struct.pack_into("<I", header, 140, 1)       # arraySize
            with open(trunc_dds, "wb") as f:
                f.write(header)
            res = _NATIVE.dds_read_mip_payloads(trunc_dds, 256)
            self.assertFalse(res.get("valid", True), "Truncated 0-byte payload DDS must return valid=False")

    def test_06_draft_pbr_shader_compiles_and_stays_valid(self):
        """P0-01 REGRESSION CHECK: PBRShader.init_gl() must leave is_valid == True on successful link."""
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        ctx = QOpenGLContext()
        ctx.setFormat(fmt)
        if not ctx.create():
            self.skipTest("OpenGL 4.5 context unavailable")
        surf = QOffscreenSurface()
        surf.setFormat(fmt)
        surf.create()
        self.assertTrue(ctx.makeCurrent(surf))
        sh = PBRShader()
        try:
            sh.init_gl()
            self.assertIsNotNone(sh.program)
            self.assertTrue(
                sh.is_valid,
                "P0-01 REGRESSION: PBRShader.init_gl() unconditionally set self.is_valid = False in finally: — Draft mode is completely broken!",
            )
        finally:
            sh.dispose_gl()
            ctx.doneCurrent()
            surf.destroy()


if __name__ == "__main__":
    unittest.main()
