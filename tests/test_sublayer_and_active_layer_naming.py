"""Tests for Solaris-conformant SublayerNode stack & active LOP layer naming."""
from __future__ import annotations

import os
import tempfile
import unittest

from usd_composer.nodes.composition.reference import ReferenceNode
from usd_composer.nodes.composition.sublayer import SublayerNode
from usd_composer.nodes.primitive.transform import TransformNode


class TestSublayerAndActiveLayerNaming(unittest.TestCase):
    def test_sublayer_does_not_create_phantom_inmemory_layer(self):
        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, "layer1.usda").replace("\\", "/")
            f2 = os.path.join(td, "layer2.usda").replace("\\", "/")
            with open(f1, "w", encoding="utf-8") as fh:
                fh.write('#usda 1.0\ndef Xform "A" {}\n')
            with open(f2, "w", encoding="utf-8") as fh:
                fh.write('#usda 1.0\ndef Xform "B" {}\n')

            sub1 = SublayerNode(name="sublayer1")
            sub1.set_param_value("file_path", f1)
            st1, lyr1 = sub1.cook(None, None)
            sub_paths_1 = list(st1.GetRootLayer().subLayerPaths)
            self.assertEqual(sub_paths_1, [f1])
            self.assertFalse(any("/stage/" in p for p in sub_paths_1))

            sub2 = SublayerNode(name="sublayer2")
            sub2.set_param_value("file_path", f2)
            st2, lyr2 = sub2.cook(st1, lyr1)
            sub_paths_2 = list(st2.GetRootLayer().subLayerPaths)
            self.assertEqual(sub_paths_2, [f2, f1])
            self.assertFalse(any("/stage/" in p for p in sub_paths_2))

            # Downstream Reference after Sublayer chain creates the first active LOP layer cleanly
            ref1 = ReferenceNode(name="reference1")
            st3, lyr3 = ref1.execute({"input": (st2, lyr2)})
            sub_paths_3 = list(st3.GetRootLayer().subLayerPaths)
            self.assertEqual(len(sub_paths_3), 3)
            self.assertIn("/stage/reference1", sub_paths_3[0])

    def test_downstream_nodes_preserve_original_active_layer_name(self):
        ref1 = ReferenceNode(name="reference1")
        st1, lyr1 = ref1.execute({})
        self.assertIn("/stage/reference1", st1.GetRootLayer().subLayerPaths[0])

        ref2 = ReferenceNode(name="reference2")
        st2, lyr2 = ref2.execute({"input": (st1, lyr1)})
        self.assertEqual(len(st2.GetRootLayer().subLayerPaths), 1)
        self.assertIn("/stage/reference1", st2.GetRootLayer().subLayerPaths[0])
        self.assertNotIn("/stage/reference2", st2.GetRootLayer().subLayerPaths[0])

        xf = TransformNode(name="transform1")
        st3, _ = xf.cook(st2, lyr2)
        self.assertIn("/stage/reference1", st3.GetRootLayer().subLayerPaths[0])
        self.assertNotIn("/stage/transform1", st3.GetRootLayer().subLayerPaths[0])

    def test_sublayer_multiparm_cook_order_and_mute(self):
        with tempfile.TemporaryDirectory() as td:
            files = []
            for idx, name in enumerate(["topA.usda", "topB.usda", "disabled.usda", "bottomC.usda"]):
                fp = os.path.join(td, name).replace("\\", "/")
                with open(fp, "w", encoding="utf-8") as fh:
                    fh.write(f'#usda 1.0\ndef Xform "Prim{idx}" {{}}\n')
                files.append(fp)

            sub = SublayerNode(name="sublayer_multi")
            sub.set_param_value(
                "sublayers",
                [
                    {"enable": True, "file_path": files[0], "position": "Top (Strongest)", "mute": False},
                    {"enable": True, "file_path": files[1], "position": "Top (Strongest)", "mute": True},
                    {"enable": False, "file_path": files[2], "position": "Top (Strongest)", "mute": False},
                    {"enable": True, "file_path": files[3], "position": "Bottom (Weakest)", "mute": False},
                ],
            )
            st, _ = sub.cook(None, None)
            self.assertEqual(list(st.GetRootLayer().subLayerPaths), [files[0], files[1], files[3]])
            self.assertTrue(st.IsLayerMuted(files[1]))
            self.assertFalse(st.IsLayerMuted(files[0]))


if __name__ == "__main__":
    unittest.main()
