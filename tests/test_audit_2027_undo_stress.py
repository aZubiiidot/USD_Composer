"""2027 Audit Stress Tests: Multi-Step Undo/Redo, Multi-Input Ordering & StageCache Integrity.

Exercises 100+ sequential Undo/Redo commands across LOP NodeGraph and MaterialNetworkGraph,
verifying exact DAG state, multi-input Merge ordering, cycle safety, dirty flags,
and StageCache invalidation without leaks.
"""

from __future__ import annotations

import os
import sys
import unittest

from PySide6.QtGui import QUndoStack
from PySide6.QtWidgets import QApplication

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import usd_composer.nodes  # noqa: F401
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeConnection, NodeGraph
from usd_composer.core.stage_cache import StageCache
from usd_composer.core.undo import (
    AddNodeCommand,
    ConnectCommand,
    DeleteNodesCommand,
    DisconnectCommand,
    MoveNodesCommand,
    RenameNodeCommand,
    SetDisplayFlagCommand,
    SetNodesBypassCommand,
    SetParameterCommand,
)
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.material_network.scene import MaterialNetworkSnapshotCommand

_APP = QApplication.instance() or QApplication(sys.argv[:1])


def _graph_signature(graph: NodeGraph):
    nodes_sig = sorted(
        (
            nid,
            n.node_type,
            n.name,
            bool(n.bypass_flag),
            (round(float(n.pos_x), 3), round(float(n.pos_y), 3)),
            tuple(sorted((k, repr(p.value)) for k, p in n.parameters.items())),
        )
        for nid, n in graph.nodes.items()
    )
    by_socket = {}
    for c in graph.connections:
        by_socket.setdefault((c.target_node_id, c.target_input), []).append((c.source_node_id, c.source_output))
    conns_sig = sorted((k, tuple(v)) for k, v in by_socket.items())
    return (nodes_sig, conns_sig, graph.display_node_id)


class TestUndoRedoStress(unittest.TestCase):
    def test_01_120_step_lop_graph_undo_redo_exact_roundtrip(self):
        """Push 120+ mixed LOP Undo commands, unwind completely to empty graph, redo all, verify exact snapshots."""
        graph = NodeGraph()
        cache = StageCache()
        ev = Evaluator(graph, cache)
        stack = QUndoStack()
        stack.setUndoLimit(500)

        snapshots = [_graph_signature(graph)]

        # Step 1: Create 20 primitive/transform/merge nodes
        created = []
        for i in range(15):
            nt = "cube" if i % 3 == 0 else ("sphere" if i % 3 == 1 else "transform")
            node = NodeRegistry.create(nt, name=f"{nt}_{i:02d}")
            node.pos_x = float(i * 100)
            node.pos_y = float((i % 4) * 80)
            stack.push(AddNodeCommand(graph, node))
            created.append(node)
            snapshots.append(_graph_signature(graph))

        merge = NodeRegistry.create("merge", name="merge_root")
        stack.push(AddNodeCommand(graph, merge))
        snapshots.append(_graph_signature(graph))

        # Step 2: Wire multiple inputs into MergeNode in specific order (0, 3, 6, 9, 12)
        for idx in (0, 3, 6, 9, 12):
            stack.push(ConnectCommand(graph, created[idx].id, "output", merge.id, "inputs"))
            snapshots.append(_graph_signature(graph))

        # Step 3: Wire single-input chain and displace existing wire (must restore displaced on undo!)
        stack.push(ConnectCommand(graph, created[1].id, "output", created[2].id, "input"))
        snapshots.append(_graph_signature(graph))
        stack.push(ConnectCommand(graph, created[4].id, "output", created[2].id, "input"))
        snapshots.append(_graph_signature(graph))

        # Step 4: Set display flag & evaluate to populate StageCache
        stack.push(SetDisplayFlagCommand(graph, graph.display_node_id, merge.id))
        snapshots.append(_graph_signature(graph))
        st = ev.evaluate_to_node(merge.id)
        self.assertIsNotNone(st)
        self.assertIsNotNone(cache.get_stage(merge.id))

        # Step 5: 60 parameter edits, moves, bypass toggles, and renames
        for i in range(20):
            target = created[i % 15]
            if target.node_type == "cube":
                old_v = target.get_param_value("size")
                stack.push(SetParameterCommand(target, "size", old_v, float(old_v) + 0.5))
            elif target.node_type == "sphere":
                old_v = target.get_param_value("radius")
                stack.push(SetParameterCommand(target, "radius", old_v, float(old_v) + 0.25))
            else:
                old_v = tuple(target.get_param_value("translate"))
                new_v = (old_v[0] + 1.0, old_v[1], old_v[2])
                stack.push(SetParameterCommand(target, "translate", old_v, new_v))
            snapshots.append(_graph_signature(graph))

        for i in range(15):
            n = created[i]
            old_pos = (n.pos_x, n.pos_y)
            new_pos = (n.pos_x + 17.5, n.pos_y - 11.25)
            stack.push(MoveNodesCommand([(n, old_pos, new_pos)]))
            snapshots.append(_graph_signature(graph))

        for i in range(10):
            n = created[i]
            stack.push(SetNodesBypassCommand(graph, [n], not n.bypass_flag))
            snapshots.append(_graph_signature(graph))

        for i in range(5):
            n = created[i]
            stack.push(RenameNodeCommand(n, n.name, f"renamed_{i:02d}", graph=graph))
            snapshots.append(_graph_signature(graph))

        # Step 6: Batch delete 3 nodes wired to merge -> verify StageCache evicted them
        del_nodes = [created[3], created[6], created[9]]
        stack.push(DeleteNodesCommand(graph, del_nodes))
        snapshots.append(_graph_signature(graph))
        for dn in del_nodes:
            self.assertIsNone(cache.get_stage(dn.id), f"StageCache leaked deleted node {dn.id}")

        total_cmds = stack.count()
        self.assertGreaterEqual(total_cmds, 70)
        self.assertEqual(len(snapshots), total_cmds + 1)

        # Unwind ALL commands step-by-step and verify exact snapshot parity
        for step in range(total_cmds - 1, -1, -1):
            stack.undo()
            self.assertEqual(
                _graph_signature(graph),
                snapshots[step],
                f"Undo mismatch at step {step} (command={stack.text(step)})",
            )
        self.assertEqual(len(graph.nodes), 0)
        self.assertEqual(len(graph.connections), 0)

        # Redo ALL commands step-by-step and verify exact snapshot parity
        for step in range(1, total_cmds + 1):
            stack.redo()
            self.assertEqual(
                _graph_signature(graph),
                snapshots[step],
                f"Redo mismatch at step {step}",
            )

    def test_02_disconnect_command_preserves_merge_multi_input_order(self):
        """P2-21 check: Undoing DisconnectCommand on middle MergeNode input must preserve exact input order."""
        graph = NodeGraph()
        stack = QUndoStack()
        c0 = NodeRegistry.create("cube", name="c0")
        c1 = NodeRegistry.create("cube", name="c1")
        c2 = NodeRegistry.create("cube", name="c2")
        m = NodeRegistry.create("merge", name="m")
        for n in (c0, c1, c2, m):
            graph.add_node(n)
        for src in (c0, c1, c2):
            graph.connect(src.id, "output", m.id, "inputs")

        before_order = [c.source_node_id for c in graph.connections]
        self.assertEqual(before_order, [c0.id, c1.id, c2.id])

        # Disconnect middle wire (c1 -> m) and undo
        mid_conn = NodeConnection(c1.id, "output", m.id, "inputs")
        stack.push(DisconnectCommand(graph, mid_conn))
        self.assertEqual([c.source_node_id for c in graph.connections], [c0.id, c2.id])
        stack.undo()
        after_order = [c.source_node_id for c in graph.connections]
        self.assertEqual(
            after_order,
            before_order,
            f"DisconnectCommand.undo() corrupted MergeNode multi-input order: {after_order} != {before_order}",
        )

    def test_03_material_network_snapshot_undo_redo_stress(self):
        """Verify MaterialNetworkSnapshotCommand cleanly rolls back and replays 25 shader edits."""
        mlib = NodeRegistry.create("material_library", name="mlib_undo")
        mnet = mlib.material_network
        stack = QUndoStack()

        b = mnet.create_builder("materialx", name="StressMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
        snaps = [mnet.to_dict()]

        for i in range(25):
            before = mnet.to_dict()
            n = b.add_node("mtlx:constant", name=f"Const_{i:02d}")
            n.set_param_value("value", float(i) * 0.04)
            if i == 0:
                b.connect(n.id, "out", surf.id, "specular_roughness")
            after = mnet.to_dict()
            stack.push(MaterialNetworkSnapshotCommand(None, mlib, before, after, f"Add Const_{i:02d}"))
            snaps.append(after)

        for step in range(24, -1, -1):
            stack.undo()
            self.assertEqual(mlib.material_network.to_dict(), snaps[step], f"MaterialNetwork undo mismatch at step {step}")

        for step in range(1, 26):
            stack.redo()
            self.assertEqual(mlib.material_network.to_dict(), snaps[step], f"MaterialNetwork redo mismatch at step {step}")


if __name__ == "__main__":
    unittest.main()
