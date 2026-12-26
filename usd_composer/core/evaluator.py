"""
DAG topological evaluator and cooking engine for USD Composer.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple, Callable, TYPE_CHECKING
from pxr import Usd, Sdf
from usd_composer.core.graph import NodeGraph, NodeConnection
from usd_composer.core.stage_cache import StageCache
if TYPE_CHECKING:
    from usd_composer.nodes.base import BaseNode

_LOGGER = logging.getLogger(__name__)


class Evaluator:
    """Evaluates the node graph DAG up to the target (display) node."""

    def __init__(self, graph: NodeGraph, stage_cache: Optional[StageCache] = None):
        self.graph = graph
        self.stage_cache = stage_cache or StageCache()
        self.current_time_code: float = 0.0
        self.eval_version: int = 0

        # Signals / Callbacks
        self.on_evaluation_complete: List[Callable[[Optional[Usd.Stage], Optional[str]], None]] = []
        self.on_evaluation_error: List[Callable[[str, str], None]] = []
        self.on_evaluation_cancelled: List[Callable[[], None]] = []
        self._cancel_requested: bool = False

        if self.graph is not None and self.stage_cache.invalidate not in self.graph.on_node_removed:
            self.graph.on_node_removed.append(self.stage_cache.invalidate)

    def request_cancel(self):
        """Signals the evaluator to abort the current cook."""
        self._cancel_requested = True

    def reset_cancel(self):
        """Clears the cancellation flag for subsequent cook requests."""
        self._cancel_requested = False

    def evaluate_to_node(
        self,
        target_node_id: Optional[str] = None,
        time_code: Optional[float] = None,
    ) -> Optional[Usd.Stage]:
        """
        Evaluates the graph starting from root inputs down to target_node_id.
        If target_node_id is None, uses graph.display_node_id.
        """
        if time_code is not None:
            self.current_time_code = time_code

        target_id = target_node_id or self.graph.display_node_id
        if not target_id or target_id not in self.graph.nodes:
            self._cancel_requested = False
            self._notify_complete(None, None)
            return None

        try:
            ancestor_ids = self._get_ancestors(target_id)
            subgraph_ids = ancestor_ids.union({target_id})
            order = self._topological_sort(subgraph_ids)

            cooked_results: Dict[str, Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]] = {}

            for nid in order:
                if self._cancel_requested:
                    self._notify_cancelled()
                    return None

                node = self.graph.nodes[nid]

                if not node.is_dirty:
                    cached_stage = self.stage_cache.get_stage(nid)
                    cached_layer = self.stage_cache.get_layer(nid)
                    if cached_stage is not None:
                        cooked_results[nid] = (cached_stage, cached_layer)
                        continue

                incoming_conns = self.graph.get_incoming_connections(nid)
                inputs: Dict[str, Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]] = {}
                multi_meta: Dict[str, List[Tuple[str, str]]] = {}

                for conn in incoming_conns:
                    upstream_res = cooked_results.get(conn.source_node_id, (None, None))
                    target_socket = next((s for s in node.inputs if s.name == conn.target_input), None)
                    if target_socket and target_socket.multi_input:
                        if conn.target_input not in inputs:
                            inputs[conn.target_input] = []
                            multi_meta[conn.target_input] = []
                        inputs[conn.target_input].append(upstream_res)
                        src_node = self.graph.nodes.get(conn.source_node_id)
                        multi_meta[conn.target_input].append(
                            (conn.source_node_id, src_node.name if src_node else conn.source_node_id)
                        )
                    else:
                        inputs[conn.target_input] = upstream_res

                node._multi_input_meta = multi_meta

                try:
                    node.last_error = None
                    out_stage, out_layer = node.execute(inputs, self.current_time_code)
                    node._last_stage = out_stage
                    node._last_layer = out_layer
                    node.is_dirty = False
                    self.eval_version += 1
                    if out_stage is not None:
                        self.stage_cache.set_stage(nid, out_stage)
                        if out_layer is not None:
                            self.stage_cache.set_layer(nid, out_layer)
                    else:
                        self.stage_cache.invalidate(nid)
                    cooked_results[nid] = (out_stage, out_layer)
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc()
                    err_msg = f"Error cooking node '{node.name}': {e}\n{tb}"
                    node.last_error = err_msg
                    _LOGGER.error(err_msg)
                    self._notify_error(nid, err_msg)
                    return None

            target_stage, _ = cooked_results.get(target_id, (None, None))
            try:
                from usd_composer.core.expressions import ExpressionEngine
                ExpressionEngine.set_last_stage(target_stage)
            except Exception as exc:
                _LOGGER.debug("ExpressionEngine.set_last_stage skipped: %s", exc)
            self._notify_complete(target_stage, target_id)
            return target_stage
        finally:
            self._cancel_requested = False

    def _get_ancestors(self, node_id: str) -> Set[str]:
        ancestors: Set[str] = set()
        queue = [node_id]
        while queue:
            curr = queue.pop(0)
            for conn in self.graph.get_incoming_connections(curr):
                src = conn.source_node_id
                if src not in ancestors:
                    ancestors.add(src)
                    queue.append(src)
        return ancestors

    def _topological_sort(self, node_ids: Set[str]) -> List[str]:
        in_degree: Dict[str, int] = {nid: 0 for nid in node_ids}
        adj: Dict[str, List[str]] = {nid: [] for nid in node_ids}

        for nid in node_ids:
            for conn in self.graph.get_outgoing_connections(nid):
                if conn.target_node_id in node_ids:
                    adj[nid].append(conn.target_node_id)
                    in_degree[conn.target_node_id] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        sorted_nodes: List[str] = []

        while queue:
            curr = queue.pop(0)
            sorted_nodes.append(curr)
            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return sorted_nodes

    def _notify_complete(self, stage: Optional[Usd.Stage], node_id: Optional[str]):
        for cb in self.on_evaluation_complete:
            cb(stage, node_id)

    def _notify_error(self, node_id: str, message: str):
        for cb in self.on_evaluation_error:
            cb(node_id, message)

    def _notify_cancelled(self):
        self._cancel_requested = False
        for cb in self.on_evaluation_cancelled:
            cb()
