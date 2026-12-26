"""
Expression Engine for USD Composer.
Provides Solaris/Houdini-style procedural expression evaluation (e.g. $OS, $LASTPRIM).
"""

import logging
import os
import re
from typing import Optional, Dict, Any, List, Tuple, Callable, TYPE_CHECKING

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from usd_composer.nodes.base import BaseNode
    from usd_composer.core.graph import NodeGraph


class ExpressionEngine:
    """Evaluates expressions like $OS, $LASTPRIM in parameter strings and values."""

    @classmethod
    def get_registered_variables(cls) -> List[Tuple[str, str]]:
        """Returns list of (variable_token, description) for autocomplete."""
        return [
            ("$OS", "Node name (e.g. 'ASSET' or 'primitive1')"),
            ("$LASTPRIM", "Last authored prim path from input 0"),
            ("$DEFAULTPRIMITIVE", "Default primitive name of loaded USD asset (e.g. 'Axe')"),
        ]

    _last_stage: Optional[Any] = None

    @classmethod
    def set_last_stage(cls, stage: Any):
        cls._last_stage = stage

    @classmethod
    def resolve_defaultprimitive(cls, node: Optional["BaseNode"] = None, graph: Optional["NodeGraph"] = None) -> str:
        """
        $DEFAULTPRIMITIVE resolves to the defaultPrim metadata name of an imported USD asset.
        Checks current node's file parameter or traces back through incoming nodes.
        e.g. Axe.usda -> 'Axe'.
        """
        if node is None:
            if cls._last_stage:
                try:
                    dp = cls._last_stage.GetDefaultPrim()
                    if dp and dp.IsValid():
                        return dp.GetName()
                except Exception as _exc:
                    _LOGGER.debug("resolve_defaultprimitive _last_stage check failed: %s", _exc)
            return ""

        from pxr import Sdf, Usd
        active_graph = graph or getattr(node, "graph", None)

        def _get_default_prim_from_node(n: "BaseNode") -> str:
            if not n:
                return ""
            # 1. Check node's source asset path hook
            if hasattr(n, "get_source_asset_path"):
                try:
                    fp_str = n.get_source_asset_path(evaluate=True)
                except Exception:
                    fp_str = n.get_source_asset_path(evaluate=False)
                if fp_str and os.path.exists(fp_str):
                    try:
                        layer = Sdf.Layer.FindOrOpen(fp_str)
                        if layer and layer.defaultPrim:
                            return str(layer.defaultPrim)
                    except Exception as _exc:
                        _LOGGER.debug("Failed reading defaultPrim from %s: %s", fp_str, _exc)
            # 2. Check node's last stage default prim
            if hasattr(n, "_last_stage") and n._last_stage:
                try:
                    dp = n._last_stage.GetDefaultPrim()
                    if dp and dp.IsValid():
                        return dp.GetName()
                except Exception as _exc:
                    _LOGGER.debug("Failed reading _last_stage defaultPrim on %s: %s", getattr(n, "name", "?"), _exc)
            # 3. Check node's last layer default prim
            if hasattr(n, "_last_layer") and n._last_layer:
                try:
                    if n._last_layer.defaultPrim:
                        return str(n._last_layer.defaultPrim)
                except Exception as _exc:
                    _LOGGER.debug("Failed reading _last_layer defaultPrim on %s: %s", getattr(n, "name", "?"), _exc)
            return ""

        # Check current node
        res = _get_default_prim_from_node(node)
        if res:
            return res

        # Trace incoming connections
        if active_graph:
            visited = set()
            queue = [node.id]
            while queue:
                curr_id = queue.pop(0)
                if curr_id in visited:
                    continue
                visited.add(curr_id)
                conns = active_graph.get_incoming_connections(curr_id)
                for c in conns:
                    src_n = active_graph.get_node(c.source_node_id)
                    if src_n:
                        res = _get_default_prim_from_node(src_n)
                        if res:
                            return res
                        queue.append(src_n.id)
        return ""

    @classmethod
    def resolve_os(cls, node: "BaseNode", graph: Optional["NodeGraph"] = None) -> str:
        """$OS resolves to the current node's name."""
        if node is None:
            return ""
        return getattr(node, "name", "")

    @classmethod
    def resolve_lastprim(cls, node: "BaseNode", graph: Optional["NodeGraph"] = None) -> str:
        """
        $LASTPRIM resolves to the last authored primitive path from the node
        connected to input 0 ('input'). Returns empty string if not connected or no prim found.
        """
        if node is None:
            return ""

        active_graph = graph or getattr(node, "graph", None)
        if not active_graph:
            return ""

        # Find incoming connection on input 0 ('input')
        incoming_conns = active_graph.get_incoming_connections(node.id)
        input_conn = next(
            (c for c in incoming_conns if c.target_input in ("input", "0", "")),
            None
        )
        if not input_conn and incoming_conns:
            # Fallback to first incoming connection if any
            input_conn = incoming_conns[0]

        if not input_conn:
            return ""

        source_node = active_graph.get_node(input_conn.source_node_id)
        if not source_node:
            return ""

        return cls.get_node_last_prim(source_node, active_graph)

    @classmethod
    def get_node_last_prim(cls, source_node: "BaseNode", graph: Optional["NodeGraph"] = None) -> str:
        """Determines the last prim created or configured by source_node."""
        if hasattr(source_node, "get_target_prim_paths"):
            paths = source_node.get_target_prim_paths(evaluate=True)
            if paths:
                return paths[-1]

        # Fallback: check authored layer if available
        if hasattr(source_node, "_last_layer") and source_node._last_layer:
            layer = source_node._last_layer
            if layer.rootPrims:
                last_root = list(layer.rootPrims)[-1]
                # Return path of deepest spec if possible, or root prim path
                return str(last_root.path)

        return ""

    @classmethod
    def resolve(
        cls,
        text: Any,
        node: Optional["BaseNode"] = None,
        graph: Optional["NodeGraph"] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Replaces all $VAR occurrences in text with resolved values.
        Supports $OS, $LASTPRIM, $DEFAULTPRIMITIVE.
        """
        if not isinstance(text, str):
            text = str(text if text is not None else "")

        if "$" not in text:
            return text

        def replacer(match: re.Match) -> str:
            var_name = match.group(1).upper()
            if var_name == "OS":
                return cls.resolve_os(node, graph)
            elif var_name == "LASTPRIM":
                return cls.resolve_lastprim(node, graph)
            elif var_name == "DEFAULTPRIMITIVE":
                return cls.resolve_defaultprimitive(node, graph)
            # Unrecognized variable: return original untouched
            return match.group(0)

        # Match $NAME or ${NAME} pattern
        resolved = re.sub(r"\$\{?([A-Za-z0-9_]+)\}?", replacer, text)
        return resolved
