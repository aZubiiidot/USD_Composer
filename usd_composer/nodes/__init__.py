"""
USD Composer built-in and plugin node discovery package.

Any Python module placed anywhere under `usd_composer/nodes/` that defines a
`BaseNode` subclass decorated with `@register_node` is discovered and registered
automatically via `discover_nodes()`.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Dict, List, Type

from usd_composer.nodes.base import BaseNode, NodeRegistry, SocketDef, NodeAction, register_node


def discover_nodes() -> Dict[str, Type[BaseNode]]:
    """Automatically import all modules under `usd_composer.nodes` to trigger `@register_node`."""
    for _, module_name, _ in pkgutil.walk_packages(__path__, prefix=f"{__name__}."):
        if module_name == f"{__name__}.base":
            continue
        importlib.import_module(module_name)
    return NodeRegistry.get_all()


discover_nodes()

__all__: List[str] = [
    "BaseNode",
    "NodeRegistry",
    "NodeAction",
    "SocketDef",
    "register_node",
    "discover_nodes",
]
