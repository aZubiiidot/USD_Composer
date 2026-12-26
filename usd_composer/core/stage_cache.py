"""
Stage and Sdf.Layer in-memory cache for USD Composer.
"""

from typing import Dict, Optional, Tuple
from pxr import Usd, Sdf


class StageCache:
    """Manages cached in-memory stages and Sdf.Layers for nodes."""

    def __init__(self):
        self._node_layers: Dict[str, Sdf.Layer] = {}
        self._node_stages: Dict[str, Usd.Stage] = {}

    def get_layer(self, node_id: str) -> Optional[Sdf.Layer]:
        return self._node_layers.get(node_id)

    def set_layer(self, node_id: str, layer: Sdf.Layer):
        self._node_layers[node_id] = layer

    def get_stage(self, node_id: str) -> Optional[Usd.Stage]:
        return self._node_stages.get(node_id)

    def set_stage(self, node_id: str, stage: Usd.Stage):
        self._node_stages[node_id] = stage

    def invalidate(self, node_id: str):
        self._node_layers.pop(node_id, None)
        self._node_stages.pop(node_id, None)

    def clear(self):
        self._node_layers.clear()
        self._node_stages.clear()
