"""
Project management and .aZusd file I/O for USD Composer.
"""

import json
import logging
import os
from typing import Optional, Dict, Any
from usd_composer.core.graph import NodeGraph

_LOGGER = logging.getLogger(__name__)


class Project:
    """Manages project state, file saving, and loading."""

    @staticmethod
    def _default_settings() -> Dict[str, Any]:
        return {
            "start_time": 1.0,
            "end_time": 240.0,
            "fps": 24.0,
            "up_axis": "Y",
        }

    def __init__(self, graph: NodeGraph):
        self.graph = graph
        self.file_path: Optional[str] = None
        self.is_modified: bool = False
        self.ui_state: Dict[str, Any] = {}
        self.settings: Dict[str, Any] = self._default_settings()

        # Track graph modifications
        self.graph.on_graph_dirty.append(self._on_graph_modified)

    def _on_graph_modified(self):
        self.is_modified = True

    def new_project(self):
        self.graph.clear()
        self.file_path = None
        self.is_modified = False
        self.ui_state = {}
        self.settings = self._default_settings()

    def save_project(self, path: Optional[str] = None, ui_state: Optional[Dict[str, Any]] = None) -> bool:
        target_path = path or self.file_path
        if not target_path:
            return False
        if ui_state is not None:
            self.ui_state = ui_state

        data = {
            "version": "1.0.0",
            "settings": self.settings,
            "graph": self.graph.to_dict(),
            "ui_state": self.ui_state,
        }

        tmp_path = f"{target_path}.tmp"
        try:
            parent_dir = os.path.dirname(os.path.abspath(target_path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
            self.file_path = target_path
            self.is_modified = False
            return True
        except Exception as e:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError as _exc:
                _LOGGER.debug("Failed removing temp project file %s: %s", tmp_path, _exc)
            _LOGGER.error("Error saving project to %s: %s", target_path, e)
            return False

    def load_project(self, path: str) -> bool:
        if not os.path.isfile(path):
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Project root must be a JSON object")

            raw_settings = data.get("settings", {})
            if raw_settings is None:
                raw_settings = {}
            if not isinstance(raw_settings, dict):
                raise ValueError("Project 'settings' must be a dictionary")

            graph_data = data.get("graph", {})
            if not isinstance(graph_data, dict):
                raise ValueError("Project 'graph' must be a dictionary")

            raw_ui = data.get("ui_state", {}) or {}
            if not isinstance(raw_ui, dict):
                raise ValueError("Project 'ui_state' must be a dictionary")

            self.graph.from_dict(graph_data)

            fresh_settings = self._default_settings()
            fresh_settings.update(raw_settings)
            self.settings = fresh_settings
            self.ui_state = raw_ui

            self.file_path = path
            self.is_modified = False
            return True
        except Exception as e:
            print(f"Error loading project from {path}: {e}")
            return False
