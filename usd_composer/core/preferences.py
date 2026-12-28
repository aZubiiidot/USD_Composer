"""
Persistent application preferences and recent projects manager for USD Composer.
Stores configuration in <project_root>/preferences/preferences.json with atomic writes
and automatic migration from legacy ~/.usd_composer/preferences.json on first run.
"""

from __future__ import annotations
import copy
import json
import logging
import os
import shutil
from typing import Any, Callable, Dict, List, Optional

_LOGGER = logging.getLogger(__name__)


def _default_project_prefs_path() -> str:
    project_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    return os.path.join(project_root, "preferences", "preferences.json")


def _legacy_home_prefs_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".usd_composer", "preferences.json")


DEFAULT_PREFERENCES: Dict[str, Any] = {
    "general": {
        "recent_projects": [],
        "max_recent_projects": 10,
        "reopen_last_project": False,
        "confirm_unsaved_on_close": True,
        "undo_limit": 100,
        "wire_style": "rounded",
        "snap_to_grid": False,
    },
    "viewport": {
        "default_renderer": "OpenGL",  # "OpenGL" | "RTX"
        "default_shading_mode": "Smooth Shaded",
        "low_spec_mode": False,
        "msaa_samples": 4,
        "enable_fxaa": True,
        "enable_ssao_by_default": True,
        "enable_shadows_by_default": True,
        "shadow_map_resolution": 2048,
        "opengl_quality_preset": "High",  # "Draft" | "Standard" | "High" | "Ultra"
        "shadow_mode": "PCSS",            # "Off" | "PCF" | "PCSS"
        "ao_mode": "XeGTAO",              # "Off" | "SSAO" | "XeGTAO"
        "enable_ltc_lights": True,
        "enable_ssr": True,
        "enable_ssgi": True,
        "enable_refraction": True,
        "enable_ssss": True,
        "enable_bloom": False,
        "aa_mode": "TAA",                 # "Off" | "MSAA + FXAA" | "TAA"
        "taa_sharpness": 0.25,
        "exposure": 0.0,
        "pathtracer_max_samples": 128,
        "pathtracer_bounces": 3,
        "pathtracer_interactive_scale": 0.5,
        "rtx_enable_restir": True,
        "rtx_denoiser_mode": "auto",
        "viewport_texture_res_cap": 2048,
        "vram_texture_budget_mb": 2048,
        "vram_residency_mode": "exclusive",  # "exclusive" | "keep_both"
        "dds_sidecar_max_dim": 2048,
        "auto_generate_dds_sidecars": True,
        "auto_lod_enabled": True,
        "auto_lod_poly_budget": 8000000,
        "auto_lod_instanced_budget": 24000000,
        "enable_screen_size_culling": True,
        "enable_interactive_fast": True,
        "interactive_fast_mode": "Auto",  # "Off" | "Auto" | "Always On"
    },
    "usd": {
        "default_up_axis": "Y",
        "default_meters_per_unit": 1.0,
        "custom_schema_dirs": [],
        "mdl_search_paths": [],
        "use_system_mdl_paths": False,
        "suppress_crate_warnings": True,
    },
}


class PreferencesManager:
    """Singleton manager for persistent user preferences and recent project history."""

    _instance: Optional[PreferencesManager] = None

    def __init__(self, config_path: Optional[str] = None):
        is_default_location = False
        if config_path:
            self.config_path = os.path.abspath(config_path)
        else:
            env_path = os.environ.get("USD_COMPOSER_PREFS_PATH")
            if env_path:
                self.config_path = os.path.abspath(env_path)
            else:
                self.config_path = _default_project_prefs_path()
                is_default_location = True
        self.data: Dict[str, Any] = copy.deepcopy(DEFAULT_PREFERENCES)
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        loaded = self.load()
        if is_default_location and not loaded:
            legacy_path = _legacy_home_prefs_path()
            if os.path.isfile(legacy_path):
                try:
                    os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
                    shutil.copy2(legacy_path, self.config_path)
                    loaded = self.load()
                except Exception as e:
                    print(f"[PreferencesManager] Legacy migration skipped: {e}")
            if not loaded:
                self.save()

    @classmethod
    def get_instance(cls) -> PreferencesManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def add_listener(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    @staticmethod
    def _deep_merge(target: Dict[str, Any], source: Dict[str, Any]) -> None:
        for k, v in source.items():
            if isinstance(v, dict) and isinstance(target.get(k), dict):
                PreferencesManager._deep_merge(target[k], v)
            else:
                target[k] = copy.deepcopy(v)

    def load(self) -> bool:
        self.data = copy.deepcopy(DEFAULT_PREFERENCES)
        if not os.path.isfile(self.config_path):
            return False
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self._deep_merge(self.data, loaded)
            return True
        except Exception:
            return False

    def save(self) -> bool:
        try:
            parent_dir = os.path.dirname(self.config_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            tmp_path = self.config_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp_path, self.config_path)
            for cb in list(self._listeners):
                try:
                    cb(self.data)
                except Exception as _exc:
                    _LOGGER.warning("Preference listener %r raised: %s", cb, _exc)
            return True
        except Exception as e:
            print(f"[PreferencesManager] Error saving preferences to '{self.config_path}': {e}")
            return False

    def get(self, key_path: str, default: Any = None) -> Any:
        parts = key_path.split(".")
        cur: Any = self.data
        for p in parts:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur

    def set(self, key_path: str, value: Any, save_now: bool = True) -> None:
        parts = key_path.split(".")
        cur = self.data
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = value
        if save_now:
            self.save()

    def reset_to_defaults(self, save_now: bool = True) -> None:
        recent = self.get_recent_projects()
        self.data = copy.deepcopy(DEFAULT_PREFERENCES)
        self.data["general"]["recent_projects"] = recent
        if save_now:
            self.save()

    # ------------------------------------------------------------------
    # Recent Projects Management
    # ------------------------------------------------------------------
    def get_recent_projects(self, existing_only: bool = False) -> List[str]:
        raw = self.data.get("general", {}).get("recent_projects", [])
        if not isinstance(raw, list):
            return []
        out: List[str] = []
        for p in raw:
            if isinstance(p, str) and p.strip():
                norm = os.path.normpath(os.path.abspath(p.strip()))
                if existing_only and not os.path.isfile(norm):
                    continue
                if norm not in out:
                    out.append(norm)
        return out

    def add_recent_project(self, path: str) -> None:
        if not path or not str(path).strip():
            return
        norm = os.path.normpath(os.path.abspath(str(path).strip()))
        cur = self.get_recent_projects(existing_only=False)
        if norm in cur:
            cur.remove(norm)
        cur.insert(0, norm)
        max_n = max(1, int(self.get("general.max_recent_projects", 10) or 10))
        self.data.setdefault("general", {})["recent_projects"] = cur[:max_n]
        self.save()

    def clear_recent_projects(self) -> None:
        self.data.setdefault("general", {})["recent_projects"] = []
        self.save()


def apply_runtime_preferences(prefs: Optional[PreferencesManager] = None) -> None:
    """Applies viewport texture cap, MDL search paths, and Crate warning suppression to active runtime."""
    p = prefs or PreferencesManager.get_instance()
    suppress_crate = bool(p.get("usd.suppress_crate_warnings", True))
    os.environ["PXR_USDC_EMIT_DEPRECATION_WARNINGS"] = "0" if suppress_crate else "1"

    try:
        cap = int(p.get("viewport.viewport_texture_res_cap", 2048) or 2048)
        cap = max(512, min(4096, cap))
        vram_mb = int(p.get("viewport.vram_texture_budget_mb", 2048) or 2048)
        vram_mb = max(256, min(32768, vram_mb))
        raw_dds_dim = p.get("viewport.dds_sidecar_max_dim", 2048)
        if isinstance(raw_dds_dim, str) and raw_dds_dim.strip().lower() == "native":
            dds_dim = 0
        else:
            dds_dim = int(raw_dds_dim) if raw_dds_dim is not None else 2048
            if dds_dim != 0:
                dds_dim = max(512, min(4096, dds_dim))
        auto_dds = bool(p.get("viewport.auto_generate_dds_sidecars", True))
        res_mode = str(p.get("viewport.vram_residency_mode", "exclusive") or "exclusive").strip().lower()
        if res_mode not in ("exclusive", "keep_both"):
            res_mode = "exclusive"
        from usd_composer.renderer.textures import TextureManager
        old_cap = int(getattr(TextureManager, "VIEWPORT_MAX_DIM", 2048) or 2048)
        old_dds = int(getattr(TextureManager, "DDS_SIDECAR_MAX_DIM", 2048) or 0)
        TextureManager.VIEWPORT_MAX_DIM = cap
        TextureManager.VRAM_TEXTURE_BUDGET_MB = vram_mb
        TextureManager.DDS_SIDECAR_MAX_DIM = dds_dim
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = auto_dds
        TextureManager.VRAM_RESIDENCY_MODE = res_mode
        if (old_cap != cap or old_dds != dds_dim) and hasattr(TextureManager, "invalidate_resolution_caches"):
            TextureManager.invalidate_resolution_caches()
        elif hasattr(TextureManager, "_dds_prewarm_lock"):
            with TextureManager._dds_prewarm_lock:
                TextureManager._dds_prewarm_seen.clear()
    except Exception as _exc:
        _LOGGER.debug("Skipped runtime TextureManager preference sync: %s", _exc)

    mdl_paths = [
        os.path.normpath(os.path.abspath(str(x).strip()))
        for x in (p.get("usd.mdl_search_paths", []) or [])
        if isinstance(x, str) and x.strip() and os.path.isdir(x.strip())
    ]
    use_sys_mdl = bool(p.get("usd.use_system_mdl_paths", False))
    if mdl_paths:
        parts: List[str] = []
        if use_sys_mdl:
            existing_env = os.environ.get("MDL_SYSTEM_PATH", "")
            parts = [s for s in existing_env.split(os.pathsep) if s]
        for mp in mdl_paths:
            if mp not in parts:
                parts.append(mp)
        os.environ["MDL_SYSTEM_PATH"] = os.pathsep.join(parts)
        try:
            from usd_composer.renderer import usd_composer_native as _ox
            if getattr(_ox, "mdl_is_initialized", lambda: False)():
                for mp in mdl_paths:
                    _ox.mdl_add_search_path(mp)
        except Exception as _exc:
            _LOGGER.debug("Skipped runtime MDL search path sync: %s", _exc)

