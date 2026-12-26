---
name: ui-pyside6-and-undo
description: Build and maintain PySide6 panels, WorkspaceManager tabs, Node/Material editors, ParameterPanel, Timeline, Gizmo interaction, QUndoStack commands, and HiDPI dark-theme SVG icons without Qt C++ dangling pointer or GL lifecycle bugs.
---

# PySide6 UI, Workspace Lifecycle & Undo Discipline

Use this skill whenever editing `usd_composer/ui/` or `usd_composer/core/undo.py`.

## 1. Qt C++ Lifecycle & `shiboken6.isValid()` Rules
1. **Never cache raw Qt widget attributes on `ComposerMainWindow`:**
   - Users can close, clone, split, or reparent ANY pane tab via `WorkspaceManager`.
   - Always resolve panels dynamically through `workspace.get_instances_by_type(panel_type)` (valid `PANEL_TYPES` in `workspace.py:33-41`: `viewport`, `node_editor`, `parameters`, `scene_tree`, `scene_details`, `scene_layers`, `ascii_inspector`), and guard every widget access with `shiboken6.isValid(widget)`.
   - Never assume `self.viewport_3d`, `self.scene_details`, `self.node_view`, etc. are non-`None` (especially in `apply_ui_state()` and `menu_builder.py`).
2. **GL Context Reparenting (`QOpenGLWidget`):**
   - Dragging a `GLViewportWidget` tab to another `PaneTabWidget` triggers `cleanup_gl()` → `initializeGL()`.
   - `cleanup_gl()` MUST dispose Gizmo, HUD overlays, `_GridTextTextureCache`, renderer GL resources, and unregister listeners under `makeCurrent()`.
   - `initializeGL()` MUST restore `_scene_dirty = True`, clear `_grid_cache_key`, and re-attach `_delta_tracker` / `ColorManager` / `PreferencesManager` listeners.
   - Any UI callback triggering `renderer.rebuild_from_stage()` (e.g., `display_panel.py`, `_on_preferences_changed`) MUST wrap the call in `vp.makeCurrent()` / `vp.doneCurrent()`.
3. **Global Event Filter Hygiene (`main_window.py:503-582`):**
   - Never intercept keys when `QApplication.activeModalWidget()`, `activePopupWidget()`, `watched.window() is not self`, or any `QLineEdit`/`QTextEdit`/`QPlainTextEdit`/`QAbstractSpinBox`/`QComboBox` has focus.

## 2. Mandatory `QUndoStack` Discipline
Every user-initiated mutation MUST push a `QUndoCommand` (`core/undo.py` or `ui/material_network/scene.py`):
- **Single-input wire replacement (`ConnectCommand`):** Save and restore displaced connections; always check `_would_create_cycle()` BEFORE disconnecting.
- **Multi-input wire order (`RemoveNodeCommand`, `DeleteNodesCommand`, `DisconnectCommand`):** Snapshot exact socket ordering in `redo()` (not `__init__`) and restore exact indices on `undo()` so `Merge`/`Sublayer`/`Reference` USD composition strength order is preserved!
- **Multi-step UI actions** (`Y` multi-wire cut, Copy/Paste, Alt+Drag clone, batch parameter edits): Wrap in `undo_stack.beginMacro(...)` / `endMacro()`.
- **Material Network parameters & signature switches:** Push undo commands even when `current_node` is a `MaterialBuilder` or `ShaderNodeInstance` (do not skip `QUndoStack` just because `hasattr(node, "graph")` is `False`).
- **Project Dirty Flag:** Every undoable edit (including `TransformNodeCommand` gizmo commits and locked-camera moves) MUST mark `Project.is_modified = True` via `graph._notify_dirty()` / window helper.
- **No Unconfirmed Disk Writes in Dialogs:** `PreferencesDialog` (`Reset to Defaults`, `Reload Schemas`) must never mutate singleton `prefs.data` or save to disk before the user clicks **Save / OK**.

## 3. Node Editor, Parameter Panel & Timeline Contracts
- **Dynamic Port Resolution:** Never hardcode `"input"`/`"output"` in wire-drop or rewire-insert (`MergeNode` uses `"inputs"`!). Always save drop target state *before* cancelling ghost placement.
- **Deep Node Cloning on Copy/Paste:** Preserve extra node state (`MaterialLibraryNode.material_network`, `bypass_flag`) via full serialization/clone — not just `parameters`.
- **Same-Type Rebind Sync:** Any custom widget in `ui/parameters/` must implement `set_value()` and `set_node_context()` so switching between two nodes of the same type or triggering Undo/Redo never shows stale values.
- **Timecode Consistency:** Pass `self._current_time_code` to every USD `.Get(tc)` call in `SceneGraphDetails` / `details_tabs.py` (never bare `.Get()`).
- **Preferences Consistency:** Never use `or default` on float prefs like `taa_sharpness = 0.0`. Every key exposed in `PreferencesDialog` must be wired in `apply_preferences()` without being silently overwritten later.

## 4. Dark Theme, HiDPI & SVG Icon Rules
- Palette: `#1C1C1C` / `#262626` surfaces, `#E57E25` brand orange accent, `DM Sans` / `Segoe UI` fonts. Keep global QSS rules centralized in `ui/theme.py` (never write temp SVGs to `%TEMP%`).
- All icons live under `usd_composer/ui/resources/icons/` (`viewBox="0 0 24 24"`, filter-free `QSvgRenderer`-valid original SVGs — **ZERO Houdini/SideFX SVGs, ZERO Unicode emoji buttons, ZERO 1× non-HiDPI `QPixmap(18, 18)`**).
- Surface cook/validation errors visibly on nodes (red border + `!` badge + tooltip) and show progress indicators for blocking operations.

## Verification Commands (Isolated)
```powershell
.\runtime\python\python.exe -s -B -X faulthandler -m unittest tests.test_audit_phase4b_ui_p2 tests.test_timeline_ruler_and_ui tests.test_material_network tests.test_material_network_rename_and_naming tests.test_unified_param_ui tests.test_camera_popout_and_filmgate -v
```
