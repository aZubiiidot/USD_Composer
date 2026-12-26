---
name: add-lop-node
description: Create or modify a Solaris-style USD LOP node in usd_composer/nodes/ with correct @register_node metadata, Sdf.Path/instance-proxy guards, stage metadata/session preservation, Undo integration, icons, and deterministic tests.
---

# Adding or Modifying a LOP Node (`usd_composer/nodes/`)

Use this skill whenever adding a new LOP node or updating an existing node in `usd_composer/nodes/`.

## Architecture Contract
- All LOP nodes inherit from `BaseNode` (`usd_composer/nodes/base.py`) and register via `@register_node`.
- Auto-discovery (`usd_composer/nodes/__init__.py`) walks all packages under `usd_composer/nodes/` via `pkgutil.walk_packages`. Place your node in the appropriate category subpackage (`composition/`, `layer/`, `lighting/`, `modify/`, `primitive/`, `shading/`, `utility/`, or a new package with `__init__.py`).
- Evaluation flows through `Evaluator.evaluate_to_node(node_id, time_code)` (`core/evaluator.py`, **not** `GraphEvaluator`) → `node.cook(in_stage, in_layer, time_code) -> (out_stage, out_layer)`.

## Step-by-Step Implementation Checklist

1. **Class & Registration:**
   - Decorate with `@register_node`. Define unique snake_case `node_type`, `display_name`, and `category`.
   - Override `_init_sockets()` ONLY if differing from default `input (stage, multi_input=False)` → `output (stage)` (e.g., `MergeNode` uses `inputs` with `multi_input=True`).
2. **Parameters (`core/parameters.py`):**
   - Use exact `ParamType` values: `FLOAT`, `INT`, `STRING`, `BOOL`, `VEC2/3/4`, `INT2/3/4`, `COLOR3/4`, `CHOICE`, `FILE_LOAD`, `FILE_SAVE`, `PRIM_PATH`, `TEXT`, `BUTTON`, `LABEL`, `MULTIPARM`.
   - **Never share mutable default lists/dicts** across instances (`copy.deepcopy` in `Parameter` or build fresh lists per node).
   - **Never use `or default` on numeric parameters** (`0.0` is falsy! Always check `if val is None:`).
   - Support declarative Solaris UI metadata (`tab`, `section`, `enable_param`, `enabled_when_param`, `enabled_when_equals`, `join_next`, `widget_hint`) so `SolarisDeclarativeNodeWidget` (`ui/parameters/solaris_ui.py`) renders it cleanly without custom boilerplate.
3. **USD Authoring Safety & Correctness (CRITICAL):**
   - **Validate every prim path** with `self.validate_prim_path(path)` before calling `Sdf.Path(...)` or `stage.DefinePrim/OverridePrim` (rejects `"/"`, relative paths, and property paths `.attr`).
   - **Filter Instance Proxies:** Whenever resolving Solaris patterns via `resolve_prim_patterns(stage, pattern)` (`core/prim_pattern.py`), ALWAYS skip `if prim.IsInstanceProxy(): continue` before authoring attributes, xforms, bindings, or activation (otherwise `Tf.ErrorException` crashes!).
   - **Never mutate upstream cached layers/dicts in place:** Always author onto the fresh layer returned by `self.create_layer_and_stage(in_stage)` and copy `dict(in_layer.customLayerData)` before editing.
   - **Preserve Root-Layer Stage Metadata & Session State:** If your node constructs a new root layer (like `Merge`, `TimeShift`, `ConfigureLayer Flatten`), copy `upAxis`, `metersPerUnit`, `defaultPrim`, `startTimeCode`, `endTimeCode`, `timeCodesPerSecond`, `framesPerSecond`, plus `LoadRules` and `MutedLayers` from `in_stage`.
   - **Expression Tokens:** Use `ExpressionEngine.resolve(text, node=self)` (`core/expressions.py`), never nonexistent `ExpressionEngine.evaluate`. Read raw code/scripts with `get_param_value(..., evaluate=False)`.
   - **Actions:** Implement `get_actions() -> List[NodeAction]` and `execute_action(self, action_name: str, context: Dict[str, Any]) -> Tuple[bool, str]` (NOT `run_action`).
4. **Fast Paths & Serialization:**
   - Implement `get_target_prim_paths()` so downstream `$LASTPRIM` works accurately.
   - If the node has interactive transform parameters, implement `is_transform_only_param(param_name)` and `apply_interactive_viewport_sync(...)` to avoid full stage rebuilds during gizmo/slider drags.
   - If the node stores extra state outside `self.parameters` (like `MaterialLibraryNode.material_network`), override `to_dict()`/`from_dict()` AND ensure `NodeView.paste_at()` clones it. Never deserialize security flags (like `_trusted`) from project JSON!
5. **Icon & UI Integration:**
   - Add an original, filter-free `24×24` SVG icon at `usd_composer/ui/resources/icons/nodes/<node_type>.svg` (matching the category palette in `docs/2027_audit/04_GITHUB_BUILD_AND_ICON_PLAN.md`).
   - Verify the node appears in `TAB` menu (`TabMenu`) and renders cleanly in `ParameterPanel`.
6. **Testing (Isolated):**
   - Write deterministic `unittest.TestCase` tests in `tests/` using `Usd.Stage.CreateInMemory()` / `tempfile` covering:
     - Default cook & USD attribute verification
     - `0.0` numeric edge cases & invalid/relative/`"/"` prim paths
     - Native-instanced stage (instance proxy safety)
     - Bypass flag, Undo/Redo (`AddNodeCommand`, `SetParameterCommand`, `DeleteNodesCommand`), and `.aZusd` `to_dict()`/`from_dict()` roundtrip.
   - Run with the `build-and-test-isolated` skill!
