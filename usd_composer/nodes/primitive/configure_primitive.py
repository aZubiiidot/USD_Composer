"""
Houdini Solaris Configure Primitive LOP node for USD Composer.
Configures Purpose, Proxy Primitive, Instanceable, Activation, Visibility, Extents, Kind
(with Fix Kind Hierarchy), Schema (Type, Specifier, Apply API Schemas),
Draw Mode (Apply, Draw Mode, Draw Mode Color), Asset Info, and Custom Data.
"""

from typing import Any, List, Optional, Tuple
from pxr import Usd, Sdf, UsdGeom, Kind, Gf
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.prim_pattern import is_prim_pattern, resolve_prim_patterns
from usd_composer.nodes.base import BaseNode, register_node
from usd_composer.nodes.layer.configure_layer import _parse_typed_value
from usd_composer.schemas import apply_api_schema, get_available_primitive_types


@register_node
class ConfigurePrimitiveNode(BaseNode):
    node_type = "configure_primitive"
    nice_name = "Configure Primitive"
    category = "Primitives"
    description = "Configures prim metadata, schema, draw mode, assetInfo, and customData on target primitives."

    _ENABLE_FOR_PARAM = {
        "purpose": "set_purpose",
        "proxy_prim": "set_proxy_prim",
        "instanceable": "set_instanceable",
        "activation": "set_activation",
        "visibility": "set_visibility",
        "extents": "set_extents",
        "kind": "set_kind",
        "prim_type": "set_type",
        "specifier": "set_specifier",
        "api_schemas": "set_api_schemas",
        "apply_draw_mode": "set_apply_draw_mode",
        "draw_mode": "set_draw_mode",
        "draw_mode_color": "set_draw_mode_color",
        "card_geometry": "set_card_geometry",
        "card_texture_xneg": "set_card_texture_xneg",
        "card_texture_xpos": "set_card_texture_xpos",
        "card_texture_yneg": "set_card_texture_yneg",
        "card_texture_ypos": "set_card_texture_ypos",
        "card_texture_zneg": "set_card_texture_zneg",
        "card_texture_zpos": "set_card_texture_zpos",
        "asset_identifier": "set_asset_identifier",
        "asset_name": "set_asset_name",
        "asset_thumbnail": "set_asset_thumbnail",
        "asset_version": "set_asset_version",
        "translate": "set_transform",
        "rotate": "set_transform",
        "scale": "set_transform",
    }

    def _init_parameters(self):
        self.add_parameter(Parameter("prim_path", "Primitives", ParamType.PRIM_PATH, "$LASTPRIM"))

        self.add_parameter(Parameter("set_purpose", "Enable Purpose", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "purpose", "Purpose", ParamType.CHOICE, "Default",
                options=["Default", "Render", "Proxy", "Guide"], enable_param="set_purpose",
            )
        )

        self.add_parameter(Parameter("set_proxy_prim", "Enable Proxy Primitive", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("proxy_prim", "Proxy Primitive", ParamType.PRIM_PATH, "", enable_param="set_proxy_prim"))

        self.add_parameter(Parameter("set_instanceable", "Enable Instanceable", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "instanceable", "Instanceable", ParamType.CHOICE, "Instanceable",
                options=["Instanceable", "Not Instanceable"], enable_param="set_instanceable",
            )
        )

        self.add_parameter(Parameter("set_activation", "Enable Activation", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("activation", "Activation", ParamType.BOOL, True, enable_param="set_activation"))

        self.add_parameter(Parameter("set_visibility", "Enable Visibility", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "visibility", "Visibility", ParamType.CHOICE, "Inherit Parent Visibility",
                options=["Inherit Parent Visibility", "Invisible"], enable_param="set_visibility",
            )
        )

        self.add_parameter(Parameter("set_extents", "Enable Set Extents", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "extents", "Set Extents", ParamType.CHOICE, "Primitives Missing Extents",
                options=["Primitives Missing Extents", "All Primitives"], enable_param="set_extents",
            )
        )

        self.add_parameter(Parameter("set_kind", "Enable Kind", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "kind", "Kind", ParamType.CHOICE, "None",
                options=["None", "Assembly", "Group", "Component", "Subcomponent"], enable_param="set_kind",
            )
        )
        self.add_parameter(Parameter("fix_kind_hierarchy", "Fix Kind Hierarchy", ParamType.BOOL, False, inline=True))

        # Schema
        self.add_parameter(Parameter("set_type", "Enable Type", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "prim_type",
                "Type",
                ParamType.CHOICE,
                "None",
                options=get_available_primitive_types(),
                enable_param="set_type",
                section="Schema",
            )
        )
        self.add_parameter(Parameter("set_specifier", "Enable Specifier", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "specifier", "Primitive Specifier", ParamType.CHOICE, "Define",
                options=["Define", "Over", "Class"], enable_param="set_specifier", section="Schema",
            )
        )
        self.add_parameter(Parameter("set_api_schemas", "Enable Apply API Schemas", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "api_schemas", "Apply API Schemas", ParamType.STRING, "",
                enable_param="set_api_schemas", section="Schema", widget_hint="api_schemas",
            )
        )

        # Draw Mode (Apply, Draw Mode, Draw Mode Color, Card Geometry, 6x Card Textures)
        self.add_parameter(Parameter("set_apply_draw_mode", "Enable Apply Draw Mode", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "apply_draw_mode", "Apply Draw Mode On This Primitive", ParamType.BOOL, False,
                enable_param="set_apply_draw_mode", section="Draw Mode", inline=True,
            )
        )
        self.add_parameter(Parameter("set_draw_mode", "Enable Draw Mode", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "draw_mode",
                "Draw Mode",
                ParamType.CHOICE,
                "Full Geometry",
                options=["Full Geometry", "Origin Axes", "Bounding Box", "Textured Cards"],
                enable_param="set_draw_mode",
                section="Draw Mode",
            )
        )
        self.add_parameter(Parameter("set_draw_mode_color", "Enable Draw Mode Color", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "draw_mode_color", "Draw Mode Color", ParamType.COLOR3, [0.18, 0.18, 0.18],
                enable_param="set_draw_mode_color", section="Draw Mode",
            )
        )
        self.add_parameter(Parameter("set_card_geometry", "Enable Card Geometry", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "card_geometry", "Card Geometry", ParamType.CHOICE, "Cross",
                options=["Cross", "Box", "From Texture"], enable_param="set_card_geometry", section="Draw Mode",
            )
        )
        tex_filter = "Image Files (*.png *.jpg *.jpeg *.exr *.tif *.tx *.rat);;All Files (*.*)"
        for key, lbl in (
            ("xneg", "-X Texture"),
            ("xpos", "+X Texture"),
            ("yneg", "-Y Texture"),
            ("ypos", "+Y Texture"),
            ("zneg", "-Z Texture"),
            ("zpos", "+Z Texture"),
        ):
            self.add_parameter(Parameter(f"set_card_texture_{key}", f"Enable {lbl}", ParamType.BOOL, False, hidden=True))
            self.add_parameter(
                Parameter(
                    f"card_texture_{key}", lbl, ParamType.FILE_LOAD, "",
                    enable_param=f"set_card_texture_{key}", section="Draw Mode", file_filter=tex_filter,
                )
            )

        # Asset Info
        self.add_parameter(Parameter("set_asset_identifier", "Enable Asset Identifier", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter("asset_identifier", "Asset Identifier", ParamType.STRING, "", enable_param="set_asset_identifier", section="Asset Info")
        )
        self.add_parameter(Parameter("set_asset_name", "Enable Asset Name", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter("asset_name", "Asset Name", ParamType.STRING, "", enable_param="set_asset_name", section="Asset Info")
        )
        self.add_parameter(Parameter("set_asset_thumbnail", "Enable Asset Thumbnail", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "asset_thumbnail", "Asset Thumbnail", ParamType.FILE_LOAD, "",
                enable_param="set_asset_thumbnail", section="Asset Info",
                file_filter="Image Files (*.png *.jpg *.jpeg *.exr *.tif);;All Files (*.*)",
            )
        )
        self.add_parameter(Parameter("set_asset_version", "Enable Asset Version", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter("asset_version", "Asset Version", ParamType.STRING, "", enable_param="set_asset_version", section="Asset Info")
        )
        self.add_parameter(
            Parameter(
                "asset_info_extra", "Asset Info Count", ParamType.MULTIPARM, [],
                section="Asset Info", widget_hint="typed_kv", multiparm_item_label="Asset Info",
            )
        )

        # Custom Data
        self.add_parameter(
            Parameter(
                "custom_data", "Custom Data Count", ParamType.MULTIPARM, [],
                section="Custom Data", widget_hint="typed_kv", multiparm_item_label="Custom Data",
            )
        )

        # Legacy transform parameters kept silent/backward-compatible for old projects & tests
        self.add_parameter(Parameter("set_transform", "Set Transform", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("translate", "Translate", ParamType.VEC3, [0.0, 0.0, 0.0], hidden=True))
        self.add_parameter(Parameter("rotate", "Rotate", ParamType.VEC3, [0.0, 0.0, 0.0], hidden=True))
        self.add_parameter(Parameter("scale", "Scale", ParamType.VEC3, [1.0, 1.0, 1.0], hidden=True))

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True):
        # Backward compatibility for old test values
        if name == "purpose" and str(value).lower() in ("default", "render", "proxy", "guide"):
            value = str(value).capitalize()
        elif name == "visibility":
            sv = str(value).lower()
            if sv == "inherited":
                value = "Inherit Parent Visibility"
            elif sv == "invisible":
                value = "Invisible"
        elif name == "instanceable" and isinstance(value, bool):
            value = "Instanceable" if value else "Not Instanceable"

        super().set_param_value(name, value, mark_dirty=mark_dirty)
        en_key = self._ENABLE_FOR_PARAM.get(name)
        if en_key and en_key in self.parameters and not getattr(self, "_ui_updating", False):
            self.parameters[en_key].set_value_silent(True)

    @staticmethod
    def _fix_ancestors_for_kind(prim: Usd.Prim, leaf_kind: str):
        if not leaf_kind or not Kind.Registry.HasKind(leaf_kind):
            return
        ancestors: List[Usd.Prim] = []
        curr = prim.GetParent()
        while curr and curr.IsValid() and not curr.IsPseudoRoot():
            ancestors.append(curr)
            curr = curr.GetParent()
        if not ancestors:
            return
        if Kind.Registry.IsA(leaf_kind, Kind.Tokens.subcomponent):
            has_comp = any(
                (Usd.ModelAPI(a).GetKind() or "") == "component"
                for a in ancestors
            )
            for i, a in enumerate(ancestors):
                ak = Usd.ModelAPI(a).GetKind() or ""
                if i == 0 and not has_comp:
                    Usd.ModelAPI(a).SetKind("component")
                elif not ak or not Kind.Registry.IsA(ak, Kind.Tokens.group):
                    Usd.ModelAPI(a).SetKind("group")
        elif Kind.Registry.IsA(leaf_kind, Kind.Tokens.model):
            for a in ancestors:
                ak = Usd.ModelAPI(a).GetKind() or ""
                if not ak or not Kind.Registry.IsA(ak, Kind.Tokens.group):
                    Usd.ModelAPI(a).SetKind("group")

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if not in_stage:
            return None, None

        stage, layer = self.create_layer_and_stage(in_stage)
        prim_path_str = str(self.get_param_value("prim_path", "") or "").strip()
        if not prim_path_str:
            return stage, layer

        if is_prim_pattern(prim_path_str):
            target_prims = resolve_prim_patterns(stage, prim_path_str)
        else:
            p_norm = prim_path_str if prim_path_str.startswith("/") else "/" + prim_path_str
            if not Sdf.Path.IsValidPathString(p_norm):
                return stage, layer
            sdf_path = Sdf.Path(p_norm)
            prim = stage.GetPrimAtPath(sdf_path)
            if not prim.IsValid():
                prim = stage.OverridePrim(sdf_path)
            target_prims = [prim] if prim.IsValid() else []

        fix_hierarchy = bool(self.get_param_value("fix_kind_hierarchy", False))

        for prim in target_prims:
            if not prim.IsValid() or prim.IsPseudoRoot() or prim.IsInstanceProxy():
                continue
            # Specifier (Define / Over / Class)
            if self.get_param_value("set_specifier", False):
                spec_str = self.get_param_value("specifier", "Define")
                spec_map = {"Define": Sdf.SpecifierDef, "Over": Sdf.SpecifierOver, "Class": Sdf.SpecifierClass}
                ps = Sdf.CreatePrimInLayer(layer, prim.GetPath())
                if ps:
                    ps.specifier = spec_map.get(spec_str, Sdf.SpecifierDef)

            # Type
            if self.get_param_value("set_type", False):
                t_val = str(self.get_param_value("prim_type", "None") or "None")
                prim.SetTypeName("" if t_val == "None" else t_val)

            # API Schemas
            if self.get_param_value("set_api_schemas", False):
                raw_apis = str(self.get_param_value("api_schemas", "") or "")
                for tok in [x.strip() for x in raw_apis.replace(",", " ").split() if x.strip()]:
                    apply_api_schema(prim, tok)

            # Purpose
            if self.get_param_value("set_purpose", False):
                purp = str(self.get_param_value("purpose", "Default")).lower()
                img = UsdGeom.Imageable(prim)
                if img:
                    img.CreatePurposeAttr().Set(purp)

            # Proxy Primitive
            if self.get_param_value("set_proxy_prim", False):
                pp = str(self.get_param_value("proxy_prim", "") or "").strip()
                img = UsdGeom.Imageable(prim)
                if img and pp and Sdf.Path.IsValidPathString(pp):
                    img.CreateProxyPrimRel().SetTargets([Sdf.Path(pp)])

            # Instanceable
            if self.get_param_value("set_instanceable", False):
                inst_val = self.get_param_value("instanceable", "Instanceable")
                is_inst = inst_val if isinstance(inst_val, bool) else (str(inst_val) == "Instanceable")
                prim.SetInstanceable(bool(is_inst))

            # Activation
            if self.get_param_value("set_activation", False):
                act = bool(self.get_param_value("activation", True))
                prim.SetActive(act)

            # Visibility
            if self.get_param_value("set_visibility", False):
                vis_str = str(self.get_param_value("visibility", "Inherit Parent Visibility"))
                tok = UsdGeom.Tokens.invisible if vis_str.lower() == "invisible" else UsdGeom.Tokens.inherited
                img = UsdGeom.Imageable(prim)
                if img:
                    img.CreateVisibilityAttr().Set(tok)

            # Set Extents
            if self.get_param_value("set_extents", False):
                ext_mode = self.get_param_value("extents", "Primitives Missing Extents")
                bnd = UsdGeom.Boundable(prim)
                if bnd:
                    ext_attr = bnd.GetExtentAttr()
                    if ext_mode == "All Primitives" or not ext_attr.HasAuthoredValue():
                        ext_val = UsdGeom.Boundable.ComputeExtentFromPlugins(bnd, Usd.TimeCode(time_code))
                        if ext_val is not None:
                            ext_attr.Set(ext_val)

            # Kind & Fix Kind Hierarchy
            if self.get_param_value("set_kind", False):
                k_val = str(self.get_param_value("kind", "None")).lower()
                if k_val == "none":
                    Usd.ModelAPI(prim).SetKind("")
                else:
                    Usd.ModelAPI(prim).SetKind(k_val)
                    if fix_hierarchy:
                        self._fix_ancestors_for_kind(prim, k_val)
            elif fix_hierarchy:
                cur_k = Usd.ModelAPI(prim).GetKind() or ""
                if cur_k:
                    self._fix_ancestors_for_kind(prim, cur_k)

            # Draw Mode (always applies GeomModelAPI when any draw mode option is enabled)
            draw_flags = (
                "set_apply_draw_mode", "set_draw_mode", "set_draw_mode_color", "set_card_geometry",
                "set_card_texture_xneg", "set_card_texture_xpos",
                "set_card_texture_yneg", "set_card_texture_ypos",
                "set_card_texture_zneg", "set_card_texture_zpos",
            )
            if any(self.get_param_value(f, False) for f in draw_flags):
                geom_model = UsdGeom.ModelAPI.Apply(prim)

                if self.get_param_value("set_apply_draw_mode", False):
                    adm = bool(self.get_param_value("apply_draw_mode", False))
                    geom_model.CreateModelApplyDrawModeAttr().Set(adm)

                if self.get_param_value("set_draw_mode", False):
                    dm_str = str(self.get_param_value("draw_mode", "Full Geometry"))
                    dm_map = {
                        "Full Geometry": UsdGeom.Tokens.default_,
                        "Origin Axes": UsdGeom.Tokens.origin,
                        "Bounding Box": UsdGeom.Tokens.bounds,
                        "Textured Cards": UsdGeom.Tokens.cards,
                    }
                    geom_model.CreateModelDrawModeAttr().Set(dm_map.get(dm_str, UsdGeom.Tokens.default_))

                if self.get_param_value("set_draw_mode_color", False):
                    col = self.get_param_value("draw_mode_color", [0.18, 0.18, 0.18])
                    if isinstance(col, (list, tuple)) and len(col) >= 3:
                        geom_model.CreateModelDrawModeColorAttr().Set(Gf.Vec3f(float(col[0]), float(col[1]), float(col[2])))

                if self.get_param_value("set_card_geometry", False):
                    cg_str = str(self.get_param_value("card_geometry", "Cross"))
                    cg_map = {
                        "Cross": UsdGeom.Tokens.cross,
                        "Box": UsdGeom.Tokens.box,
                        "From Texture": UsdGeom.Tokens.fromTexture,
                    }
                    geom_model.CreateModelCardGeometryAttr().Set(cg_map.get(cg_str, UsdGeom.Tokens.cross))

                tex_creators = {
                    "xneg": geom_model.CreateModelCardTextureXNegAttr,
                    "xpos": geom_model.CreateModelCardTextureXPosAttr,
                    "yneg": geom_model.CreateModelCardTextureYNegAttr,
                    "ypos": geom_model.CreateModelCardTextureYPosAttr,
                    "zneg": geom_model.CreateModelCardTextureZNegAttr,
                    "zpos": geom_model.CreateModelCardTextureZPosAttr,
                }
                for key, creator in tex_creators.items():
                    if self.get_param_value(f"set_card_texture_{key}", False):
                        t_path = str(self.get_param_value(f"card_texture_{key}", "") or "").strip().replace("\\", "/")
                        creator().Set(Sdf.AssetPath(t_path))

            # Asset Info
            if self.get_param_value("set_asset_identifier", False):
                val = str(self.get_param_value("asset_identifier", "") or "").strip()
                Usd.ModelAPI(prim).SetAssetIdentifier(Sdf.AssetPath(val))
            if self.get_param_value("set_asset_name", False):
                Usd.ModelAPI(prim).SetAssetName(str(self.get_param_value("asset_name", "") or ""))
            if self.get_param_value("set_asset_thumbnail", False):
                val = str(self.get_param_value("asset_thumbnail", "") or "").strip().replace("\\", "/")
                prim.SetAssetInfoByKey("thumbnail", Sdf.AssetPath(val))
            if self.get_param_value("set_asset_version", False):
                Usd.ModelAPI(prim).SetAssetVersion(str(self.get_param_value("asset_version", "") or ""))
            for entry in (self.get_param_value("asset_info_extra", []) or []):
                if isinstance(entry, dict):
                    kn = str(entry.get("name", "") or "").strip()
                    if kn:
                        prim.SetAssetInfoByKey(kn, _parse_typed_value(entry.get("type", "String"), entry.get("value", "")))

            # Custom Data
            for entry in (self.get_param_value("custom_data", []) or []):
                if isinstance(entry, dict):
                    kn = str(entry.get("name", "") or "").strip()
                    if kn:
                        prim.SetCustomDataByKey(kn, _parse_typed_value(entry.get("type", "String"), entry.get("value", "")))

            # Legacy Transform support
            if self.get_param_value("set_transform", False):
                xf = UsdGeom.Xformable(prim)
                if xf:
                    t = self.get_param_value("translate", [0.0, 0.0, 0.0])
                    r = self.get_param_value("rotate", [0.0, 0.0, 0.0])
                    s = self.get_param_value("scale", [1.0, 1.0, 1.0])
                    api = UsdGeom.XformCommonAPI(xf)
                    api.SetTranslate(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
                    api.SetRotate(Gf.Vec3f(float(r[0]), float(r[1]), float(r[2])))
                    api.SetScale(Gf.Vec3f(float(s[0]), float(s[1]), float(s[2])))

        return stage, layer
