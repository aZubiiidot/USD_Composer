"""
Parameter definitions and schemas for USD Composer nodes.
"""

import copy
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Tuple


class ParamType(Enum):
    FLOAT = "float"
    INT = "int"
    STRING = "string"
    BOOL = "bool"
    VEC2 = "vec2"
    VEC3 = "vec3"
    VEC4 = "vec4"
    INT2 = "int2"
    INT3 = "int3"
    INT4 = "int4"
    COLOR3 = "color3"
    COLOR4 = "color4"
    CHOICE = "choice"
    FILE_LOAD = "file_load"
    FILE_SAVE = "file_save"
    PRIM_PATH = "prim_path"
    TEXT = "text"
    BUTTON = "button"
    LABEL = "label"
    MULTIPARM = "multiparm"


# Shared vector type metadata table: ParamType -> (dimensions, is_int)
VECTOR_PARAM_SPECS: Dict[ParamType, Tuple[int, bool]] = {
    ParamType.VEC2: (2, False),
    ParamType.VEC3: (3, False),
    ParamType.VEC4: (4, False),
    ParamType.INT2: (2, True),
    ParamType.INT3: (3, True),
    ParamType.INT4: (4, True),
}


def is_vector_param_type(param_type: ParamType) -> bool:
    """Return True if `param_type` represents a multi-component float or integer vector."""
    return param_type in VECTOR_PARAM_SPECS


def get_param_containers(param: "Parameter") -> List[Tuple[str, str]]:
    """
    Resolve ordered enclosing containers [(title, folder_type), ...] for a parameter.
    `folder_type` is one of 'tab', 'collapsible', or 'simple'.
    """
    explicit = getattr(param, "containers", None)
    if explicit is not None:
        return [(str(t or ""), str(s or "collapsible")) for t, s in explicit]
    path: List[Tuple[str, str]] = []
    tab = getattr(param, "tab", None)
    if tab:
        path.append((str(tab), "tab"))
    sec = getattr(param, "section", None)
    sstyle = getattr(param, "section_style", "collapsible") or "collapsible"
    if sec or sstyle == "plain":
        path.append((str(sec or ""), "simple" if sstyle == "plain" else "collapsible"))
    return path


class Parameter:
    """Represents a single node parameter with type validation and change events."""

    def __init__(
        self,
        name: str,
        label: Optional[str] = None,
        param_type: ParamType = ParamType.STRING,
        default: Any = None,
        options: Optional[List[str]] = None,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        step: Optional[float] = None,
        help_text: str = "",
        category: str = "General",
        enable_param: Optional[str] = None,
        section: Optional[str] = None,
        section_style: str = "collapsible",
        tab: Optional[str] = None,
        containers: Optional[List[Tuple[str, str]]] = None,
        widget_hint: Optional[str] = None,
        file_filter: Optional[str] = None,
        multiparm_item_label: Optional[str] = None,
        multiparm_schema: Optional[List["Parameter"]] = None,
        separator_after: bool = False,
        join_next: bool = False,
        show_label: bool = True,
        label_align: str = "left",
        inline: bool = False,
        enabled_when_param: Optional[str] = None,
        enabled_when_equals: Optional[Tuple[str, Any]] = None,
        placeholder: Optional[str] = None,
        hidden: bool = False,
    ):
        self.name = name
        self.label = label if label is not None else name.replace("_", " ").title()
        self.param_type = param_type
        self.default = copy.deepcopy(default)
        self._value = copy.deepcopy(default)
        self.options = list(options) if options is not None else []
        self.min_value = min_value
        self.max_value = max_value
        is_float_scalar_or_vec = param_type in (ParamType.FLOAT, ParamType.VEC2, ParamType.VEC3, ParamType.VEC4)
        self.step = step if step is not None else (0.1 if is_float_scalar_or_vec else 1)
        self.help_text = help_text
        self.category = category
        self.enable_param = enable_param
        self.section = section
        self.section_style = section_style or "collapsible"
        self.tab = tab
        self.containers = [(str(t or ""), str(ft or "collapsible")) for t, ft in containers] if containers is not None else None
        self.inline = bool(inline or widget_hint == "inline_checkbox")
        self.widget_hint = None if widget_hint == "inline_checkbox" and inline else widget_hint
        self.file_filter = file_filter
        self.multiparm_item_label = multiparm_item_label
        self.multiparm_schema = multiparm_schema
        self.separator_after = separator_after
        self.join_next = bool(join_next)
        self.show_label = bool(show_label)
        self.label_align = str(label_align or "left").lower()
        if self.label_align not in ("left", "center", "right"):
            self.label_align = "left"
        self.enabled_when_param = enabled_when_param
        self.enabled_when_equals = enabled_when_equals
        self.placeholder = placeholder
        self.hidden = hidden
        self._change_callbacks: List[Callable[[Any], None]] = []

    @property
    def value(self) -> Any:
        return self._value

    @value.setter
    def value(self, new_val: Any):
        if self._value != new_val:
            self._value = new_val
            for cb in self._change_callbacks:
                cb(self._value)

    def set_value_silent(self, new_val: Any):
        """Sets the parameter value without triggering change callbacks."""
        self._value = new_val

    def add_callback(self, callback: Callable[[Any], None]):
        if callback not in self._change_callbacks:
            self._change_callbacks.append(callback)

    def remove_callback(self, callback: Callable[[Any], None]):
        if callback in self._change_callbacks:
            self._change_callbacks.remove(callback)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.param_type.value,
            "value": self._value,
        }

    def from_dict(self, data: dict):
        if "value" in data:
            self._value = copy.deepcopy(data["value"])
