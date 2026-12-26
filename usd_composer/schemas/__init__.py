"""
USD Composer OpenUSD codeless schema plugin loader and dynamic discovery helpers.
"""

from usd_composer.schemas.schema_registry import (
    ensure_plugins_registered,
    get_applied_api_schemas,
    get_available_primitive_types,
    get_usd_mdl_plugin_dir,
    apply_api_schema,
)

# Register USD Composer's codeless schema plugins immediately when imported
ensure_plugins_registered()

__all__ = [
    "ensure_plugins_registered",
    "get_applied_api_schemas",
    "get_available_primitive_types",
    "get_usd_mdl_plugin_dir",
    "apply_api_schema",
]
