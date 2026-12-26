"""
USD Schema Catalog utility.
Delegates to the unified OpenUSD plugin and schema registry in `usd_composer.schemas`.
"""

from typing import List
from usd_composer.schemas.schema_registry import get_available_primitive_types

__all__ = ["get_available_primitive_types"]
