"""
Kind-based primitive selection resolver for USD Composer.
Enables Solaris-style selection filtering by Primitive, Component, Group, Model, or Assembly.
"""

from pxr import Usd, Sdf, Kind


def resolve_selection_by_kind(stage: Usd.Stage, prim_path: Sdf.Path, selection_mode: str) -> Sdf.Path:
    """
    Resolves the clicked prim path to an ancestor matching the requested selection_mode.
    selection_mode can be: 'Primitive', 'Component', 'Group', 'Model', 'Assembly'.
    """
    if not stage or not prim_path or prim_path == Sdf.Path.emptyPath:
        return Sdf.Path.emptyPath

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return prim_path

    if selection_mode == "Primitive":
        return prim_path

    curr = prim
    while curr and curr.IsValid() and curr.GetPath() != Sdf.Path.absoluteRootPath:
        model_api = Usd.ModelAPI(curr)
        kind = model_api.GetKind() or ""

        if selection_mode == "Component":
            if kind == "component" or Kind.Registry.IsA(kind, Kind.Tokens.component):
                return curr.GetPath()

        elif selection_mode == "Group":
            if kind == "group" or Kind.Registry.IsA(kind, Kind.Tokens.group):
                return curr.GetPath()

        elif selection_mode == "Model":
            if model_api.IsModel():
                return curr.GetPath()

        elif selection_mode == "Assembly":
            if kind == "assembly" or Kind.Registry.IsA(kind, Kind.Tokens.assembly):
                return curr.GetPath()

        elif selection_mode == "Subcomponent":
            if kind == "subcomponent" or Kind.Registry.IsA(kind, Kind.Tokens.subcomponent):
                return curr.GetPath()

        curr = curr.GetParent()

    # If no ancestor matched the kind filter, fallback to the original prim
    return prim_path
