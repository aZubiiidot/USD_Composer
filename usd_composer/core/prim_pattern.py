"""Houdini Solaris-style USD primitive pattern matcher and set-expression evaluator."""

from __future__ import annotations
import re
from typing import Callable, Dict, List, Optional, Set, Tuple
from pxr import Kind, Sdf, Usd, UsdGeom, UsdLux


def is_prim_pattern(raw: str) -> bool:
    """Returns True if raw contains Solaris pattern syntax rather than a single literal prim path."""
    if not raw:
        return False
    s = raw.strip()
    if (
        any(ch in s for ch in ("*", "?", "%", "[", "{", "&", "^", "!"))
        or ".collection:" in s
        or "," in s
        or " " in s
        or "\n" in s
        or "\t" in s
    ):
        return True
    return False


def _match_type(prim: Usd.Prim, type_token: str) -> bool:
    t = type_token.strip()
    if not t:
        return True
    if prim.GetTypeName() == t:
        return True
    low = t.lower()
    if low == "mesh":
        return prim.IsA(UsdGeom.Mesh)
    if low == "gprim":
        return prim.IsA(UsdGeom.Gprim)
    if low == "xform":
        return prim.IsA(UsdGeom.Xform)
    if low == "camera":
        return prim.IsA(UsdGeom.Camera)
    if low == "curves":
        return prim.IsA(UsdGeom.Curves)
    if low == "points":
        return prim.IsA(UsdGeom.Points)
    if low == "pointinstancer":
        return prim.IsA(UsdGeom.PointInstancer)
    if low == "skeleton":
        from pxr import UsdSkel
        return prim.IsA(UsdSkel.Skeleton)
    if low == "light":
        return prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.DomeLight)
    return False


def _match_kind(prim: Usd.Prim, kind_token: str) -> bool:
    t = kind_token.strip()
    if not t:
        return False
    k = Usd.ModelAPI(prim).GetKind()
    if not k:
        return False
    if k == t:
        return True
    try:
        return bool(Kind.Registry.IsA(k, t))
    except Exception:
        return False


def _match_purpose(prim: Usd.Prim, purpose_token: str) -> bool:
    t = purpose_token.strip().lower()
    if not t:
        return False
    img = UsdGeom.Imageable(prim)
    if not img:
        return False
    try:
        return str(img.ComputePurpose() or "default").lower() == t
    except Exception:
        return False


def _expand_braces(pattern: str, max_expansions: int = 256) -> List[str]:
    """Expand {a,b,c} brace expressions with bounded expansion count (ReDoS guard)."""
    patterns: List[str] = [pattern]
    while len(patterns) < max_expansions:
        next_list: List[str] = []
        changed = False
        for cur in patterns:
            m = re.search(r"\{([^{}]+)\}", cur)
            if not m:
                next_list.append(cur)
                continue
            changed = True
            prefix = cur[: m.start()]
            suffix = cur[m.end() :]
            for opt in m.group(1).split(","):
                next_list.append(prefix + opt.strip() + suffix)
                if len(next_list) >= max_expansions:
                    break
            if len(next_list) >= max_expansions:
                break
        patterns = next_list
        if not changed:
            break
    return patterns


def _glob_to_regex(pattern: str) -> re.Pattern:
    expanded = _expand_braces(pattern)
    alt_regexes: List[str] = []
    for pat in expanded:
        parts: List[str] = []
        i = 0
        n = len(pat)
        while i < n:
            ch = pat[i]
            if ch == "*":
                if i + 1 < n and pat[i + 1] == "*":
                    if i + 2 < n and pat[i + 2] == "/":
                        parts.append("(?:.*/)?")
                        i += 3
                        continue
                    parts.append(".*")
                    i += 2
                    continue
                parts.append("[^/]*")
            elif ch == "?":
                parts.append("[^/]")
            elif ch == "[":
                end_b = pat.find("]", i + 1)
                if end_b != -1:
                    inner = pat[i + 1 : end_b]
                    if inner.startswith("!"):
                        inner = "^" + inner[1:]
                    char_cls = f"[{inner}]" if inner else ""
                    valid_cls = False
                    if char_cls:
                        try:
                            re.compile(char_cls)
                            valid_cls = True
                        except re.error:
                            valid_cls = False
                    if valid_cls:
                        parts.append(char_cls)
                    else:
                        parts.append(re.escape(pat[i : end_b + 1]))
                    i = end_b + 1
                    continue
                parts.append(re.escape(ch))
            else:
                parts.append(re.escape(ch))
            i += 1
        alt_regexes.append("".join(parts))
    try:
        return re.compile("^(?:" + "|".join(alt_regexes) + ")$")
    except re.error:
        return re.compile(r"(?!)")


def _all_stage_prims(stage: Usd.Stage, include_inactive: bool = False) -> Tuple[List[Usd.Prim], Dict[str, Usd.Prim]]:
    pred = Usd.PrimAllPrimsPredicate if include_inactive else Usd.TraverseInstanceProxies()
    prims: List[Usd.Prim] = []
    by_path: Dict[str, Usd.Prim] = {}
    for p in Usd.PrimRange.Stage(stage, pred):
        if p.IsPseudoRoot():
            continue
        ps = p.GetPath().pathString
        prims.append(p)
        by_path[ps] = p
    return prims, by_path


def _eval_atom(
    stage: Usd.Stage,
    tok: str,
    all_prims: List[Usd.Prim],
    by_path: Dict[str, Usd.Prim],
) -> Set[str]:
    if not tok:
        return set()

    # Collection: %collection:Name or /path.collection:Name
    if tok.startswith("%collection:") or ".collection:" in tok:
        col_spec = tok[len("%collection:") :] if tok.startswith("%collection:") else tok
        cols_to_eval = []
        if ".collection:" in col_spec:
            prim_part, col_name = col_spec.split(".collection:", 1)
            prim_part = prim_part if prim_part.startswith("/") else "/" + prim_part
            if Sdf.Path.IsValidPathString(prim_part):
                c_prim = stage.GetPrimAtPath(Sdf.Path(prim_part))
                if c_prim and c_prim.IsValid():
                    col_api = Usd.CollectionAPI.Get(c_prim, col_name)
                    if col_api:
                        cols_to_eval.append(col_api)
        else:
            col_name = col_spec.strip()
            if col_name:
                for p in all_prims:
                    if p.HasAPI(Usd.CollectionAPI, col_name):
                        col_api = Usd.CollectionAPI.Get(p, col_name)
                        if col_api:
                            cols_to_eval.append(col_api)
        matched: Set[str] = set()
        for col_api in cols_to_eval:
            try:
                mq = col_api.ComputeMembershipQuery()
                for inc_path in Usd.CollectionAPI.ComputeIncludedPaths(mq, stage):
                    ps = inc_path.pathString
                    if ps in by_path:
                        matched.add(ps)
            except Exception:
                continue
        return matched

    # Hierarchy functions: %descendants(...), %ancestors(...), %children(...)
    for func_name in ("%descendants(", "%ancestors(", "%children("):
        if tok.startswith(func_name) and tok.endswith(")"):
            inner_expr = tok[len(func_name) : -1].strip()
            seeds = _eval_expr(stage, inner_expr, all_prims, by_path)
            out: Set[str] = set()
            if func_name == "%descendants(":
                seed_prefixes = tuple(s.rstrip("/") + "/" for s in seeds)
                for p in all_prims:
                    ps = p.GetPath().pathString
                    if ps.startswith(seed_prefixes):
                        out.add(ps)
            elif func_name == "%children(":
                for s in seeds:
                    sp = by_path.get(s)
                    if sp:
                        for ch in sp.GetChildren():
                            cps = ch.GetPath().pathString
                            if cps in by_path:
                                out.add(cps)
            else:  # %ancestors(
                for s in seeds:
                    sp = by_path.get(s)
                    if sp:
                        cur = sp.GetParent()
                        while cur and cur.IsValid() and not cur.IsPseudoRoot():
                            cps = cur.GetPath().pathString
                            if cps in by_path:
                                out.add(cps)
                            cur = cur.GetParent()
            return out

    # %variant(set=val)
    if tok.startswith("%variant(") and tok.endswith(")"):
        inner = tok[len("%variant(") : -1].strip()
        if "=" in inner:
            vset_name, var_name = [x.strip() for x in inner.split("=", 1)]
            out = set()
            for p in all_prims:
                vsets = p.GetVariantSets()
                if vsets.HasVariantSet(vset_name) and vsets.GetVariantSet(vset_name).GetVariantSelection() == var_name:
                    out.add(p.GetPath().pathString)
            return out
        return set()

    # %applies(SchemaName)
    if tok.startswith("%applies(") and tok.endswith(")"):
        schema = tok[len("%applies(") : -1].strip()
        if not schema:
            return set()
        return {
            p.GetPath().pathString
            for p in all_prims
            if any(s == schema or s.startswith(schema + ":") for s in p.GetAppliedSchemas())
        }

    # Simple flags
    if tok == "%visible":
        return {
            p.GetPath().pathString
            for p in all_prims
            if not UsdGeom.Imageable(p) or UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible
        }
    if tok == "%hidden":
        return {
            p.GetPath().pathString
            for p in all_prims
            if UsdGeom.Imageable(p) and UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible
        }
    if tok == "%active":
        return {p.GetPath().pathString for p in all_prims if p.IsActive()}
    if tok == "%inactive":
        return {p.GetPath().pathString for p in all_prims if not p.IsActive()}
    if tok == "%instance":
        return {p.GetPath().pathString for p in all_prims if p.IsInstance() or p.IsInstanceProxy()}

    # Prefix + %type:, %kind:, %purpose:
    for marker, fn in (
        ("%type:", _match_type),
        ("%kind:", _match_kind),
        ("%purpose:", _match_purpose),
    ):
        if marker in tok:
            prefix_part, arg = tok.split(marker, 1)
            prefix_part = prefix_part.rstrip("/") or "/"
            if "*" in prefix_part or "?" in prefix_part or "[" in prefix_part or "{" in prefix_part:
                rx = _glob_to_regex(prefix_part.rstrip("/") + "/**")
                return {p.GetPath().pathString for p in all_prims if fn(p, arg) and rx.match(p.GetPath().pathString)}
            elif prefix_part == "/":
                return {p.GetPath().pathString for p in all_prims if fn(p, arg)}
            else:
                pref_slash = prefix_part + "/"
                return {
                    p.GetPath().pathString
                    for p in all_prims
                    if (p.GetPath().pathString == prefix_part or p.GetPath().pathString.startswith(pref_slash))
                    and fn(p, arg)
                }

    # Glob / Brace / Bracket path
    if any(ch in tok for ch in ("*", "?", "[", "{")):
        norm_tok = tok if tok.startswith("/") else "/" + tok
        rx = _glob_to_regex(norm_tok)
        return {p.GetPath().pathString for p in all_prims if rx.match(p.GetPath().pathString)}

    # Literal prim path
    norm_tok = tok if tok.startswith("/") else "/" + tok
    if Sdf.Path.IsValidPathString(norm_tok):
        if norm_tok in by_path:
            return {norm_tok}
        p = stage.GetPrimAtPath(Sdf.Path(norm_tok))
        if p and p.IsValid():
            return {p.GetPath().pathString}
    return set()


def _tokenize_pattern_expr(expr: str) -> List[str]:
    """Tokenizes a Solaris pattern expression keeping %func(...) arguments intact."""
    tokens: List[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace() or ch == ",":
            i += 1
            continue
        if ch in ("(", ")", "&", "^", "!"):
            tokens.append(ch)
            i += 1
            continue
        # '-' is a binary difference operator when preceded/followed by whitespace or ')'
        if ch == "-" and (i == 0 or expr[i - 1].isspace() or expr[i - 1] == ")") and (
            i + 1 >= n or expr[i + 1].isspace() or expr[i + 1] in ("(", "%", "/")
        ):
            tokens.append("-")
            i += 1
            continue

        # Read atom (handling balanced (...) inside %func(...) and {...})
        start = i
        paren_depth = 0
        brace_depth = 0
        while i < n:
            c = expr[i]
            if c == "(":
                paren_depth += 1
            elif c == ")":
                if paren_depth > 0:
                    paren_depth -= 1
                else:
                    break
            elif c == "{":
                brace_depth += 1
            elif c == "}":
                if brace_depth > 0:
                    brace_depth -= 1
            elif paren_depth == 0 and brace_depth == 0 and (c.isspace() or c in (",", "&", "^")):
                break
            i += 1
        tokens.append(expr[start:i])
    return tokens


def _eval_expr(
    stage: Usd.Stage,
    expr: str,
    all_prims: List[Usd.Prim],
    by_path: Dict[str, Usd.Prim],
) -> Set[str]:
    toks = _tokenize_pattern_expr(expr)
    if not toks:
        return set()
    pos = [0]
    all_paths = set(by_path.keys())

    def peek() -> Optional[str]:
        return toks[pos[0]] if pos[0] < len(toks) else None

    def consume() -> str:
        t = toks[pos[0]]
        pos[0] += 1
        return t

    def parse_union() -> Set[str]:
        left = parse_diff()
        while peek() is not None and peek() not in (")",):
            t = peek()
            if t in ("&", "-", "^"):
                break
            right = parse_diff()
            left = left | right
        return left

    def parse_diff() -> Set[str]:
        left = parse_inter()
        while peek() in ("-", "^"):
            consume()
            nxt = peek()
            if nxt is None or nxt in (")", "&", "-", "^"):
                break
            right = parse_inter()
            left = left - right
        return left

    def parse_inter() -> Set[str]:
        left = parse_unary()
        while peek() == "&":
            consume()
            nxt = peek()
            if nxt is None or nxt in (")", "&", "-", "^"):
                break
            right = parse_unary()
            left = left & right
        return left

    def parse_unary() -> Set[str]:
        nxt = peek()
        if nxt is None:
            return set()
        if nxt == "!":
            consume()
            nxt_after = peek()
            if nxt_after is None or nxt_after in (")", "&", "-", "^"):
                return set()
            return all_paths - parse_unary()
        if nxt == "(":
            consume()
            if peek() is None:
                return set()
            val = parse_union()
            if peek() == ")":
                consume()
            return val
        tok = consume()
        if tok in (")", "&", "-", "^"):
            return set()
        return _eval_atom(stage, tok, all_prims, by_path)

    return parse_union()


def resolve_prim_patterns(
    stage: Optional[Usd.Stage],
    pattern_str: str,
    include_instance_proxies: bool = False,
) -> List[Usd.Prim]:
    """
    Resolves Solaris-style prim patterns (*, **, ?, [0-9], {a,b}, %type:, %kind:, %purpose:,
    %variant(...), %applies(...), %collection:, .collection:, %visible/%hidden/%active/%inactive/%instance,
    %descendants(...), %ancestors(...), %children(...), and set operators &, -, ^, !, ()).
    Instance proxies are excluded by default so downstream LOP authoring never fails on read-only proxies.
    """
    if not stage or not pattern_str or not pattern_str.strip():
        return []

    include_inactive = "%inactive" in pattern_str
    all_prims, by_path = _all_stage_prims(stage, include_inactive=include_inactive)
    matched_paths = _eval_expr(stage, pattern_str, all_prims, by_path)
    return [
        p
        for p in all_prims
        if p.GetPath().pathString in matched_paths and (include_instance_proxies or not p.IsInstanceProxy())
    ]
