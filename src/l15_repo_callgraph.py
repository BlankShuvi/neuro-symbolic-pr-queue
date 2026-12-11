"""
Layer 1.5: Unified 3-Language Base-Repository AST Call-Graph & Enclosing-Symbol Indexer (Zero-Token CPU).

Upgrades Diff-Only L1 with static analysis of the pinned base repository snapshot (`base_commit` / R0)
symmetrically across Python (stdlib `ast`), Go (`tree-sitter-go`), and TypeScript/TSX/JS
(`tree-sitter-typescript`):
  1. Exact AST line-to-symbol mapping (recovers enclosing functions/methods/classes/types/
     interfaces/vars/consts even when unified diff hunk headers omit them).
  2. Base-repo 1-hop & 2-hop reverse call graph (`callee -> callers`) with compiler symbol-table
     filtering on non-call references to prevent false-positive edge explosion.
  3. Standard language module resolution:
       - Python module symbols & `MOD_RW` tracking
       - TypeScript barrel re-export resolution (`export * from '...'`, `export { ... } from '...'`,
         `export * as ns from '...'`) and local import-alias resolution
       - Go package-level symbol grouping (`package <name>`) and receiver-type to method links
"""

from __future__ import annotations

import ast
import os
import posixpath
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from l1_symbolic_graph import (
    CandidateEdge,
    PRFootprint,
    _clean_symbol,
    _module_stems_from_path,
    build_symbolic_graph,
    is_test_file,
)

SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".venv", "venv", "node_modules", "vendor", "dist", "build", "out",
    ".next", ".turbo", "coverage", "__pycache__", "docs", "examples", "benchmarks",
    "testdata", "fixtures", "__mocks__", "__fixtures__", ".storybook", "storybook",
})

GENERIC_MOD_STEMS: frozenset[str] = frozenset({
    "__init__", "index", "main", "types", "type", "utils", "util", "common",
    "core", "base", "internal", "pkg", "cmd", "src", "lib", "helpers", "helper",
    "mod", "models", "model", "config", "errors", "error", "client", "server",
})

TS_EXTS: frozenset[str] = frozenset({".ts", ".mts", ".cts", ".js", ".mjs", ".cjs"})
TSX_EXTS: frozenset[str] = frozenset({".tsx", ".jsx"})
MAX_FILE_BYTES: int = 512 * 1024  # skip huge generated/bundled files (>512 KB)

_PARSERS_CACHE: dict[str, object | None] = {}


def _get_ts_parser(kind: str):
    """Lazily initialize and cache tree-sitter parsers for 'go', 'ts', and 'tsx'."""
    if kind in _PARSERS_CACHE:
        return _PARSERS_CACHE[kind]
    try:
        from tree_sitter import Language, Parser  # type: ignore[import-not-found]
        if kind == "go":
            import tree_sitter_go  # type: ignore[import-not-found]
            parser = Parser(Language(tree_sitter_go.language()))
        elif kind == "ts":
            import tree_sitter_typescript  # type: ignore[import-not-found]
            parser = Parser(Language(tree_sitter_typescript.language_typescript()))
        elif kind == "tsx":
            import tree_sitter_typescript  # type: ignore[import-not-found]
            parser = Parser(Language(tree_sitter_typescript.language_tsx()))
        else:
            parser = None
    except Exception:  # noqa: BLE001
        parser = None
    _PARSERS_CACHE[kind] = parser
    return parser


def _node_text(node, src_bytes: bytes) -> str:
    return src_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _is_specific_ref(sym: str) -> bool:
    """True for identifiers with cross-language specificity (snake_case, PascalCase, camelCase, UPPER)."""
    if "_" in sym:
        return True
    if sym[0].isupper():
        return True
    if sym[0].islower() and any(c.isupper() for c in sym[1:]):
        return True
    return False


@dataclass
class RepoCallGraph:
    repo_dir: Path
    primary_language: str = "unknown"
    # rel_path -> list of (start_line, end_line, symbol_name)
    line_spans: dict[str, list[tuple[int, int, str]]] = field(default_factory=dict)
    # symbol -> set of direct callers (in base repo)
    callers_of: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # symbol -> set of direct callees (in base repo)
    callees_of: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # module/package stem -> set of symbols defined in that module/package
    module_symbols: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # symbol -> set of module/package stems that define it
    symbol_modules: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # Go rel_path -> "dir:package_name"
    file_package: dict[str, str] = field(default_factory=dict)
    # TS barrel re-exports: target_rel_path -> set of barrel_rel_paths that re-export it
    reexported_by: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    indexed_files: int = 0
    indexed_by_lang: dict[str, int] = field(default_factory=lambda: defaultdict(int))


def _walk_source_files(repo_dir: Path) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Single-pass pruned os.walk collecting non-test Python, Go, and TS/TSX/JS source files."""
    py_files: list[tuple[Path, str]] = []
    go_files: list[tuple[Path, str]] = []
    ts_files: list[tuple[Path, str]] = []

    for root, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        root_path = Path(root)
        for fname in sorted(filenames):
            fpath = root_path / fname
            rel = fpath.relative_to(repo_dir).as_posix()
            if is_test_file(rel):
                continue
            low = fname.lower()
            if low.endswith(".py"):
                py_files.append((fpath, rel))
            elif low.endswith(".go") and not low.endswith(".pb.go"):
                go_files.append((fpath, rel))
            elif (
                (Path(low).suffix in TS_EXTS or Path(low).suffix in TSX_EXTS)
                and not low.endswith((".d.ts", ".d.mts", ".d.cts", ".min.js", ".bundle.js"))
            ):
                ts_files.append((fpath, rel))
    return py_files, go_files, ts_files


def _index_python_file(py_file: Path, rel: str, cg: RepoCallGraph) -> None:
    try:
        if py_file.stat().st_size > MAX_FILE_BYTES:
            return
        src = py_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=rel)
    except (SyntaxError, OSError, ValueError):
        return

    cg.indexed_files += 1
    cg.indexed_by_lang["python"] += 1
    mod_stems = _module_stems_from_path(rel)
    raw_stem = py_file.stem
    if raw_stem != "__init__" and len(raw_stem) >= 3:
        mod_stems.add(raw_stem)

    spans: list[tuple[int, int, str]] = []

    def _visit_def(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            sym = _clean_symbol(node.name)
            if sym:
                start = getattr(node, "lineno", 0)
                end = getattr(node, "end_lineno", start) or start
                spans.append((start, end, sym))
                for ms in mod_stems:
                    cg.module_symbols[ms].add(sym)
                    cg.symbol_modules[sym].add(ms)
                for sub in ast.walk(node):
                    if sub is node:
                        continue
                    if isinstance(sub, ast.Call):
                        callee = None
                        if isinstance(sub.func, ast.Name):
                            callee = _clean_symbol(sub.func.id)
                        elif isinstance(sub.func, ast.Attribute):
                            callee = _clean_symbol(sub.func.attr)
                        if callee and callee != sym:
                            cg.callers_of[callee].add(sym)
                            cg.callees_of[sym].add(callee)
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        ref = _clean_symbol(sub.id)
                        if ref and ref != sym and ("_" in ref or ref[0].isupper()):
                            cg.callers_of[ref].add(sym)
                            cg.callees_of[sym].add(ref)
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    _visit_def(child)

    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _visit_def(top)
        elif isinstance(top, ast.Assign):
            for tgt in top.targets:
                if isinstance(tgt, ast.Name):
                    sym = _clean_symbol(tgt.id)
                    if sym:
                        start = getattr(top, "lineno", 0)
                        end = getattr(top, "end_lineno", start) or start
                        spans.append((start, end, sym))
                        for ms in mod_stems:
                            cg.module_symbols[ms].add(sym)
                            cg.symbol_modules[sym].add(ms)

    if spans:
        cg.line_spans[rel] = spans


def _collect_go_calls_and_refs(
    body_node,
    caller_sym: str,
    src_bytes: bytes,
    cg: RepoCallGraph,
    pending_refs: list[tuple[str, str]],
) -> None:
    """Iterative DFS inside a Go declaration body extracting direct calls and symbol/type refs."""
    if body_node is None:
        return
    stack = [body_node]
    while stack:
        node = stack.pop()
        ntype = node.type
        if ntype == "call_expression":
            fn = node.child_by_field_name("function")
            callee = None
            if fn is not None:
                if fn.type == "identifier":
                    callee = _clean_symbol(_node_text(fn, src_bytes))
                elif fn.type == "selector_expression":
                    fld = fn.child_by_field_name("field")
                    if fld is not None:
                        callee = _clean_symbol(_node_text(fld, src_bytes))
            if callee and callee != caller_sym:
                cg.callers_of[callee].add(caller_sym)
                cg.callees_of[caller_sym].add(callee)
        elif ntype == "selector_expression":
            fld = node.child_by_field_name("field")
            if fld is not None:
                ref = _clean_symbol(_node_text(fld, src_bytes))
                if ref and ref != caller_sym and _is_specific_ref(ref):
                    pending_refs.append((caller_sym, ref))
        elif ntype == "type_identifier":
            ref = _clean_symbol(_node_text(node, src_bytes))
            if ref and ref != caller_sym:
                pending_refs.append((caller_sym, ref))
        elif ntype == "identifier":
            parent = node.parent
            p_type = parent.type if parent is not None else ""
            # Skip pure binding sites (parameter names, short var LHS)
            if p_type not in ("parameter_declaration", "variadic_parameter_declaration"):
                ref = _clean_symbol(_node_text(node, src_bytes))
                if ref and ref != caller_sym and _is_specific_ref(ref):
                    pending_refs.append((caller_sym, ref))

        # Push children in reverse for deterministic traversal
        children = node.children
        for i in range(len(children) - 1, -1, -1):
            stack.append(children[i])


def _extract_go_receiver_type(recv_node, src_bytes: bytes) -> str | None:
    if recv_node is None:
        return None
    stack = [recv_node]
    while stack:
        n = stack.pop()
        if n.type == "type_identifier":
            return _clean_symbol(_node_text(n, src_bytes))
        for c in reversed(n.children):
            stack.append(c)
    return None


def _index_go_file(
    go_file: Path,
    rel: str,
    parser,
    cg: RepoCallGraph,
    repo_defined: set[str],
    pending_refs: list[tuple[str, str]],
) -> None:
    try:
        if go_file.stat().st_size > MAX_FILE_BYTES:
            return
        src_bytes = go_file.read_bytes()
        tree = parser.parse(src_bytes)
    except OSError:
        return

    cg.indexed_files += 1
    cg.indexed_by_lang["go"] += 1

    pkg_name = ""
    root = tree.root_node
    for child in root.children:
        if child.type == "package_clause":
            for sub in child.children:
                if sub.type == "package_identifier":
                    pkg_name = _node_text(sub, src_bytes).strip()
                    break
            break

    pkg_dir = Path(rel).parent.as_posix()
    if pkg_name:
        cg.file_package[rel] = f"{pkg_dir}:{pkg_name}"

    mod_stems = _module_stems_from_path(rel)
    raw_stem = go_file.stem
    if len(raw_stem) >= 3:
        mod_stems.add(raw_stem)
    if pkg_name:
        cleaned_pkg = _clean_symbol(pkg_name)
        if cleaned_pkg and pkg_name not in GENERIC_MOD_STEMS:
            mod_stems.add(cleaned_pkg)
        if pkg_dir and pkg_dir != ".":
            mod_stems.add(pkg_dir)

    spans: list[tuple[int, int, str]] = []

    def _register_sym(sym: str, start_line: int, end_line: int) -> None:
        spans.append((start_line, end_line, sym))
        repo_defined.add(sym)
        for ms in mod_stems:
            cg.module_symbols[ms].add(sym)
            cg.symbol_modules[sym].add(ms)

    def _iter_specs(decl_node, spec_types: tuple[str, ...]):
        for ch in decl_node.children:
            if ch.type in spec_types:
                yield ch
            elif ch.type.endswith("_list") or ch.type in ("var_spec_list", "const_spec_list"):
                for sub in ch.children:
                    if sub.type in spec_types:
                        yield sub

    for node in root.children:
        ntype = node.type
        if ntype == "function_declaration":
            name_n = node.child_by_field_name("name")
            sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
            if sym:
                _register_sym(sym, node.start_point[0] + 1, node.end_point[0] + 1)
                _collect_go_calls_and_refs(node.child_by_field_name("body"), sym, src_bytes, cg, pending_refs)

        elif ntype == "method_declaration":
            name_n = node.child_by_field_name("name")
            sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
            if sym:
                _register_sym(sym, node.start_point[0] + 1, node.end_point[0] + 1)
                recv_sym = _extract_go_receiver_type(node.child_by_field_name("receiver"), src_bytes)
                if recv_sym and recv_sym != sym:
                    cg.callers_of[recv_sym].add(sym)
                    cg.callees_of[sym].add(recv_sym)
                _collect_go_calls_and_refs(node.child_by_field_name("body"), sym, src_bytes, cg, pending_refs)

        elif ntype == "type_declaration":
            for spec in _iter_specs(node, ("type_spec", "type_alias")):
                name_n = spec.child_by_field_name("name")
                sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
                if sym:
                    _register_sym(sym, spec.start_point[0] + 1, spec.end_point[0] + 1)
                    _collect_go_calls_and_refs(spec.child_by_field_name("type"), sym, src_bytes, cg, pending_refs)

        elif ntype in ("var_declaration", "const_declaration"):
            spec_t = ("var_spec",) if ntype == "var_declaration" else ("const_spec",)
            for spec in _iter_specs(node, spec_t):
                val_n = spec.child_by_field_name("value")
                type_n = spec.child_by_field_name("type")
                names = spec.children_by_field_name("name")
                for name_n in names:
                    sym = _clean_symbol(_node_text(name_n, src_bytes))
                    if sym:
                        _register_sym(sym, spec.start_point[0] + 1, spec.end_point[0] + 1)
                        if val_n is not None:
                            _collect_go_calls_and_refs(val_n, sym, src_bytes, cg, pending_refs)
                        if type_n is not None:
                            _collect_go_calls_and_refs(type_n, sym, src_bytes, cg, pending_refs)

    if spans:
        cg.line_spans[rel] = spans


def _strip_quotes(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] in ("'", '"', "`") and raw[-1] == raw[0]:
        return raw[1:-1]
    return raw


def _resolve_ts_relative_import(from_rel: str, spec: str, ts_file_set: set[str]) -> str | None:
    """Resolve standard relative TypeScript/ESM module specifiers against indexed repo files."""
    if not (spec.startswith("./") or spec.startswith("../")):
        return None
    # Strip NodeNext/ESM JS-for-TS extension mapping (e.g. './foo.js' -> './foo')
    base_spec = spec
    for ext in (".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx"):
        if base_spec.endswith(ext):
            base_spec = base_spec[:-len(ext)]
            break
    parent = posixpath.dirname(from_rel)
    joined = posixpath.normpath(posixpath.join(parent, base_spec)) if parent else posixpath.normpath(base_spec)
    if joined.startswith("../"):
        return None

    probe_exts = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
    if joined in ts_file_set:
        return joined
    for ext in probe_exts:
        cand = f"{joined}{ext}"
        if cand in ts_file_set:
            return cand
    for ext in probe_exts:
        cand = f"{joined}/index{ext}"
        if cand in ts_file_set:
            return cand
    return None


def _collect_ts_calls_and_refs(
    body_node,
    caller_syms: list[str],
    src_bytes: bytes,
    local_aliases: dict[str, str],
    cg: RepoCallGraph,
    pending_refs: list[tuple[str, str]],
) -> None:
    """Iterative DFS inside a TS/TSX/JS declaration extracting direct calls, new-expressions, and refs."""
    if body_node is None or not caller_syms:
        return
    stack = [body_node]
    while stack:
        node = stack.pop()
        ntype = node.type

        if ntype == "call_expression":
            fn = node.child_by_field_name("function")
            callee = None
            if fn is not None:
                if fn.type == "identifier":
                    raw = _node_text(fn, src_bytes)
                    callee = _clean_symbol(local_aliases.get(raw, raw))
                elif fn.type == "member_expression":
                    prop = fn.child_by_field_name("property")
                    if prop is not None:
                        callee = _clean_symbol(_node_text(prop, src_bytes))
            if callee:
                for csym in caller_syms:
                    if callee != csym:
                        cg.callers_of[callee].add(csym)
                        cg.callees_of[csym].add(callee)

        elif ntype == "new_expression":
            ctor = node.child_by_field_name("constructor")
            callee = None
            if ctor is not None:
                if ctor.type == "identifier":
                    raw = _node_text(ctor, src_bytes)
                    callee = _clean_symbol(local_aliases.get(raw, raw))
                elif ctor.type == "member_expression":
                    prop = ctor.child_by_field_name("property")
                    if prop is not None:
                        callee = _clean_symbol(_node_text(prop, src_bytes))
            if callee:
                for csym in caller_syms:
                    if callee != csym:
                        cg.callers_of[callee].add(csym)
                        cg.callees_of[csym].add(callee)

        elif ntype in ("type_identifier", "identifier", "shorthand_property_identifier"):
            parent = node.parent
            p_type = parent.type if parent is not None else ""
            # Skip parameter binding names & local variable declaration LHS names
            is_binding = (
                p_type in ("required_parameter", "optional_parameter", "rest_pattern")
                and parent.child_by_field_name("pattern") == node
            ) or (
                p_type == "variable_declarator" and parent.child_by_field_name("name") == node
            )
            if not is_binding:
                raw = _node_text(node, src_bytes)
                mapped = local_aliases.get(raw, raw)
                ref = _clean_symbol(mapped)
                if ref and (ntype == "type_identifier" or _is_specific_ref(ref)):
                    for csym in caller_syms:
                        if ref != csym:
                            pending_refs.append((csym, ref))

        children = node.children
        for i in range(len(children) - 1, -1, -1):
            stack.append(children[i])


def _index_ts_file(
    ts_file: Path,
    rel: str,
    parser,
    cg: RepoCallGraph,
    repo_defined: set[str],
    file_defined: dict[str, set[str]],
    pending_refs: list[tuple[str, str]],
    pending_reexports: list[tuple[str, str, str, list[tuple[str, str]], str | None]],
) -> None:
    try:
        if ts_file.stat().st_size > MAX_FILE_BYTES:
            return
        src_bytes = ts_file.read_bytes()
        tree = parser.parse(src_bytes)
    except OSError:
        return

    cg.indexed_files += 1
    cg.indexed_by_lang["typescript"] += 1

    mod_stems = _module_stems_from_path(rel)
    raw_stem = ts_file.stem
    if raw_stem != "index" and len(raw_stem) >= 3:
        mod_stems.add(raw_stem)
    elif raw_stem == "index":
        pdir_name = Path(rel).parent.name
        cleaned_dir = _clean_symbol(pdir_name)
        if cleaned_dir and pdir_name not in GENERIC_MOD_STEMS:
            mod_stems.add(cleaned_dir)

    spans: list[tuple[int, int, str]] = []
    local_aliases: dict[str, str] = {}

    def _register_sym(sym: str, start_line: int, end_line: int) -> None:
        spans.append((start_line, end_line, sym))
        repo_defined.add(sym)
        file_defined[rel].add(sym)
        for ms in mod_stems:
            cg.module_symbols[ms].add(sym)
            cg.symbol_modules[sym].add(ms)

    root = tree.root_node

    # Pass A (within file): capture local import aliases & export-from re-exports
    for stmt in root.children:
        if stmt.type == "import_statement":
            stack = [stmt]
            while stack:
                n = stack.pop()
                if n.type == "import_specifier":
                    orig_n = n.child_by_field_name("name")
                    alias_n = n.child_by_field_name("alias")
                    if orig_n is not None and alias_n is not None:
                        orig_t = _node_text(orig_n, src_bytes).strip()
                        alias_t = _node_text(alias_n, src_bytes).strip()
                        if orig_t and alias_t and orig_t != alias_t:
                            local_aliases[alias_t] = orig_t
                for c in n.children:
                    stack.append(c)

        elif stmt.type == "export_statement":
            src_node = stmt.child_by_field_name("source")
            spec_pairs: list[tuple[str, str]] = []
            ns_name: str | None = None
            has_star = False
            for ch in stmt.children:
                if ch.type == "*":
                    has_star = True
                elif ch.type == "namespace_export":
                    for sub in ch.children:
                        if sub.type == "identifier":
                            ns_name = _node_text(sub, src_bytes).strip()
                            break
                elif ch.type == "export_clause":
                    for sub in ch.children:
                        if sub.type == "export_specifier":
                            orig_n = sub.child_by_field_name("name")
                            alias_n = sub.child_by_field_name("alias")
                            if orig_n is not None:
                                orig_t = _node_text(orig_n, src_bytes).strip()
                                alias_t = _node_text(alias_n, src_bytes).strip() if alias_n is not None else orig_t
                                spec_pairs.append((orig_t, alias_t))
                                # Even local `export { orig as alias }` links alias <-> orig
                                if src_node is None and orig_t != alias_t:
                                    c_orig, c_alias = _clean_symbol(orig_t), _clean_symbol(alias_t)
                                    if c_orig and c_alias:
                                        cg.callers_of[c_orig].add(c_alias)
                                        cg.callers_of[c_alias].add(c_orig)
            if src_node is not None:
                spec_str = _strip_quotes(_node_text(src_node, src_bytes))
                if ns_name:
                    pending_reexports.append((rel, spec_str, "namespace", [], ns_name))
                elif has_star:
                    pending_reexports.append((rel, spec_str, "star", [], None))
                elif spec_pairs:
                    pending_reexports.append((rel, spec_str, "named", spec_pairs, None))

    # Pass B (within file): visit top-level and namespace declarations
    def _visit_stmt(stmt) -> None:
        node = stmt
        if node.type == "export_statement":
            decl = node.child_by_field_name("declaration")
            if decl is not None:
                node = decl
            else:
                # Handle `export default function(...) {}` or `export default class {}`
                val = node.child_by_field_name("value")
                if val is not None and val.type in ("function_expression", "arrow_function", "class"):
                    fallback = _clean_symbol(raw_stem)
                    if fallback and raw_stem not in GENERIC_MOD_STEMS:
                        _register_sym(fallback, node.start_point[0] + 1, node.end_point[0] + 1)
                        _collect_ts_calls_and_refs(val, [fallback], src_bytes, local_aliases, cg, pending_refs)
                return

        ntype = node.type
        if ntype in ("function_declaration", "generator_function_declaration"):
            name_n = node.child_by_field_name("name")
            sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
            if sym:
                _register_sym(sym, node.start_point[0] + 1, node.end_point[0] + 1)
                _collect_ts_calls_and_refs(
                    node.child_by_field_name("body"), [sym], src_bytes, local_aliases, cg, pending_refs
                )

        elif ntype in ("class_declaration", "abstract_class_declaration"):
            name_n = node.child_by_field_name("name")
            cls_sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
            if cls_sym:
                _register_sym(cls_sym, node.start_point[0] + 1, node.end_point[0] + 1)
                for ch in node.children:
                    if ch.type == "class_heritage":
                        _collect_ts_calls_and_refs(ch, [cls_sym], src_bytes, local_aliases, cg, pending_refs)
            body = node.child_by_field_name("body")
            if body is not None:
                for member in body.children:
                    if member.type == "method_definition":
                        mname_n = member.child_by_field_name("name")
                        raw_mname = _node_text(mname_n, src_bytes).strip() if mname_n is not None else ""
                        if raw_mname == "constructor":
                            if cls_sym:
                                _collect_ts_calls_and_refs(
                                    member.child_by_field_name("body"),
                                    [cls_sym],
                                    src_bytes,
                                    local_aliases,
                                    cg,
                                    pending_refs,
                                )
                        else:
                            msym = _clean_symbol(raw_mname)
                            callers: list[str] = []
                            if msym:
                                _register_sym(msym, member.start_point[0] + 1, member.end_point[0] + 1)
                                callers.append(msym)
                            if cls_sym and cls_sym not in callers:
                                callers.append(cls_sym)
                            if callers:
                                _collect_ts_calls_and_refs(
                                    member.child_by_field_name("body"),
                                    callers,
                                    src_bytes,
                                    local_aliases,
                                    cg,
                                    pending_refs,
                                )
                    elif member.type in ("public_field_definition", "field_definition"):
                        fname_n = member.child_by_field_name("name")
                        fsym = _clean_symbol(_node_text(fname_n, src_bytes)) if fname_n is not None else None
                        callers = []
                        if fsym:
                            _register_sym(fsym, member.start_point[0] + 1, member.end_point[0] + 1)
                            callers.append(fsym)
                        if cls_sym and cls_sym not in callers:
                            callers.append(cls_sym)
                        if callers:
                            _collect_ts_calls_and_refs(
                                member.child_by_field_name("value"),
                                callers,
                                src_bytes,
                                local_aliases,
                                cg,
                                pending_refs,
                            )

        elif ntype in ("interface_declaration", "type_alias_declaration", "enum_declaration"):
            name_n = node.child_by_field_name("name")
            sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
            if sym:
                _register_sym(sym, node.start_point[0] + 1, node.end_point[0] + 1)
                _collect_ts_calls_and_refs(node, [sym], src_bytes, local_aliases, cg, pending_refs)

        elif ntype in ("lexical_declaration", "variable_declaration"):
            for ch in node.children:
                if ch.type != "variable_declarator":
                    continue
                name_n = ch.child_by_field_name("name")
                val_n = ch.child_by_field_name("value")
                if name_n is None or name_n.type != "identifier":
                    continue
                sym = _clean_symbol(_node_text(name_n, src_bytes))
                if not sym:
                    continue
                _register_sym(sym, ch.start_point[0] + 1, ch.end_point[0] + 1)
                if val_n is not None:
                    if val_n.type == "object":
                        # Also capture object-literal methods/handlers (common TS module pattern)
                        for prop in val_n.children:
                            if prop.type == "method_definition":
                                pn = prop.child_by_field_name("name")
                                psym = _clean_symbol(_node_text(pn, src_bytes)) if pn is not None else None
                                callers = [sym]
                                if psym:
                                    _register_sym(psym, prop.start_point[0] + 1, prop.end_point[0] + 1)
                                    if psym != sym:
                                        callers.append(psym)
                                _collect_ts_calls_and_refs(
                                    prop.child_by_field_name("body"),
                                    callers,
                                    src_bytes,
                                    local_aliases,
                                    cg,
                                    pending_refs,
                                )
                            elif prop.type == "pair":
                                kn = prop.child_by_field_name("key")
                                vn = prop.child_by_field_name("value")
                                ksym = (
                                    _clean_symbol(_node_text(kn, src_bytes))
                                    if kn is not None and kn.type in ("property_identifier", "identifier")
                                    else None
                                )
                                callers = [sym]
                                if ksym and vn is not None and vn.type in ("arrow_function", "function_expression"):
                                    _register_sym(ksym, prop.start_point[0] + 1, prop.end_point[0] + 1)
                                    if ksym != sym:
                                        callers.append(ksym)
                                _collect_ts_calls_and_refs(vn, callers, src_bytes, local_aliases, cg, pending_refs)
                    else:
                        _collect_ts_calls_and_refs(val_n, [sym], src_bytes, local_aliases, cg, pending_refs)

        elif ntype in ("internal_module", "module"):
            name_n = node.child_by_field_name("name")
            ns_sym = _clean_symbol(_node_text(name_n, src_bytes)) if name_n is not None else None
            if ns_sym:
                _register_sym(ns_sym, node.start_point[0] + 1, node.end_point[0] + 1)
            body = node.child_by_field_name("body")
            if body is not None:
                for sub in body.children:
                    _visit_stmt(sub)

    for stmt in root.children:
        _visit_stmt(stmt)

    if spans:
        cg.line_spans[rel] = spans


def index_python_repo(repo_dir: Path) -> RepoCallGraph:
    """Parse all non-test Python source files in `repo_dir` using stdlib `ast` (~20-80ms)."""
    cg = RepoCallGraph(repo_dir=repo_dir, primary_language="python")
    py_files, _, _ = _walk_source_files(repo_dir)
    for py_file, rel in py_files:
        _index_python_file(py_file, rel, cg)
    if cg.indexed_files == 0:
        cg.primary_language = "unknown"
    return cg


def index_repo(repo_dir: Path) -> RepoCallGraph:
    """
    Unified 3-language base-repository indexer (Python stdlib AST + Go & TS/TSX Tree-sitter).
    Strictly general language-level analysis with zero repository-specific rules.
    """
    cg = RepoCallGraph(repo_dir=repo_dir)
    py_files, go_files, ts_files = _walk_source_files(repo_dir)

    # 1. Python files (stdlib ast)
    for py_file, rel in py_files:
        _index_python_file(py_file, rel, cg)

    # 2. Go files (tree-sitter-go)
    if go_files:
        go_parser = _get_ts_parser("go")
        if go_parser is not None:
            go_defined: set[str] = set()
            go_pending_refs: list[tuple[str, str]] = []
            for go_file, rel in go_files:
                _index_go_file(go_file, rel, go_parser, cg, go_defined, go_pending_refs)
            # Post-filter non-call identifier/type references against symbols defined in the repo
            for caller_sym, ref_sym in go_pending_refs:
                if ref_sym in go_defined and ref_sym != caller_sym:
                    cg.callers_of[ref_sym].add(caller_sym)
                    cg.callees_of[caller_sym].add(ref_sym)

    # 3. TypeScript / TSX / JS files (tree-sitter-typescript)
    if ts_files:
        ts_parser = _get_ts_parser("ts")
        tsx_parser = _get_ts_parser("tsx")
        if ts_parser is not None:
            ts_defined: set[str] = set()
            ts_file_defined: dict[str, set[str]] = defaultdict(set)
            ts_pending_refs: list[tuple[str, str]] = []
            ts_pending_reexports: list[tuple[str, str, str, list[tuple[str, str]], str | None]] = []
            ts_file_set = {rel for _, rel in ts_files}

            for ts_file, rel in ts_files:
                use_tsx = ts_file.suffix.lower() in TSX_EXTS
                p = tsx_parser if (use_tsx and tsx_parser is not None) else ts_parser
                _index_ts_file(
                    ts_file,
                    rel,
                    p,
                    cg,
                    ts_defined,
                    ts_file_defined,
                    ts_pending_refs,
                    ts_pending_reexports,
                )

            # Post-filter non-call identifier/type references against symbols defined in the repo
            for caller_sym, ref_sym in ts_pending_refs:
                if ref_sym in ts_defined and ref_sym != caller_sym:
                    cg.callers_of[ref_sym].add(caller_sym)
                    cg.callees_of[caller_sym].add(ref_sym)

            # Resolve standard TS barrel re-exports (export * from / export { ... } from / export * as ns)
            star_edges: list[tuple[str, str]] = []  # (target_rel, barrel_rel)
            for barrel_rel, spec_str, kind, spec_pairs, ns_name in ts_pending_reexports:
                target_rel = _resolve_ts_relative_import(barrel_rel, spec_str, ts_file_set)
                if target_rel is None:
                    continue
                cg.reexported_by[target_rel].add(barrel_rel)
                barrel_stems = _module_stems_from_path(barrel_rel)
                if Path(barrel_rel).stem == "index":
                    pdir_name = Path(barrel_rel).parent.name
                    cleaned_dir = _clean_symbol(pdir_name)
                    if cleaned_dir and pdir_name not in GENERIC_MOD_STEMS:
                        barrel_stems.add(cleaned_dir)

                if kind == "star":
                    star_edges.append((target_rel, barrel_rel))
                    for sym in ts_file_defined.get(target_rel, ()):
                        for ms in barrel_stems:
                            cg.module_symbols[ms].add(sym)
                            cg.symbol_modules[sym].add(ms)

                elif kind == "namespace" and ns_name:
                    c_ns = _clean_symbol(ns_name)
                    if c_ns:
                        for sym in ts_file_defined.get(target_rel, ()):
                            if sym != c_ns:
                                cg.callers_of[sym].add(c_ns)
                                cg.callees_of[c_ns].add(sym)

                elif kind == "named":
                    for orig_t, alias_t in spec_pairs:
                        c_orig = _clean_symbol(orig_t)
                        c_alias = _clean_symbol(alias_t)
                        if c_orig and c_alias and c_orig != c_alias:
                            cg.callers_of[c_orig].add(c_alias)
                            cg.callers_of[c_alias].add(c_orig)
                        for sym in (c_orig, c_alias):
                            if sym:
                                for ms in barrel_stems:
                                    cg.module_symbols[ms].add(sym)
                                    cg.symbol_modules[sym].add(ms)

            # Propagate transitive `export * from` barrels up to 2 extra hops (cycle-safe)
            for _ in range(2):
                changed = False
                for target_rel, barrel_rel in star_edges:
                    outer_barrels = cg.reexported_by.get(barrel_rel)
                    if outer_barrels:
                        before = len(cg.reexported_by[target_rel])
                        cg.reexported_by[target_rel].update(outer_barrels)
                        if len(cg.reexported_by[target_rel]) > before:
                            changed = True
                if not changed:
                    break

    if cg.indexed_by_lang:
        cg.primary_language = max(cg.indexed_by_lang.items(), key=lambda kv: kv[1])[0]
    return cg


def _copy_footprint(fp: PRFootprint) -> PRFootprint:
    return PRFootprint(
        pr_id=fp.pr_id,
        source_files=set(fp.source_files),
        test_files=set(fp.test_files),
        new_source_files=set(fp.new_source_files),
        deleted_source_files=set(fp.deleted_source_files),
        hunk_ranges={k: list(v) for k, v in fp.hunk_ranges.items()},
        defined_symbols=set(fp.defined_symbols),
        written_symbols=set(fp.written_symbols),
        read_symbols=set(fp.read_symbols),
        imported_modules=set(fp.imported_modules),
        created_modules=set(fp.created_modules),
        string_literals=set(fp.string_literals),
        test_read_symbols=set(fp.test_read_symbols),
        added_loc=fp.added_loc,
        deleted_loc=fp.deleted_loc,
    )


def enrich_footprints_with_repo_ast(
    footprints: dict[str, PRFootprint],
    cg: RepoCallGraph,
) -> dict[str, set[str]]:
    """
    1. Enrich each PR's `written_symbols` with exact AST enclosing symbols from base line spans.
    2. Compute each PR's bounded 2-hop reverse-caller impact set (`impact_callers[pr_id]`)
       for indirect semantic edge recovery across Python, Go, and TypeScript.
    """
    impact_callers: dict[str, set[str]] = {}
    max_fanout = 25  # skip ultra-generic helpers called from >25 functions in base repo

    for pid, fp in footprints.items():
        # Exact AST enclosing-symbol recovery from modified hunk line ranges
        for rel_file, ranges in fp.hunk_ranges.items():
            spans = cg.line_spans.get(rel_file, [])
            if not spans:
                continue
            for r_start, r_end in ranges:
                for s_start, s_end, sym in spans:
                    if s_start <= r_end and r_start <= s_end:
                        fp.written_symbols.add(sym)

        # 2-hop reverse call-graph expansion: if PR writes `h`, what callers `c1`, `c2` reach `h`?
        hop1: set[str] = set()
        for sym in fp.written_symbols:
            callers = cg.callers_of.get(sym, set())
            if 0 < len(callers) <= max_fanout:
                hop1 |= callers

        hop2: set[str] = set()
        for sym in hop1:
            callers = cg.callers_of.get(sym, set())
            if 0 < len(callers) <= max_fanout:
                hop2 |= callers

        impact_callers[pid] = (hop1 | hop2) - fp.written_symbols

    return impact_callers


def build_repo_aware_symbolic_graph(
    footprints: dict[str, PRFootprint],
    cg: RepoCallGraph,
    *,
    include_same_file_disjoint: bool = False,
) -> list[CandidateEdge]:
    """
    Combine Diff-Only L1 edges with Base-Repo L1.5 edges across Python, Go, and TypeScript:
      - `CALLGRAPH_RW_2HOP`: PR_a modifies internal helper `h`, base code caller `w` invokes `h`,
        and PR_b calls/reads `w` (or writes `w`).
      - `MOD_RW`: PR_a modifies source module `m` (including TS barrel re-exports & Go packages)
        and PR_b explicitly imports/inspects module `m`.
    """
    local_fps = {pid: _copy_footprint(fp) for pid, fp in footprints.items()}
    impact_callers = enrich_footprints_with_repo_ast(local_fps, cg)
    base_edges = build_symbolic_graph(
        local_fps,
        include_same_file_disjoint=include_same_file_disjoint,
        include_pkg_bridges=False,
    )
    edge_map: dict[tuple[str, str], CandidateEdge] = {
        tuple(sorted((e.pr_a, e.pr_b))): e for e in base_edges
    }

    pr_ids = sorted(local_fps.keys())
    n_prs = max(1, len(pr_ids))
    max_impact_df = max(3, min(6, int(0.20 * n_prs)))

    # Suppress impact symbols that touch >20% of PRs (e.g., top-level ubiquitous dispatchers)
    imp_df: dict[str, int] = defaultdict(int)
    for pid in pr_ids:
        fp = local_fps[pid]
        for s in (impact_callers[pid] | fp.read_symbols | fp.test_read_symbols | fp.written_symbols):
            imp_df[s] += 1

    # Module/package stems written by each PR (specific module names, TS barrels, Go packages)
    mod_written: dict[str, set[str]] = {}
    mod_df: dict[str, int] = defaultdict(int)
    for pid, fp in local_fps.items():
        ms: set[str] = set()
        for f in fp.source_files:
            stem = Path(f).stem
            if stem not in ("__init__", "index", "main", "types") and len(stem) >= 4:
                cleaned = _clean_symbol(stem)
                if cleaned:
                    ms.add(cleaned)
            # TS barrel re-export propagation: writing a re-exported module updates the barrel's surface
            for barrel_rel in cg.reexported_by.get(f, ()):
                bp = Path(barrel_rel)
                bstem = bp.parent.name if bp.stem == "index" else bp.stem
                if bstem not in GENERIC_MOD_STEMS and len(bstem) >= 4:
                    cleaned_b = _clean_symbol(bstem)
                    if cleaned_b:
                        ms.add(cleaned_b)
            # Go package-level symbol grouping: writing a file in a named Go package
            pkg_info = cg.file_package.get(f)
            if pkg_info and ":" in pkg_info:
                pkg_name = pkg_info.split(":", 1)[1]
                if pkg_name not in GENERIC_MOD_STEMS and len(pkg_name) >= 4:
                    cleaned_p = _clean_symbol(pkg_name)
                    if cleaned_p:
                        ms.add(cleaned_p)
        mod_written[pid] = ms
        for m in (ms | fp.imported_modules):
            mod_df[m] += 1

    for a_id, b_id in combinations(pr_ids, 2):
        fa, fb = local_fps[a_id], local_fps[b_id]
        key = (a_id, b_id)

        # 1. 2-hop base-repo call-graph RW edge
        imp_a = {s for s in impact_callers[a_id] if imp_df[s] <= max_impact_df}
        imp_b = {s for s in impact_callers[b_id] if imp_df[s] <= max_impact_df}
        reads_a = {s for s in (fa.read_symbols | fa.test_read_symbols | fa.written_symbols) if imp_df[s] <= max_impact_df}
        reads_b = {s for s in (fb.read_symbols | fb.test_read_symbols | fb.written_symbols) if imp_df[s] <= max_impact_df}

        cg_ov = sorted((imp_a & reads_b) | (imp_b & reads_a))

        # 2. Module-level write <-> explicit import edge (catches registry / reflection / barrel PRs)
        mwa = {m for m in mod_written[a_id] if mod_df[m] <= max_impact_df}
        mwb = {m for m in mod_written[b_id] if mod_df[m] <= max_impact_df}
        ima = {m for m in fa.imported_modules if mod_df[m] <= max_impact_df}
        imb = {m for m in fb.imported_modules if mod_df[m] <= max_impact_df}
        mod_ov = sorted((mwa & imb) | (mwb & ima))

        if cg_ov or mod_ov:
            if key not in edge_map:
                edge_map[key] = CandidateEdge(pr_a=a_id, pr_b=b_id, signals=[], evidence={})
            edge = edge_map[key]
            if cg_ov and "CALLGRAPH_RW_2HOP" not in edge.signals:
                edge.signals.append("CALLGRAPH_RW_2HOP")
                edge.evidence["CALLGRAPH_RW_2HOP"] = cg_ov[:8]
            if mod_ov and "MOD_RW" not in edge.signals:
                edge.signals.append("MOD_RW")
                edge.evidence["MOD_RW"] = mod_ov[:6]

    return [edge_map[k] for k in sorted(edge_map.keys())]
