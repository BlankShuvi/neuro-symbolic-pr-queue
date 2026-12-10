"""
Layer 1: Deterministic Symbolic Read/Write & Def-Use Graph Extractor (Zero-Token CPU).

Inspired by Database Serializable Snapshot Isolation (SSI) read/write-set conflict graphs
and compiler def-use analysis. Operates purely on candidate PR unified diffs (no ground-truth
labels, zero LLM calls) to prune unrelated PR pairs and isolate sparse candidate interaction
clusters across Python, Go, and TypeScript repositories.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Iterable


# Language keywords & ultra-generic identifiers filtered from symbol read/write sets
STOP_SYMBOLS: frozenset[str] = frozenset({
    # Python
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield", "self", "cls", "args", "kwargs", "int", "str", "float",
    "bool", "list", "dict", "set", "tuple", "bytes", "object", "type", "Any", "Optional",
    "Union", "List", "Dict", "Set", "Tuple", "Callable", "Sequence", "Mapping", "Iterable",
    "Iterator", "len", "range", "enumerate", "zip", "map", "filter", "sorted", "min", "max",
    "sum", "any", "all", "isinstance", "issubclass", "hasattr", "getattr", "setattr", "super",
    "print", "repr", "format", "open", "ValueError", "TypeError", "KeyError", "RuntimeError",
    "AssertionError", "AttributeError", "NotImplementedError", "Exception", "annotations",
    "__init__", "__repr__", "__str__", "__eq__", "__hash__", "__len__", "__iter__", "__next__",
    "__future__", "pytest", "unittest", "mock", "patch", "raises", "fixture", "mark",
    # Go
    "package", "func", "var", "const", "struct", "interface", "chan", "go", "defer", "select",
    "case", "default", "switch", "fallthrough", "goto", "nil", "true", "false", "iota",
    "string", "error", "byte", "rune", "uint", "uint8", "uint16", "uint32", "uint64", "int8",
    "int16", "int32", "int64", "float32", "float64", "make", "new", "append", "copy", "delete",
    "cap", "close", "panic", "recover", "ctx", "err", "req", "res", "resp", "fmt", "testing",
    "Errorf", "Fatalf", "Helper", "Parallel", "Run", "Log", "Logf", "Equal", "NoError",
    # TypeScript / JS
    "function", "let", "export", "extends", "implements", "readonly", "public", "private",
    "protected", "static", "abstract", "enum", "namespace", "declare", "module", "require",
    "number", "boolean", "void", "never", "unknown", "undefined", "null", "this", "async",
    "Promise", "Array", "Record", "Partial", "Required", "Readonly", "Pick", "Omit", "Map",
    "Object", "String", "Number", "Boolean", "Error", "JSON", "Math", "Date", "console",
    "describe", "it", "test", "expect", "toBe", "toEqual", "toThrow", "beforeEach", "afterEach",
    # Common short variable/param names
    "id", "key", "val", "value", "values", "data", "item", "items", "name", "names", "path",
    "file", "line", "lines", "text", "msg", "out", "ret", "result", "results", "opts", "options",
    "config", "cfg", "state", "node", "nodes", "edge", "edges", "index", "count", "size", "length",
    "start", "end", "next", "prev", "first", "last", "flag", "mode", "kind", "info", "meta",
    "input", "output", "source", "target", "other", "extra", "check", "valid", "empty", "status",
    "code", "body", "head", "tail", "root", "base", "init", "main", "run", "get", "set", "add",
    "pop", "put", "push", "read", "write", "load", "save", "dump", "parse", "build", "create",
    "update", "remove", "clear", "reset", "close", "open", "call", "apply", "match", "find",
    "keys", "append", "extend", "join", "split", "strip", "replace", "lower", "upper",
})

TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs)(/|$)|(_test\.go|\.test\.[tj]sx?|\.spec\.[tj]sx?|test_[^/]+\.py)$",
    re.IGNORECASE,
)

DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")

# Symbol definition patterns (cross-language: Python, Go, TypeScript)
PY_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
PY_CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,}|[a-z_][a-z0-9_]{2,})\s*(?::[^=]+)?=\s*")
PY_IMPORT_FROM_RE = re.compile(r"^\s*from\s+([A-Za-z0-9_\.]+)\s+import\s+(.+)$")
PY_IMPORT_RE = re.compile(r"^\s*import\s+(.+)$")

GO_FUNC_RE = re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)")
GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)")
GO_VAR_RE = re.compile(r"^\s*(?:var|const)\s+([A-Za-z_][A-Za-z0-9_]*)")
GO_PKG_RE = re.compile(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)")

TS_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?"
    r"(?:function\*?|class|interface|type|enum|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)
TS_METHOD_RE = re.compile(
    r"^\s*(?:public|private|protected|static|async|readonly|\s)*([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^)]*\)\s*(?::[^{]+)?\{"
)
TS_IMPORT_RE = re.compile(r"""^\s*import\s+(?:type\s+)?(?:\{([^}]+)\}|([A-Za-z_$][A-Za-z0-9_$]*))\s+from\s+['"]([^'"]+)['"]""")

IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")
ATTR_RE = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]{2,})\b")
STRING_KEY_RE = re.compile(r"""['"]([A-Za-z_][A-Za-z0-9_./:-]{3,})['"]""")


def is_test_file(path: str) -> bool:
    return bool(TEST_PATH_RE.search(path))


def _clean_symbol(sym: str) -> str | None:
    sym = sym.strip()
    if len(sym) < 3 or sym in STOP_SYMBOLS:
        return None
    if sym.startswith("test_") or sym.startswith("Test"):
        return None
    return sym


def _module_stems_from_path(path: str) -> set[str]:
    """Extract canonical module/file stem tokens from a source file path."""
    p = Path(path)
    stems: set[str] = set()
    stem = p.stem
    if stem not in ("__init__", "index", "mod", "main", "types", "utils", "common", "base", "helpers"):
        cleaned = _clean_symbol(stem)
        if cleaned:
            stems.add(cleaned)
    # Also include normalized relative path without extension for TS relative imports
    parts = [x for x in p.with_suffix("").parts if x not in ("src", "lib", "pkg", "internal")]
    if parts:
        stems.add("/".join(parts[-2:]))
    return stems


def _extract_hunk_enclosing_symbol(header: str) -> str | None:
    header = header.strip()
    if not header:
        return None
    for pat in (PY_DEF_RE, GO_FUNC_RE, GO_TYPE_RE, TS_DEF_RE, TS_METHOD_RE):
        m = pat.search(header)
        if m:
            return _clean_symbol(m.group(1))
    return None


@dataclass
class PRFootprint:
    pr_id: str
    source_files: set[str] = field(default_factory=set)
    test_files: set[str] = field(default_factory=set)
    new_source_files: set[str] = field(default_factory=set)
    deleted_source_files: set[str] = field(default_factory=set)
    # file -> list of (start_line, end_line) in base coordinates
    hunk_ranges: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # Symbol sets (source-code focused)
    defined_symbols: set[str] = field(default_factory=set)      # Newly introduced defs/exports/modules
    written_symbols: set[str] = field(default_factory=set)      # Modified existing symbols / enclosing funcs
    read_symbols: set[str] = field(default_factory=set)         # Imported/called/referenced symbols in added lines
    imported_modules: set[str] = field(default_factory=set)     # Imported module names / path tails
    created_modules: set[str] = field(default_factory=set)      # Newly created module stems
    string_literals: set[str] = field(default_factory=set)      # Non-trivial config/route/flag/error strings
    test_read_symbols: set[str] = field(default_factory=set)    # Symbols referenced in PR's own tests
    added_loc: int = 0
    deleted_loc: int = 0


def parse_pr_diff(pr_id: str, diff_text: str) -> PRFootprint:
    """Extract deterministic file, hunk, and symbol read/write/def-use footprint from a unified diff."""
    fp = PRFootprint(pr_id=pr_id)
    lines = diff_text.splitlines()

    cur_file: str | None = None
    cur_is_new = False
    cur_is_del = False
    cur_is_test = False
    cur_enclosing: str | None = None
    added_file_lines: dict[str, list[str]] = {}

    for line in lines:
        m_file = DIFF_FILE_RE.match(line)
        if m_file:
            cur_file = m_file.group(2)
            cur_is_new = False
            cur_is_del = False
            cur_is_test = is_test_file(cur_file)
            cur_enclosing = None
            if cur_is_test:
                fp.test_files.add(cur_file)
            else:
                fp.source_files.add(cur_file)
            continue

        if cur_file is None:
            continue

        if line.startswith("--- /dev/null"):
            cur_is_new = True
            if not cur_is_test:
                fp.new_source_files.add(cur_file)
                fp.created_modules |= _module_stems_from_path(cur_file)
            continue
        if line.startswith("+++ /dev/null"):
            cur_is_del = True
            if not cur_is_test:
                fp.deleted_source_files.add(cur_file)
            continue
        if line.startswith("--- ") or line.startswith("+++ "):
            continue

        m_hunk = HUNK_RE.match(line)
        if m_hunk:
            old_start = int(m_hunk.group(1))
            old_count = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
            old_end = old_start + max(old_count, 1) - 1
            if not cur_is_test:
                fp.hunk_ranges.setdefault(cur_file, []).append((old_start, old_end))
            enc = _extract_hunk_enclosing_symbol(m_hunk.group(5))
            cur_enclosing = enc
            if enc and not cur_is_test:
                fp.written_symbols.add(enc)
            continue

        if line.startswith("+") and not line.startswith("+++"):
            code = line[1:]
            fp.added_loc += 1
            if cur_is_new and cur_file.endswith(".py") and not cur_is_test:
                added_file_lines.setdefault(cur_file, []).append(code)
            _extract_line_symbols(code, fp, is_added=True, is_new_file=cur_is_new,
                                  is_test=cur_is_test, filename=cur_file)
        elif line.startswith("-") and not line.startswith("---"):
            code = line[1:]
            fp.deleted_loc += 1
            _extract_line_symbols(code, fp, is_added=False, is_new_file=False,
                                  is_test=cur_is_test, filename=cur_file)
        elif line.startswith(" "):
            # Context line: can reveal enclosing symbol if hunk header missed it
            code = line[1:]
            if not cur_is_test:
                for pat in (PY_DEF_RE, GO_FUNC_RE, GO_TYPE_RE, TS_DEF_RE):
                    m = pat.match(code)
                    if m:
                        s = _clean_symbol(m.group(1))
                        if s:
                            cur_enclosing = s
                            fp.written_symbols.add(s)
                        break

    # For newly created Python source files, run exact stdlib ast.parse for clean def/use extraction
    for fpath, py_lines in added_file_lines.items():
        _enrich_with_python_ast("\n".join(py_lines), fp)

    # Any symbol written in an existing file is also a modified symbol; remove self-defined from read-only deps
    return fp


def _extract_line_symbols(
    code: str,
    fp: PRFootprint,
    *,
    is_added: bool,
    is_new_file: bool,
    is_test: bool,
    filename: str,
) -> None:
    stripped = code.strip()
    if not stripped or stripped.startswith(("#", "//", "/*", "*")):
        return

    # 1. Language-specific imports
    if filename.endswith(".py"):
        m_from = PY_IMPORT_FROM_RE.match(code)
        if m_from:
            mod = m_from.group(1).lstrip(".")
            if mod:
                for part in mod.split("."):
                    cs = _clean_symbol(part)
                    if cs:
                        (fp.test_read_symbols if is_test else fp.imported_modules).add(cs)
            for item in m_from.group(2).split(","):
                name = item.strip().split(" as ")[0].strip("() ")
                cs = _clean_symbol(name)
                if cs:
                    (fp.test_read_symbols if is_test else fp.read_symbols).add(cs)
            return
        m_imp = PY_IMPORT_RE.match(code)
        if m_imp:
            for item in m_imp.group(1).split(","):
                mod = item.strip().split(" as ")[0].strip()
                for part in mod.split("."):
                    cs = _clean_symbol(part)
                    if cs:
                        (fp.test_read_symbols if is_test else fp.imported_modules).add(cs)
            return

    if filename.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs")):
        m_ts = TS_IMPORT_RE.match(code)
        if m_ts:
            named, default_imp, mod_path = m_ts.group(1), m_ts.group(2), m_ts.group(3)
            mod_stem = Path(mod_path).stem
            cs_mod = _clean_symbol(mod_stem)
            if cs_mod:
                (fp.test_read_symbols if is_test else fp.imported_modules).add(cs_mod)
            if named:
                for tok in named.split(","):
                    name = tok.strip().split(" as ")[0].strip()
                    cs = _clean_symbol(name)
                    if cs:
                        (fp.test_read_symbols if is_test else fp.read_symbols).add(cs)
            if default_imp:
                cs = _clean_symbol(default_imp)
                if cs:
                    (fp.test_read_symbols if is_test else fp.read_symbols).add(cs)
            return

    # 2. Symbol definitions / writes
    def_pats = (
        (PY_DEF_RE, PY_CONST_RE) if filename.endswith(".py")
        else (GO_FUNC_RE, GO_TYPE_RE, GO_VAR_RE) if filename.endswith(".go")
        else (TS_DEF_RE, TS_METHOD_RE)
    )
    for pat in def_pats:
        m = pat.match(code)
        if m:
            cs = _clean_symbol(m.group(1))
            if cs and not is_test:
                fp.written_symbols.add(cs)
                if is_added:
                    fp.defined_symbols.add(cs)
            break

    # 3. Calls, attribute accesses, and meaningful string literals (routes/flags/env/error keys)
    target_reads = fp.test_read_symbols if is_test else fp.read_symbols
    for pat in (CALL_RE, ATTR_RE):
        for m in pat.finditer(code):
            cs = _clean_symbol(m.group(1))
            if cs:
                target_reads.add(cs)

    # Keep PascalCase / camelCase / snake_case / UPPER_SNAKE symbols (high specificity across Py/Go/TS)
    if is_added:
        for m in IDENT_RE.finditer(code):
            tok = m.group(1)
            is_camel = tok[0].islower() and any(c.isupper() for c in tok[1:])
            is_pascal = tok[0].isupper() and any(c.islower() for c in tok[1:])
            if "_" in tok or is_camel or is_pascal or (tok.isupper() and len(tok) >= 4):
                cs = _clean_symbol(tok)
                if cs:
                    target_reads.add(cs)

    for m in STRING_KEY_RE.finditer(code):
        lit = m.group(1)
        if len(lit) >= 4 and ("_" in lit or "-" in lit or "/" in lit or ":" in lit or "." in lit):
            if is_test:
                fp.test_read_symbols.add(f"lit:{lit}")
            else:
                fp.string_literals.add(lit)


def _enrich_with_python_ast(src: str, fp: PRFootprint) -> None:
    """Use exact Python AST on newly created files for crisp def/call/import sets."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            cs = _clean_symbol(node.name)
            if cs:
                fp.defined_symbols.add(cs)
                fp.written_symbols.add(cs)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                for part in node.module.split("."):
                    cs = _clean_symbol(part)
                    if cs:
                        fp.imported_modules.add(cs)
            for alias in node.names:
                cs = _clean_symbol(alias.name)
                if cs:
                    fp.read_symbols.add(cs)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                cs = _clean_symbol(node.func.id)
                if cs:
                    fp.read_symbols.add(cs)
            elif isinstance(node.func, ast.Attribute):
                cs = _clean_symbol(node.func.attr)
                if cs:
                    fp.read_symbols.add(cs)


def _ranges_overlap(r1: list[tuple[int, int]], r2: list[tuple[int, int]], margin: int = 3) -> bool:
    for a1, b1 in r1:
        for a2, b2 in r2:
            if a1 - margin <= b2 and a2 - margin <= b1:
                return True
    return False


@dataclass
class CandidateEdge:
    pr_a: str
    pr_b: str
    signals: list[str]
    evidence: dict[str, list[str]]
    directed_dep: tuple[str, str] | None = None  # (dependent, prerequisite)


def _package_export_keys(fp: PRFootprint) -> set[str]:
    """Identify package export surfaces written by a PR (__init__.py, index.ts, __all__)."""
    pkgs: set[str] = set()
    for f in fp.source_files:
        p = Path(f)
        if p.name in ("__init__.py", "index.ts", "index.js", "index.mts") or "__all__" in fp.written_symbols:
            if p.parent.name and p.parent.name not in ("src", "lib", "pkg", "."):
                pkgs.add(p.parent.name)
    return pkgs


GENERIC_FILE_STEMS = {
    "test", "tests", "util", "utils", "helper", "helpers", "common", "base",
    "core", "index", "init", "main", "types", "type", "model", "models",
    "config", "error", "errors", "client", "server", "schema", "pkg", "src",
    "lib", "api", "app", "internal", "cmd",
}


def _domain_file_stems(path_str: str) -> set[str]:
    stem = Path(path_str).stem.lower()
    if stem in ("__init__", "index", "mod", "lib"):
        return set()
    return {
        tok for tok in re.split(r"[_\-\.]+", stem)
        if len(tok) >= 4 and tok not in GENERIC_FILE_STEMS
    }


def build_symbolic_graph(
    footprints: dict[str, PRFootprint],
    *,
    include_same_file_disjoint: bool = False,
    include_string_literals: bool = True,
    include_test_symbol_bridge: bool = True,
    include_pkg_bridges: bool = True,
    hunk_margin: int = 3,
) -> list[CandidateEdge]:
    """
    Construct sparse candidate interaction edges from deterministic PR footprints.

    Signal families (all zero-token CPU):
      - TEXT_OVERLAP: overlapping hunk line ranges in same source file or dual new-file collision
      - SYM_WW: write-write overlap on the same symbol (conflict / duplicate / supersedes)
      - SYM_RW: read-write overlap on a symbol across disjoint or same files (semantic conflict / dep)
      - DEP_DEF_USE: PR_b imports/calls a module or symbol newly defined by PR_a
      - PKG_EXPORT_RW: PR_a mutates a package export surface (__init__.py/index.ts/__all__) read by PR_b
      - TEST_SRC_BRIDGE: test-only PR reads symbols/modules/literals written by source PR
      - LITERAL_OVERLAP: shared structured string key (CLI flag, route, config key, env var)
      - SAME_FILE_DISJOINT (optional ablation): same source file with disjoint hunks & symbols
    """
    pr_ids = sorted(footprints.keys())
    # Compute document frequency of symbols in pool to suppress ubiquitous repo-wide tokens
    sym_df: dict[str, int] = {}
    mod_df: dict[str, int] = {}
    lit_df: dict[str, int] = {}
    pkg_df: dict[str, int] = {}
    n_prs = max(1, len(pr_ids))
    max_df = max(3, min(6, int(0.20 * n_prs)))  # suppress ubiquitous symbols touched by >20% of pool

    pkg_writes = {pid: _package_export_keys(fp) for pid, fp in footprints.items()}
    barrel_dirs: dict[str, set[str]] = {}
    pkg_dirs: dict[str, set[str]] = {}
    pkg_stems: dict[str, set[tuple[str, str]]] = {}
    for pid, fp in footprints.items():
        all_syms = fp.written_symbols | fp.defined_symbols | fp.read_symbols | fp.test_read_symbols
        for s in all_syms:
            sym_df[s] = sym_df.get(s, 0) + 1
        for m in (fp.imported_modules | fp.created_modules):
            mod_df[m] = mod_df.get(m, 0) + 1
        for lit in fp.string_literals:
            lit_df[lit] = lit_df.get(lit, 0) + 1
        for pk in pkg_writes[pid]:
            pkg_df[pk] = pkg_df.get(pk, 0) + 1
        bdirs, pdirs, pstems = set(), set(), set()
        for f in fp.source_files:
            pf = Path(f)
            d = str(pf.parent)
            pdirs.add(d)
            if pf.name in ("__init__.py", "index.ts", "index.js", "index.tsx"):
                bdirs.add(d)
            for st in _domain_file_stems(f):
                pstems.add((d, st))
        barrel_dirs[pid] = bdirs
        pkg_dirs[pid] = pdirs
        pkg_stems[pid] = pstems

    def filt_sym(ss: Iterable[str]) -> set[str]:
        return {s for s in ss if sym_df.get(s, 0) <= max_df}

    def filt_mod(ms: Iterable[str]) -> set[str]:
        return {m for m in ms if mod_df.get(m, 0) <= max_df}

    def filt_lit(ls: Iterable[str]) -> set[str]:
        return {l for l in ls if lit_df.get(l, 0) <= max_df}

    edges: list[CandidateEdge] = []
    for a_id, b_id in combinations(pr_ids, 2):
        fa, fb = footprints[a_id], footprints[b_id]
        signals: list[str] = []
        evidence: dict[str, list[str]] = {}
        directed_dep: tuple[str, str] | None = None

        # 1. Textual hunk overlap or dual new-file collision
        shared_src = fa.source_files & fb.source_files
        overlap_files = [
            f for f in sorted(shared_src)
            if (f in fa.new_source_files and f in fb.new_source_files)
            or _ranges_overlap(fa.hunk_ranges.get(f, []), fb.hunk_ranges.get(f, []), margin=hunk_margin)
        ]
        if overlap_files:
            signals.append("TEXT_OVERLAP")
            evidence["TEXT_OVERLAP"] = overlap_files

        # 2. Symbol Write-Write (WW)
        wa, wb = filt_sym(fa.written_symbols), filt_sym(fb.written_symbols)
        ww = sorted(wa & wb)
        if ww:
            signals.append("SYM_WW")
            evidence["SYM_WW"] = ww[:10]

        # 3. Directed Def-Use (new module or newly defined symbol referenced by peer)
        da, db = filt_sym(fa.defined_symbols), filt_sym(fb.defined_symbols)
        ra = filt_sym(fa.read_symbols | (fa.test_read_symbols if include_test_symbol_bridge else set()))
        rb = filt_sym(fb.read_symbols | (fb.test_read_symbols if include_test_symbol_bridge else set()))
        cma, cmb = filt_mod(fa.created_modules), filt_mod(fb.created_modules)
        ima, imb = filt_mod(fa.imported_modules), filt_mod(fb.imported_modules)

        b_uses_a = sorted(((da - db) & rb) | ((cma - cmb) & imb))
        a_uses_b = sorted(((db - da) & ra) | ((cmb - cma) & ima))
        if b_uses_a and not a_uses_b:
            signals.append("DEP_DEF_USE")
            evidence["DEP_DEF_USE"] = [f"{b_id}->{a_id}:{s}" for s in b_uses_a[:8]]
            directed_dep = (b_id, a_id)
        elif a_uses_b and not b_uses_a:
            signals.append("DEP_DEF_USE")
            evidence["DEP_DEF_USE"] = [f"{a_id}->{b_id}:{s}" for s in a_uses_b[:8]]
            directed_dep = (a_id, b_id)
        elif a_uses_b and b_uses_a:
            signals.append("MUTUAL_DEF_USE")
            evidence["MUTUAL_DEF_USE"] = sorted(set(a_uses_b + b_uses_a))[:10]

        # 4. Symbol Read-Write (RW) — SSI classic cross-file semantic interference detector
        rw_ab = sorted((wa & rb) - set(ww))
        rw_ba = sorted((wb & ra) - set(ww))
        rw = sorted(set(rw_ab) | set(rw_ba))
        if rw:
            signals.append("SYM_RW")
            evidence["SYM_RW"] = rw[:10]

        # 5. Package Export Surface Read-Write (__init__.py / index.ts / __all__)
        # Only connect when peer explicitly imports that package or also writes its __all__/exports
        pka = {p for p in pkg_writes[a_id] if pkg_df.get(p, 0) <= max_df}
        pkb = {p for p in pkg_writes[b_id] if pkg_df.get(p, 0) <= max_df}
        pkg_ov = sorted((pka & (imb | pkb)) | (pkb & (ima | pka)))
        if pkg_ov:
            signals.append("PKG_EXPORT_RW")
            evidence["PKG_EXPORT_RW"] = pkg_ov[:6]

        # 6. Test-Only PR to Source PR Bridge (handles all-or-none code+test splits & test-vs-code conflicts)
        if include_test_symbol_bridge:
            a_test_only = not fa.source_files and bool(fa.test_files)
            b_test_only = not fb.source_files and bool(fb.test_files)
            if a_test_only and fb.source_files:
                b_mod_stems = set().union(*(_module_stems_from_path(f) for f in fb.source_files))
                b_lits = {f"lit:{l}" for l in filt_lit(fb.string_literals)}
                bridge = sorted((fa.test_read_symbols & (wb | db | b_mod_stems | b_lits)))
                if bridge:
                    signals.append("TEST_SRC_BRIDGE")
                    evidence["TEST_SRC_BRIDGE"] = bridge[:8]
            elif b_test_only and fa.source_files:
                a_mod_stems = set().union(*(_module_stems_from_path(f) for f in fa.source_files))
                a_lits = {f"lit:{l}" for l in filt_lit(fa.string_literals)}
                bridge = sorted((fb.test_read_symbols & (wa | da | a_mod_stems | a_lits)))
                if bridge:
                    signals.append("TEST_SRC_BRIDGE")
                    evidence["TEST_SRC_BRIDGE"] = bridge[:8]

        # 7. Structured string literals (CLI options, route paths, env/config keys)
        if include_string_literals:
            lit_ov = sorted(filt_lit(fa.string_literals) & filt_lit(fb.string_literals))
            if lit_ov:
                signals.append("LITERAL_OVERLAP")
                evidence["LITERAL_OVERLAP"] = lit_ov[:8]

        # 7b. Package Namespace Barrel Bridge & Same-Package Domain Stem Cohesion (language-agnostic)
        if include_pkg_bridges:
            b_ov = sorted((barrel_dirs[a_id] & pkg_dirs[b_id]) | (barrel_dirs[b_id] & pkg_dirs[a_id]))
            if b_ov:
                signals.append("PKG_NAMESPACE_BRIDGE")
                evidence["PKG_NAMESPACE_BRIDGE"] = b_ov[:4]

            stem_ov = sorted({f"{d}/{s}" for d, s in (pkg_stems[a_id] & pkg_stems[b_id])})
            if not stem_ov:
                for da, sa in pkg_stems[a_id]:
                    for db, sb in pkg_stems[b_id]:
                        if da == db and (sa.startswith(sb) or sb.startswith(sa)) and min(len(sa), len(sb)) >= 5:
                            stem_ov.append(f"{da}/{min(sa, sb, key=len)}*")
                            break
                    if stem_ov:
                        break
            if stem_ov:
                signals.append("SAME_PKG_STEM")
                evidence["SAME_PKG_STEM"] = stem_ov[:4]

        # 8. Optional soft signal: same source file even with disjoint hunks/symbols
        if include_same_file_disjoint and shared_src and not overlap_files:
            signals.append("SAME_FILE_DISJOINT")
            evidence["SAME_FILE_DISJOINT"] = sorted(shared_src)[:8]

        if signals:
            edges.append(CandidateEdge(
                pr_a=a_id,
                pr_b=b_id,
                signals=signals,
                evidence=evidence,
                directed_dep=directed_dep,
            ))

    return edges


def extract_pool_footprints(pool_dir: Path) -> dict[str, PRFootprint]:
    """Load and parse all PR diffs inside a BulkPR-Bench pool directory."""
    diffs_dir = pool_dir / "diffs"
    footprints: dict[str, PRFootprint] = {}
    for diff_file in sorted(diffs_dir.glob("*.diff")):
        pr_id = diff_file.stem
        footprints[pr_id] = parse_pr_diff(pr_id, diff_file.read_text(encoding="utf-8", errors="replace"))
    return footprints
