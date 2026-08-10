"""tree-sitter based Python entity/edge extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Parser

_LANGUAGE = Language(tspython.language())
_PARSER = Parser(_LANGUAGE)


@dataclass
class ParsedEntity:
    entity_id: str
    kind: str
    qualname: str
    path: str
    name: str
    start_line: int
    end_line: int


@dataclass
class ParsedEdge:
    src_id: str
    dst_id: str
    edge_type: str


@dataclass
class ParseResult:
    entities: list[ParsedEntity] = field(default_factory=list)
    edges: list[ParsedEdge] = field(default_factory=list)


def _node_text(source: bytes, node) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _entity_id(path: str, kind: str, qualname: str) -> str:
    return f"{path}::{kind}::{qualname}"


def parse_python_file(path: Path, repo_root: Path | None = None) -> ParseResult:
    """Parse a single Python file into entities and edges."""
    repo_root = repo_root or path.parent
    rel = path.relative_to(repo_root).as_posix()
    source = path.read_bytes()
    tree = _PARSER.parse(source)
    root = tree.root_node

    result = ParseResult()
    module_qual = rel.replace("/", ".").removesuffix(".py")
    if module_qual.endswith(".__init__"):
        module_qual = module_qual[: -len(".__init__")]
    module_id = _entity_id(rel, "module", module_qual)
    n_lines = max(1, source.count(b"\n") + 1)
    result.entities.append(
        ParsedEntity(
            entity_id=module_id,
            kind="module",
            qualname=module_qual,
            path=rel,
            name=Path(rel).stem,
            start_line=1,
            end_line=n_lines,
        )
    )

    file_id = _entity_id(rel, "file", rel)
    result.entities.append(
        ParsedEntity(
            entity_id=file_id,
            kind="file",
            qualname=rel,
            path=rel,
            name=Path(rel).name,
            start_line=1,
            end_line=n_lines,
        )
    )
    result.edges.append(ParsedEdge(src_id=file_id, dst_id=module_id, edge_type="contains"))

    # Pass 1: collect imports, classes, functions
    func_nodes: list[tuple] = []  # (node, entity_id, simple_name)
    name_to_id: dict[str, str] = {}

    def collect(node, class_prefix: str = ""):
        if node.type == "import_statement":
            for child in node.children:
                if child.type == "dotted_name":
                    imported = _node_text(source, child)
                    result.edges.append(
                        ParsedEdge(src_id=module_id, dst_id=f"import::{imported}", edge_type="imports")
                    )
        elif node.type == "import_from_statement":
            module_node = node.child_by_field_name("module_name")
            if module_node is not None:
                imported = _node_text(source, module_node)
                result.edges.append(
                    ParsedEdge(src_id=module_id, dst_id=f"import::{imported}", edge_type="imports")
                )
        elif node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node is None:
                return
            name = _node_text(source, name_node)
            qual = f"{class_prefix}.{name}" if class_prefix else name
            full_qual = f"{module_qual}.{qual}"
            cid = _entity_id(rel, "class", full_qual)
            result.entities.append(
                ParsedEntity(
                    entity_id=cid,
                    kind="class",
                    qualname=full_qual,
                    path=rel,
                    name=name,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                )
            )
            result.edges.append(ParsedEdge(src_id=module_id, dst_id=cid, edge_type="defines"))
            for child in node.children:
                collect(child, class_prefix=qual)
            return
        elif node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node is None:
                return
            name = _node_text(source, name_node)
            if class_prefix:
                qual = f"{class_prefix}.{name}"
                kind = "method"
            else:
                qual = name
                kind = "function"
            full_qual = f"{module_qual}.{qual}"
            is_test = name.startswith("test_") or "/tests/" in f"/{rel}/" or rel.startswith("tests/")
            if is_test and kind in {"function", "method"}:
                kind = "test"
            fid = _entity_id(rel, kind, full_qual)
            result.entities.append(
                ParsedEntity(
                    entity_id=fid,
                    kind=kind,
                    qualname=full_qual,
                    path=rel,
                    name=name,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                )
            )
            result.edges.append(ParsedEdge(src_id=module_id, dst_id=fid, edge_type="defines"))
            name_to_id[name] = fid
            func_nodes.append((node, fid, name))
            return

        for child in node.children:
            collect(child, class_prefix=class_prefix)

    collect(root)

    # Pass 2: call edges with full local name map
    for node, caller_id, _ in func_nodes:
        _extract_calls(source, node, caller_id, name_to_id, result)

    return result


def _extract_calls(
    source: bytes,
    func_node,
    caller_id: str,
    local_funcs: dict[str, str],
    result: ParseResult,
) -> None:
    stack = list(func_node.children)
    while stack:
        node = stack.pop()
        if node.type == "call":
            fn = node.child_by_field_name("function")
            if fn is not None:
                name = None
                if fn.type == "identifier":
                    name = _node_text(source, fn)
                elif fn.type == "attribute":
                    attr = fn.child_by_field_name("attribute")
                    if attr is not None:
                        name = _node_text(source, attr)
                if name and name in local_funcs and local_funcs[name] != caller_id:
                    result.edges.append(
                        ParsedEdge(src_id=caller_id, dst_id=local_funcs[name], edge_type="calls")
                    )
        stack.extend(node.children)


def parse_repository(repo_root: Path, paths: list[Path] | None = None) -> ParseResult:
    """Parse all .py files under repo_root (or an explicit path list)."""
    repo_root = repo_root.resolve()
    if paths is None:
        paths = sorted(repo_root.rglob("*.py"))
    merged = ParseResult()
    module_by_qual: dict[str, str] = {}

    for path in paths:
        if not path.is_file():
            continue
        if any(p in {".git", ".venv", "venv", "__pycache__", "node_modules"} for p in path.parts):
            continue
        pr = parse_python_file(path, repo_root=repo_root)
        merged.entities.extend(pr.entities)
        merged.edges.extend(pr.edges)
        for e in pr.entities:
            if e.kind == "module":
                module_by_qual[e.qualname] = e.entity_id
                module_by_qual[e.name] = e.entity_id

    resolved: list[ParsedEdge] = []
    for edge in merged.edges:
        if edge.edge_type == "imports" and edge.dst_id.startswith("import::"):
            name = edge.dst_id.removeprefix("import::")
            target = module_by_qual.get(name) or module_by_qual.get(name.split(".")[-1])
            if target:
                resolved.append(ParsedEdge(src_id=edge.src_id, dst_id=target, edge_type="imports"))
        else:
            resolved.append(edge)
    merged.edges = resolved

    tests = [e for e in merged.entities if e.kind == "test"]
    imports = [e for e in merged.edges if e.edge_type == "imports"]
    module_to_funcs: dict[str, list[str]] = {}
    for e in merged.entities:
        if e.kind in {"function", "method", "class"}:
            for m in merged.entities:
                if m.kind == "module" and m.path == e.path:
                    module_to_funcs.setdefault(m.entity_id, []).append(e.entity_id)
                    break

    for t in tests:
        test_module_ids = [
            e.entity_id for e in merged.entities if e.kind == "module" and e.path == t.path
        ]
        for tm in test_module_ids:
            for imp in imports:
                if imp.src_id == tm:
                    for fid in module_to_funcs.get(imp.dst_id, []):
                        merged.edges.append(
                            ParsedEdge(src_id=t.entity_id, dst_id=fid, edge_type="tests")
                        )

    return merged
