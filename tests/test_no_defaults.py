"""AST lint (design §12): no function-parameter defaults and no dataclass
field defaults anywhere in toy_wm/ library code. The one sanctioned home
for defaults is argparse. Allowlist: tests/no_defaults_allowlist.txt."""

import ast
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "toy_wm")
ALLOWLIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "no_defaults_allowlist.txt")


def _allowlist():
    if not os.path.exists(ALLOWLIST_PATH):
        return set()
    with open(ALLOWLIST_PATH) as f:
        return {ln.strip() for ln in f if ln.strip() and not ln.startswith("#")}


def test_no_defaults_in_library_code():
    allow = _allowlist()
    violations = []
    for dirpath, _dirs, files in os.walk(ROOT):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT)
            with open(path) as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.Lambda)):
                    name = getattr(node, "name", "<lambda>")
                    key = f"{rel}:{name}"
                    has = bool(node.args.defaults) or any(
                        d is not None for d in node.args.kw_defaults)
                    if has and key not in allow:
                        violations.append(key)
                if isinstance(node, ast.ClassDef):
                    for stmt in node.body:
                        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                            key = f"{rel}:{node.name}.{stmt.target.id}"  # type: ignore
                            if key not in allow:
                                violations.append(key)
    assert not violations, f"parameter/field defaults outside argparse: {violations}"
