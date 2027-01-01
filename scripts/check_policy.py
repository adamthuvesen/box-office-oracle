"""Check Git's index for private paths and validate the project's enforcement references."""

import ast
import re
import sys
from pathlib import Path

PRIVATE = (
    "docs/internal/",
    "web/data/",
    "data/generated/",
    "artifacts/",
    "model_registry/registry.json",
)
PRIVATE_SUFFIXES = {
    ".pem",
    ".private",
    ".key",
    ".crt",
    ".csr",
    ".p8",
    ".p12",
    ".pfx",
    ".parquet",
    ".pkl",
    ".model",
    ".joblib",
    ".h5",
    ".hdf5",
}


def private_path(name: str) -> bool:
    name = name.casefold()
    path = Path(name)
    return (
        name.startswith(PRIVATE)
        or (path.name != ".env.example" and (path.name == ".env" or path.name.startswith(".env.")))
        or (name.startswith("data/") and path.suffix not in {".md", ".yml"})
        or path.name in {"config.yaml", "local_config.yaml"}
        or bool({"keys", "secrets"}.intersection(path.parts))
        or path.suffix in PRIVATE_SUFFIXES
    )


def check_rules(text: str, indexed: set[str]) -> list[str]:
    table = text.partition("## Enforced Rules\n")[2].split("\n## ", 1)[0]
    rows = [row for row in table.splitlines() if row.startswith("| ")][2:]
    if not rows:
        return ["AGENTS.md needs an Enforced Rules table"]
    errors = []
    for row in rows:
        refs = re.findall(r"`([^`]+?)::([^`]+)`", row)
        if not refs:
            errors.append(f"Add an enforcement reference to {row}")
        for filename, key in refs:
            path = Path(filename)
            source = (
                path.read_text()
                if filename in indexed and path.is_file() and not path.is_symlink()
                else ""
            )
            if path.suffix == ".py":
                exists = any(
                    (
                        isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.name == key
                    )
                    or (
                        isinstance(node, ast.Name)
                        and isinstance(node.ctx, ast.Store)
                        and node.id == key
                    )
                    for node in ast.walk(ast.parse(source))
                )
            else:
                exists = key in source
            if not exists:
                errors.append(f"Update stale AGENTS.md reference {filename}::{key}")
    return errors


if __name__ == "__main__":
    indexed = set(sys.stdin.read().split("\0"))
    problems = check_rules(Path("AGENTS.md").read_text(), indexed)
    for name in sorted(indexed):
        if name and private_path(name):
            problems.append(f"Unstage private path {name} and use synthetic fixtures instead")
    if problems:
        sys.exit("\n".join(problems))
