import io
import json
import os
import tokenize
from pathlib import Path

ROOT = Path(r"e:\Projects\Automated_Machine_Learning")
EXCLUDE_DIRS = {
    "env",
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
}


def should_skip(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    return any(excluded.lower() in parts for excluded in EXCLUDE_DIRS)


def strip_python_comments(code: str) -> str:
    reader = io.StringIO(code).readline
    tokens = []
    try:
        for tok in tokenize.generate_tokens(reader):
            tok_type, tok_str, start, end, line = tok
            if tok_type == tokenize.COMMENT:
                continue
            tokens.append(tok)
        return tokenize.untokenize(tokens)
    except Exception:
        return code


def strip_yaml_or_m_comments(text: str, marker: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(marker):
            continue
        lines.append(line)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def process_py(path: Path) -> bool:
    original = path.read_text(encoding="utf-8")
    updated = strip_python_comments(original)
    if updated != original:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def process_ipynb(path: Path) -> bool:
    original = path.read_text(encoding="utf-8")
    notebook = json.loads(original)
    changed = False

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        if isinstance(source, list):
            code = "".join(source)
            updated = strip_python_comments(code)
            if updated != code:
                cell["source"] = updated.splitlines(keepends=True)
                changed = True
        elif isinstance(source, str):
            updated = strip_python_comments(source)
            if updated != source:
                cell["source"] = updated
                changed = True

    if changed:
        path.write_text(json.dumps(notebook, indent=4), encoding="utf-8")
    return changed


def process_generic(path: Path, marker: str) -> bool:
    original = path.read_text(encoding="utf-8")
    updated = strip_yaml_or_m_comments(original, marker)
    if updated != original:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def main() -> None:
    changed_files = []

    for current_root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d.lower() not in {x.lower() for x in EXCLUDE_DIRS}]

        root_path = Path(current_root)
        if should_skip(root_path):
            continue

        for file_name in files:
            path = root_path / file_name
            suffix = path.suffix.lower()
            try:
                changed = False
                if suffix == ".py":
                    changed = process_py(path)
                elif suffix == ".ipynb":
                    changed = process_ipynb(path)
                elif suffix in {".yaml", ".yml"}:
                    changed = process_generic(path, "#")
                elif suffix == ".m":
                    changed = process_generic(path, "%")

                if changed:
                    changed_files.append(str(path.relative_to(ROOT)))
            except Exception:
                continue

    print(f"Updated {len(changed_files)} file(s)")
    for rel in changed_files:
        print(rel)


if __name__ == "__main__":
    main()
