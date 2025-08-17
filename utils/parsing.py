from pathlib import Path
from typing import List
import os

# Supported file extensions (code + docs)
TEXTABLE = {
    ".py", ".js", ".ts", ".tsx", ".java", ".go", ".rb", ".php", ".rs",
    ".cpp", ".c", ".cs", ".md", ".rst", ".txt"
}

def iter_files(root: str) -> List[str]:
    """Walk through a repo and return list of parseable files."""
    files = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            p = os.path.join(dirpath, f)
            if Path(p).suffix.lower() in TEXTABLE and ".git" not in p:
                files.append(p)
    return files

def read_text(path: str) -> str:
    """Read file contents safely, handling encoding issues."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1", errors="ignore") as f:
            return f.read()
