import tempfile, shutil, os
from git import Repo

def clone_repo(repo_url: str) -> str:
    """Clone a GitHub repo into a temporary directory and return its path."""
    tmpdir = tempfile.mkdtemp(prefix="repo_")
    Repo.clone_from(repo_url, tmpdir, depth=1)
    return tmpdir

def cleanup(path: str):
    """Remove the cloned repo folder after use."""
    if path and os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
