from pathlib import Path

from app.config import PROJECT_DIR, settings


def relative_storage_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_DIR.resolve()).as_posix()
    except ValueError:
        # Absolute custom storage directories are supported as well.
        return str(resolved)


def absolute_storage_path(stored_path: str) -> Path:
    candidate = Path(stored_path)
    path = candidate.resolve() if candidate.is_absolute() else (PROJECT_DIR / candidate).resolve()
    root = settings.storage_path.resolve()
    if path != root and root not in path.parents:
        raise ValueError("Invalid storage path.")
    return path
