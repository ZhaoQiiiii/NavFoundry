"""Locate web package pages and assets independent of the process cwd."""
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parents[1]
PAGES_DIRECTORY = WEB_ROOT / "frontend" / "pages"
ASSETS_DIRECTORY = WEB_ROOT / "frontend" / "assets"


def _validated_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError("web resource name is required")
    if name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(f"invalid web resource name: {name!r}")
    path = Path(name)
    if path.is_absolute() or path.name != name:
        raise ValueError(f"invalid web resource name: {name!r}")
    return name


def _resource(directory, name):
    path = directory / _validated_name(name)
    if not path.is_file():
        raise FileNotFoundError(f"web resource not found: {path}")
    return path.resolve()


def page_path(name: str) -> Path:
    """Absolute path to a page under core/web/frontend/pages/."""
    return _resource(PAGES_DIRECTORY, name)


def asset_path(name: str) -> Path:
    """Absolute path to a static asset under core/web/frontend/assets/."""
    return _resource(ASSETS_DIRECTORY, name)
