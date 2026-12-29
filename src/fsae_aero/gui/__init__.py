"""Interactive workstation and native desktop client for IntellAero-FSAE."""

from .desktop import detect_desktop_backend, install_desktop_shortcut, launch_desktop
from .server import StudioServer, create_server, serve

__all__ = [
    "StudioServer",
    "create_server",
    "detect_desktop_backend",
    "install_desktop_shortcut",
    "launch_desktop",
    "serve",
]
