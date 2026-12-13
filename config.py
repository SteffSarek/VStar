import json
import shutil
import sys
from pathlib import Path


def get_app_dir() -> Path:
    """Gibt den dauerhaften Programmordner zurück (als .py oder kompilierte .exe)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_resource_path(filename: str) -> Path:
    """Findet eingebettete Dateien wie VStar.ico auch in PyInstaller-Bundles (_MEIPASS)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / filename
        if candidate.is_file():
            return candidate
    return get_app_dir() / filename


CONFIG_FILE = get_app_dir() / "vstar_config.json"


def get_default_config() -> dict:
    """Liefert saubere Standardwerte ohne fest codierte lokale Benutzerpfade."""
    return {
        "solver": "ASTAP",
        "astap_path": shutil.which("astap") or "",
        "ffmpeg_path": shutil.which("ffmpeg") or "ffmpeg",
        "api_key": "",
        "aperture_r": 6,
        "annulus_in": 10,
        "annulus_out": 15,
        "max_comp_stars": 5,
        "last_folder": "",
        "bav_observer": "",
    }


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Lädt gespeicherte Einstellungen und ergänzt fehlende Schlüssel mit Standardwerten."""
    config = get_default_config()
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                config.update(saved)
        except Exception:
            pass
    return config


def save_config(config: dict, path: Path = CONFIG_FILE) -> bool:
    """Speichert Einstellungen sicher im JSON-Format."""
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        return True
    except OSError:
        return False