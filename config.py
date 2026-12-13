import json
import shutil
from pathlib import Path

CONFIG_FILE = Path("vstar_config.json")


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