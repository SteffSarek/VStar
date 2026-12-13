import logging
from pathlib import Path
from PyQt6.QtCore import QObject, pyqtSignal


class QtLogEmitter(QObject):
    """Sendet Log-Nachrichten thread-sicher an die PyQt6-Oberfläche."""
    log_signal = pyqtSignal(str)


class QtLogHandler(logging.Handler):
    """Leitet Python-Log-Einträge an das PyQt6-Signal weiter."""
    def __init__(self):
        super().__init__()
        self.emitter = QtLogEmitter()

    def emit(self, record):
        try:
            msg = self.format(record)
            self.emitter.log_signal.emit(msg)
        except Exception:
            self.handleError(record)


def setup_logger(name: str = "VStarAnalyzer", log_file: str = "vstar_analyzer.log"):
    """
    Richtet das Logging ein (Datei, Konsole und thread-sicheres GUI-Signal).
    Gibt das Tuple (logger, qt_handler) zurück.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Bestehende Handler entfernen, um doppelte Ausgaben zu vermeiden
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )

    # 1. Datei-Handler (überschreibt alte Logs beim Neustart für saubere Fehlersuche)
    try:
        log_path = Path(log_file)
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as e:
        print(f"Warnung: Konnte Log-Datei nicht erstellen: {e}")

    # 2. Konsolen-Handler (Ausgabe im Terminal)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 3. GUI-Handler (thread-sicher über PyQt6-Signale)
    qt_handler = QtLogHandler()
    qt_handler.setLevel(logging.INFO)
    qt_handler.setFormatter(formatter)
    logger.addHandler(qt_handler)

    return logger, qt_handler