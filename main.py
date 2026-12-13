import sys
from pathlib import Path
from PyQt6.QtWidgets import QApplication

# Sicherstellen, dass lokale Pakete unabhängig vom Startverzeichnis gefunden werden
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import get_app_dir
from utils.logger import setup_logger
from gui.main_window import MainWindow


def main():
    logger, qt_handler = setup_logger(
        name="VStarAnalyzer",
        log_file=str(get_app_dir() / "vstar_analyzer.log"),
    )

    # Unbehandelte Ausnahmen sicher protokollieren
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.critical(
            "Unbehandelter Programmfehler!",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

    sys.excepthook = handle_exception

    app = QApplication(sys.argv)
    app.setApplicationName("VStar Analyzer")
    app.setStyle("Fusion")

    window = MainWindow(logger=logger, qt_log_handler=qt_handler)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()