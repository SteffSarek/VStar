import logging
from PyQt6.QtCore import QThread, pyqtSignal

from core.exporters import export_animated_timelapse

logger = logging.getLogger("VStarAnalyzer")


class PlateSolveWorker(QThread):
    """Führt Plate-Solving im Hintergrund aus (inkl. automatischem Fallback & Bildwechsel)."""
    status_signal = pyqtSignal(str)
    frame_changed_signal = pyqtSignal()
    finished_signal = pyqtSignal(bool, str, str)  # (success, message, solver_used)

    def __init__(self, backend, solver_type: str, astap_path: str, api_key: str):
        super().__init__()
        self.backend = backend
        self.solver_type = solver_type
        self.astap_path = astap_path
        self.api_key = api_key
        self._cancelled = False

    def request_cancel(self):
        self._cancelled = True

    def run(self):
        max_attempts = min(5, len(self.backend.file_list))
        if max_attempts == 0:
            self.finished_signal.emit(False, "Keine Bilder geladen.", self.solver_type)
            return

        for i in range(max_attempts):
            if self._cancelled:
                self.finished_signal.emit(False, "Vom Benutzer abgebrochen.", "Abbruch")
                return

            if i > 0:
                filepath = self.backend.file_list[i]
                logger.info(f"Wechsle zu Bild {i + 1} als neues Referenzbild für Plate-Solving...")
                self.status_signal.emit(f"Löse Bild {i + 1} mit {self.solver_type}...")
                self.backend.load_fits_file(filepath)
                self.frame_changed_signal.emit()
            else:
                self.status_signal.emit(f"Löse Referenzbild mit {self.solver_type}...")

            success, message = self.backend.run_plate_solve(
                solver_type=self.solver_type,
                astap_path=self.astap_path,
                api_key=self.api_key,
            )

            if self._cancelled:
                self.finished_signal.emit(False, "Vom Benutzer abgebrochen.", "Abbruch")
                return

            solver_used = self.solver_type
            if not success and self.solver_type == "ASTAP" and self.api_key:
                logger.warning(f"ASTAP gescheitert ({message}). Starte Fallback auf Astrometry.net...")
                self.status_signal.emit(f"Bild {i + 1}: Fallback auf Astrometry.net...")
                success, message = self.backend.run_plate_solve(
                    solver_type="Astrometry.net",
                    astap_path=self.astap_path,
                    api_key=self.api_key,
                )
                solver_used = "Astrometry.net"

            if self._cancelled:
                self.finished_signal.emit(False, "Vom Benutzer abgebrochen.", "Abbruch")
                return

            if success:
                self.finished_signal.emit(True, f"Bild {i + 1} erfolgreich gelöst!", solver_used)
                return
            logger.warning(f"Plate-Solve Bild {i + 1} fehlgeschlagen: {message}")

        self.finished_signal.emit(
            False,
            f"Plate-Solving für die ersten {max_attempts} Bilder fehlgeschlagen.",
            self.solver_type,
        )


class CatalogWorker(QThread):
    """Universeller Hintergrund-Thread für Online-Abfragen (SIMBAD, VSX, Gaia DR3)."""
    finished_signal = pyqtSignal(object)
    error_signal = pyqtSignal(str)

    def __init__(self, task_fn, *args, **kwargs):
        super().__init__()
        self.task_fn = task_fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.task_fn(*self.args, **self.kwargs)
            self.finished_signal.emit(result)
        except Exception as e:
            logger.exception("Fehler im Katalog-Worker")
            self.error_signal.emit(str(e))


class PhotometryWorker(QThread):
    """Führt das globale Sternmuster-Tracking und die Ensemble-Photometrie über alle FITS aus."""
    progress_signal = pyqtSignal(int, int)            # (aktuell, gesamt)
    preview_signal = pyqtSignal(str)                  # filepath für Live-Vorschau
    finished_signal = pyqtSignal(bool, object, int, int)  # (stat_ok, stats, valid, total)
    error_signal = pyqtSignal(str)

    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self._cancelled = False

    def request_cancel(self):
        self._cancelled = True
        logger.info("Abbruch der Serien-Photometrie angefordert...")

    def run(self):
        try:
            total = len(self.backend.file_list)
            logger.info(
                f"Starte Serien-Photometrie: {total} Bilder | "
                f"Ensemble: {len(self.backend.comp_stars)} Vergleichsstern(e) | "
                f"Globales Sternmuster-Tracking (astroalign)"
            )

            ref_count = self.backend.prepare_batch_tracking()
            if ref_count < 4:
                self.error_signal.emit(
                    f"Nur {ref_count} Sterne im Referenzbild erkannt. "
                    "Für das globale Sternmuster-Tracking werden mindestens 4 Sterne benötigt."
                )
                return

            valid_raw = 0
            for idx, filepath in enumerate(self.backend.file_list):
                if self._cancelled:
                    logger.warning(f"Photometrie nach {idx}/{total} Bildern vom Benutzer abgebrochen.")
                    break

                is_valid, _, _ = self.backend.analyze_single_file(filepath, fallback_index=idx)
                if is_valid:
                    valid_raw += 1

                if idx % 3 == 0 or idx == total - 1:
                    self.progress_signal.emit(idx + 1, total)

                if idx % 15 == 0 or idx == total - 1:
                    self.preview_signal.emit(filepath)

            logger.info(f"Roh-Messung beendet: {valid_raw}/{total} Bilder erfolgreich ausgerichtet & vermessen.")
            logger.info("Berechne HJD-Korrektur, 3-Sigma-Ausreißer-Clipping und Lomb-Scargle-Periode...")

            stat_ok, stats = self.backend.recalculate_from_tracking_data()
            final_valid = len(self.backend.results_time_raw)
            self.finished_signal.emit(stat_ok, stats, final_valid, total)

        except Exception as e:
            logger.exception("Kritischer Fehler in der Serien-Photometrie")
            self.error_signal.emit(str(e))


class VideoExportWorker(QThread):
    """Rendert das 24-fps synchronisierte Timelapse-Video im Hintergrund."""
    progress_signal = pyqtSignal(int)              # 0..100 %
    finished_signal = pyqtSignal(bool, str, str)   # (success, message, output_path)

    def __init__(self, backend, output_mp4: str, ffmpeg_path: str = "ffmpeg", fps: int = 24):
        super().__init__()
        self.backend = backend
        self.output_mp4 = output_mp4
        self.ffmpeg_path = ffmpeg_path
        self.fps = fps
        self._cancelled = False

    def request_cancel(self):
        self._cancelled = True

    def run(self):
        success, msg = export_animated_timelapse(
            backend=self.backend,
            output_mp4=self.output_mp4,
            ffmpeg_path=self.ffmpeg_path,
            fps=self.fps,
            progress_callback=lambda frac: self.progress_signal.emit(int(frac * 100)),
            cancel_check=lambda: self._cancelled,
        )
        self.finished_signal.emit(success, msg, self.output_mp4)