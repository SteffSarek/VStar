from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QIcon
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config import get_resource_path, load_config, save_config
from core.astro_backend import AstroBackend
from core.exporters import export_csv
from core.tracking import micro_centroid
from gui.dialogs import BavExportDialog, ResultsSummaryDialog, SettingsDialog
from gui.plot_widget import AstroPlotWidget
from gui.workers import CatalogWorker, PhotometryWorker, PlateSolveWorker, VideoExportWorker


DARK_STYLESHEET = """
QMainWindow, QDialog, QWidget { background-color: #0d1321; color: #dce6f5; }
QScrollArea { background-color: #0d1321; border: none; }
QGroupBox {
    background-color: #131c2e; border: 1px solid #24334d; border-radius: 7px;
    margin-top: 12px; padding: 10px 8px 8px 8px; font-weight: bold; color: #8fa6c9;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; background-color: #0d1321; }
QLabel { background-color: transparent; color: #dce6f5; }
QPushButton {
    background-color: #1b2840; color: #e2ecfa; border: 1px solid #2d4063;
    border-radius: 6px; padding: 7px 10px; font-weight: bold;
}
QPushButton:hover { background-color: #253656; border-color: #3d5785; }
QPushButton[accent="primary"] { background-color: #2563eb; border-color: #3b82f6; color: #ffffff; }
QPushButton[accent="primary"]:hover { background-color: #1d4ed8; }
QPushButton[accent="green"] { background-color: #1d6f42; border-color: #278e55; color: #ffffff; }
QPushButton[accent="green"]:hover { background-color: #165934; }
QPushButton[accent="teal"] { background-color: #136878; border-color: #1b8699; color: #ffffff; }
QPushButton[accent="teal"]:hover { background-color: #0e525f; }
QPushButton[accent="amber"] { background-color: #9a5b1a; border-color: #b8732a; color: #ffffff; }
QPushButton[accent="amber"]:hover { background-color: #7d4914; }
QPushButton[accent="danger"] { background-color: #b91c1c; border-color: #dc2626; color: #ffffff; }
QPushButton[accent="danger"]:hover { background-color: #991b1b; }
QPushButton:disabled, QPushButton[accent]:disabled {
    background-color: #111928; color: #4a5b75; border-color: #1c283d;
}
QListWidget, QPlainTextEdit, QLineEdit, QSpinBox {
    background-color: #0a0f1a; color: #dce6f5; border: 1px solid #24334d; border-radius: 5px;
    padding: 3px;
}
QProgressBar {
    border: 1px solid #24334d; border-radius: 5px; text-align: center;
    background-color: #0a0f1a; color: #dce6f5; height: 18px;
}
QProgressBar::chunk { background-color: #2563eb; border-radius: 4px; }
QStatusBar { background-color: #0a0f1a; color: #8fa6c9; border-top: 1px solid #1e2c45; }
"""


class MainWindow(QMainWindow):
    """Hauptfenster des VStar Analyzer v3.0 (PyQt6 + Globales Sternmuster-Tracking)."""

    def __init__(self, logger, qt_log_handler):
        super().__init__()
        self.logger = logger
        self.qt_log_handler = qt_log_handler
        self.config = load_config()

        self.backend = AstroBackend(logger=self.logger)
        self._apply_config_to_backend()

        self.selection_mode: str | None = None  # 'target' | 'comp' | None
        self.show_known_vars = False
        self.active_worker = None
        self.last_stats = None

        self.setWindowTitle("VStar Analyzer v3.0 – Globales Tracking & Ensemble-Photometrie")
        self.resize(1380, 880)
        self.setStyleSheet(DARK_STYLESHEET)

        icon_path = get_resource_path("VStar.ico")
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._build_ui()
        self.qt_log_handler.emitter.log_signal.connect(self._append_log)
        self.logger.info("VStar Analyzer v3.0 (PyQt6) gestartet. Bereit zum Laden von FITS-Dateien.")

    def _apply_config_to_backend(self):
        self.backend.aperture_r = int(self.config.get("aperture_r", 6))
        self.backend.annulus_in = int(self.config.get("annulus_in", 10))
        self.backend.annulus_out = int(self.config.get("annulus_out", 15))

    def _set_btn_accent(self, btn: QPushButton, accent: str | None):
        btn.setProperty("accent", accent or "")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(main_splitter)

        # --- LINKE SIDEBAR (Scrollable) ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(380)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        sidebar = QWidget()
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setSpacing(8)

        # Einstellungen & Zurücksetzen nebeneinander
        top_row = QHBoxLayout()
        btn_settings = QPushButton("⚙ Einstellungen")
        btn_settings.clicked.connect(self.open_settings)
        self.btn_reset = QPushButton("↺ Zurücksetzen")
        self.btn_reset.clicked.connect(self.handle_reset_session)
        top_row.addWidget(btn_settings)
        top_row.addWidget(self.btn_reset)
        sb_layout.addLayout(top_row)

        # 1. Dateien
        grp_files = QGroupBox("1. FITS Daten")
        l_files = QVBoxLayout(grp_files)
        self.btn_load_file = QPushButton("Einzelne FITS laden")
        self.btn_load_file.clicked.connect(self.handle_load_fits)
        self.btn_load_folder = QPushButton("📂 Ordner (Serie) laden")
        self._set_btn_accent(self.btn_load_folder, "primary")
        self.btn_load_folder.clicked.connect(self.handle_load_folder)
        l_files.addWidget(self.btn_load_file)
        l_files.addWidget(self.btn_load_folder)
        sb_layout.addWidget(grp_files)

        # 2. Astrometrie
        grp_astro = QGroupBox("2. Astrometrie")
        l_astro = QVBoxLayout(grp_astro)
        self.btn_solve = QPushButton("Plate-Solve Referenzbild")
        self._set_btn_accent(self.btn_solve, "primary")
        self.btn_solve.setEnabled(False)
        self.btn_solve.clicked.connect(self.handle_solve)

        self.btn_find_vars = QPushButton("🔭 Bekannte Veränderliche (VSX)")
        self._set_btn_accent(self.btn_find_vars, "teal")
        self.btn_find_vars.setEnabled(False)
        self.btn_find_vars.clicked.connect(self.handle_find_variables)
        l_astro.addWidget(self.btn_solve)
        l_astro.addWidget(self.btn_find_vars)
        sb_layout.addWidget(grp_astro)

        # 3. Ziel & Vergleichsstern-Ensemble
        grp_stars = QGroupBox("3. Ziel && Vergleichssterne (Ensemble)")
        l_stars = QVBoxLayout(grp_stars)

        self.lbl_target = QLabel("Zielstern: –")
        self.lbl_target.setStyleSheet("color: #60a5fa; font-weight: bold;")
        l_stars.addWidget(self.lbl_target)

        self.btn_target = QPushButton("🎯 Zielstern im Bild wählen")
        self.btn_target.setEnabled(False)
        self.btn_target.clicked.connect(lambda: self.set_selection_mode("target"))
        l_stars.addWidget(self.btn_target)

        self.btn_add_comp = QPushButton("➕ Vergleichsstern manuell wählen")
        self.btn_add_comp.setEnabled(False)
        self.btn_add_comp.clicked.connect(lambda: self.set_selection_mode("comp"))
        l_stars.addWidget(self.btn_add_comp)

        self.btn_smart_comp = QPushButton("⚡ Auto-Ensemble (Gaia DR3)")
        self._set_btn_accent(self.btn_smart_comp, "primary")
        self.btn_smart_comp.setEnabled(False)
        self.btn_smart_comp.clicked.connect(self.handle_smart_ensemble)
        l_stars.addWidget(self.btn_smart_comp)

        self.list_comps = QListWidget()
        self.list_comps.setMaximumHeight(110)
        l_stars.addWidget(self.list_comps)

        comp_btns = QHBoxLayout()
        self.btn_rem_comp = QPushButton("Entfernen")
        self.btn_rem_comp.clicked.connect(self.handle_remove_comp)
        self.btn_clear_comps = QPushButton("Alle leeren")
        self.btn_clear_comps.clicked.connect(self.handle_clear_comps)
        comp_btns.addWidget(self.btn_rem_comp)
        comp_btns.addWidget(self.btn_clear_comps)
        l_stars.addLayout(comp_btns)
        sb_layout.addWidget(grp_stars)

        # 4. Serien-Photometrie
        grp_run = QGroupBox("4. Photometrie (Globales Tracking)")
        l_run = QVBoxLayout(grp_run)
        self.btn_analyze = QPushButton("▶ Serien-Photometrie starten")
        self._set_btn_accent(self.btn_analyze, "green")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.handle_batch_analyze)
        l_run.addWidget(self.btn_analyze)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        l_run.addWidget(self.progress_bar)

        self.btn_toggle_view = QPushButton("👁 Zwischen Bild && Lichtkurve wechseln")
        self.btn_toggle_view.setEnabled(False)
        self.btn_toggle_view.clicked.connect(self.handle_toggle_view)
        l_run.addWidget(self.btn_toggle_view)
        sb_layout.addWidget(grp_run)

        # 5. Exporte
        grp_exp = QGroupBox("5. Exporte")
        l_exp = QVBoxLayout(grp_exp)
        self.btn_export_csv = QPushButton("Als CSV speichern")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.clicked.connect(self.handle_export_csv)

        self.btn_export_png = QPushButton("Graph als PNG speichern")
        self.btn_export_png.setEnabled(False)
        self.btn_export_png.clicked.connect(self.handle_export_png)

        self.btn_export_vid = QPushButton("🎬 Animiertes Video (24 fps)")
        self._set_btn_accent(self.btn_export_vid, "amber")
        self.btn_export_vid.setEnabled(False)
        self.btn_export_vid.clicked.connect(self.handle_export_video)

        self.btn_export_bav = QPushButton("BAV Export (Format C && Blatt)")
        self._set_btn_accent(self.btn_export_bav, "primary")
        self.btn_export_bav.setEnabled(False)
        self.btn_export_bav.clicked.connect(self.handle_export_bav)

        for b in (self.btn_export_csv, self.btn_export_png, self.btn_export_vid, self.btn_export_bav):
            l_exp.addWidget(b)
        sb_layout.addWidget(grp_exp)
        sb_layout.addStretch()

        scroll.setWidget(sidebar)
        main_splitter.addWidget(scroll)

        # --- RECHTER BEREICH (Plot oben + Live-Logfenster unten) ---
        right_splitter = QSplitter(Qt.Orientation.Vertical)

        self.plot_widget = AstroPlotWidget()
        self.plot_widget.canvas_clicked.connect(self._on_canvas_click)
        right_splitter.addWidget(self.plot_widget)

        log_container = QWidget()
        log_layout = QVBoxLayout(log_container)
        log_layout.setContentsMargins(0, 4, 0, 0)
        log_header = QHBoxLayout()
        log_header.addWidget(QLabel("Live-Log"))
        log_header.addStretch()
        btn_copy_log = QPushButton("Log kopieren")
        btn_copy_log.clicked.connect(lambda: QApplication.clipboard().setText(self.log_view.toPlainText()))
        btn_clear_log = QPushButton("Leeren")
        btn_clear_log.clicked.connect(lambda: self.log_view.clear())
        log_header.addWidget(btn_copy_log)
        log_header.addWidget(btn_clear_log)
        log_layout.addLayout(log_header)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.log_view)
        right_splitter.addWidget(log_container)

        right_splitter.setStretchFactor(0, 4)
        right_splitter.setStretchFactor(1, 1)

        main_splitter.addWidget(right_splitter)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)

        self.statusBar().showMessage("Bereit.")

    # ------------------------------------------------------------------
    # Logging & UI-Zustände
    # ------------------------------------------------------------------
    def _append_log(self, msg: str):
        self.log_view.appendPlainText(msg)
        sb = self.log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _refresh_comp_list(self):
        self.list_comps.clear()
        for idx, c in enumerate(self.backend.comp_stars, start=1):
            mag_str = f" ({c['mag']} mag)" if c["mag"] != "na" else ""
            self.list_comps.addItem(f"C{idx}: {c['name']}{mag_str}")
        self._update_button_states()

    def _update_button_states(self):
        busy = self.active_worker is not None and self.active_worker.isRunning()
        has_img = self.backend.current_image_data is not None
        has_wcs = self.backend.wcs is not None and self.backend.wcs.has_celestial
        has_target = self.backend.target_star_initial is not None
        has_comps = len(self.backend.comp_stars) > 0
        has_results = len(self.backend.results_time_raw) > 0

        self.btn_reset.setEnabled(not busy)
        self.btn_load_file.setEnabled(not busy)
        self.btn_load_folder.setEnabled(not busy)
        self.btn_solve.setEnabled(has_img and (not busy or isinstance(self.active_worker, PlateSolveWorker)))
        self.btn_find_vars.setEnabled(has_wcs and not busy)
        self.btn_target.setEnabled(has_img and not busy)
        self.btn_add_comp.setEnabled(has_img and not busy)
        self.btn_smart_comp.setEnabled(has_wcs and has_target and not busy)
        self.btn_rem_comp.setEnabled(has_comps and not busy)
        self.btn_clear_comps.setEnabled(has_comps and not busy)
        self.btn_analyze.setEnabled((has_target and has_comps and not busy) or isinstance(self.active_worker, PhotometryWorker))
        self.btn_toggle_view.setEnabled(has_img and has_results and not busy)

        self.btn_export_csv.setEnabled(has_results and not busy)
        self.btn_export_png.setEnabled(has_results and not busy)
        self.btn_export_bav.setEnabled(has_results and not busy)
        self.btn_export_vid.setEnabled((has_results and not busy) or isinstance(self.active_worker, VideoExportWorker))

    def _redraw_fits(self):
        fname = Path(self.backend.current_filepath).name if self.backend.current_filepath else "Kein Bild"
        self.plot_widget.show_fits_image(
            data=self.backend.current_image_data,
            target_pos=self.backend.target_star_initial,
            comp_stars=self.backend.comp_stars,
            known_variables=self.backend.known_variables,
            show_known_vars=self.show_known_vars,
            aperture_r=self.backend.aperture_r,
            title=f"Referenzbild: {fname} ({len(self.backend.file_list)} Bilder)",
        )

    # ------------------------------------------------------------------
    # Aktionen: Einstellungen & Laden
    # ------------------------------------------------------------------
    def open_settings(self):
        dlg = SettingsDialog(self.config, self)
        if dlg.exec():
            self.config = dlg.get_config()
            save_config(self.config)
            self._apply_config_to_backend()
            self.logger.info("Einstellungen gespeichert und übernommen.")
            if self.backend.current_image_data is not None and not self.plot_widget.is_lightcurve_showing:
                self._redraw_fits()

    def handle_reset_session(self):
        if self.active_worker is not None and self.active_worker.isRunning():
            return
        self.backend.reset()
        self.selection_mode = None
        self.show_known_vars = False
        self.last_stats = None
        self.btn_find_vars.setText("🔭 Bekannte Veränderliche (VSX)")
        self.lbl_target.setText("Zielstern: –")
        self.progress_bar.setValue(0)
        self._refresh_comp_list()
        self.plot_widget.show_fits_image(None)
        self.statusBar().showMessage("Zurückgesetzt. Bereit für neue FITS-Daten.")

    def handle_load_fits(self):
        start_dir = self.config.get("last_folder", "")
        filepath, _ = QFileDialog.getOpenFileName(
            self, "FITS Datei wählen", start_dir, "FITS Dateien (*.fit *.fits *.fts)"
        )
        if filepath:
            self.config["last_folder"] = str(Path(filepath).parent)
            save_config(self.config)
            self.backend.file_list = [filepath]
            self._after_load(*self.backend.load_fits_file(filepath))

    def handle_load_folder(self):
        start_dir = self.config.get("last_folder", "")
        folder = QFileDialog.getExistingDirectory(self, "Ordner mit FITS-Serie wählen", start_dir)
        if folder:
            self.config["last_folder"] = folder
            save_config(self.config)
            self._after_load(*self.backend.load_folder(folder))

    def _after_load(self, success: bool, message: str):
        if not success:
            QMessageBox.critical(self, "Fehler beim Laden", message)
            return
        self.selection_mode = None
        self.show_known_vars = False
        self.btn_find_vars.setText("🔭 Bekannte Veränderliche (VSX)")
        self.lbl_target.setText("Zielstern: –")
        self.progress_bar.setValue(0)
        self._refresh_comp_list()
        self._redraw_fits()
        wcs_txt = "WCS vorhanden" if (self.backend.wcs and self.backend.wcs.has_celestial) else "Kein WCS – bitte Plate-Solve starten"
        self.statusBar().showMessage(f"Geladen: {len(self.backend.file_list)} Dateien | {wcs_txt}")

    # ------------------------------------------------------------------
    # Aktionen: Astrometrie & Kataloge
    # ------------------------------------------------------------------
    def handle_solve(self):
        if isinstance(self.active_worker, PlateSolveWorker) and self.active_worker.isRunning():
            self.active_worker.request_cancel()
            self.btn_solve.setEnabled(False)
            self.btn_solve.setText("Stoppe...")
            return

        solver = self.config.get("solver", "ASTAP")
        worker = PlateSolveWorker(
            self.backend, solver, self.config.get("astap_path", ""), self.config.get("api_key", "")
        )
        worker.status_signal.connect(self.statusBar().showMessage)
        worker.frame_changed_signal.connect(self._redraw_fits)
        worker.finished_signal.connect(self._on_solve_finished)
        self.active_worker = worker
        self.btn_solve.setText("⏹ Abbrechen (Plate-Solve)")
        self._set_btn_accent(self.btn_solve, "danger")
        self._update_button_states()
        worker.start()

    def _on_solve_finished(self, success: bool, msg: str, solver_used: str):
        self.active_worker = None
        self.btn_solve.setText("Plate-Solve Referenzbild")
        self._set_btn_accent(self.btn_solve, "primary")
        self._update_button_states()
        if success:
            self.statusBar().showMessage(f"Plate-Solving erfolgreich ({solver_used})!")
        else:
            self.statusBar().showMessage(f"Plate-Solving: {msg}")
            if solver_used != "Abbruch":
                QMessageBox.warning(self, "Plate-Solving", msg)

    def handle_find_variables(self):
        if self.show_known_vars:
            self.show_known_vars = False
            self.btn_find_vars.setText("🔭 Bekannte Veränderliche (VSX)")
            self._redraw_fits()
            return

        self.statusBar().showMessage("Frage AAVSO VSX Katalog ab...")
        worker = CatalogWorker(self.backend.find_all_variables)
        worker.finished_signal.connect(self._on_vars_found)
        worker.error_signal.connect(self._on_catalog_error)
        self.active_worker = worker
        self._update_button_states()
        worker.start()

    def _on_vars_found(self, result):
        self.active_worker = None
        success, msg, _ = result
        if success:
            self.show_known_vars = True
            self.btn_find_vars.setText("🔭 Veränderliche ausblenden")
            self._redraw_fits()
        else:
            QMessageBox.information(self, "VSX Suche", msg)
        self.statusBar().showMessage(msg)
        self._update_button_states()

    def handle_smart_ensemble(self):
        if not self.backend.target_star_initial:
            return
        tx, ty = self.backend.target_star_initial
        max_stars = int(self.config.get("max_comp_stars", 5))
        self.statusBar().showMessage(f"Suche bis zu {max_stars} stabile Vergleichssterne in Gaia DR3...")
        worker = CatalogWorker(self.backend.find_smart_comparison_stars, tx, ty, max_stars=max_stars)
        worker.finished_signal.connect(self._on_smart_ensemble_done)
        worker.error_signal.connect(self._on_catalog_error)
        self.active_worker = worker
        self._update_button_states()
        worker.start()

    def _on_smart_ensemble_done(self, result):
        self.active_worker = None
        success, stars, msg = result
        if success and stars:
            self.backend.clear_comp_stars()
            for s in stars:
                self.backend.add_comp_star(s["pos"], s["name"], s["mag"])
            self._refresh_comp_list()
            self._redraw_fits()
        else:
            QMessageBox.warning(self, "Auto-Ensemble", msg)
        self.statusBar().showMessage(msg)
        self._update_button_states()

    def _on_catalog_error(self, err: str):
        self.active_worker = None
        self._update_button_states()
        QMessageBox.warning(self, "Katalog-Fehler", err)

    # ------------------------------------------------------------------
    # Stern-Auswahl im Bild
    # ------------------------------------------------------------------
    def set_selection_mode(self, mode: str):
        self.selection_mode = mode
        if self.plot_widget.is_lightcurve_showing:
            self._redraw_fits()
        if mode == "target":
            self.statusBar().showMessage("Klicke im Bild auf den Zielstern...")
        elif mode == "comp":
            self.statusBar().showMessage("Klicke im Bild auf einen Vergleichsstern (mehrere möglich!)...")

    def _on_canvas_click(self, x: float, y: float):
        if self.backend.current_image_data is None or self.plot_widget.is_lightcurve_showing:
            return
        if self.active_worker is not None and self.active_worker.isRunning():
            return

        # Magnet für eingeblendete VSX-Veränderliche
        if self.show_known_vars and self.backend.known_variables:
            for vx, vy, vname, vtype in self.backend.known_variables:
                if (x - vx) ** 2 + (y - vy) ** 2 < 225:
                    self.backend.target_star_initial = (vx, vy)
                    self.backend.target_star_name = vname
                    self.lbl_target.setText(f"Zielstern: {vname} ({vtype})")
                    self.logger.info(f"Zielstern aus VSX gewählt: {vname} bei X={vx:.1f}, Y={vy:.1f}")
                    self.selection_mode = None
                    self._redraw_fits()
                    self._update_button_states()
                    return

        if self.selection_mode is None:
            return

        snapped, ok = micro_centroid(self.backend.current_image_data, (x, y), box=16)
        pos = snapped if ok else (x, y)

        if self.selection_mode == "target":
            self.backend.target_star_initial = pos
            self.backend.target_star_name = f"Stern ({pos[0]:.0f},{pos[1]:.0f})"
            self.lbl_target.setText(f"Zielstern: {self.backend.target_star_name}")
            self.logger.info(f"Zielstern markiert: X={pos[0]:.1f}, Y={pos[1]:.1f}")
            self.selection_mode = None
            self._redraw_fits()
            self._update_button_states()
            if self.backend.wcs and self.backend.wcs.has_celestial:
                self._identify_clicked_star(pos, is_target=True)
        elif self.selection_mode == "comp":
            self.backend.add_comp_star(pos, name=f"Manuell ({pos[0]:.0f},{pos[1]:.0f})", mag="na")
            self._refresh_comp_list()
            self._redraw_fits()
            self.selection_mode = None

    def _identify_clicked_star(self, pos: tuple[float, float], is_target: bool):
        worker = CatalogWorker(self.backend.identify_star, pos[0], pos[1])
        worker.finished_signal.connect(lambda res: self._on_star_identified(res, is_target))
        worker.error_signal.connect(lambda _e: setattr(self, "active_worker", None))
        self.active_worker = worker
        worker.start()

    def _on_star_identified(self, res, is_target: bool):
        self.active_worker = None
        coords, simbad_txt = res
        clean_name = simbad_txt.split(" (")[0].strip()
        if is_target and "Kein bekannter" not in simbad_txt and "Fehler" not in simbad_txt:
            self.backend.target_star_name = clean_name
            self.lbl_target.setText(f"Zielstern: {clean_name}")
        self.logger.info(f"SIMBAD Identifikation ({coords}): {simbad_txt}")
        self._update_button_states()

    def handle_remove_comp(self):
        row = self.list_comps.currentRow()
        if row >= 0:
            self.backend.remove_comp_star(row)
            self._refresh_comp_list()
            self._redraw_fits()

    def handle_clear_comps(self):
        self.backend.clear_comp_stars()
        self._refresh_comp_list()
        self._redraw_fits()

    # ------------------------------------------------------------------
    # Serien-Photometrie
    # ------------------------------------------------------------------
    def handle_batch_analyze(self):
        if isinstance(self.active_worker, PhotometryWorker) and self.active_worker.isRunning():
            self.active_worker.request_cancel()
            self.btn_analyze.setEnabled(False)
            self.btn_analyze.setText("Stoppe...")
            return

        self.progress_bar.setValue(0)
        worker = PhotometryWorker(self.backend)
        worker.progress_signal.connect(self._on_photometry_progress)
        worker.preview_signal.connect(self._on_photometry_preview)
        worker.finished_signal.connect(self._on_photometry_finished)
        worker.error_signal.connect(self._on_photometry_error)
        self.active_worker = worker

        self.btn_analyze.setText("⏹ Abbrechen")
        self._set_btn_accent(self.btn_analyze, "danger")
        self._update_button_states()
        worker.start()

    def _on_photometry_progress(self, current: int, total: int):
        pct = int((current / max(1, total)) * 100)
        self.progress_bar.setValue(pct)
        self.statusBar().showMessage(f"Globales Tracking & Photometrie: Bild {current}/{total} ({pct}%)...")

    def _on_photometry_preview(self, filepath: str):
        self.plot_widget.show_live_preview(
            filepath,
            self.backend.target_star_current,
            self.backend.comp_stars_current,
            self.backend.aperture_r,
        )

    def _on_photometry_finished(self, stat_ok: bool, stats, valid_count: int, total_count: int):
        self.active_worker = None
        self.btn_analyze.setText("▶ Serien-Photometrie starten")
        self._set_btn_accent(self.btn_analyze, "green")
        self.progress_bar.setValue(100)
        self.last_stats = stats if stat_ok else None
        self._update_button_states()

        if stat_ok and valid_count > 0:
            self.logger.info(
                f"Photometrie fertig! Ausbeute: {valid_count}/{total_count} | "
                f"Amplitude: {stats['amplitude']:.3f} mag | Periode: {stats['period']}"
            )
            self.plot_widget.show_lightcurve(
                self.backend.plot_times,
                self.backend.results_delta_mag,
                self.backend.base_jd,
                self.backend.target_star_name,
                len(self.backend.comp_stars),
            )
            self.statusBar().showMessage(f"Fertig! {valid_count}/{total_count} Bilder erfolgreich ausgewertet.")
            ResultsSummaryDialog(stats, valid_count, total_count, len(self.backend.comp_stars), self).exec()
        else:
            self.statusBar().showMessage("Photometrie beendet – zu wenige gültige Messpunkte.")
            QMessageBox.warning(self, "Auswertung", f"Keine vollständige Lichtkurve möglich:\n{stats}")

    def _on_photometry_error(self, err: str):
        self.active_worker = None
        self.btn_analyze.setText("▶ Serien-Photometrie starten")
        self._set_btn_accent(self.btn_analyze, "green")
        self._update_button_states()
        QMessageBox.critical(self, "Photometrie Fehler", err)

    def handle_toggle_view(self):
        if self.plot_widget.is_lightcurve_showing:
            self._redraw_fits()
        elif self.backend.plot_times:
            self.plot_widget.show_lightcurve(
                self.backend.plot_times,
                self.backend.results_delta_mag,
                self.backend.base_jd,
                self.backend.target_star_name,
                len(self.backend.comp_stars),
            )

    # ------------------------------------------------------------------
    # Exporte (CSV, PNG, BAV, 24-fps Video)
    # ------------------------------------------------------------------
    def handle_export_csv(self):
        filepath, _ = QFileDialog.getSaveFileName(self, "CSV speichern", "lichtkurve.csv", "CSV Dateien (*.csv)")
        if filepath:
            ok, msg = export_csv(self.backend, filepath)
            if ok:
                self.statusBar().showMessage(f"Gespeichert: {Path(filepath).name}")
            else:
                QMessageBox.critical(self, "CSV Fehler", msg)

    def handle_export_png(self):
        filepath, _ = QFileDialog.getSaveFileName(self, "Graph als PNG speichern", "lichtkurve.png", "PNG Bild (*.png)")
        if filepath:
            try:
                self.plot_widget.save_current_figure(filepath)
                self.logger.info(f"Graph als PNG gespeichert: {Path(filepath).name}")
                self.statusBar().showMessage(f"PNG gespeichert: {Path(filepath).name}")
            except Exception as e:
                QMessageBox.critical(self, "PNG Fehler", str(e))

    def handle_export_bav(self):
        dlg = BavExportDialog(self.backend, self.config, self)
        if dlg.exec():
            save_config(self.config)

    def handle_export_video(self):
        if isinstance(self.active_worker, VideoExportWorker) and self.active_worker.isRunning():
            self.active_worker.request_cancel()
            self.btn_export_vid.setEnabled(False)
            self.btn_export_vid.setText("Stoppe Video...")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Animiertes Video speichern", "vstar_timelapse_24fps.mp4", "MP4 Video (*.mp4)"
        )
        if not filepath:
            return

        self.progress_bar.setValue(0)
        worker = VideoExportWorker(
            self.backend, filepath, ffmpeg_path=self.config.get("ffmpeg_path", "ffmpeg"), fps=24
        )
        worker.progress_signal.connect(self._on_video_progress)
        worker.finished_signal.connect(self._on_video_finished)
        self.active_worker = worker

        self.btn_export_vid.setText("⏹ Video abbrechen")
        self._set_btn_accent(self.btn_export_vid, "danger")
        self._update_button_states()
        worker.start()

    def _on_video_progress(self, pct: int):
        self.progress_bar.setValue(pct)
        self.statusBar().showMessage(f"Rendere synchronisiertes 24-fps Video: {pct}%...")

    def _on_video_finished(self, success: bool, msg: str, filepath: str):
        self.active_worker = None
        self.btn_export_vid.setText("🎬 Animiertes Video (24 fps)")
        self._set_btn_accent(self.btn_export_vid, "amber")
        self._update_button_states()
        if success:
            self.progress_bar.setValue(100)
            self.statusBar().showMessage(f"Video gespeichert: {Path(filepath).name}")
            QMessageBox.information(self, "Video fertig", f"Das 24-fps Timelapse wurde gespeichert:\n{filepath}")
        else:
            self.statusBar().showMessage("Video-Export beendet.")
            QMessageBox.warning(self, "Video-Export", msg)

    def closeEvent(self, event):
        if self.active_worker is not None and self.active_worker.isRunning():
            if hasattr(self.active_worker, "request_cancel"):
                self.active_worker.request_cancel()
            self.active_worker.wait(2000)
        event.accept()