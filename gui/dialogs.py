from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
)

from core.exporters import (
    export_bav_format_c,
    export_bav_lightcurve_png,
    export_bav_report,
)


class SettingsDialog(QDialog):
    """Konfigurationsdialog für Solver, FFmpeg, Photometrie-Radien und Ensemble-Größe."""

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.config = dict(config)
        self.setWindowTitle("Einstellungen – VStar Analyzer v3.0")
        self.setMinimumWidth(560)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # --- Astrometrie & Externe Tools ---
        grp_tools = QGroupBox("Astrometrie & Externe Tools")
        form_tools = QFormLayout(grp_tools)

        solver_row = QHBoxLayout()
        self.rb_astap = QRadioButton("ASTAP (Lokal, schnell)")
        self.rb_astrometry = QRadioButton("Astrometry.net (Online)")
        if self.config.get("solver", "ASTAP") == "ASTAP":
            self.rb_astap.setChecked(True)
        else:
            self.rb_astrometry.setChecked(True)
        solver_row.addWidget(self.rb_astap)
        solver_row.addWidget(self.rb_astrometry)
        solver_row.addStretch()
        form_tools.addRow("Bevorzugter Solver:", solver_row)

        self.edit_astap = QLineEdit(self.config.get("astap_path", ""))
        btn_astap = QPushButton("Suchen...")
        btn_astap.clicked.connect(lambda: self._browse_exe(self.edit_astap, "ASTAP wählen"))
        row_astap = QHBoxLayout()
        row_astap.addWidget(self.edit_astap)
        row_astap.addWidget(btn_astap)
        form_tools.addRow("ASTAP Pfad:", row_astap)

        self.edit_api = QLineEdit(self.config.get("api_key", ""))
        self.edit_api.setEchoMode(QLineEdit.EchoMode.Password)
        form_tools.addRow("Astrometry.net API-Key:", self.edit_api)

        self.edit_ffmpeg = QLineEdit(self.config.get("ffmpeg_path", "ffmpeg"))
        btn_ffmpeg = QPushButton("Suchen...")
        btn_ffmpeg.clicked.connect(lambda: self._browse_exe(self.edit_ffmpeg, "FFmpeg wählen"))
        row_ffmpeg = QHBoxLayout()
        row_ffmpeg.addWidget(self.edit_ffmpeg)
        row_ffmpeg.addWidget(btn_ffmpeg)
        form_tools.addRow("FFmpeg Pfad (für Video):", row_ffmpeg)

        layout.addWidget(grp_tools)

        # --- Photometrie & Ensemble ---
        grp_phot = QGroupBox("Photometrie & Vergleichsstern-Ensemble")
        form_phot = QFormLayout(grp_phot)

        self.spin_ap = QSpinBox()
        self.spin_ap.setRange(2, 40)
        self.spin_ap.setValue(int(self.config.get("aperture_r", 6)))

        self.spin_in = QSpinBox()
        self.spin_in.setRange(4, 60)
        self.spin_in.setValue(int(self.config.get("annulus_in", 10)))

        self.spin_out = QSpinBox()
        self.spin_out.setRange(6, 80)
        self.spin_out.setValue(int(self.config.get("annulus_out", 15)))

        btn_reset = QPushButton("↺ Standard")
        btn_reset.clicked.connect(self._reset_radii)

        rad_row = QHBoxLayout()
        rad_row.addWidget(QLabel("Apertur:"))
        rad_row.addWidget(self.spin_ap)
        rad_row.addWidget(QLabel("Innen:"))
        rad_row.addWidget(self.spin_in)
        rad_row.addWidget(QLabel("Außen:"))
        rad_row.addWidget(self.spin_out)
        rad_row.addWidget(btn_reset)
        form_phot.addRow("Radien (Pixel):", rad_row)

        self.spin_max_comp = QSpinBox()
        self.spin_max_comp.setRange(1, 10)
        self.spin_max_comp.setValue(int(self.config.get("max_comp_stars", 5)))
        form_phot.addRow("Max. Auto-Vergleichssterne:", self.spin_max_comp)

        layout.addWidget(grp_phot)

        # --- Buttons ---
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton("Abbrechen")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Speichern")
        btn_save.setDefault(True)
        btn_save.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        layout.addLayout(btn_row)

    def _browse_exe(self, target_edit: QLineEdit, title: str):
        path, _ = QFileDialog.getOpenFileName(self, title, "", "Ausführbare Dateien (*.exe *);;Alle Dateien (*)")
        if path:
            target_edit.setText(path)

    def _reset_radii(self):
        self.spin_ap.setValue(6)
        self.spin_in.setValue(10)
        self.spin_out.setValue(15)

    def _validate_and_accept(self):
        ap = self.spin_ap.value()
        r_in = self.spin_in.value()
        r_out = self.spin_out.value()
        if not (ap < r_in < r_out):
            QMessageBox.warning(
                self,
                "Ungültige Radien",
                "Es muss gelten: Apertur < Annulus Innen < Annulus Außen!",
            )
            return
        self.config["solver"] = "ASTAP" if self.rb_astap.isChecked() else "Astrometry.net"
        self.config["astap_path"] = self.edit_astap.text().strip()
        self.config["api_key"] = self.edit_api.text().strip()
        self.config["ffmpeg_path"] = self.edit_ffmpeg.text().strip() or "ffmpeg"
        self.config["aperture_r"] = ap
        self.config["annulus_in"] = r_in
        self.config["annulus_out"] = r_out
        self.config["max_comp_stars"] = self.spin_max_comp.value()
        self.accept()

    def get_config(self) -> dict:
        return self.config


class BavExportDialog(QDialog):
    """Dialog für BAV-Export (Format C / Report + DIN A5 Lichtkurvenblatt)."""

    def __init__(self, backend, config: dict, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.config = config
        self.setWindowTitle("BAV Export Einstellungen")
        self.setMinimumWidth(460)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.edit_const = QLineEdit("UMa")
        self.edit_var = QLineEdit(self.backend.target_star_name)
        self.edit_obs = QLineEdit(self.config.get("bav_observer", ""))
        self.edit_filter = QLineEdit("CV")
        self.edit_comp_name = QLineEdit(self.backend.comp_star_name)
        self.edit_comp_mag = QLineEdit(self.backend.comp_star_mag)

        form.addRow("Sternbild (3 Buchstaben, z. B. UMa):", self.edit_const)
        form.addRow("Variabler Stern:", self.edit_var)
        form.addRow("BAV-Beobachterkürzel:", self.edit_obs)
        form.addRow("Filter (z. B. V, TG, CV):", self.edit_filter)
        form.addRow("Vergleichsstern Name:", self.edit_comp_name)
        form.addRow("Vergleichsstern Helligkeit (mag):", self.edit_comp_mag)
        layout.addLayout(form)

        fmt_row = QHBoxLayout()
        self.rb_format_c = QRadioButton("Format C")
        self.rb_report = QRadioButton("BAV Report-Datei")
        self.rb_format_c.setChecked(True)
        fmt_row.addWidget(QLabel("Text-Format:"))
        fmt_row.addWidget(self.rb_format_c)
        fmt_row.addWidget(self.rb_report)
        fmt_row.addStretch()
        layout.addLayout(fmt_row)

        self.chk_png = QCheckBox("Zusätzlich BAV-Lichtkurvenblatt (.png) erzeugen")
        self.chk_png.setChecked(True)
        layout.addWidget(self.chk_png)

        ext_row = QHBoxLayout()
        self.rb_min = QRadioButton("Minimum")
        self.rb_max = QRadioButton("Maximum")
        self.rb_min.setChecked(True)
        ext_row.addWidget(QLabel("Markiertes Extremum:"))
        ext_row.addWidget(self.rb_min)
        ext_row.addWidget(self.rb_max)
        ext_row.addStretch()
        layout.addLayout(ext_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton("Abbrechen")
        btn_cancel.clicked.connect(self.reject)
        btn_export = QPushButton("Exportieren")
        btn_export.setDefault(True)
        btn_export.clicked.connect(self._execute_export)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_export)
        layout.addLayout(btn_row)

    def _execute_export(self):
        v_name = self.edit_var.text().strip() or "Unbekannt"
        obs = self.edit_obs.text().strip()
        filt = self.edit_filter.text().strip() or "CV"
        c_name = self.edit_comp_name.text().strip() or "na"
        c_mag = self.edit_comp_mag.text().strip() or "na"
        const_name = self.edit_const.text().strip() or "XXX"
        do_png = self.chk_png.isChecked()
        use_format_c = self.rb_format_c.isChecked()

        if not obs and (use_format_c or do_png):
            QMessageBox.warning(self, "Fehlende Daten", "Ein BAV-Beobachterkürzel ist erforderlich!")
            return

        self.config["bav_observer"] = obs

        heute = datetime.now().strftime("%Y%m%d")
        default_txt = f"{obs}_{heute}_1.txt" if obs else f"BAV_Export_{heute}.txt"
        filepath_txt, _ = QFileDialog.getSaveFileName(
            self, "Speicherort für BAV Text-Export", default_txt, "Text Dateien (*.txt)"
        )
        if not filepath_txt:
            return

        if use_format_c:
            ok, msg = export_bav_format_c(self.backend, filepath_txt, v_name, obs, filt, c_name, c_mag)
        else:
            ok, msg = export_bav_report(self.backend, filepath_txt, filt)

        if not ok:
            QMessageBox.critical(self, "Export Fehler", msg)
            return

        summary = f"Text-Export gespeichert:\n{filepath_txt}"
        if do_png:
            jd_full = self.backend.results_time_raw[0] if self.backend.results_time_raw else 2450000
            jd_short = str(int(jd_full))[2:]
            png_name = f"{const_name}_{v_name.replace(' ', '')}_{jd_short}_{obs}.png"
            filepath_png = str(Path(filepath_txt).parent / png_name)
            extremum = "min" if self.rb_min.isChecked() else "max"
            png_ok, png_msg = export_bav_lightcurve_png(
                self.backend, filepath_png, v_name, obs, filt, c_name, c_mag, extremum
            )
            summary += f"\n\nLichtkurvenblatt:\n{filepath_png if png_ok else png_msg}"

        QMessageBox.information(self, "BAV Export abgeschlossen", summary)
        self.accept()


class ResultsSummaryDialog(QDialog):
    """Kompakte Auswertungs-Zusammenfassung nach der Serien-Photometrie."""

    def __init__(self, stats: dict, valid_count: int, total_count: int, ensemble_size: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Photometrie abgeschlossen")
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        title = QLabel("✨ Photometrie erfolgreich beendet")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #2ecc71; margin: 8px;")
        layout.addWidget(title)

        info_text = (
            f"<b>Max. Helligkeit:</b> {stats['max_mag']:.3f} mag<br>"
            f"<b>Min. Helligkeit:</b> {stats['min_mag']:.3f} mag<br>"
            f"<span style='font-size:15px; color:#e67e22;'><b>Amplitude: {stats['amplitude']:.3f} mag</b></span><br><br>"
            f"<span style='color:#3498db;'><b>Dominante Periode: {stats['period']}</b></span><br>"
            f"<b>Vergleichssterne (Ensemble):</b> {ensemble_size}<br>"
            f"<b>Ausbeute (nach 3σ-Clipping):</b> {valid_count} / {total_count} Bildern"
        )
        lbl = QLabel(info_text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("padding: 12px; background-color: #252526; border-radius: 6px;")
        layout.addWidget(lbl)

        btn_ok = QPushButton("Schließen")
        btn_ok.clicked.connect(self.accept)
        layout.addWidget(btn_ok)