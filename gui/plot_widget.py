from astropy.io import fits
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from core.tracking import ensure_2d_float


class AstroPlotWidget(QWidget):
    """
    Kapselt das Matplotlib-Canvas und die Zoom/Pan-Toolbar für PyQt6.
    Zeigt wahlweise das FITS-Sternfeld (mit Markierungen) oder die fertige Lichtkurve an.
    """
    canvas_clicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_lightcurve_showing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(figsize=(8, 6), facecolor="#0d1321")
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor("#0b0f18")
        self.ax.set_title("Kein Bild geladen", color="white")
        self.ax.axis("off")

        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.toolbar)

        self.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_click(self, event):
        if event.inaxes != self.ax:
            return
        if self.toolbar.mode != "":
            return
        if event.xdata is not None and event.ydata is not None:
            self.canvas_clicked.emit(float(event.xdata), float(event.ydata))

    def show_fits_image(
        self,
        data: np.ndarray | None,
        target_pos: tuple[float, float] | None = None,
        comp_stars: list[dict] | None = None,
        known_variables: list | None = None,
        show_known_vars: bool = False,
        aperture_r: int = 6,
        title: str = "Referenzbild",
    ):
        self.toolbar.setVisible(True)

        if self.is_lightcurve_showing or data is None:
            self.is_lightcurve_showing = False
            xlim, ylim = None, None
        else:
            cur_xlim, cur_ylim = self.ax.get_xlim(), self.ax.get_ylim()
            if cur_xlim != (0.0, 1.0) and cur_ylim != (0.0, 1.0):
                xlim, ylim = cur_xlim, cur_ylim
            else:
                xlim, ylim = None, None

        self.ax.clear()
        self.figure.patch.set_facecolor("#0d1321")
        self.ax.set_facecolor("black")
        self.ax.axis("off")

        if data is None:
            self.ax.set_title("Kein Bild geladen", color="white")
            self.canvas.draw_idle()
            return

        self.ax.set_aspect("equal")
        finite = data[np.isfinite(data)]
        if finite.size > 0:
            vmin, vmax = np.percentile(finite, 5), np.percentile(finite, 99)
            if vmax <= vmin:
                vmax = vmin + 1.0
        else:
            vmin, vmax = 0.0, 1.0

        self.ax.imshow(data, cmap="gray_r", origin="lower", vmin=vmin, vmax=vmax)
        self.ax.set_title(title, color="white", fontsize=11)

        stroke = [patheffects.withStroke(linewidth=3, foreground="black")]

        # Bekannte VSX-Veränderliche
        if show_known_vars and known_variables:
            for vx, vy, vname, _vtype in known_variables:
                self.ax.add_patch(
                    patches.Circle((vx, vy), radius=aperture_r + 2, edgecolor="#00ffff", facecolor="none", lw=1.4, alpha=0.9)
                )
                txt = self.ax.text(vx + 10, vy + 10, vname, color="#00ffff", fontsize=8, weight="bold")
                txt.set_path_effects(stroke)

        # Zielstern (Rot)
        if target_pos is not None:
            tx, ty = target_pos
            self.ax.add_patch(
                patches.Circle((tx, ty), radius=aperture_r, edgecolor="#ff3b30", facecolor="none", lw=2.0)
            )
            txt = self.ax.text(tx + aperture_r + 4, ty + aperture_r + 4, "T", color="#ff3b30", fontsize=9, weight="bold")
            txt.set_path_effects(stroke)

        # Vergleichssterne / Ensemble (Grün)
        if comp_stars:
            for idx, comp in enumerate(comp_stars, start=1):
                cx, cy = comp["pos"]
                self.ax.add_patch(
                    patches.Circle((cx, cy), radius=aperture_r, edgecolor="#2ecc71", facecolor="none", lw=2.0)
                )
                txt = self.ax.text(cx + aperture_r + 4, cy + aperture_r + 4, f"C{idx}", color="#2ecc71", fontsize=9, weight="bold")
                txt.set_path_effects(stroke)

        if xlim is not None and ylim is not None:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def show_live_preview(
        self,
        filepath: str,
        target_pos: tuple[float, float] | None,
        comp_positions: list[tuple[float, float]],
        aperture_r: int = 6,
    ):
        """Zeichnet eine schnelle Live-Tracking-Vorschau während der Serien-Photometrie."""
        try:
            with fits.open(filepath, memmap=False) as hdul:
                raw = hdul[0].data if hdul[0].data is not None else hdul[1].data
                data = ensure_2d_float(raw)

            self.is_lightcurve_showing = False
            self.ax.clear()
            self.figure.patch.set_facecolor("#0d1321")
            self.ax.set_facecolor("black")
            self.ax.set_aspect("equal")
            self.ax.axis("off")

            vmin, vmax = np.percentile(data, 5), np.percentile(data, 99)
            if vmax <= vmin:
                vmax = vmin + 1.0
            self.ax.imshow(data, cmap="gray_r", origin="lower", vmin=vmin, vmax=vmax)
            self.ax.set_title("Live-Tracking Vorschau (Globales Sternmuster)...", color="#f39c12", fontsize=11)

            if target_pos is not None:
                self.ax.add_patch(
                    patches.Circle(target_pos, radius=aperture_r, edgecolor="#ff3b30", facecolor="none", lw=2.0)
                )
            for cpos in comp_positions:
                self.ax.add_patch(
                    patches.Circle(cpos, radius=aperture_r, edgecolor="#2ecc71", facecolor="none", lw=2.0)
                )

            self.figure.tight_layout()
            self.canvas.draw_idle()
        except Exception:
            pass

    def show_lightcurve(
        self,
        plot_times: list[float],
        mags: list[float],
        base_jd: int | None = None,
        target_name: str = "Unbekannt",
        ensemble_size: int = 1,
    ):
        """Zeigt die fertige Lichtkurve mit gleitendem Durchschnitt an."""
        if not plot_times or not mags:
            return

        self.is_lightcurve_showing = True
        self.toolbar.setVisible(True)
        self.ax.clear()
        self.ax.set_aspect("auto")
        self.ax.axis("on")
        self.figure.patch.set_facecolor("white")
        self.ax.set_facecolor("white")

        x = np.asarray(plot_times, dtype=float)
        y = np.asarray(mags, dtype=float)
        xlabel = f"HJD {base_jd} +" if base_jd is not None else "Zeit (Bildnummer)"

        self.ax.plot(x, y, marker="o", markersize=4, linestyle="", color="black", alpha=0.6, label="Messwerte")

        if len(x) > 5:
            w_size = max(3, min(25, len(y) // 20))
            pad_left = w_size // 2
            pad_right = w_size - 1 - pad_left
            y_padded = np.pad(y, (pad_left, pad_right), mode="edge")
            y_smooth = np.convolve(y_padded, np.ones(w_size) / w_size, mode="valid")
            self.ax.plot(x, y_smooth, "r--", linewidth=1.6, label="Gleitender Durchschnitt")

        self.ax.invert_yaxis()
        if len(y) > 5:
            p1, p99 = float(np.percentile(y, 1)), float(np.percentile(y, 99))
            margin = max((p99 - p1) * 0.15, 0.02)
            self.ax.set_ylim(p99 + margin, p1 - margin)

        ens_txt = f"Ensemble ({ensemble_size} Sterne)" if ensemble_size > 1 else "1 Vergleichsstern"
        self.ax.set_title(f"Lichtkurve: {target_name} ({ens_txt})", color="black", pad=12, weight="bold")
        self.ax.set_xlabel(xlabel, color="black", weight="bold")
        self.ax.set_ylabel("Δ mag (instrumentell)", color="black", weight="bold")
        self.ax.tick_params(colors="black", direction="in")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("black")
            spine.set_linewidth(1)
        self.ax.grid(True, color="gray", linestyle=":", alpha=0.5)
        self.ax.legend(loc="best", facecolor="white", edgecolor="black", labelcolor="black", framealpha=0.9)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def save_current_figure(self, filepath: str):
        self.figure.savefig(filepath, dpi=300, bbox_inches="tight", facecolor=self.figure.get_facecolor())