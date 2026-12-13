import csv
import logging
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.time import Time
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from core.tracking import ensure_2d_float

logger = logging.getLogger("VStarAnalyzer")


def export_csv(backend, filepath: str) -> tuple[bool, str]:
    if not backend.plot_times or not backend.results_delta_mag:
        return False, "Keine Messdaten zum Exportieren vorhanden."
    try:
        with open(filepath, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(["Zeit (Relativ)", "Zeit (HJD/Raw)", "Delta Magnitude"])
            for t_plot, t_raw, mag in zip(
                backend.plot_times, backend.results_time_raw, backend.results_delta_mag
            ):
                writer.writerow([f"{t_plot:.5f}", f"{t_raw:.6f}", f"{mag:.4f}"])
        logger.info(f"CSV exportiert: {Path(filepath).name}")
        return True, "CSV erfolgreich gespeichert."
    except Exception as e:
        logger.exception("CSV-Export fehlgeschlagen")
        return False, f"Fehler beim CSV-Export: {e}"


def export_bav_format_c(
    backend,
    filepath: str,
    var_name: str,
    bav_obs: str,
    filter_band: str,
    comp_name: str = "na",
    comp_mag: str = "na",
    remarks: str = "na",
) -> tuple[bool, str]:
    if not backend.results_time_raw or not backend.results_delta_mag:
        return False, "Keine Daten zum Exportieren."
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("#TYPE=Extended\n")
            f.write("#DELIM=|\n")
            f.write(f"#BAVOBS={bav_obs}\n")
            f.write("#OBSCODE=\n")
            f.write("#OBSTYPE=CCD\n")
            f.write("#DATE=HJD\n")
            f.write("#SOFTWARE=VStar Analyzer v3.0\n")
            f.write("#BAVCAT=\n")

            for t, mag in zip(backend.results_time_raw, backend.results_delta_mag):
                calc_mag = mag
                if comp_mag != "na":
                    try:
                        calc_mag = mag + float(comp_mag.replace(",", "."))
                    except ValueError:
                        pass
                line = (
                    f"{var_name}|{t:.5f}|{calc_mag:.3f}|na|{filter_band}|no|dif|"
                    f"{comp_name}|{comp_mag}|na|na|na|na|na|{remarks}\n"
                )
                f.write(line)

        logger.info(f"BAV Format C exportiert: {Path(filepath).name}")
        return True, "BAV Format C erfolgreich exportiert."
    except Exception as e:
        logger.exception("BAV Format C Export fehlgeschlagen")
        return False, f"Fehler beim Export: {e}"


def export_bav_report(backend, filepath: str, filter_band: str) -> tuple[bool, str]:
    if not backend.results_time_raw or not backend.results_delta_mag:
        return False, "Keine Daten zum Exportieren."
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("#BAV-Report\n")
            f.write(f"#Rem = Filter: {filter_band}\n")
            for t, mag in zip(backend.results_time_raw, backend.results_delta_mag):
                f.write(f"{t:.5f} {mag:.3f}\n")
        logger.info(f"BAV Report exportiert: {Path(filepath).name}")
        return True, "BAV Report erfolgreich exportiert."
    except Exception as e:
        logger.exception("BAV Report Export fehlgeschlagen")
        return False, f"Fehler beim Export: {e}"


def export_bav_lightcurve_png(
    backend,
    filepath: str,
    var_name: str,
    bav_obs: str,
    filter_band: str,
    comp_name: str,
    comp_mag: str,
    extremum: str = "min",
    remarks: str = "na",
) -> tuple[bool, str]:
    if not backend.results_time_raw or not backend.results_delta_mag:
        return False, "Keine Daten für den Plot."

    try:
        # Thread-sichere Figure (DIN A5 Hochformat, weißer Hintergrund)
        fig = Figure(figsize=(8.27, 11.69), dpi=200, facecolor="white")
        FigureCanvasAgg(fig)

        ax = fig.add_axes([0.15, 0.45, 0.75, 0.40])
        ax.set_facecolor("white")

        t = np.array(backend.results_time_raw, dtype=float)
        y = np.array(backend.results_delta_mag, dtype=float)

        ax.plot(t, y, marker="d", markersize=4, linestyle="", color="black", alpha=0.5, label="Messwerte")
        ax.invert_yaxis()
        ax.set_ylabel(f"delta mag ({filter_band}) instr", weight="bold", color="black")
        ax.set_xlabel("JD heliozentrisch (UTC)", weight="bold", color="black")
        ax.tick_params(colors="black")
        ax.grid(True, linestyle=":", color="gray", alpha=0.5)

        # Lokale Parabel für das exakte Extremum
        sort_idx = np.argsort(t)
        t_sorted, y_sorted = t[sort_idx], y[sort_idx]

        w_size = max(3, min(25, len(y_sorted) // 20))
        pad_left = w_size // 2
        pad_right = w_size - 1 - pad_left
        y_padded = np.pad(y_sorted, (pad_left, pad_right), mode="edge")
        y_smooth = np.convolve(y_padded, np.ones(w_size) / w_size, mode="valid")

        smooth_idx = int(np.argmax(y_smooth) if extremum == "min" else np.argmin(y_smooth))
        t_raw_ex = t_sorted[smooth_idx]

        window_mask = np.abs(t - t_raw_ex) < 0.04
        if np.sum(window_mask) < 15:
            nearest = np.argsort(np.abs(t - t_raw_ex))
            t_win = t[nearest[: min(len(t), 30)]]
            y_win = y[nearest[: min(len(t), 30)]]
        else:
            t_win = t[window_mask]
            y_win = y[window_mask]

        t_offset = t_win - t_win[0]
        coeffs = np.polyfit(t_offset, y_win, 2)
        poly = np.poly1d(coeffs)

        t_eval = np.linspace(t_win.min(), t_win.max(), 1000)
        y_eval = poly(t_eval - t_win[0])

        fit_idx = int(np.argmax(y_eval) if extremum == "min" else np.argmin(y_eval))
        ex_t, ex_y = float(t_eval[fit_idx]), float(y_eval[fit_idx])

        ax.plot(t_eval, y_eval, color="black", linestyle="--", linewidth=2.5, label="Lokaler Fit (Parabel)")
        ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="black", fontsize=8)

        for spine in ax.spines.values():
            spine.set_edgecolor("black")

        span = max(float(np.max(y) - np.min(y)), 0.05)
        arrow_y = ex_y + 0.15 * span if extremum == "min" else ex_y - 0.15 * span
        ax.annotate(
            "",
            xy=(ex_t, ex_y),
            xytext=(ex_t, arrow_y),
            arrowprops=dict(facecolor="black", shrink=0.05, width=1.5, headwidth=6),
        )

        date_str = Time(t[0], format="jd").isot.split("T")[0] if t[0] > 2000000 else "Datum unbekannt"
        fig.text(0.15, 0.88, f"{var_name}", fontsize=14, weight="bold", ha="left", color="black")
        fig.text(0.90, 0.88, f"{date_str}", fontsize=14, ha="right", color="black")

        ex_label = "Minimum" if extremum == "min" else "Maximum"
        lines = [
            (f"{ex_label}:", f"{ex_t:.4f} HJD"),
            ("Vergl.-Sterne:", f"C = {comp_name} (mag = {comp_mag})"),
            ("Fotometer, Filter:", f"CCD mit {filter_band}-Filter"),
            ("Fotometrie mit:", "VStar Analyzer v3.0"),
            ("Auswertung:", "Lokale Parabel (Polynom 2)"),
            ("Anzahl Messpunkte n =", f"{len(t)}"),
            ("Beobachter:", f"{bav_obs}"),
            ("Bemerkungen:", f"{remarks}"),
        ]

        start_y = 0.38
        line_step = 0.025
        for i, (col1, col2) in enumerate(lines):
            y_pos = start_y - (i * line_step)
            fig.text(0.15, y_pos, col1, fontsize=10, weight="bold" if i == 0 else "normal", color="black")
            fig.text(0.40, y_pos, col2, fontsize=10, color="black")

        fig.text(0.15, start_y - (len(lines) + 1) * line_step, "Generiert mit VStar Analyzer v3.0 für BAV", fontsize=8, color="gray")
        fig.savefig(filepath, dpi=200, bbox_inches="tight", facecolor="white")
        fig.clear()

        logger.info(f"BAV Lichtkurvenblatt gespeichert: {Path(filepath).name}")
        return True, "BAV Lichtkurvenblatt (PNG) erfolgreich erstellt."
    except Exception as e:
        logger.exception("BAV Lichtkurvenblatt fehlgeschlagen")
        return False, f"Fehler bei Lichtkurvenblatt-Erstellung: {e}"


def export_animated_timelapse(
    backend,
    output_mp4: str,
    ffmpeg_path: str = "ffmpeg",
    fps: int = 24,
    progress_callback=None,
    cancel_check=None,
) -> tuple[bool, str]:
    """
    Rendert ein synchronisiertes 24-fps MP4-Video:
    Links der zentrierte FITS-Ausschnitt des Sterns, rechts die animierte Lichtkurve
    mit Min/Max/Med-Hilfslinien und mitlaufendem gleitendem Durchschnitt.
    """
    if not backend.results_filepaths or not backend.results_time_raw:
        return False, "Keine Daten für ein Video vorhanden."

    process = None
    fig = None
    try:
        ffmpeg_cmd = [
            ffmpeg_path,
            "-y",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            output_mp4,
        ]
        logger.info(f"Starte Video-Export ({fps} fps): {Path(output_mp4).name}")
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            process = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except FileNotFoundError:
            return False, f"FFmpeg ('{ffmpeg_path}') wurde nicht gefunden. Bitte Pfad in den Einstellungen prüfen!"

        x_data = backend.plot_times
        y_data = backend.results_delta_mag

        val_brightest = float(np.min(y_data))
        val_faintest = float(np.max(y_data))
        val_median = float(np.median(y_data))

        w_size = max(3, min(25, len(y_data) // 20))
        pad_left = w_size // 2
        pad_right = w_size - 1 - pad_left
        y_padded = np.pad(y_data, (pad_left, pad_right), mode="edge")
        y_smooth = np.convolve(y_padded, np.ones(w_size) / w_size, mode="valid")

        total_frames = min(len(backend.results_filepaths), len(x_data), len(y_data))
        xlabel = f"HJD {backend.base_jd} +" if backend.base_jd else "Zeit (Bilder)"

        # Thread-sichere Figure (kein pyplot!)
        fig = Figure(figsize=(6, 4), dpi=150, facecolor="#1a1a1a")
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)

        margin_y = max((val_faintest - val_brightest) * 0.1, 0.02)
        margin_x = max((max(x_data) - min(x_data)) * 0.08, 1e-4)
        bbox_props = dict(boxstyle="square,pad=0.2", fc="#1a1a1a", ec="none")

        for idx in range(total_frames):
            if cancel_check and cancel_check():
                process.terminate()
                return False, "Video-Export abgebrochen."

            filepath = backend.results_filepaths[idx]
            tx, ty = backend.results_t_pos[idx]

            with fits.open(filepath, memmap=False) as hdul:
                raw = hdul[0].data if hdul[0].data is not None else hdul[1].data
                data = ensure_2d_float(raw)

            crop_r = 200
            ty_i, tx_i = int(round(ty)), int(round(tx))
            y1, y2 = max(0, ty_i - crop_r), min(data.shape[0], ty_i + crop_r)
            x1, x2 = max(0, tx_i - crop_r), min(data.shape[1], tx_i + crop_r)
            img_crop = data[y1:y2, x1:x2]

            vmin, vmax = np.percentile(img_crop, 15), np.percentile(img_crop, 99)
            if vmax <= vmin:
                vmax = vmin + 1.0

            img_norm = np.clip((img_crop - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
            img_color = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2BGR)

            center_x = tx_i - x1
            center_y = ty_i - y1
            cv2.circle(img_color, (center_x, center_y), backend.aperture_r + 5, (0, 0, 255), 2)
            img_resized = cv2.resize(img_color, (600, 600), interpolation=cv2.INTER_NEAREST)

            # Graph updaten
            ax.clear()
            ax.set_facecolor("#1a1a1a")
            ax.invert_yaxis()
            ax.set_ylim(val_faintest + margin_y, val_brightest - margin_y)
            ax.set_xlim(min(x_data) - margin_x, max(x_data) + margin_x)
            ax.set_xlabel(xlabel, color="white", weight="bold")
            ax.set_ylabel("Δ mag", color="white", weight="bold")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("gray")

            ax.axhline(val_brightest, color="#2ecc71", linestyle="--", alpha=0.4, linewidth=1, zorder=1)
            ax.axhline(val_faintest, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1, zorder=1)
            ax.axhline(val_median, color="gray", linestyle=":", alpha=0.5, linewidth=1, zorder=1)

            text_x = max(x_data) + margin_x * 0.95
            ax.text(text_x, val_brightest, "Max", color="#2ecc71", va="center", ha="right", fontsize=8, weight="bold", bbox=bbox_props, zorder=10)
            ax.text(text_x, val_faintest, "Min", color="#e74c3c", va="center", ha="right", fontsize=8, weight="bold", bbox=bbox_props, zorder=10)
            ax.text(text_x, val_median, "Med", color="gray", va="center", ha="right", fontsize=8, weight="bold", bbox=bbox_props, zorder=10)

            if idx > 0:
                ax.plot(x_data[: idx + 1], y_smooth[: idx + 1], "r--", linewidth=1.5, alpha=0.9, zorder=5)

            ax.plot(x_data[: idx + 1], y_data[: idx + 1], marker="o", markersize=3, linestyle="", color="gray", alpha=0.5, zorder=6)
            ax.plot(x_data[idx], y_data[idx], marker="o", markersize=8, color="red", zorder=7)

            fig.tight_layout()
            canvas.draw()
            plot_img = np.asarray(canvas.buffer_rgba())
            plot_bgr = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)

            h_p, w_p = plot_bgr.shape[:2]
            new_w = int(w_p * (600 / h_p))
            # FFmpeg libx264 (yuv420p) benötigt gerade Breite!
            if (600 + new_w) % 2 != 0:
                new_w += 1
            plot_resized = cv2.resize(plot_bgr, (new_w, 600))

            final_frame = np.hstack((img_resized, plot_resized))
            ok, buffer = cv2.imencode(".png", final_frame)
            if ok and process.stdin:
                process.stdin.write(buffer.tobytes())

            if progress_callback:
                progress_callback((idx + 1) / total_frames)

        if process.stdin:
            process.stdin.close()
        process.wait()

        if process.returncode != 0:
            return False, f"FFmpeg beendete mit Fehlercode {process.returncode}."

        logger.info(f"Animiertes Video erfolgreich erstellt: {output_mp4}")
        return True, "Video erfolgreich erstellt!"

    except Exception as e:
        logger.exception("Video-Export fehlgeschlagen")
        if process and process.poll() is None:
            process.terminate()
        return False, f"Fehler beim Video-Export:\n{e}"
    finally:
        if fig is not None:
            fig.clear()