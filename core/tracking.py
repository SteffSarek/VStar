import logging
import math
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from photutils.centroids import centroid_com

try:
    import astroalign as aa
except ImportError:
    aa = None


def ensure_2d_float(data: np.ndarray) -> np.ndarray:
    """
    Stellt sicher, dass das FITS-Bild als 2D-Array im nativen Float32-Format vorliegt.
    Falls ein 3D-Farbbild (RGB-FITS) geladen wird, wird automatisch der Grünkanal genutzt.
    """
    arr = np.asarray(data).squeeze()
    if arr.ndim == 3:
        if arr.shape[0] in (3, 4):
            arr = arr[1]      # Kanal-Reihenfolge (C, H, W) -> Grün
        elif arr.shape[-1] in (3, 4):
            arr = arr[..., 1] # Kanal-Reihenfolge (H, W, C) -> Grün
        else:
            arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unerwartete Bilddimension für Tracking: {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def micro_centroid(data: np.ndarray, pos: tuple[float, float], box: int = 14) -> tuple[tuple[float, float], bool]:
    """
    Verfeinert eine grob bekannte Sternposition auf den exakten Helligkeitsschwerpunkt
    (Sub-Pixel-Genauigkeit). Gibt ((x, y), erfolg) zurück.
    """
    x, y = float(pos[0]), float(pos[1])
    hx = box // 2
    xi, yi = int(round(x)), int(round(y))

    h, w = data.shape
    y1, y2 = max(0, yi - hx), min(h, yi + hx)
    x1, x2 = max(0, xi - hx), min(w, xi + hx)

    cutout = data[y1:y2, x1:x2].astype(np.float64)
    if cutout.size < 9 or not np.isfinite(cutout).any():
        return (x, y), False

    # NaNs sicher durch lokalen Median ersetzen
    finite_vals = cutout[np.isfinite(cutout)]
    if finite_vals.size < 9:
        return (x, y), False

    bkg = float(np.median(finite_vals))
    clean = np.nan_to_num(cutout, nan=bkg) - bkg

    peak = float(np.max(clean))
    if peak <= 0:
        return (x, y), False

    # Hintergrundrauschen unterhalb von 20% des Peaks ausblenden
    clean[clean < 0.2 * peak] = 0.0

    if np.sum(clean) > 0:
        try:
            xc, yc = centroid_com(clean)
            if math.isfinite(xc) and math.isfinite(yc):
                return (float(x1 + xc), float(y1 + yc)), True
        except Exception:
            pass

    return (x, y), False


class GlobalStarTracker:
    """
    Robustes globales Sternmuster-Tracking (Asterism Matching) nach dem Vorbild von MeStar.
    Erkennt Verschiebung, Bildfelddrehung und Maßstabsänderungen über das gesamte Sternfeld.
    """

    def __init__(self, logger: logging.Logger | None = None, max_stars: int = 60):
        self.logger = logger or logging.getLogger("VStarAnalyzer")
        self.max_stars = max_stars
        self.ref_stars: np.ndarray | None = None
        self.ref_shape: tuple[int, int] | None = None

    def detect_stars(
        self,
        image_data: np.ndarray,
        max_stars: int | None = None,
        threshold_sigma: float = 5.0,
        border_margin: int = 12,
    ) -> np.ndarray:
        """
        Extrahiert schnell und robust die hellsten Sterne als (N, 2)-Array [(x, y), ...].
        Nutzt leichtes Gauß-Filtering, um einzelne Hotpixel zu ignorieren.
        """
        limit = max_stars or self.max_stars
        data = ensure_2d_float(image_data)
        h, w = data.shape

        # Schnelle Hintergrund- und Rauschschätzung über Stichprobe (spart Zeit bei 4K-FITS)
        step = max(1, min(h, w) // 250)
        sample = data[::step, ::step]
        sample = sample[np.isfinite(sample)]
        if sample.size < 50:
            return np.empty((0, 2), dtype=np.float64)

        median_bg = float(np.median(sample))
        mad = float(np.median(np.abs(sample - median_bg)))
        sigma = max(1.4826 * mad, 1e-5)

        # Hintergrund abziehen und leicht glätten (unterdrückt Einzelpixel-Hotpixel)
        residual = np.nan_to_num(data - median_bg, nan=0.0)
        smooth = gaussian_filter(residual, sigma=1.2)

        # Lokale Maxima finden (Mindestabstand ~9 Pixel zwischen zwei Sternen)
        local_max = (smooth == maximum_filter(smooth, size=9))
        threshold = threshold_sigma * sigma
        ys, xs = np.where(local_max & (smooth > threshold))

        # Randbereich ausschließen
        inside = (
            (xs >= border_margin)
            & (xs < w - border_margin)
            & (ys >= border_margin)
            & (ys < h - border_margin)
        )
        xs, ys = xs[inside], ys[inside]

        if xs.size == 0:
            return np.empty((0, 2), dtype=np.float64)

        # Nach Helligkeit im geglätteten Bild sortieren und hellste Sterne wählen
        peak_vals = smooth[ys, xs]
        order = np.argsort(peak_vals)[::-1][:limit]

        stars = []
        for idx in order:
            px, py = int(xs[idx]), int(ys[idx])
            # Schneller 7x7 Schwerpunkt für saubere Dreiecks-Geometrie
            cut = np.clip(residual[py - 3 : py + 4, px - 3 : px + 4], 0.0, None)
            total = float(cut.sum())
            if total <= 0:
                continue
            yy, xx = np.mgrid[py - 3 : py + 4, px - 3 : px + 4]
            cx = float((xx * cut).sum() / total)
            cy = float((yy * cut).sum() / total)
            stars.append([cx, cy])

        return np.asarray(stars, dtype=np.float64).reshape(-1, 2)

    def set_reference(self, ref_image_data: np.ndarray) -> int:
        """
        Analysiert das Referenzbild einmalig und merkt sich dessen Sternmuster.
        Gibt die Anzahl der gefundenen Referenzsterne zurück.
        """
        data = ensure_2d_float(ref_image_data)
        self.ref_shape = data.shape
        self.ref_stars = self.detect_stars(data, max_stars=self.max_stars)

        # Falls sehr wenige Sterne gefunden wurden (z. B. kurzes Feld), Schwelle senken
        if len(self.ref_stars) < 10:
            self.ref_stars = self.detect_stars(data, max_stars=self.max_stars, threshold_sigma=3.0)

        self.logger.info(f"Referenzbild analysiert: {len(self.ref_stars)} Leitsterne für globales Tracking erkannt.")
        return len(self.ref_stars)

    def transform_points(
        self,
        current_image_data: np.ndarray,
        ref_points: list[tuple[float, float]],
        refine_centroid: bool = True,
    ) -> tuple[list[tuple[float, float]] | None, bool, dict]:
        """
        Richtet das aktuelle Bild anhand der Stern-Dreiecke am Referenzbild aus
        und berechnet die exakten neuen Koordinaten für alle übergebenen Punkte
        (z. B. [Zielstern, Vergleichsstern_1, Vergleichsstern_2, ...]).

        Rückgabe: (neue_punkte_oder_None, erfolg_bool, diagnose_dict)
        """
        if aa is None:
            return None, False, {"error": "Das Paket 'astroalign' ist nicht installiert (pip install astroalign)."}

        if self.ref_stars is None or len(self.ref_stars) < 4:
            return None, False, {"error": "Zu wenige Referenzsterne (< 4) im Referenzbild."}

        data = ensure_2d_float(current_image_data)
        h, w = data.shape

        curr_stars = self.detect_stars(data, max_stars=self.max_stars)
        if len(curr_stars) < 4:
            curr_stars = self.detect_stars(data, max_stars=self.max_stars, threshold_sigma=3.0)

        if len(curr_stars) < 4:
            return None, False, {"error": f"Nur {len(curr_stars)} Sterne im Bild erkannt (Wolken/Unschärfe?)."}

        try:
            # Globale Ähnlichkeitstransformation (Verschiebung + Drehung + Maßstab) berechnen
            transf, (matched_src, matched_dst) = aa.find_transform(
                self.ref_stars,
                curr_stars,
                max_control_points=50,
            )
        except aa.MaxIterError:
            return None, False, {"error": "Sternmuster konnte nicht eindeutig zugeordnet werden (Wolken/starker Drift)."}
        except Exception as e:
            return None, False, {"error": f"Alignment-Fehler: {e}"}

        # Alle Referenz-Koordinaten (Ziel + Vergleichssterne) ins neue Bild transformieren
        pts_arr = np.asarray(ref_points, dtype=np.float64).reshape(-1, 2)
        mapped = transf(pts_arr)

        final_points: list[tuple[float, float]] = []
        margin = 10.0

        for idx, (mx, my) in enumerate(mapped):
            if not (math.isfinite(mx) and math.isfinite(my)):
                return None, False, {"error": "Ungültige transformierte Koordinaten."}

            if not (margin <= mx < w - margin and margin <= my < h - margin):
                return None, False, {"error": f"Stern #{idx + 1} ist aus dem Bildfeld gewandert."}

            if refine_centroid:
                snapped, ok = micro_centroid(data, (mx, my), box=14)
                # Falls der Stern im Minimum extrem schwach ist, behalten wir die
                # präzise globale Matrix-Position als sicheres Fallback!
                final_points.append(snapped if ok else (float(mx), float(my)))
            else:
                final_points.append((float(mx), float(my)))

        info = {
            "matched_stars": len(matched_src),
            "rotation_deg": float(math.degrees(transf.rotation)),
            "shift_x": float(transf.translation[0]),
            "shift_y": float(transf.translation[1]),
            "scale": float(transf.scale),
        }
        return final_points, True, info