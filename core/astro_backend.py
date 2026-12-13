import logging
import subprocess
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.timeseries import LombScargle
from astropy.stats import sigma_clip

from astroquery.simbad import Simbad
from astroquery.astrometry_net import AstrometryNet
from astroquery.vizier import Vizier
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry, ApertureStats

from core.tracking import GlobalStarTracker, ensure_2d_float, micro_centroid

warnings.simplefilter("ignore", category=FITSFixedWarning)


class AstroBackend:
    """
    Zentrale FITS-, Astrometrie- und Ensemble-Photometrie-Engine für VStar Analyzer v3.
    Nutzt globales Sternmuster-Tracking (astroalign) statt fragilem Template-Matching.
    """

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger("VStarAnalyzer")
        self.tracker = GlobalStarTracker(logger=self.logger)

        self.current_image_data: np.ndarray | None = None
        self.current_header = None
        self.current_filepath: str | None = None
        self.wcs: WCS | None = None

        self.target_star_initial: tuple[float, float] | None = None
        self.target_star_current: tuple[float, float] | None = None
        self.target_star_name: str = "Unbekannt"

        # Ensemble-Photometrie: Liste aus Dicts [{"pos": (x, y), "name": str, "mag": str}, ...]
        self.comp_stars: list[dict] = []
        self.comp_stars_current: list[tuple[float, float]] = []

        self.file_list: list[str] = []
        self.tracking_data: list[dict] = []
        self.known_variables: list[tuple[float, float, str, str]] = []

        # Bereinigte Auswertungsdaten (nach Sigma-Clipping)
        self.results_time_raw: list[float] = []
        self.results_delta_mag: list[float] = []
        self.results_filepaths: list[str] = []
        self.results_t_pos: list[tuple[float, float]] = []
        self.plot_times: list[float] = []
        self.base_jd: int | None = None

        # Einstellbare Photometrie-Radien
        self.aperture_r: int = 6
        self.annulus_in: int = 10
        self.annulus_out: int = 15

    # ------------------------------------------------------------------
    # Hilfsmethoden für Vergleichssterne (Ensemble)
    # ------------------------------------------------------------------
    @property
    def comp_star_name(self) -> str:
        if not self.comp_stars:
            return "na"
        if len(self.comp_stars) == 1:
            return self.comp_stars[0]["name"]
        return f"Ensemble ({len(self.comp_stars)} Sterne)"

    @property
    def comp_star_mag(self) -> str:
        if len(self.comp_stars) == 1:
            return self.comp_stars[0]["mag"]
        return "na"

    def add_comp_star(self, pos: tuple[float, float], name: str = "Manuell", mag: str = "na"):
        self.comp_stars.append({"pos": (float(pos[0]), float(pos[1])), "name": name, "mag": mag})
        self.logger.info(f"Vergleichsstern hinzugefügt: {name} bei X={pos[0]:.1f}, Y={pos[1]:.1f} (mag={mag})")

    def remove_comp_star(self, index: int):
        if 0 <= index < len(self.comp_stars):
            removed = self.comp_stars.pop(index)
            self.logger.info(f"Vergleichsstern entfernt: {removed['name']}")

    def clear_comp_stars(self):
        self.comp_stars.clear()
        self.comp_stars_current.clear()

    def reset(self):
        """Versetzt das gesamte Backend sauber in den Startzustand zurück."""
        self.current_image_data = None
        self.current_header = None
        self.current_filepath = None
        self.wcs = None
        self.target_star_initial = None
        self.target_star_current = None
        self.target_star_name = "Unbekannt"
        self.comp_stars.clear()
        self.comp_stars_current.clear()
        self.file_list.clear()
        self.tracking_data.clear()
        self.known_variables.clear()
        self.results_time_raw.clear()
        self.results_delta_mag.clear()
        self.results_filepaths.clear()
        self.results_t_pos.clear()
        self.plot_times.clear()
        self.base_jd = None
        self.tracker.ref_stars = None
        self.tracker.ref_shape = None
        self.logger.info("Sitzung zurückgesetzt. Bereit für neue FITS-Daten.")

    # ------------------------------------------------------------------
    # FITS Laden & Zeitstempel
    # ------------------------------------------------------------------
    def _fix_sip_header(self, header):
        if "A_ORDER" in header and "CTYPE1" in header:
            if not str(header["CTYPE1"]).endswith("-SIP"):
                header["CTYPE1"] = str(header["CTYPE1"]) + "-SIP"
            if not str(header["CTYPE2"]).endswith("-SIP"):
                header["CTYPE2"] = str(header["CTYPE2"]) + "-SIP"

    def _read_obs_time(self, header, fallback_value: float) -> float:
        for key in ("DATE-OBS", "JD", "MJD-OBS"):
            val = header.get(key)
            if val is not None:
                try:
                    if key == "JD":
                        return float(val)
                    if key == "MJD-OBS":
                        return float(Time(float(val), format="mjd").jd)
                    return float(Time(str(val).strip()).jd)
                except Exception:
                    continue
        return float(fallback_value)

    def load_fits_file(self, filepath: str) -> tuple[bool, str]:
        try:
            path = Path(filepath)
            with fits.open(path, memmap=False) as hdul:
                raw_data = hdul[0].data
                if raw_data is None and len(hdul) > 1:
                    raw_data = hdul[1].data
                self.current_image_data = ensure_2d_float(raw_data)
                self.current_header = hdul[0].header.copy()
                self.current_filepath = str(path)

                self._fix_sip_header(self.current_header)
                try:
                    wcs_obj = WCS(self.current_header)
                    self.wcs = wcs_obj if wcs_obj.has_celestial else None
                except Exception:
                    self.wcs = None

            self.target_star_initial = None
            self.target_star_current = None
            self.target_star_name = "Unbekannt"
            self.comp_stars.clear()
            self.comp_stars_current.clear()
            self.tracking_data.clear()
            self.known_variables.clear()

            # Hinweis bei hoher Sättigung (ohne wie MeStar zu blockieren!)
            max_val = float(np.nanmax(self.current_image_data))
            if max_val >= 65000:
                self.logger.info(
                    f"Hinweis: Bild enthält Pixel >= 65000 ADU (Max: {max_val:.0f}). "
                    "VStar Analyzer misst dennoch tolerant weiter."
                )

            self.logger.info(f"Referenz-FITS geladen: {path.name} ({self.current_image_data.shape[1]}x{self.current_image_data.shape[0]} px)")
            return True, "FITS erfolgreich geladen."
        except Exception as e:
            self.logger.exception(f"Fehler beim Laden von {filepath}")
            return False, f"Fehler beim Laden: {e}"

    def load_folder(self, folderpath: str) -> tuple[bool, str]:
        folder = Path(folderpath)
        if not folder.is_dir():
            return False, "Ordner existiert nicht."

        valid_suffixes = {".fit", ".fits", ".fts"}
        files = [str(p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in valid_suffixes]
        files.sort()

        if not files:
            return False, "Keine FITS-Dateien in diesem Ordner gefunden."

        self.file_list = files
        self.logger.info(f"Ordner gescannt: {len(files)} FITS-Dateien in '{folder.name}' gefunden.")
        return self.load_fits_file(self.file_list[0])

    # ------------------------------------------------------------------
    # Astrometrie (Plate Solving & Kataloge)
    # ------------------------------------------------------------------
    def run_plate_solve(self, solver_type: str, astap_path: str = "", api_key: str = "") -> tuple[bool, str]:
        if not self.current_filepath:
            return False, "Kein Bild geladen."

        if solver_type == "ASTAP":
            if not astap_path or not Path(astap_path).is_file():
                return False, "ASTAP Pfad ungültig. Bitte in den Einstellungen prüfen."
            try:
                # Bildfeld (FOV in Grad) nach Möglichkeit aus FITS-Header berechnen (sonst 1.5° Fallback)
                fov_arg = "1.5"
                try:
                    fl = float(self.current_header.get("FOCALLEN", 0))
                    px = float(self.current_header.get("XPIXSZ", 0))
                    if fl > 0 and px > 0 and self.current_image_data is not None:
                        calc_fov = (self.current_image_data.shape[0] * px / fl) * 206.265 / 3600.0
                        if 0.1 < calc_fov < 20.0:
                            fov_arg = f"{calc_fov:.2f}"
                except Exception:
                    pass

                cmd = [astap_path, "-f", self.current_filepath, "-fov", fov_arg, "-r", "180"]
                self.logger.info(f"Starte ASTAP Plate-Solve: {' '.join(cmd)}")
                creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
                subprocess.run(cmd, capture_output=True, text=True, creationflags=creationflags)

                wcs_file = Path(self.current_filepath).with_suffix(".wcs")
                if wcs_file.is_file():
                    header = fits.Header.fromtextfile(str(wcs_file))
                    self._fix_sip_header(header)
                    self.wcs = WCS(header)
                    wcs_file.unlink(missing_ok=True)
                    self.logger.info("ASTAP Plate-Solving erfolgreich!")
                    return True, "ASTAP Solving erfolgreich!"
                return False, "ASTAP konnte das Bild nicht lösen."
            except Exception as e:
                self.logger.exception("ASTAP Fehler")
                return False, f"ASTAP Fehler: {e}"

        if solver_type == "Astrometry.net":
            if not api_key:
                return False, "Kein Astrometry.net API-Key eingegeben."
            try:
                self.logger.info("Starte Online Plate-Solving über Astrometry.net...")
                ast = AstrometryNet()
                ast.api_key = api_key
                wcs_header = ast.solve_from_image(
                    self.current_filepath, solve_timeout=120
                )
                if wcs_header:
                    self._fix_sip_header(wcs_header)
                    self.wcs = WCS(wcs_header)
                    self.logger.info("Astrometry.net Plate-Solving erfolgreich!")
                    return True, "Astrometry.net Solving erfolgreich!"
                return False, "Astrometry.net Timeout oder fehlgeschlagen."
            except Exception as e:
                self.logger.exception("Astrometry.net Fehler")
                return False, f"Astrometry.net Fehler: {e}"

        return False, f"Unbekannter Solver: {solver_type}"

    def identify_star(self, x: float, y: float) -> tuple[str | None, str]:
        if self.wcs is None or not self.wcs.has_celestial:
            return None, "Astrometrie fehlt! Bitte erst 'Plate-Solve' ausführen."

        coord_str = "Unbekannt"
        try:
            ra, dec = self.wcs.pixel_to_world_values(x, y)
            coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame="icrs")
            coord_str = coord.to_string("hmsdms")

            custom_simbad = Simbad()
            custom_simbad.add_votable_fields("otype")
            result = custom_simbad.query_region(coord, radius=1.5 * u.arcmin)

            if result is not None and len(result) > 0:
                name_col = next((c for c in result.colnames if "MAIN_ID" in c.upper() or "ID" in c.upper()), result.colnames[0])
                otype_col = next((c for c in result.colnames if "OTYPE" in c.upper()), None)

                name = result[name_col][0]
                otype = result[otype_col][0] if otype_col else "Star"
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")
                if isinstance(otype, bytes):
                    otype = otype.decode("utf-8", errors="ignore")
                return coord_str, f"{name} ({otype})"
            return coord_str, "Kein bekannter Stern im Umkreis."
        except Exception as e:
            self.logger.warning(f"SIMBAD Abfrage fehlgeschlagen: {e}")
            return coord_str, f"SIMBAD Fehler: {e}"

    def _query_vizier(self, coord, radius, catalog: str, columns=None, column_filters=None, row_limit: int = 400):
        """Fragt VizieR robust über mehrere Spiegelserver mit jeweils neuer Instanz ab."""
        servers = ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr", "vizier.nao.ac.jp")
        last_err = None
        for server in servers:
            try:
                kwargs = {"row_limit": row_limit, "vizier_server": server}
                if columns is not None:
                    kwargs["columns"] = columns
                if column_filters is not None:
                    kwargs["column_filters"] = column_filters
                v = Vizier(**kwargs)
                return v.query_region(coord, radius=radius, catalog=catalog)
            except Exception as exc:
                last_err = exc
                self.logger.debug(f"VizieR-Server '{server}' für {catalog} fehlgeschlagen: {exc}")
        if last_err is not None:
            raise last_err
        return None

    def find_all_variables(self) -> tuple[bool, str, list]:
        if self.wcs is None or not self.wcs.has_celestial or self.current_image_data is None:
            return False, "Astrometrie fehlt!", []
        try:
            h, w = self.current_image_data.shape
            ra_cen, dec_cen = self.wcs.pixel_to_world_values(w / 2, h / 2)
            center_coord = SkyCoord(ra=ra_cen, dec=dec_cen, unit=(u.deg, u.deg), frame="icrs")

            self.logger.info("Frage AAVSO VSX Katalog über VizieR ab...")
            results = self._query_vizier(center_coord, radius=0.8 * u.deg, catalog="B/vsx/vsx", row_limit=5000)

            if not results or len(results) == 0:
                return False, "Keine Veränderlichen im Bildfeld gefunden.", []

            vsx_table = results[0]
            self.known_variables.clear()
            name_col = "Name" if "Name" in vsx_table.colnames else vsx_table.colnames[0]
            type_col = "Type" if "Type" in vsx_table.colnames else None
            ra_col = "_RAJ2000" if "_RAJ2000" in vsx_table.colnames else "RAJ2000"
            dec_col = "_DEJ2000" if "_DEJ2000" in vsx_table.colnames else "DEJ2000"
            spam_prefixes = ("Gaia DR", "ZTF J", "CRTS J", "ATO J", "ASASSN", "WISE J", "CSS J", "TIC ")

            for row in vsx_table:
                name = row[name_col]
                if np.ma.is_masked(name):
                    continue
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")
                if any(prefix in str(name) for prefix in spam_prefixes):
                    continue

                otype = row[type_col] if type_col and not np.ma.is_masked(row[type_col]) else "Var"
                if isinstance(otype, bytes):
                    otype = otype.decode("utf-8", errors="ignore")

                ra_val, dec_val = row[ra_col], row[dec_col]
                if isinstance(ra_val, (str, bytes)):
                    ra_s = ra_val.decode("utf-8") if isinstance(ra_val, bytes) else ra_val
                    dec_s = dec_val.decode("utf-8") if isinstance(dec_val, bytes) else dec_val
                    c_coord = SkyCoord(ra=ra_s, dec=dec_s, unit=(u.hourangle, u.deg))
                else:
                    c_coord = SkyCoord(ra=ra_val, dec=dec_val, unit=(u.deg, u.deg), frame="icrs")

                px, py = self.wcs.world_to_pixel(c_coord)
                if 0 <= px < w and 0 <= py < h:
                    snap_pos, is_ok = micro_centroid(self.current_image_data, (px, py), box=40)
                    if is_ok:
                        px, py = snap_pos
                    self.known_variables.append((float(px), float(py), str(name), str(otype)))

            self.logger.info(f"VSX-Suche abgeschlossen: {len(self.known_variables)} bekannte Veränderliche gefunden.")
            return True, f"{len(self.known_variables)} Variablen gefunden!", self.known_variables
        except Exception as e:
            self.logger.exception("Fehler bei VSX-Suche")
            return False, f"VSX-Fehler: {e}", []

    def find_smart_comparison_stars(self, target_x: float, target_y: float, max_stars: int = 5) -> tuple[bool, list[dict], str]:
        """
        Sucht bis zu `max_stars` stabile Vergleichssterne über Gaia DR3 (Ensemble).
        Übernimmt die MeStar-Qualitätsidee: Filtert hohe RUWE-Werte (> 1.4) und bekannte VSX-Variablen aus!
        """
        if self.wcs is None or not self.wcs.has_celestial or self.current_image_data is None:
            return False, [], "Astrometrie fehlt! Bitte erst Plate-Solve ausführen."

        try:
            ra, dec = self.wcs.pixel_to_world_values(target_x, target_y)
            t_coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame="icrs")
            target_mag = None

            self.logger.info("Suche optimales Vergleichsstern-Ensemble in Gaia DR3 (inkl. RUWE-Check)...")

            # 1. Versuch: Zielstern-Helligkeit in Gaia DR3 (mit 30" Radius & Mirror-Fallback)
            for server in (None, "vizier.cfa.harvard.edu"):
                try:
                    v_t = Vizier(columns=["Gmag"], row_limit=20) if server is None else Vizier(
                        columns=["Gmag"], row_limit=20, vizier_server=server
                    )
                    res = v_t.query_region(t_coord, radius=30 * u.arcsec, catalog="I/355/gaiadr3")
                    if res and len(res) > 0:
                        mags = [float(r["Gmag"]) for r in res[0] if not np.ma.is_masked(r["Gmag"])]
                        if mags:
                            target_mag = min(mags)
                            break
                except Exception as exc:
                    self.logger.debug(f"Gaia Zielstern-Abfrage ({server or 'default'}) fehlgeschlagen: {exc}")

            # 2. Versuch: Backup über VSX-Katalog
            if target_mag is None:
                try:
                    v_vsx = Vizier(columns=["max"], row_limit=10)
                    vsx_res = v_vsx.query_region(t_coord, radius=30 * u.arcsec, catalog="B/vsx/vsx")
                    if vsx_res and len(vsx_res) > 0:
                        mags = []
                        for r in vsx_res[0]:
                            if not np.ma.is_masked(r["max"]):
                                clean = str(r["max"]).strip("Vp<>() ")
                                try:
                                    mags.append(float(clean))
                                except ValueError:
                                    pass
                        if mags:
                            target_mag = min(mags)
                            self.logger.info(f"Zielstern-Helligkeit aus VSX-Backup ermittelt: ~{target_mag:.2f} mag")
                except Exception:
                    pass

            # 3. Fallback: Falls Katalog-Mag fehlt, vergleichen wir direkt anhand des gemessenen Bildflusses!
            target_flux_ref = self._measure_star(self.current_image_data, (target_x, target_y))
            if target_mag is not None:
                mag_filter = f"{target_mag - 1.5}..{target_mag + 4.5}"
            else:
                self.logger.info("Zielstern nicht in Gaia/VSX-Helligkeit gefunden – nutze Bildfluss-Abgleich.")
                mag_filter = "<14.5"

            neighbors_res = self._query_vizier(
                t_coord,
                radius=30 * u.arcmin,
                catalog="I/355/gaiadr3",
                columns=["Source", "_RAJ2000", "_DEJ2000", "Gmag", "RUWE"],
                column_filters={"Gmag": mag_filter},
                row_limit=400,
            )

            if not neighbors_res or len(neighbors_res) == 0:
                return False, [], "Keine passenden Nachbarsterne in Gaia DR3 gefunden."

            gaia_table = neighbors_res[0]
            h, w = self.current_image_data.shape
            # 12% Sicherheitsabstand zum Bildrand gegen Bildfelddrehung / Stack-Ränder
            margin_x = max(60, int(w * 0.12))
            margin_y = max(60, int(h * 0.12))
            candidates = []

            for row in gaia_table:
                if np.ma.is_masked(row["Gmag"]):
                    continue
                # MeStar-Qualitätsfilter: Doppelsterne/unsaubere Astrometrie (RUWE > 1.4) meiden
                if "RUWE" in gaia_table.colnames and not np.ma.is_masked(row["RUWE"]):
                    if float(row["RUWE"]) > 1.4:
                        continue

                cand_mag = float(row["Gmag"])
                if target_mag is not None:
                    mag_diff = abs(cand_mag - target_mag)
                else:
                    mag_diff = 0.0

                c_coord = SkyCoord(ra=row["_RAJ2000"], dec=row["_DEJ2000"], unit=(u.deg, u.deg), frame="icrs")
                px, py = self.wcs.world_to_pixel(c_coord)
                if not (margin_x <= px < w - margin_x and margin_y <= py < h - margin_y):
                    continue

                snap_pos, is_ok = micro_centroid(self.current_image_data, (px, py), box=30)
                if not is_ok:
                    continue
                px, py = snap_pos

                # Mindestabstand zum Zielstern
                if np.hypot(px - target_x, py - target_y) < 40:
                    continue

                # Bekannte VSX-Veränderliche ausschließen
                if any(np.hypot(px - vx, py - vy) < 12 for vx, vy, _, _ in self.known_variables):
                    continue

                if target_mag is None and target_flux_ref > 0:
                    c_flux = self._measure_star(self.current_image_data, (px, py))
                    if c_flux <= 0:
                        continue
                    mag_diff = abs(-2.5 * np.log10(c_flux / target_flux_ref))

                gaia_id = str(row["Source"]) if "Source" in gaia_table.colnames else "Unbekannt"
                candidates.append({
                    "pos": (float(px), float(py)),
                    "name": f"Gaia DR3 {gaia_id}",
                    "mag": f"{cand_mag:.3f}",
                    "mag_diff": mag_diff,
                })

            # Nach geringster Helligkeitsdifferenz sortieren & Mindestabstand zwischen Vergleichssternen sichern
            candidates.sort(key=lambda c: c["mag_diff"])
            selected: list[dict] = []
            for cand in candidates:
                cx, cy = cand["pos"]
                if all(np.hypot(cx - s["pos"][0], cy - s["pos"][1]) >= 35 for s in selected):
                    selected.append({"pos": cand["pos"], "name": cand["name"], "mag": cand["mag"]})
                if len(selected) >= max_stars:
                    break

            if not selected:
                return False, [], "Keine geeigneten, konstanten Vergleichssterne im Bildfeld gefunden."

            mag_info = f"~{target_mag:.2f} mag" if target_mag is not None else "Fluss-Abgleich"
            self.logger.info(f"Auto-Ensemble gefunden: {len(selected)} stabile Gaia-DR3-Sterne (Ziel: {mag_info}).")
            return True, selected, f"Ziel ({mag_info}) | {len(selected)} stabile Vergleichssterne (RUWE <= 1.4) ausgewählt."
        except Exception as e:
            self.logger.exception("Fehler bei Auto-Ensemble Suche")
            return False, [], f"Gaia-Suche fehlgeschlagen: {e}"

    # ------------------------------------------------------------------
    # Photometrie & Globales Tracking
    # ------------------------------------------------------------------
    def _measure_star(self, data: np.ndarray, pos: tuple[float, float]) -> float:
        try:
            aperture = CircularAperture(pos, r=self.aperture_r)
            annulus = CircularAnnulus(pos, r_in=self.annulus_in, r_out=self.annulus_out)
            stats = ApertureStats(data, annulus)
            bkg_median = float(stats.median)
            phot_table = aperture_photometry(data, aperture)
            raw_flux = float(phot_table["aperture_sum"][0])
            final_flux = raw_flux - (bkg_median * aperture.area)
            return final_flux if np.isfinite(final_flux) and final_flux > 0 else -1.0
        except Exception:
            return -1.0

    def prepare_batch_tracking(self) -> int:
        """Bereitet das globale Sternmuster-Tracking anhand des Referenzbildes vor."""
        if self.current_image_data is None:
            raise ValueError("Kein Referenzbild geladen.")
        self.tracking_data.clear()
        return self.tracker.set_reference(self.current_image_data)

    def analyze_single_file(self, filepath: str, fallback_index: int) -> tuple[bool, float, float]:
        """
        Misst ein einzelnes FITS-Bild mithilfe des globalen Sternmuster-Trackers
        und berechnet die Ensemble-Differenzhelligkeit (Zielstern gegen Summe aller Vergleichssterne).
        """
        ref_points = [self.target_star_initial] + [c["pos"] for c in self.comp_stars]

        try:
            with fits.open(filepath, memmap=False) as hdul:
                raw_data = hdul[0].data
                if raw_data is None and len(hdul) > 1:
                    raw_data = hdul[1].data
                data = ensure_2d_float(raw_data)
                header = hdul[0].header
                obs_time = self._read_obs_time(header, fallback_index)

            if fallback_index == 0 and Path(filepath) == Path(self.current_filepath or ""):
                t_pos, _ = micro_centroid(data, self.target_star_initial, box=14)
                c_positions = [micro_centroid(data, c["pos"], box=14)[0] for c in self.comp_stars]
                align_ok = True
                align_info = {"matched_stars": len(self.tracker.ref_stars or []), "rotation_deg": 0.0, "shift_x": 0.0, "shift_y": 0.0}
            else:
                mapped, align_ok, align_info = self.tracker.transform_points(data, ref_points, refine_centroid=True)
                if align_ok and mapped:
                    t_pos = mapped[0]
                    c_positions = mapped[1:]
                else:
                    t_pos = self.target_star_initial
                    c_positions = [c["pos"] for c in self.comp_stars]

            self.target_star_current = t_pos
            self.comp_stars_current = c_positions

            t_flux = self._measure_star(data, t_pos) if align_ok else -1.0
            c_fluxes = [self._measure_star(data, cp) for cp in c_positions] if align_ok else []

            all_comps_ok = len(c_fluxes) > 0 and all(f > 0 for f in c_fluxes)
            is_valid = bool(align_ok and t_flux > 0 and all_comps_ok)

            if is_valid:
                # Klassische Ensemble-Photometrie: Zielstern gegen Summe der Vergleichsflüsse
                # (bei 1 Vergleichsstern exakt identisch mit dem bisherigen Verfahren)
                ensemble_flux = sum(c_fluxes)
                delta_mag = float(-2.5 * np.log10(t_flux / ensemble_flux))
            else:
                delta_mag = 0.0

            self.tracking_data.append({
                "filepath": filepath,
                "obs_time": obs_time,
                "t_pos": t_pos,
                "c_positions": c_positions,
                "valid": is_valid,
                "delta_mag": delta_mag,
                "align_info": align_info,
            })
            return is_valid, obs_time, delta_mag

        except Exception as e:
            self.logger.debug(f"Frame {fallback_index + 1} fehlgeschlagen ({Path(filepath).name}): {e}")
            self.tracking_data.append({
                "filepath": filepath,
                "obs_time": float(fallback_index),
                "t_pos": self.target_star_initial,
                "c_positions": [c["pos"] for c in self.comp_stars],
                "valid": False,
                "delta_mag": 0.0,
                "align_info": {"error": str(e)},
            })
            return False, float(fallback_index), 0.0

    def recalculate_from_tracking_data(self) -> tuple[bool, dict | str]:
        """Berechnet HJD-Korrektur, 3-Sigma-Ausreißer-Clipping und Statistik."""
        raw_times, raw_mags, raw_files, raw_tpos = [], [], [], []

        target_coord = None
        if self.wcs and self.wcs.has_celestial and self.target_star_initial:
            try:
                ra, dec = self.wcs.pixel_to_world_values(*self.target_star_initial)
                target_coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame="icrs")
            except Exception:
                pass

        for frame in self.tracking_data:
            if not frame["valid"]:
                continue
            obs_time = frame["obs_time"]
            if target_coord and obs_time > 2000000:
                try:
                    t = Time(obs_time, format="jd")
                    ltt = t.light_travel_time(target_coord, kind="heliocentric")
                    obs_time = float((t + ltt).jd)
                except Exception:
                    pass
            raw_times.append(obs_time)
            raw_mags.append(frame["delta_mag"])
            raw_files.append(frame["filepath"])
            raw_tpos.append(frame["t_pos"])

        # Chronologisch sortieren
        if raw_times:
            order = np.argsort(raw_times)
            raw_times = [raw_times[i] for i in order]
            raw_mags = [raw_mags[i] for i in order]
            raw_files = [raw_files[i] for i in order]
            raw_tpos = [raw_tpos[i] for i in order]

        if len(raw_mags) > 10:
            clipped = sigma_clip(raw_mags, sigma=3.0, maxiters=3)
            mask = ~np.ma.getmaskarray(clipped)
            self.results_time_raw = np.array(raw_times)[mask].tolist()
            self.results_delta_mag = np.array(raw_mags)[mask].tolist()
            self.results_filepaths = [f for f, keep in zip(raw_files, mask) if keep]
            self.results_t_pos = [p for p, keep in zip(raw_tpos, mask) if keep]
        else:
            self.results_time_raw = raw_times
            self.results_delta_mag = raw_mags
            self.results_filepaths = raw_files
            self.results_t_pos = raw_tpos

        # Plot-Zeitachse vorbereiten
        if self.results_time_raw and self.results_time_raw[0] > 2400000:
            self.base_jd = int(self.results_time_raw[0])
            self.plot_times = [t - self.base_jd for t in self.results_time_raw]
        else:
            self.base_jd = None
            self.plot_times = list(self.results_time_raw)

        return self.calculate_statistics()

    def calculate_statistics(self) -> tuple[bool, dict | str]:
        if len(self.results_delta_mag) < 5:
            return False, "Zu wenige gültige Messpunkte (< 5)."

        y = np.array(self.results_delta_mag)
        t = np.array(self.results_time_raw)

        mag_faintest = float(np.percentile(y, 99))
        mag_brightest = float(np.percentile(y, 1))
        amplitude = mag_faintest - mag_brightest

        period_str = "N/A"
        try:
            ls = LombScargle(t, y)
            frequency, power = ls.autopower()
            best_period = 1.0 / frequency[np.argmax(power)]
            if t[0] > 2000000:
                hours = best_period * 24.0
                period_str = f"{hours:.2f} Stunden" if hours >= 2 else f"{hours * 60:.1f} Min"
            else:
                period_str = f"{best_period:.1f} Bilder"
        except Exception:
            pass

        return True, {
            "min_mag": mag_faintest,
            "max_mag": mag_brightest,
            "amplitude": amplitude,
            "period": period_str,
        }