import os
import glob
import subprocess
import json
import numpy as np
import cv2  
import matplotlib.pyplot as plt

import warnings
from astropy.wcs import FITSFixedWarning
warnings.simplefilter('ignore', category=FITSFixedWarning)

from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u

from astroquery.simbad import Simbad
from astroquery.astrometry_net import AstrometryNet 
from astroquery.vizier import Vizier

from photutils.centroids import centroid_com
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry, ApertureStats
from astropy.timeseries import LombScargle
from astropy.stats import sigma_clip

class AstroBackend:
    def __init__(self):
        self.current_image_data = None
        self.current_header = None
        self.current_filepath = None 
        self.wcs = None 
        self.current_image_data = None
        
        self.target_star_initial = None 
        self.comp_star_initial = None
        self.target_star_current = None
        self.comp_star_current = None
        
        self.target_star_name = "Unbekannt"
        self.comp_star_name = "na"
        self.comp_star_mag = "na"
        
        self.global_template = None
        self.tpl_x1 = 0
        self.tpl_y1 = 0
        
        self.tracking_data = [] 
        
        self.file_list = []
        self.results_time_raw = [] 
        self.results_delta_mag = []
        self.plot_times = [] 
        self.known_variables = []
        
        # --- NEU: Schalter für statisches Tracking ---
        self.use_static_tracking = False
        
        # --- NEU: Einstellbare Photometrie-Radien ---
        self.aperture_r = 6
        self.annulus_in = 10
        self.annulus_out = 15
        
    def export_bav_format_c(self, filepath, var_name, bav_obs, filter_band, comp_name="na", comp_mag="na", remarks="na"):
        if not self.results_time_raw or not self.results_delta_mag:
            return False, "Keine Daten zum Exportieren."
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("#TYPE=Extended\n")
                f.write("#DELIM=|\n")
                f.write(f"#BAVOBS={bav_obs}\n")
                f.write("#OBSCODE=\n")
                f.write("#OBSTYPE=CCD\n")
                f.write("#DATE=HJD\n")
                f.write("#SOFTWARE=VStar Analyzer v2.0\n")
                f.write("#BAVCAT=\n")

                for t, mag in zip(self.results_time_raw, self.results_delta_mag):
                    calc_mag = mag
                    if comp_mag != "na":
                        try:
                            calc_mag = mag + float(comp_mag.replace(',', '.'))
                        except ValueError:
                            pass
                    
                    line = f"{var_name}|{t:.5f}|{calc_mag:.3f}|na|{filter_band}|no|dif|{comp_name}|{comp_mag}|na|na|na|na|na|{remarks}\n"
                    f.write(line)
            return True, "BAV Format C erfolgreich exportiert."
        except Exception as e:
            return False, f"Fehler beim Export: {e}"

    def export_bav_report(self, filepath, filter_band):
        if not self.results_time_raw or not self.results_delta_mag:
            return False, "Keine Daten zum Exportieren."
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("#BAV-Report\n")
                f.write(f"#Rem = Filter: {filter_band}\n")
                for t, mag in zip(self.results_time_raw, self.results_delta_mag):
                    f.write(f"{t:.5f} {mag:.3f}\n")
            return True, "BAV Report erfolgreich exportiert."
        except Exception as e:
            return False, f"Fehler beim Export: {e}"    

    def export_bav_lightcurve_png(self, filepath, var_name, bav_obs, filter_band, comp_name, comp_mag, extremum="min", remarks="na"):
        if not self.results_time_raw or not self.results_delta_mag:
            return False, "Keine Daten für den Plot."
        
        try:
            # Wir zwingen Matplotlib für diesen Export in den Standard-Modus (weiß)
            with plt.style.context('default'):
                # DIN A5 Hochformat-Proportionen
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor('white')
                
                # Graphen-Bereich in der oberen Hälfte
                ax = fig.add_axes([0.15, 0.45, 0.75, 0.4])
                ax.set_facecolor('white')
                
                t = np.array(self.results_time_raw)
                y = np.array(self.results_delta_mag)
                
                # Scatter-Plot der rohen Messpunkte
                ax.plot(t, y, marker='d', markersize=4, linestyle='', color='black', alpha=0.5, label='Messwerte')
                
                ax.invert_yaxis()  # Helligkeit: kleinerer Wert = heller (weiter oben)
                ax.set_ylabel(f"delta mag ({filter_band}) instr", weight='bold', color='black')
                ax.set_xlabel("JD heliozentrisch (UTC)", weight='bold', color='black')
                ax.tick_params(colors='black')
                ax.grid(True, linestyle=':', color='gray', alpha=0.5)

                # --- NEU: Lokale Parabel für das exakte Extremum ---
                # 1. Grobes Extremum finden (geglättet, um Ausreißer zu ignorieren!)
                # Erst zeitlich sortieren, damit die Glättung funktioniert
                sort_idx = np.argsort(t)
                t_sorted = t[sort_idx]
                y_sorted = y[sort_idx]
                
                # Gleitenden Durchschnitt berechnen (wie in der GUI-Vorschau)
                w_size = max(3, min(25, len(y_sorted) // 20))
                pad_left = w_size // 2
                pad_right = w_size - 1 - pad_left
                y_padded = np.pad(y_sorted, (pad_left, pad_right), mode='edge')
                y_smooth = np.convolve(y_padded, np.ones(w_size)/w_size, mode='valid')
                
                # Jetzt das Extremum der GEGLÄTTETEN Kurve suchen
                smooth_idx = np.argmax(y_smooth) if extremum == "min" else np.argmin(y_smooth)
                t_raw_ex = t_sorted[smooth_idx]
                
                # 2. Fenster von ca. 1 Stunde (+/- 0.04 Tage) um das Extremum bilden
                window_mask = np.abs(t - t_raw_ex) < 0.04
                
                # Fallback: Falls zu wenige Bilder gemacht wurden, nimm die nächsten 30 Punkte
                if np.sum(window_mask) < 15:
                    sort_idx = np.argsort(np.abs(t - t_raw_ex))
                    window_mask = sort_idx[:min(len(t), 30)]
                    
                t_win = t[window_mask]
                y_win = y[window_mask]
                
                # 3. Parabel (Polynom 2. Grades) fitten
                t_offset = t_win - t_win[0]
                z = np.polyfit(t_offset, y_win, 2)
                p = np.poly1d(z)
                
                t_eval = np.linspace(t_win.min(), t_win.max(), 1000)
                y_eval = p(t_eval - t_win[0])
                
                # 4. Mathematisch exaktes Minimum/Maximum auf der Kurve finden
                fit_idx = np.argmax(y_eval) if extremum == "min" else np.argmin(y_eval)
                ex_t = t_eval[fit_idx]
                ex_y = y_eval[fit_idx]
                
                # 5. Parabel in den Graphen einzeichnen
                ax.plot(t_eval, y_eval, color='black', linestyle='--', linewidth=2.5, label='Lokaler Fit (Parabel)')
                # ----------------------------------------------------

                # Legende anzeigen
                ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="black", fontsize=8)
                
                for spine in ax.spines.values():
                    spine.set_edgecolor('black')
                
                # Pfeil-Markierung
                arrow_y = ex_y + 0.15 * (np.max(y) - np.min(y)) if extremum == "min" else ex_y - 0.15 * (np.max(y) - np.min(y))
                ax.annotate('', xy=(ex_t, ex_y), xytext=(ex_t, arrow_y),
                            arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
                
                # Kopfbereich (Header)
                date_str = Time(t[0], format='jd').isot.split('T')[0]
                fig.text(0.15, 0.88, f"{var_name}", fontsize=14, weight='bold', ha='left', color='black')
                fig.text(0.9, 0.88, f"{date_str}", fontsize=14, ha='right', color='black')
                
                # Metadaten-Block (Tabelle unterhalb)
                text_x_col1 = 0.15
                text_x_col2 = 0.40
                start_y = 0.38
                line_step = 0.025
                
                ex_label = "Minimum" if extremum == "min" else "Maximum"
                
                lines = [
                    (f"{ex_label}:", f"{ex_t:.4f} HJD"), # <-- HIER: JD in HJD ändern
                    ("Vergl.-Sterne:", f"C = {comp_name} (mag = {comp_mag})"),
                    ("Fotometer, Filter:", f"CCD mit {filter_band}-Filter"),
                    ("Fotometrie mit:", "VStar Analyzer v1.0"),
                    ("Auswertung:", f"Lokale Parabel (Polynom 2)"),
                    ("Luftmasse X =", "Optionale Angabe"),
                    ("Anzahl Messpunkte n =", f"{len(t)}"),
                    ("Beobachter:", f"{bav_obs}"),
                    ("Bemerkungen:", f"{remarks}")
                ]
                
                for i, (col1, col2) in enumerate(lines):
                    y_pos = start_y - (i * line_step)
                    fig.text(text_x_col1, y_pos, col1, fontsize=10, weight='bold' if i == 0 else 'normal', color='black')
                    fig.text(text_x_col2, y_pos, col2, fontsize=10, color='black')
                
                # Unterer Rand
                fig.text(0.15, start_y - (len(lines) + 1) * line_step, "Generiert mit VStar Analyzer für BAV", fontsize=8, color='gray')
                
                fig.savefig(filepath, dpi=200, bbox_inches='tight', facecolor='white')
                plt.close(fig)
                return True, "BAV Lichtkurvenblatt (PNG) erfolgreich erstellt."
        except Exception as e:
            return False, f"Fehler bei Lichtkurvenblatt-Erstellung: {e}"

    def load_fits_file(self, filepath):
        try:
            with fits.open(filepath) as hdul:
                self.current_image_data = hdul[0].data
                self.current_header = hdul[0].header
                self.current_filepath = filepath
                
                # --- NEU: SIP Header Fix (repariert Astrometry/ASTAP Ungenauigkeiten) ---
                if 'A_ORDER' in self.current_header and 'CTYPE1' in self.current_header:
                    if not self.current_header['CTYPE1'].endswith('-SIP'):
                        self.current_header['CTYPE1'] += '-SIP'
                    if not self.current_header['CTYPE2'].endswith('-SIP'):
                        self.current_header['CTYPE2'] += '-SIP'
                # ------------------------------------------------------------------------
                
                try:
                    self.wcs = WCS(self.current_header)
                except:
                    self.wcs = None

            self.target_star_initial = None
            self.comp_star_initial = None
            self.target_star_current = None
            self.comp_star_current = None
            
            self.target_star_name = "Unbekannt"
            self.comp_star_name = "na"
            self.comp_star_mag = "na"
            
            self.global_template = None
            self.tracking_data = []
            self.known_variables = [] 
            return True, "FITS erfolgreich geladen."
        except Exception as e:
            return False, f"Fehler beim Laden: {e}"

    def load_folder(self, folderpath):
        search_path_1 = os.path.join(folderpath, "*.fit")
        search_path_2 = os.path.join(folderpath, "*.fits")
        self.file_list = sorted(glob.glob(search_path_1) + glob.glob(search_path_2))
        
        if not self.file_list:
            return False, "Keine FITS in diesem Ordner."
        return self.load_fits_file(self.file_list[0])

    def run_plate_solve(self, solver_type, astap_path="", api_key=""):
        if not self.current_filepath:
            return False, "Kein Bild geladen."

        if solver_type == "ASTAP":
            if not astap_path or not os.path.exists(astap_path):
                return False, "ASTAP Pfad ungültig."
            try:
                cmd = [astap_path, '-f', self.current_filepath, '-fov', '1.5']
                subprocess.run(cmd, capture_output=True, text=True)
                wcs_file = self.current_filepath.rsplit('.', 1)[0] + '.wcs'
                
                if os.path.exists(wcs_file):
                    header = fits.Header.fromtextfile(wcs_file)
                    
                    # --- NEU: SIP Header Fix ---
                    if 'A_ORDER' in header and 'CTYPE1' in header:
                        if not header['CTYPE1'].endswith('-SIP'):
                            header['CTYPE1'] += '-SIP'
                        if not header['CTYPE2'].endswith('-SIP'):
                            header['CTYPE2'] += '-SIP'
                    # ---------------------------
                    
                    self.wcs = WCS(header)
                    os.remove(wcs_file)
                    return True, "ASTAP Solving erfolgreich!"
                else:
                    return False, "ASTAP konnte das Bild nicht lösen."
            except Exception as e:
                return False, f"ASTAP Fehler: {e}"

        elif solver_type == "Astrometry.net":
            if not api_key:
                return False, "Kein API-Key eingegeben."
            try:
                ast = AstrometryNet()
                ast.api_key = api_key
                wcs_header = ast.solve_from_image(self.current_filepath, force_image_upload=True, solve_timeout=120)
                if wcs_header:
                    self.wcs = WCS(wcs_header)
                    return True, "Astrometry.net Solving erfolgreich!"
                else:
                    return False, "Astrometry.net Timeout oder fehlgeschlagen."
            except Exception as e:
                return False, f"Astrometry.net Fehler: {e}"
        return False, "Unbekannter Solver."

    def identify_star(self, x, y):
        if self.wcs is None or not self.wcs.has_celestial:
            return None, "Astrometrie fehlt! Bitte erst 'Plate-Solve' ausführen."

        coord_str = "Unbekannt"
        try:
            ra, dec = self.wcs.pixel_to_world_values(x, y)
            coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame='icrs')
            coord_str = coord.to_string('hmsdms')
            
            custom_simbad = Simbad()
            custom_simbad.add_votable_fields('otype', 'flux(V)') 
            result = custom_simbad.query_region(coord, radius=2.0 * u.arcmin)
            
            if result is not None and len(result) > 0:
                name_col = 'MAIN_ID' if 'MAIN_ID' in result.colnames else next((c for c in result.colnames if 'ID' in c.upper() or 'NAME' in c.upper()), result.colnames[0])
                otype_col = next((c for c in result.colnames if 'OTYPE' in c.upper()), None)
                name = result[name_col][0]
                if np.ma.is_masked(name): name = "Unknown"
                otype = result[otype_col][0] if otype_col else "Unknown"
                if np.ma.is_masked(otype): otype = "Unknown"
                if isinstance(name, bytes): name = name.decode('utf-8')
                if isinstance(otype, bytes): otype = otype.decode('utf-8')
                return coord_str, f"{name} ({otype})"
            else:
                return coord_str, "Kein bekannter Stern im engen Umkreis."
        except Exception as e:
            return coord_str, f"SIMBAD Fehler: {e}"

    def find_all_variables(self):
        if self.wcs is None or not self.wcs.has_celestial:
            return False, "Astrometrie fehlt!", []
        try:
            h, w = self.current_image_data.shape
            ra_cen, dec_cen = self.wcs.pixel_to_world_values(w/2, h/2)
            center_coord = SkyCoord(ra=ra_cen, dec=dec_cen, unit=(u.deg, u.deg), frame='icrs')

            try:
                v = Vizier(row_limit=5000) 
                results = v.query_region(center_coord, radius=0.8 * u.deg, catalog='B/vsx/vsx')
            except Exception:
                v = Vizier(row_limit=5000, vizier_server='vizier.cfa.harvard.edu')
                results = v.query_region(center_coord, radius=0.8 * u.deg, catalog='B/vsx/vsx')
            
            if results is None or len(results) == 0:
                return False, "Keine Variablen gefunden.", []

            vsx_table = results[0] 
            self.known_variables = []
            name_col = 'Name' if 'Name' in vsx_table.colnames else vsx_table.colnames[0]
            type_col = 'Type' if 'Type' in vsx_table.colnames else None
            ra_col = '_RAJ2000' if '_RAJ2000' in vsx_table.colnames else 'RAJ2000'
            dec_col = '_DEJ2000' if '_DEJ2000' in vsx_table.colnames else 'DEJ2000'
            spam_prefixes = ('Gaia DR', 'ZTF J', 'CRTS J', 'ATO J', 'ASASSN', 'WISE J', 'CSS J', 'TIC ')

            for row in vsx_table:
                name = row[name_col]
                if np.ma.is_masked(name): continue
                if isinstance(name, bytes): name = name.decode('utf-8')
                if any(prefix in name for prefix in spam_prefixes): continue
                
                otype = row[type_col] if type_col else "Var"
                if np.ma.is_masked(otype): otype = "Var"
                if isinstance(otype, bytes): otype = otype.decode('utf-8')

                ra_val = row[ra_col]
                dec_val = row[dec_col]

                if isinstance(ra_val, str) or isinstance(ra_val, bytes):
                    if isinstance(ra_val, bytes): ra_val = ra_val.decode('utf-8')
                    if isinstance(dec_val, bytes): dec_val = dec_val.decode('utf-8')
                    c_coord = SkyCoord(ra=ra_val, dec=dec_val, unit=(u.hourangle, u.deg))
                else:
                    c_coord = SkyCoord(ra=ra_val, dec=dec_val, unit=(u.deg, u.deg), frame='icrs')

                px, py = self.wcs.world_to_pixel(c_coord)
                
                if 0 <= px < w and 0 <= py < h:
                    # --- NEU: Auto-Snap korrigiert den WCS-Versatz ---
                    snap_pos, is_ok = self._micro_centroid(self.current_image_data, (px, py), box=60)
                    if is_ok:
                        px, py = snap_pos
                    # -------------------------------------------------
                    
                    self.known_variables.append((float(px), float(py), name, otype))

            if len(self.known_variables) > 0:
                return True, f"{len(self.known_variables)} Variablen gefunden!", self.known_variables
            else:
                return False, "Nur Survey-Variablen gefunden.", []

        except Exception as e:
            return False, f"Fehler: {e}", []

    def find_smart_comparison_star(self, target_x, target_y):
        if self.wcs is None or not self.wcs.has_celestial:
            return False, None, "Astrometrie fehlt!"

        try:
            ra, dec = self.wcs.pixel_to_world_values(target_x, target_y)
            t_coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame='icrs')
            target_mag = None

            # ---------------- AB HIER ERSETZEN ----------------
            # 1. Gaia DR3 fragen (Sucht im Umkreis und nimmt den HELLSTEN Stern)
            try:
                v_gaia_target = Vizier(columns=['Gmag'], row_limit=50)
                res = v_gaia_target.query_region(t_coord, radius=15 * u.arcsec, catalog='I/355/gaiadr3')
                if res and len(res) > 0:
                    # Sammle alle Helligkeiten und filtere leere Einträge heraus
                    mags = [float(row['Gmag']) for row in res[0] if not np.ma.is_masked(row['Gmag'])]
                    if mags:
                        target_mag = min(mags)  # <-- WICHTIG: Nimmt den kleinsten Wert (hellster Stern)
            except: pass

            # 2. VSX Katalog als Backup (Nimmt ebenfalls den hellsten)
            if target_mag is None:
                try:
                    v_vsx = Vizier(columns=['max'], row_limit=10)
                    vsx_res = v_vsx.query_region(t_coord, radius=15 * u.arcsec, catalog='B/vsx/vsx')
                    if vsx_res and len(vsx_res) > 0:
                        mags = []
                        for row in vsx_res[0]:
                            if not np.ma.is_masked(row['max']):
                                m_str = str(row['max']).replace('V', '').replace('p', '').replace('<', '').replace('>', '').replace('(', '').replace(')', '').strip()
                                try: mags.append(float(m_str))
                                except: pass
                        if mags:
                            target_mag = min(mags)
                except: pass

            if target_mag is None:
                return False, None, "Helligkeit des Zielsterns nicht ermittelbar."
            # ---------------- BIS HIER ERSETZEN ----------------

            try:
                v_gaia = Vizier(columns=['Source', '_RAJ2000', '_DEJ2000', 'Gmag'], 
                                column_filters={"Gmag": f"{target_mag-2.0}..{target_mag+2.0}"},
                                row_limit=300)
                
                try:
                    neighbors_res = v_gaia.query_region(t_coord, radius=25 * u.arcmin, catalog='I/355/gaiadr3')
                except:
                    v_gaia.vizier_server = 'vizier.cfa.harvard.edu'
                    neighbors_res = v_gaia.query_region(t_coord, radius=25 * u.arcmin, catalog='I/355/gaiadr3')
                
                if not neighbors_res or len(neighbors_res) == 0:
                    return False, None, "Keine passenden Sterne im Gaia-Katalog gefunden."

                gaia_table = neighbors_res[0]
                best_candidate = None
                min_mag_diff = 999.0

                for row in gaia_table:
                    if np.ma.is_masked(row['Gmag']): continue
                    cand_mag = float(row['Gmag'])
                    mag_diff = abs(cand_mag - target_mag)

                    ra_val = row['_RAJ2000']
                    dec_val = row['_DEJ2000']
                    c_coord = SkyCoord(ra=ra_val, dec=dec_val, unit=(u.deg, u.deg), frame='icrs')
                    px, py = self.wcs.world_to_pixel(c_coord)

                    if 25 <= px < self.current_image_data.shape[1]-25 and 25 <= py < self.current_image_data.shape[0]-25:
                        
                        # --- NEU: Auto-Snap für den Vergleichsstern ---
                        snap_pos, is_ok = self._micro_centroid(self.current_image_data, (px, py), box=60)
                        if not is_ok:
                            continue  # <--- WICHTIG: Wenn der Stern auf dem Bild unsichtbar ist, überspringen!
                        px, py = snap_pos
                        # ----------------------------------------------
                        
                        if abs(px - target_x) > 40 or abs(py - target_y) > 40:
                            is_known_var = False
                            for var_star in self.known_variables:
                                vx, vy, vname, vtype = var_star
                                if abs(px - vx) < 5 and abs(py - vy) < 5:
                                    is_known_var = True
                                    break
                            if not is_known_var and mag_diff < min_mag_diff:
                                min_mag_diff = mag_diff
                                gaia_id = row['Source'] if 'Source' in gaia_table.colnames else "Unbekannt"
                                best_candidate = (float(px), float(py), f"Gaia DR3 {gaia_id}", cand_mag, mag_diff)

                if best_candidate:
                    x, y, name, mag, diff = best_candidate
                    self.comp_star_name = name
                    self.comp_star_mag = f"{mag:.3f}"
                    return True, (x, y), f"Zielstern: ca. {target_mag:.2f} mag\nVergleichsstern gefunden:\n{mag:.2f} mag (Diff: {diff:.2f} mag)"
                else:
                    return False, None, "Kein geeigneter, konstanter Stern im Gaia-Katalog gefunden."

            except Exception as e:
                return False, None, f"Fehler bei Gaia-Abfrage: {e}"

        except Exception as e:
            return False, None, f"Fehler bei Smart-Comp: {e}"

    def _micro_centroid(self, data, pos, box=14):
        x, y = pos
        hx = box // 2
        
        # --- KORREKTUR: Ausdrückliche Umwandlung in float ---
        xi, yi = int(round(float(x))), int(round(float(y)))
        # ----------------------------------------------------
        
        y1, y2 = max(0, yi - hx), min(data.shape[0], yi + hx)
        x1, x2 = max(0, xi - hx), min(data.shape[1], xi + hx)
        cutout = data[y1:y2, x1:x2].astype(float)

        if cutout.size < 9: return pos, False

        bkg = np.median(cutout)
        clean = cutout - bkg
        
        peak = np.max(clean)
        if peak <= 0: return pos, False
        clean[clean < 0.2 * peak] = 0

        if np.sum(clean) > 0:
            try:
                xc, yc = centroid_com(clean)
                final_x = x1 + xc
                final_y = y1 + yc
                return (final_x, final_y), True
            except: pass
        return pos, False

    def _measure_star(self, data, pos):
        try:
            aperture = CircularAperture(pos, r=self.aperture_r)
            annulus = CircularAnnulus(pos, r_in=self.annulus_in, r_out=self.annulus_out)
            stats = ApertureStats(data, annulus)
            bkg_median = stats.median
            phot_table = aperture_photometry(data, aperture)
            raw_flux = phot_table['aperture_sum'][0]
            final_flux = raw_flux - (bkg_median * aperture.area)
            return final_flux if final_flux > 0 else -1
        except:
            return -1

    def analyze_single_file(self, filepath, fallback_index):
        try:
            with fits.open(filepath) as hdul:
                data, header = hdul[0].data, hdul[0].header
                
                obs_time = None
                for key in ['DATE-OBS', 'JD', 'MJD-OBS']:
                    if key in header:
                        try:
                            obs_time = Time(header[key]).jd
                            break
                        except: pass
                if obs_time is None: obs_time = fallback_index
                
                if fallback_index == 0:
                    tx, ty = int(self.target_star_initial[0]), int(self.target_star_initial[1])
                    h_size = 120
                    self.tpl_y1 = max(0, ty - h_size)
                    self.tpl_y2 = min(data.shape[0], ty + h_size)
                    self.tpl_x1 = max(0, tx - h_size)
                    self.tpl_x2 = min(data.shape[1], tx + h_size)
                    
                    self.global_template = data[self.tpl_y1:self.tpl_y2, self.tpl_x1:self.tpl_x2].astype(np.float32)
                    self.target_star_current = self.target_star_initial
                    self.comp_star_current = self.comp_star_initial
                    
                    t_flux = self._measure_star(data, self.target_star_current)
                    c_flux = self._measure_star(data, self.comp_star_current)
                    
                    is_valid = t_flux > 0 and c_flux > 0
                    delta_mag = -2.5 * np.log10(t_flux / c_flux) if is_valid else 0
                    
                    self.tracking_data.append({
                        "filepath": filepath, "obs_time": obs_time, 
                        "t_pos": self.target_star_current, "c_pos": self.comp_star_current, 
                        "valid": is_valid, "delta_mag": delta_mag
                    })
                    return is_valid, obs_time, delta_mag

                # ... (oberhalb bleibt alles gleich, inkl. dem if fallback_index == 0 Block) ...

                # --- NEU: Tracking-Weiche ---
                if self.use_static_tracking:
                    # ROCK SOLID MODE: Wir nehmen für jedes Bild stur die exakten Klicks vom 1. Bild
                    self.target_star_current = self.target_star_initial
                    self.comp_star_current = self.comp_star_initial
                    t_ok, c_ok = True, True
                    
                else:
                    # CLASSIC MODE: Template Matching & Micro Centroiding
                    tx, ty = int(self.target_star_initial[0]), int(self.target_star_initial[1])
                    s_size = 350
                    sy1 = max(0, ty - s_size)
                    sy2 = min(data.shape[0], ty + s_size)
                    sx1 = max(0, tx - s_size)
                    sx2 = min(data.shape[1], tx + s_size)
                    
                    search_area = data[sy1:sy2, sx1:sx2].astype(np.float32)
                    
                    t_ok, c_ok = False, False
                    if search_area.shape[0] >= self.global_template.shape[0] and search_area.shape[1] >= self.global_template.shape[1]:
                        res = cv2.matchTemplate(search_area, self.global_template, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, max_loc = cv2.minMaxLoc(res)

                        if max_val >= 0.2:
                            match_full_x = sx1 + max_loc[0]
                            match_full_y = sy1 + max_loc[1]
                            drift_x = match_full_x - self.tpl_x1
                            drift_y = match_full_y - self.tpl_y1

                            t_rough = (self.target_star_initial[0] + drift_x, self.target_star_initial[1] + drift_y)
                            c_rough = (self.comp_star_initial[0] + drift_x, self.comp_star_initial[1] + drift_y)

                            t_pos, t_ok = self._micro_centroid(data, t_rough)
                            c_pos, c_ok = self._micro_centroid(data, c_rough)

                    self.target_star_current = t_pos if t_ok else self.target_star_current
                    self.comp_star_current = c_pos if c_ok else self.comp_star_current
                # ------------------------------

                t_flux = self._measure_star(data, self.target_star_current)
                c_flux = self._measure_star(data, self.comp_star_current)
                
                is_valid = t_ok and c_ok and t_flux > 0 and c_flux > 0
                delta_mag = -2.5 * np.log10(t_flux / c_flux) if is_valid else 0
                
                self.tracking_data.append({
                    "filepath": filepath, "obs_time": obs_time, 
                    "t_pos": self.target_star_current, "c_pos": self.comp_star_current, 
                    "valid": is_valid, "delta_mag": delta_mag
                })
                
                if is_valid: return True, obs_time, delta_mag
                return False, obs_time, 0
                
        except Exception as e:
            self.tracking_data.append({
                "filepath": filepath, "obs_time": fallback_index, 
                "t_pos": self.target_star_initial, "c_pos": self.comp_star_initial, 
                "valid": False, "delta_mag": 0
            })
            return False, 0, str(e)

    def remeasure_frame(self, index, t_pos, c_pos):
        if 0 <= index < len(self.tracking_data):
            frame = self.tracking_data[index]
            try:
                with fits.open(frame["filepath"]) as hdul:
                    data = hdul[0].data
                    t_pos_refined, _ = self._micro_centroid(data, t_pos, box=14)
                    c_pos_refined, _ = self._micro_centroid(data, c_pos, box=14)
                    
                    frame["t_pos"] = t_pos_refined
                    frame["c_pos"] = c_pos_refined
                    
                    t_flux = self._measure_star(data, t_pos_refined)
                    c_flux = self._measure_star(data, c_pos_refined)
                    
                    if t_flux > 0 and c_flux > 0:
                        frame["valid"] = True
                        frame["delta_mag"] = -2.5 * np.log10(t_flux / c_flux)
                    else:
                        frame["valid"] = False
                        frame["delta_mag"] = 0
            except:
                frame["valid"] = False

    def recalculate_from_tracking_data(self):
        raw_times = []
        raw_mags = []
        raw_filepaths = []
        raw_t_pos = []
        
        # Koordinaten des Zielsterns für die HJD-Korrektur ermitteln
        target_coord = None
        if self.wcs and self.wcs.has_celestial and self.target_star_initial:
            try:
                ra, dec = self.wcs.pixel_to_world_values(*self.target_star_initial)
                target_coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame='icrs')
            except:
                pass

        for frame in self.tracking_data:
            if frame["valid"]:
                obs_time = frame["obs_time"]
                
                # Automatische HJD-Konvertierung (Lichtlaufzeitkorrektur)
                if target_coord and obs_time > 2000000:
                    try:
                        t = Time(obs_time, format='jd')
                        ltt = t.light_travel_time(target_coord, kind='heliocentric')
                        obs_time = (t + ltt).jd
                    except:
                        pass
                        
                raw_times.append(obs_time)
                raw_mags.append(frame["delta_mag"])
                raw_filepaths.append(frame["filepath"])
                raw_t_pos.append(frame["t_pos"])
                
        # Sigma Clipping für Ausreißer (entfernt Werte > 3 Standardabweichungen)
        if len(raw_mags) > 10:
            clipped = sigma_clip(raw_mags, sigma=3.0, maxiters=3)
            mask = ~np.ma.getmaskarray(clipped) 
            
            self.results_time_raw = np.array(raw_times)[mask].tolist()
            self.results_delta_mag = np.array(raw_mags)[mask].tolist()
            self.results_filepaths = np.array(raw_filepaths)[mask].tolist()
            self.results_t_pos = np.array(raw_t_pos)[mask].tolist()
        else:
            self.results_time_raw = raw_times
            self.results_delta_mag = raw_mags
            self.results_filepaths = raw_filepaths
            self.results_t_pos = raw_t_pos
            
        return self.calculate_statistics()

    def calculate_statistics(self):
        if len(self.results_delta_mag) < 5:
            return False, "Zu wenige Messpunkte."
        
        y = np.array(self.results_delta_mag)
        t = np.array(self.results_time_raw)
        
        mag_faintest = np.percentile(y, 99) 
        mag_brightest = np.percentile(y, 1) 
        amplitude = mag_faintest - mag_brightest
        
        period_str = "N/A"
        try:
            ls = LombScargle(t, y)
            frequency, power = ls.autopower()
            best_frequency = frequency[np.argmax(power)]
            best_period = 1.0 / best_frequency
            if t[0] > 2000000:
                hours = best_period * 24
                period_str = f"{hours:.2f} Stunden" if hours >= 2 else f"{hours * 60:.1f} Min"
            else:
                period_str = f"{best_period:.1f} Bilder"
        except: pass

        return True, {
            "min_mag": mag_faintest,
            "max_mag": mag_brightest,
            "amplitude": amplitude,
            "period": period_str
        }
        
    def export_animated_timelapse(self, output_mp4, progress_callback=None):
        if not hasattr(self, 'results_filepaths') or not self.results_time_raw:
            return False, "Keine Daten für ein Video vorhanden."
            
        try:
            import cv2
            import numpy as np
            import subprocess
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from astropy.io import fits

            # FFmpeg Command vorbereiten
            fps = 15
            ffmpeg_cmd = [
                'ffmpeg', '-y', '-f', 'image2pipe', '-vcodec', 'png', '-r', str(fps),
                '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', output_mp4
            ]
            
            process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

            # Extrahiere die gefilterten Daten für den Plot
            x_data = self.plot_times
            y_data = self.results_delta_mag
            
            # Statistik für die Hilfslinien berechnen
            val_brightest = np.min(y_data)
            val_faintest = np.max(y_data) 
            val_median = np.median(y_data) 
            
            # Gleitenden Durchschnitt berechnen
            w_size = max(3, min(25, len(y_data) // 20))
            pad_left = w_size // 2
            pad_right = w_size - 1 - pad_left
            y_padded = np.pad(y_data, (pad_left, pad_right), mode='edge')
            y_smooth = np.convolve(y_padded, np.ones(w_size)/w_size, mode='valid')
            
            total_frames = min(len(self.results_filepaths), len(x_data), len(y_data))

            if self.results_time_raw[0] > 2400000:
                base_jd = int(self.results_time_raw[0])
                xlabel = f"HJD {base_jd} +"
            else:
                xlabel = "Zeit (Bilder)"

            # Matplotlib Figure aufbauen
            fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
            fig.patch.set_facecolor('#1a1a1a')
            
            margin_y = (val_faintest - val_brightest) * 0.1
            margin_x = (max(x_data) - min(x_data)) * 0.08 # Hauch breiter für die Schrift
            
            canvas = FigureCanvasAgg(fig)

            for idx in range(total_frames):
                filepath = self.results_filepaths[idx]
                tx, ty = self.results_t_pos[idx] 
                
                # 1. BILD AUSLESEN UND CROPPEN
                with fits.open(filepath) as hdul:
                    data = hdul[0].data
                    
                crop_r = 200
                ty, tx = int(ty), int(tx)
                y1, y2 = max(0, ty - crop_r), min(data.shape[0], ty + crop_r)
                x1, x2 = max(0, tx - crop_r), min(data.shape[1], tx + crop_r)
                
                img_crop = data[y1:y2, x1:x2]
                
                vmin, vmax = np.percentile(img_crop, 15), np.percentile(img_crop, 99) 
                if vmax - vmin == 0: vmax = vmin + 1 
                    
                img_norm = np.clip((img_crop - vmin) / (vmax - vmin) * 255, 0, 255).astype(np.uint8)
                img_color = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2BGR)
                
                center_x = tx - x1
                center_y = ty - y1
                cv2.circle(img_color, (center_x, center_y), self.aperture_r + 5, (0, 0, 255), 2)
                
                img_resized = cv2.resize(img_color, (600, 600), interpolation=cv2.INTER_NEAREST)

                # 2. GRAPH UPDATEN
                ax.clear()
                ax.set_facecolor('#1a1a1a')
                ax.invert_yaxis()
                
                ax.set_ylim(val_faintest + margin_y, val_brightest - margin_y)
                ax.set_xlim(min(x_data) - margin_x, max(x_data) + margin_x)
                ax.set_xlabel(xlabel, color='white', weight='bold')
                ax.set_ylabel("Δ mag", color='white', weight='bold')
                ax.tick_params(colors='white')
                for spine in ax.spines.values(): spine.set_edgecolor('gray')
                
                # Horizontale Hilfslinien einzeichnen (zorder=1 damit sie hinten liegen)
                ax.axhline(val_brightest, color='#2ecc71', linestyle='--', alpha=0.4, linewidth=1, zorder=1)
                ax.axhline(val_faintest, color='#e74c3c', linestyle='--', alpha=0.4, linewidth=1, zorder=1)
                ax.axhline(val_median, color='gray', linestyle=':', alpha=0.5, linewidth=1, zorder=1)
                
                # --- NEU: Text ganz bündig nach rechts schieben und Box hinterlegen ---
                text_x = max(x_data) + margin_x * 0.95 
                # Diese bbox macht einen kleinen dunkelgrauen Hintergrund hinter die Schrift
                bbox_props = dict(boxstyle="square,pad=0.2", fc="#1a1a1a", ec="none")
                
                ax.text(text_x, val_brightest, 'Max', color='#2ecc71', va='center', ha='right', fontsize=8, weight='bold', bbox=bbox_props, zorder=10)
                ax.text(text_x, val_faintest, 'Min', color='#e74c3c', va='center', ha='right', fontsize=8, weight='bold', bbox=bbox_props, zorder=10)
                ax.text(text_x, val_median, 'Med', color='gray', va='center', ha='right', fontsize=8, weight='bold', bbox=bbox_props, zorder=10)
                
                # Den gleitenden Durchschnitt bis zum aktuellen Frame zeichnen
                if idx > 0:
                    ax.plot(x_data[:idx+1], y_smooth[:idx+1], "r--", linewidth=1.5, alpha=0.9, zorder=5)
                
                # Bisherige und aktuelle Punkte malen
                ax.plot(x_data[:idx+1], y_data[:idx+1], marker='o', markersize=3, linestyle='', color='gray', alpha=0.5, zorder=6)
                ax.plot(x_data[idx], y_data[idx], marker='o', markersize=8, color='red', zorder=7)
                
                canvas.draw()
                plot_img = np.array(canvas.buffer_rgba())
                plot_bgr = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)
                
                h, w = plot_bgr.shape[:2]
                new_w = int(w * (600 / h))
                plot_resized = cv2.resize(plot_bgr, (new_w, 600))

                # 3. BEIDES NEBENEINANDER KLEBEN
                final_frame = np.hstack((img_resized, plot_resized))

                # 4. AN FFMPEG SENDEN
                is_success, buffer = cv2.imencode('.png', final_frame)
                process.stdin.write(buffer.tobytes())

                if progress_callback:
                    progress_callback((idx + 1) / total_frames)

            # Aufräumen
            process.stdin.close()
            process.wait()
            plt.close(fig)

            return True, "Video erfolgreich erstellt!"

        except Exception as e:
            return False, f"Fehler beim Video-Export:\n{e}"