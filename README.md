\# VStar Analyzer v3.0



\*\*VStar Analyzer\*\* ist eine moderne Desktop-Software (PyQt6) zur differentiellen Ensemble-Photometrie und Lichtkurven-Analyse veränderlicher Sterne aus FITS-Aufnahmeserien – optimiert für Smart-Teleskope (z. B. ZWO Seestar S50, DWARF) sowie klassische Astrofotografie-Setups.



\---



\## Features



\- \*\*Globales Sternmuster-Tracking (`astroalign`):\*\* Richtet jedes Bild anhand geometrischer Stern-Dreiecke (Asterism Matching) am Referenzbild aus – unempfindlich gegenüber Montierungs-Drift und Alt-Az-Bildfelddrehung.

\- \*\*Ensemble-Photometrie (mehrere Vergleichssterne):\*\* Kombiniert beliebig viele Vergleichssterne zu einer stabilen Referenz-Helligkeit und reduziert Messrauschen deutlich.

\- \*\*Gaia-DR3 Auto-Ensemble:\*\* Sucht automatisch bis zu 5 (einstellbar) konstante Vergleichssterne in Gaia DR3, filtert problematische Sterne (`RUWE > 1.4`), bekannte VSX-Veränderliche und Randsterne (12 % Sicherheitsabstand) automatisch aus.

\- \*\*Plate-Solving \& Katalog-Overlay:\*\*

&#x20; - Lokales Plate-Solving über \*\*ASTAP\*\* (mit automatischer Bildfeld-Berechnung aus dem FITS-Header) sowie optionalem Online-Fallback auf \*\*Astrometry.net\*\*.

&#x20; - Einblendung bekannter Veränderlicher aus dem \*\*AAVSO VSX\*\*-Katalog (klickbar als Zielstern) und automatische Stern-Identifikation via \*\*SIMBAD\*\*.

\- \*\*Wissenschaftliche Auswertung:\*\*

&#x20; - Automatische heliozentrische Lichtlaufzeitkorrektur (\*\*HJD\*\*).

&#x20; - 3σ-Ausreißer-Clipping, gleitender Durchschnitt und \*\*Lomb-Scargle-Periodensuche\*\*.

&#x20; - Tolerante Messung (bricht nicht komplett ab, falls einzelne Kernpixel heller Sterne gesättigt sind).

\- \*\*Vielseitige Exporte:\*\*

&#x20; - \*\*CSV\*\* (Rohdaten, HJD \& Δmag) \& \*\*PNG\*\* (hochauflösende Lichtkurve).

&#x20; - \*\*BAV-Export:\*\* Format C, BAV-Report und fertiges DIN-A5-Lichtkurvenblatt (`.png`) mit lokalem Parabel-Fit für exakte Minimum-/Maximum-Zeitpunkte.

&#x20; - \*\*Animiertes 24-fps MP4-Timelapse:\*\* Synchronisiertes Split-Screen-Video mit zentriertem Sternausschnitt links und live mitlaufender Lichtkurve (inkl. Min/Max/Med-Linien \& Trendkurve) rechts.

\- \*\*Flüssige PyQt6-Oberfläche \& Live-Log:\*\* Alle rechenintensiven Aufgaben laufen in eigenen `QThread`-Workern mit Fortschrittsbalken, Abbruch-Funktion und Live-Protokollierung (`vstar\_analyzer.log`).



\---



\## Projektstruktur



```text

vstar\_v3/

├── main.py                 # Startpunkt der Anwendung

├── config.py               # Laden \& Speichern lokaler Benutzereinstellungen

├── requirements.txt        # Python-Abhängigkeiten

├── utils/

│   └── logger.py           # Thread-sicheres Logging (Datei + GUI-Live-Log)

├── core/

│   ├── tracking.py         # Globales Sternmuster-Tracking (astroalign) \& Centroiding

│   ├── astro\_backend.py    # FITS-I/O, Plate-Solving, VSX/Gaia/SIMBAD \& Ensemble-Photometrie

│   └── exporters.py        # CSV-, BAV- und 24-fps FFmpeg-Video-Exporter

└── gui/

&#x20;   ├── main\_window.py      # Hauptfenster im dunklen Astro-Design

&#x20;   ├── plot\_widget.py      # Interaktiver FITS-Viewer \& Lichtkurven-Plot

&#x20;   ├── dialogs.py          # Einstellungs-, BAV-Export- und Ergebnis-Dialoge

&#x20;   └── workers.py          # QThread-Worker für alle Hintergrundaufgaben

```



\---



\## Installation



\### Voraussetzungen

\- \*\*Python 3.10+\*\*

\- Optional für lokales Plate-Solving: \*\*\[ASTAP](https://www.hnsky.org/astap.htm)\*\* (inkl. Sternkatalog, z. B. D50)

\- Optional für animierten MP4-Video-Export: \*\*\[FFmpeg](https://ffmpeg.org/)\*\*



\### Einrichtung

```bash

git clone https://github.com/<DEIN-BENUTZERNAME>/<DEIN-REPO-NAME>.git

cd <DEIN-REPO-NAME>



\# Virtuelle Umgebung erstellen (empfohlen)

python -m venv .venv

\# Windows:

.venv\\Scripts\\activate

\# Linux / macOS:

source .venv/bin/activate



\# Pakete installieren

pip install -r requirements.txt

```



\### Starten

```bash

python main.py

```



\---



\## Typischer Workflow



1\. \*\*Einstellungen (`⚙`):\*\* Pfade zu `astap\_cli` (oder `astap`) und `ffmpeg` prüfen, ggf. Photometrie-Radien und maximale Anzahl automatischer Vergleichssterne festlegen.

2\. \*\*FITS laden:\*\* Über \*\*Ordner (Serie) laden\*\* eine FITS-Aufnahmeserie (z. B. Grünkanal-Shortstacks oder Roh-FITS) öffnen.

3\. \*\*Astrometrie:\*\* \*\*Plate-Solve Referenzbild\*\* starten und optional über \*\*Bekannte Veränderliche (VSX)\*\* bekannte variable Sterne im Bildfeld einblenden.

4\. \*\*Sterne wählen:\*\* Zielstern im Bild anklicken (oder direkt einen markierten VSX-Stern wählen) und über \*\*Auto-Ensemble (Gaia DR3)\*\* automatisch stabile Vergleichssterne setzen lassen (einzelne Sterne lassen sich jederzeit manuell ergänzen oder entfernen).

5\. \*\*Auswerten \& Exportieren:\*\* \*\*Serien-Photometrie starten\*\* und das Ergebnis als CSV, PNG, BAV-Paket oder synchronisiertes 24-fps MP4-Timelapse speichern.



\---



\## Hinweis



Die lokalen Einstellungen (`vstar\_config.json`) sowie Logdateien (`\*.log`) werden automatisch über `.gitignore` ausgeschlossen, sodass keine persönlichen Pfade oder API-Keys versehentlich ins Repository gelangen.

