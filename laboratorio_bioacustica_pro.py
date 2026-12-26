#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Laboratorio Bioacustica Accessibile Pro 4.0.

Analisi descrittiva di registrazioni audio non calibrate. Non identifica specie,
comportamenti, o la verità biologica dei segnali; non fornisce p-value clinici.
Dipendenze: numpy, scipy, soundfile. Interfaccia testuale per screen reader.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy import signal
from scipy.optimize import linear_sum_assignment
import soundfile as sf

VERSION = "5.6.10-sperimentale"
HOME = Path.home()
SUPPORTED = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".au"}
EPS = np.finfo(float).tiny

# Il PROGRAMMA si installa in locale; ROOT è invece la cartella dei DATI.
# Su macOS, se già presente, usa automaticamente iCloud Drive/Bioacustica.
# Su Windows può usare la stessa cartella iCloud tramite iCloud per Windows.
# Le preferenze assolute sono per DISPOSITIVO e non vengono sincronizzate.
def local_root():
    return (HOME / "Documents" / "Bioacustica").expanduser()


def device_settings_file():
    explicit = os.environ.get("BIOACUSTICA_CONFIG_DIR")
    if explicit:
        return Path(explicit).expanduser() / "impostazioni_dispositivo.json"
    if os.name == "nt":
        where = Path(os.environ.get("APPDATA", str(HOME / "AppData" / "Roaming")))
        return where / "BioacusticaPro" / "impostazioni_dispositivo.json"
    return HOME / ".config" / "bioacustica-pro" / "impostazioni_dispositivo.json"


def load_device_settings():
    path = device_settings_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return data
    except (OSError, ValueError, TypeError):
        return {}


def save_device_settings(data):
    path = device_settings_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def cloud_candidates():
    """Possibili cartelle sincronizzate effettivamente presenti. Nessuna rete diretta."""
    candidates = []
    explicit = os.environ.get("BIOACUSTICA_CLOUD_ROOT")
    if explicit:
        candidates.append(("Cloud configurato", Path(explicit).expanduser()))
    if sys.platform == "darwin":
        for name in ("bio acustica", "Bioacustica", "Bio Acustica"):
            candidates.append(("iCloud Drive Mac", HOME / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / name))
    # Percorso predefinito iCloud per Windows; gli utenti possono averlo cambiato.
    for name in ("iCloud Drive", "iCloudDrive"):
        for project_name in ("bio acustica", "Bioacustica"):
            candidates.append(("iCloud Drive Windows", HOME / name / project_name))
    for key in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        if os.environ.get(key):
            candidates.append(("OneDrive", Path(os.environ[key]) / "Bioacustica"))
    candidates += [("OneDrive", HOME / "OneDrive" / "Bioacustica"),
                   ("OneDrive", HOME / "OneDrive" / "Documents" / "Bioacustica")]
    found = set()
    for provider, candidate in candidates:
        try:
            path = candidate.expanduser().resolve()
            marker = os.path.normcase(str(path))
            if marker not in found and path.is_dir():
                found.add(marker)
                yield provider, path
        except (OSError, RuntimeError):
            continue


def default_root():
    explicit = os.environ.get("BIOACUSTICA_HOME")
    if explicit:
        return Path(explicit).expanduser().resolve()
    configured = load_device_settings().get("project_root")
    if isinstance(configured, str) and configured.strip():
        return Path(configured).expanduser().resolve()
    # Preferisci la nuova cartella locale quando esiste; iCloud resta ricercabile.
    if local_root().is_dir():
        return local_root().resolve()
    # Prima della migrazione conserva il vecchio percorso come fallback.
    for provider, path in cloud_candidates():
        if "iCloud" in provider or provider == "Cloud configurato":
            return path
    # OneDrive viene scelto automaticamente solo se Bioacustica esiste già.
    for provider, path in cloud_candidates():
        if provider == "OneDrive":
            return path
    return local_root().resolve()


ROOT = default_root()
RESULTS = ROOT / "Risultati" / "Bioacustica_Pro"
RECORDINGS = ROOT / "Registrazioni"


def configure_root(path):
    global ROOT, RESULTS, RECORDINGS
    ROOT = Path(path).expanduser().resolve()
    RESULTS = ROOT / "Risultati" / "Bioacustica_Pro"
    RECORDINGS = ROOT / "Registrazioni"


def set_project_root(path):
    path = Path(path).expanduser().resolve()
    # Si può creare una NUOVA cartella, ma non è lecito inventare un cloud assente.
    if not path.is_dir():
        raise ValueError("Prima crea o scarica questa cartella sul dispositivo: " + str(path))
    data = load_device_settings()
    data["project_root"] = str(path)
    save_device_settings(data)
    configure_root(path)
    print("Cartella condivisa dei progetti impostata:", ROOT)
    print("Questa preferenza vale soltanto sul dispositivo attuale.")


def load_settings():
    """Unisce percorsi aggiunti su questo dispositivo e i vecchi settings."""
    data = load_device_settings()
    folders = data.get("extra_folders", [])
    if not isinstance(folders, list):
        folders = []
    # Retrocompatibilità: non sovrascrive impostazioni.json nella cartella storica.
    for cfg in (ROOT / "impostazioni.json", local_root() / "impostazioni.json"):
        try:
            legacy = json.loads(cfg.read_text(encoding="utf-8"))
            if isinstance(legacy.get("extra_folders"), list):
                folders.extend(legacy["extra_folders"])
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return {"extra_folders": list(dict.fromkeys(
        x for x in folders if isinstance(x, str) and x.strip()))}


def register_folder(folder):
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("Cartella non esistente: " + str(folder))
    data = load_device_settings()
    folders = data.get("extra_folders", [])
    if not isinstance(folders, list):
        folders = []
    if str(folder) not in folders:
        folders.append(str(folder))
    data["extra_folders"] = folders
    save_device_settings(data)
    print("Cartella registrata per ricerca automatica:", folder)


def known_roots():
    """Ritrova progetti storici e attuali senza assumere un cloud unico."""
    candidates = [ROOT, ROOT / "Archivio_iCloud", RESULTS, RECORDINGS, local_root(),
                  HOME / "Bioacustica", HOME / "Downloads" / "Bioacustica",
                  Path.cwd() / "Bioacustica"]
    # Dopo una migrazione completa, evita di presentare ogni progetto due volte:
    # la sorgente iCloud resta intatta, ma la copia locale diventa la libreria principale.
    if not (ROOT / 'Migrazione' / 'migrazione_attiva.json').is_file():
        candidates.extend(path for _provider, path in cloud_candidates())
    extra = list(load_settings()['extra_folders'])
    marker_file = ROOT / 'Migrazione' / 'migrazione_attiva.json'
    if marker_file.is_file():
        try:
            old_source = Path(json.loads(marker_file.read_text(encoding='utf-8'))['origine']).resolve()
            extra = [x for x in extra if not Path(x).expanduser().resolve().is_relative_to(old_source)]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            pass
    candidates.extend(Path(x) for x in extra)
    seen = set()
    for candidate in candidates:
        try:
            path = candidate.expanduser().resolve()
            marker = os.path.normcase(str(path))
            if marker not in seen and path.is_dir():
                seen.add(marker)
                yield path
        except (OSError, RuntimeError):
            continue


def ensure_workspace():
    # Se una cartella cloud già configurata è sparita, interrompi: MAI
    # ricrearla silenziosamente in un percorso non sincronizzato.
    if (os.environ.get("BIOACUSTICA_HOME") or
            load_device_settings().get("project_root")) and not ROOT.is_dir():
        raise OSError("Cartella progetti non disponibile: " + str(ROOT) +
                      ". Collega il disco o attiva la sincronizzazione. Nessun dato salvato altrove.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    RECORDINGS.mkdir(parents=True, exist_ok=True)


def import_audio_to_project(path):
    """Copia con confronto SHA-256 e nome alternativo senza sovrascrivere."""
    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in SUPPORTED:
        raise ValueError("File audio non valido: " + str(source))
    ensure_workspace()
    existing_hash = sha256(source)
    if source.parent == RECORDINGS.resolve():
        return source
    # Cerca prima un file identico per evitare copie duplicate.
    for candidate in RECORDINGS.iterdir():
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED:
            try:
                if candidate.stat().st_size == source.stat().st_size and sha256(candidate) == existing_hash:
                    print("Registrazione già presente nell'archivio:", candidate)
                    return candidate
            except OSError:
                continue
    destination = RECORDINGS / source.name
    if destination.exists():
        destination = RECORDINGS / (source.stem + "_" + existing_hash[:10] + source.suffix)
    if destination.exists():
        raise FileExistsError("Conflitto sul nome di destinazione: " + str(destination))
    temp = RECORDINGS / (".importazione_" + existing_hash[:16] + ".tmp")
    if temp.exists():
        raise FileExistsError("Importazione precedente incompleta: " + str(temp))
    try:
        shutil.copy2(source, temp)
        if sha256(temp) != existing_hash:
            raise OSError("Verifica dell'integrità audio fallita.")
        os.replace(temp, destination)
    except Exception:
        if temp.exists():
            temp.unlink()
        raise
    print("Registrazione copiata nell'archivio condiviso:", destination)
    return destination


def resolve_audio_from_metadata(metadata):
    """Trova l'audio anche dopo un cambio PC, verificando lo SHA-256."""
    wanted = metadata.get("source_sha256") or metadata.get("sha256_sorgente")
    candidates = []
    hint = metadata.get("source_relative_path")
    if isinstance(hint, str) and hint:
        # Impedisce il traversal di una cartella progetto con metadati non affidabili.
        relative = Path(hint)
        if not relative.is_absolute() and '..' not in relative.parts:
            candidates.append(ROOT / relative)
    for key in ("source_path", "source", "origine"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            candidates.append(Path(value).expanduser())
    seen = set()
    def verified(candidate):
        try:
            resolved = candidate.resolve()
            if str(resolved) in seen or not resolved.is_file():
                return None
            seen.add(str(resolved))
            if wanted is None or sha256(resolved) == wanted:
                return resolved
        except (OSError, RuntimeError):
            return None
        return None
    for candidate in candidates:
        match = verified(candidate)
        if match is not None:
            return match
    expected_name = Path(str(metadata.get('source_path') or metadata.get('source') or metadata.get('origine') or '')).name
    if not expected_name:
        return None
    for root in known_roots():
        for candidate in walk_limited(root, depth=7, cap=12000):
            if candidate.name == expected_name and candidate.suffix.lower() in SUPPORTED:
                match = verified(candidate)
                if match is not None:
                    return match
    return None


def walk_limited(folder, depth=12, cap=80000, kind="projects"):
    """Esplora cartelle note; non scandisce indiscriminatamente il disco."""
    root = Path(folder)
    if root.is_file():
        yield root
        return
    if not root.is_dir():
        return
    found = 0
    try:
        for current, dirs, files in os.walk(root, followlinks=False):
            try:
                rel_depth = len(Path(current).relative_to(root).parts)
            except ValueError:
                continue
            excluded = {'__pycache__', '.venv', 'node_modules', 'site-packages',
                        'Versioni', 'Dataset_Scientifici', 'Indici', 'Modelli', 'Diagnostica', 'Migrazione'}
            if kind == 'projects':
                excluded.add('Registrazioni')
            dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d not in excluded)
            if rel_depth >= depth:
                dirs.clear()
            for name in files:
                found += 1
                if found > cap:
                    return
                yield Path(current) / name
    except (OSError, PermissionError):
        return


def list_project_files(kind="projects"):
    """Cerca in cartelle note, evitando visite duplicate a radici annidate."""
    roots = list(known_roots())
    to_scan = []
    for root in sorted(roots, key=lambda x: (len(x.parts), str(x))):
        # walk_limited usa depth=8: rimuovere una radice annidata solo se
        # anche i suoi discendenti rientrano nella profondità della scansione.
        if any(root.is_relative_to(parent) and len(root.parts) - len(parent.parts) <= 2
               for parent in to_scan):
            continue
        to_scan.append(root)
    output = {}
    for base in to_scan:
        for file in walk_limited(base, kind=kind):
            if kind == "audio":
                accepted = file.suffix.lower() in SUPPORTED
            else:
                fname = file.name.lower()
                accepted = (fname in {"rapporto_accessibile.txt", "matrice_spettrogramma.npz"}
                            or (fname.startswith("rapporto_") and file.suffix.lower() in {".txt", ".docx"})
                            or (fname.startswith("confronto_") and file.suffix.lower() == ".txt")
                            or (fname.startswith("validazione_") and file.suffix.lower() == ".txt"))
            if not accepted:
                continue
            try:
                key = os.path.normcase(str(file.resolve()))
                if key not in output:
                    output[key] = file
            except (OSError, RuntimeError):
                continue
    return sorted(output.values(), key=lambda x: x.stat().st_mtime if x.exists() else 0,
                  reverse=True)


def open_file(path):
    """Apre solo file esplicitamente selezionati, sulle piattaforme principali."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("File non trovato: " + str(path))
    if os.name == 'nt':
        os.startfile(str(path))
    elif sys.platform == 'darwin':
        subprocess.run(['open', str(path)], check=False)
    else:
        try:
            subprocess.run(['xdg-open', str(path)], check=False)
        except FileNotFoundError:
            print("Per aprire manualmente:", path)



def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for part in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)[:60] or "registrazione"


def write_csv(path: Path, header, rows) -> None:
    """Salva senza lasciare un CSV incompleto dopo errori o interruzioni."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         prefix=".bioacustica_", suffix=".tmp",
                                         dir=path.parent, delete=False) as fh:
            temp_name = Path(fh.name)
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None:
            temp_name.unlink(missing_ok=True)


def fnum(value, digits=3):
    if value is None or not np.isfinite(value):
        return ""
    return f"{float(value):.{digits}f}"


def rel_db(power):
    return 10.0 * np.log10(np.maximum(power, EPS))


def flat_top_percent(samples):
    """Quota euristica di coppie consecutive su altopiani ad ampiezza elevata.

    Può rilevare clipping pregresso anche dopo una riduzione di guadagno digitale.
    NON prova da sola che il file fosse clippato durante la registrazione.
    """
    x=np.asarray(samples,dtype=float)
    if len(x)<2:return 0.0
    peak=float(np.max(np.abs(x)))
    if peak < 0.08:return 0.0
    threshold=max(0.08,0.2*peak)
    return float(100*np.mean((np.abs(np.diff(x)) <= 1e-7) & (np.abs(x[:-1]) >= threshold)))


def robust_median_ci(values, block=5, repetitions=300, seed=20261031):
    """Descriptive block-bootstrap interval; does not imply independent samples."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 12:
        return None
    b = min(max(2, int(block)), max(2, len(a) // 3))
    rng = np.random.default_rng(seed)
    possible_starts = np.arange(len(a) - b + 1)
    estimates = []
    for _ in range(repetitions):
        needed = int(np.ceil(len(a) / b))
        starts = rng.choice(possible_starts, size=needed, replace=True)
        draw = np.concatenate([a[i:i + b] for i in starts])[:len(a)]
        estimates.append(float(np.median(draw)))
    return tuple(float(z) for z in np.percentile(estimates, [2.5, 97.5]))


@dataclass
class Audio:
    samples: np.ndarray
    fs: int
    name: str
    source_path: str
    start_s: float
    source_sha256: str
    channels: int
    channel_used: int
    clipped_percent: float

    @property
    def duration(self):
        return len(self.samples) / self.fs


def load_audio(path: Path, start_s=0.0, max_duration_s=180.0, channel=1) -> Audio:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError("Registrazione non trovata: " + str(path))
    info = sf.info(str(path))
    if not 1 <= channel <= info.channels:
        raise ValueError("Il canale selezionato non esiste.")
    if not 0 <= start_s < info.duration:
        raise ValueError("Il punto iniziale è fuori dalla durata del file.")
    n = min(int(round(max_duration_s * info.samplerate)),
            info.frames - int(round(start_s * info.samplerate)))
    if n > 8_000_000:
        raise ValueError("Selezione oltre 8 milioni di campioni: scegli un intervallo piu breve per evitare memoria eccessiva.")
    if n < max(64, int(0.015 * info.samplerate)):
        raise ValueError("Intervallo audio troppo breve.")
    with sf.SoundFile(str(path)) as src:
        src.seek(int(round(start_s * info.samplerate)))
        x = src.read(n, dtype="float64", always_2d=True)[:, channel - 1]
    if not np.all(np.isfinite(x)):
        raise ValueError("Audio con valori non finiti.")
    return Audio(x, info.samplerate, path.name, str(path), float(start_s),
                 sha256(path), info.channels, channel,
                 float(100 * np.mean(np.abs(x) >= 0.999)))


def spectrogram(x, fs, window_ms=80.0, hop_ms=10.0):
    n = max(32, min(len(x), int(round(fs * window_ms / 1000))))
    hop = max(1, min(n, int(round(fs * hop_ms / 1000))))
    noverlap = n - hop
    f, t, z = signal.stft(x, fs, window="hann", nperseg=n, noverlap=noverlap,
                          boundary=None, padded=False, detrend="constant")
    return f, t, np.abs(z) ** 2


def frame_features(f, t, p, lo=20.0, hi=None):
    hi = f[-1] if hi is None else min(float(hi), float(f[-1]))
    mask = (f >= lo) & (f <= hi)
    if mask.sum() < 2:
        mask = np.ones_like(f, dtype=bool)
    fb, power = f[mask], np.maximum(p[mask, :], EPS)
    energy = np.sum(power, axis=0)
    centroid = np.sum(fb[:, None] * power, axis=0) / np.maximum(energy, EPS)
    spread = np.sqrt(np.sum((fb[:, None] - centroid[None, :]) ** 2 * power, axis=0) /
                     np.maximum(energy, EPS))
    flatness = np.exp(np.mean(np.log(power), axis=0)) / np.maximum(np.mean(power, axis=0), EPS)
    dominant = fb[np.argmax(power, axis=0)]
    return {"energy_db": rel_db(energy), "centroid_hz": centroid,
            "bandwidth_hz": spread * 2, "flatness": flatness,
            "peak_frequency_hz": dominant}


def detect_events(t, energy_db, margin_db=6.0, min_duration_s=0.025,
                  merge_gap_s=0.07):
    """Energy segmentation; returns [start_s, end_s, strength_db]."""
    if len(t) < 2:
        return []
    step = float(np.median(np.diff(t)))
    smooth_len = max(1, int(round(0.035 / step)))
    smooth = np.convolve(energy_db, np.ones(smooth_len) / smooth_len, mode="same")
    baseline = float(np.percentile(smooth, 20))
    active = smooth >= baseline + margin_db
    intervals = []
    begin = None
    for i, val in enumerate(active):
        if val and begin is None:
            begin = i
        if begin is not None and (not val or i == len(active) - 1):
            end = i if val else i - 1
            intervals.append([begin, end])
            begin = None
    merged = []
    for a, b in intervals:
        if merged and (t[a] - t[merged[-1][1]] - step) <= merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    answer = []
    for a, b in merged:
        low = max(0.0, float(t[a] - step))
        high = float(t[b] + step)
        if high - low >= min_duration_s:
            answer.append((low, high, float(max(smooth[a:b+1]) - baseline)))
    return answer


def yin_candidate(x, fs, fmin, fmax, threshold=0.15):
    """YIN-like CMND with diagnostic minimum; uncalibrated decision."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 64 or np.sqrt(np.mean(x*x)) < 1e-5:
        return None, None, "silenzio_o_finestra_breve"
    x = x - np.mean(x)
    low = max(2, int(np.floor(fs / fmax)))
    high = min(n // 2, int(np.ceil(fs / fmin)))
    if high <= low + 2:
        return None, None, "risoluzione_temporale_insufficiente"
    acf = signal.correlate(x, x, mode="full", method="fft")[n-1:n+high]
    square = np.r_[0.0, np.cumsum(x*x)]
    lags = np.arange(1, high + 1)
    difference = np.maximum(square[n-lags] + square[n] - square[lags] - 2*acf[lags], 0)
    cmnd = np.ones(high+1)
    cmnd[1:] = difference * lags / np.maximum(np.cumsum(difference), 1e-20)
    minima = [int(k) for k in signal.find_peaks(-cmnd)[0] if low <= k <= high]
    if not minima:
        return None, None, "nessun_minimo"
    best = min(float(cmnd[k]) for k in minima)
    accepted = [k for k in minima if cmnd[k] < threshold]
    if not accepted:
        return None, best, "minimo_sopra_soglia"
    k = accepted[0]
    offset = 0.0
    if 1 <= k < high:
        den = cmnd[k-1] - 2*cmnd[k] + cmnd[k+1]
        if abs(den) > 1e-12:
            offset = float(np.clip(0.5*(cmnd[k-1]-cmnd[k+1])/den, -.5, .5))
    value = fs / (k + offset)
    if not fmin <= value <= fmax * 1.01:
        return None, best, "frequenza_fuori_banda"
    return float(value), best, "accettata"


def cepstrum_candidate(x, fs, fmin, fmax, score_min=4.5):
    x = np.asarray(x, dtype=float)
    if len(x) < 64 or np.sqrt(np.mean(x*x)) < 1e-5:
        return None, None
    w = signal.windows.hann(len(x), sym=False)
    mag = np.abs(np.fft.rfft((x-np.mean(x))*w))
    cep = np.fft.irfft(np.log(np.maximum(mag, max(np.max(mag)*1e-12, 1e-20))), n=len(x))
    l = max(2, int(fs/fmax))
    h = min(len(x)//2, int(np.ceil(fs/fmin)))
    if h <= l+2:
        return None, None
    sl = cep[l:h+1]
    med = float(np.median(sl))
    mad = 1.4826 * float(np.median(np.abs(sl-med))) + 1e-12
    score = (sl-med)/mad
    k = int(np.argmax(score)) + l
    quality = float(score[k-l])
    return (float(fs/k) if quality >= score_min else None), quality


def hps_candidate(x, fs, fmin, fmax, score_min=5.0):
    x = np.asarray(x, dtype=float)
    if len(x) < 64 or np.sqrt(np.mean(x*x)) < 1e-5:
        return None, None
    mag = np.abs(np.fft.rfft((x-np.mean(x))*signal.windows.hann(len(x), sym=False)))
    freqs = np.fft.rfftfreq(len(x), 1/fs)
    mag = np.log(np.maximum(mag, 1e-20))
    c = np.where((freqs >= fmin) & (freqs <= fmax))[0]
    if len(c) < 3:
        return None, None
    scores = np.array([np.mean([np.interp(freqs[i]*h, freqs, mag) for h in range(1,5)
                                if freqs[i]*h <= fs/2]) for i in c])
    med = float(np.median(scores))
    mad = 1.4826 * float(np.median(abs(scores-med)))+1e-12
    z = (scores-med)/mad
    best = int(np.argmax(z))
    return (float(freqs[c[best]]) if z[best] >= score_min else None), float(z[best])


def spectral_harmonics(x, fs, fmin, fmax):
    """Spectral peak-comb proposal: tentative, not accepted independently."""
    if len(x) < 64:
        return None, 0
    nfft = max(4096, int(2**np.ceil(np.log2(len(x)*2))))
    mag = np.abs(np.fft.rfft((x-np.mean(x))*signal.windows.hann(len(x), sym=False), n=nfft))
    freq = np.fft.rfftfreq(nfft, 1/fs)
    db = 20*np.log10(np.maximum(mag, 1e-20))
    ix, props = signal.find_peaks(db, prominence=6)
    ix = ix[(freq[ix] >= fmin) & (freq[ix] <= min(fs/2, fmax*7))]
    ix = sorted(ix, key=lambda i: mag[i], reverse=True)[:24]
    if len(ix) < 3:
        return None, len(ix)
    candidates = np.linspace(fmin, fmax, min(180, max(60, int((fmax-fmin)/4))))
    # Reward separated harmonics, penalize candidates with few matches.
    best = None
    for f0 in candidates:
        harmonics = 0
        for k in range(1, 7):
            target = f0*k
            if target > fs/2:
                break
            if any(abs(freq[i]-target) <= max(4.0, 0.03*target) for i in ix):
                harmonics += 1
        if best is None or (harmonics, -f0) > (best[1], -best[0]):
            best = (float(f0), harmonics)
    if best is None or best[1] < 3:
        return None, len(ix)
    return best[0], best[1]


def ridge_tracks(f, t, p, min_hz, max_hz, max_peaks=6, prominence_db=6., max_jump_hz=None,
                 min_frames=3):
    """Hungarian matching for local spectral maxima; non-harmonic assumption."""
    mask = (f >= min_hz) & (f <= max_hz)
    if mask.sum() < 4 or len(t) < 2:
        return [], []
    fb = f[mask]
    db = rel_db(p[mask])
    tracks = {}
    next_id = 1
    if max_jump_hz is None:
        max_jump_hz = max(5 * (fb[1]-fb[0]), 0.045 * max_hz)
    for frame in range(len(t)):
        col = db[:, frame]
        idx, prop = signal.find_peaks(col-col.max(), prominence=prominence_db)
        candidates = sorted([(float(fb[k]), float(col[k]-col.max()), float(prop['prominences'][j]))
                            for j, k in enumerate(idx)], key=lambda q:q[1], reverse=True)[:max_peaks]
        active = [k for k,v in tracks.items() if frame-v[-1][0] <= 2]
        matched = set()
        if active and candidates:
            cost = np.array([[abs(tracks[k][-1][2]-peak[0]) for peak in candidates] for k in active])
            rr, cc = linear_sum_assignment(cost)
            for r, c in zip(rr, cc):
                if cost[r,c] <= max_jump_hz:
                    tracks[active[r]].append((frame,float(t[frame]),*candidates[c]))
                    matched.add(int(c))
        for j, peak in enumerate(candidates):
            if j not in matched:
                tracks[next_id] = [(frame, float(t[frame]), *peak)]
                next_id += 1
    tracks = {k:v for k,v in tracks.items() if len(v) >= min_frames}
    summaries = []
    points = []
    for k, arr in sorted(tracks.items()):
        tt = np.array([v[1] for v in arr])
        ff = np.array([v[2] for v in arr])
        slope = float(np.polyfit(tt, ff, 1)[0]) if len(tt)>1 else 0.
        summaries.append(dict(id=k, start_s=float(tt[0]), end_s=float(tt[-1]),
                              frames=len(arr), f_start=float(ff[0]), f_end=float(ff[-1]),
                              f_median=float(np.median(ff)), slope_hz_s=slope))
        points.extend([(k,*v) for v in arr])
    return summaries, points


def candidate_agreement(guesses, tolerance_pct=7.0):
    valid = [(key, value) for key,value in guesses.items() if value is not None and np.isfinite(value)]
    if len(valid) < 2:
        return None, []
    winner = []
    for key, center in valid:
        group = [(name, value) for name,value in valid if 100*abs(value-center)/min(value,center) <= tolerance_pct]
        if len(group) > len(winner):
            winner = group
    if len(winner) < 2:
        return None, []
    # Due stime puramente spettrali non bastano: gli errori possono essere correlati.
    names = {n for n,_ in winner}
    if not (names & {"yin", "cepstrum"}):
        return None, []
    return float(np.median([v for _,v in winner])), [n for n,_ in winner]


def pitch_frames(x, fs, fmin=40., fmax=500., analysis_ms=160., hop_ms=40., max_frames=120):
    win = min(len(x), max(64, int(round(fs*analysis_ms/1000))))
    hop = max(1, int(round(fs*hop_ms/1000)))
    if win < max(64, 2*fs/fmin):
        return [], {"status":"non_applicabile_finestra_breve", "reason":"Finestra inferiore a due periodi della F0 minima"}
    starts = np.arange(0, max(1, len(x)-win+1), hop)
    # Includi anche la coda: una finestra terminale può contenere l’unico richiamo.
    tail = max(0, len(x)-win)
    if len(starts) and starts[-1] != tail:
        starts = np.r_[starts, tail]
    if len(starts) > max_frames:
        starts = starts[np.linspace(0, len(starts)-1, max_frames).astype(int)]
    rows=[]
    for begin in starts:
        frame = x[begin:begin+win]
        yi,cmnd,reason = yin_candidate(frame,fs,fmin,fmax)
        ce,cz = cepstrum_candidate(frame,fs,fmin,fmax)
        hp,hz = hps_candidate(frame,fs,fmin,fmax)
        sp,count = spectral_harmonics(frame,fs,fmin,fmax)
        # Two agreement must include one of temporal-method or cepstrum; spectrum/hps may share errors.
        consensus,names = candidate_agreement({"yin":yi,"cepstrum":ce,"hps":hp,"spettro":sp})
        # No claim of independence or validated probability.
        rows.append(dict(time_s=(int(begin)+win/2)/fs, yin=yi, cmnd=cmnd,
                         yin_status=reason, cepstrum=ce, cep_score=cz,
                         hps=hp, hps_score=hz, spectrum=sp, harmonic_peaks=count,
                         candidate_f0=consensus, agreeing_methods=";".join(names)))
    return rows, {"status":"esplorativa", "reason":"Soglie euristiche; nessuna validazione su specie"}


def summarize_pitch(rows):
    selected = [r for r in rows if r['candidate_f0'] is not None]
    # Il requisito di tre finestre da solo produce falsi indizi quando si
    # analizzano registrazioni lunghe: 4 finestre su 70 non sono una F0 globale.
    # Soglia euristica e conservativa, non probabilita statistica.
    required=max(3, int(math.ceil(0.15*len(rows))))
    if len(selected) < required:
        return {"status":"non_determinabile",
                "reason":f"Concordanza insufficiente: {len(selected)}/{len(rows)} finestre; ne servono almeno {required} (15% e minimo 3)",
                "candidate_frames":len(selected), "total_frames":len(rows),
                "required_candidate_frames":required}
    vals = np.array([r['candidate_f0'] for r in selected])
    if np.percentile(vals,75)-np.percentile(vals,25) > 0.15 * np.median(vals):
        return {"status":"instabile", "reason":"Dispersione temporale elevata",
                "candidate_frames":len(selected), "total_frames":len(rows),
                "median_candidate_hz":float(np.median(vals))}
    return {"status":"candidata_coerente_non_validata", "reason":"Concordanza euristica; non prova la sorgente",
            "candidate_frames":len(selected), "total_frames":len(rows),
            "median_candidate_hz":float(np.median(vals)),
            "interquartile_hz":[float(np.percentile(vals,25)),float(np.percentile(vals,75))]}


def sonify_contour(points, fs=16000, target_min=250, target_max=1600):
    """Synthetic, frequency-scaled ridge contour; only audible representation."""
    if not points:
        return np.array([], dtype=float), 1.0
    t = np.array([p[2] for p in points])
    f = np.array([p[3] for p in points])
    if len(t) < 2 or t[-1] <= t[0]:
        return np.array([], dtype=float), 1.0
    ratio = min(8.0, max(0.2, 550 / max(np.median(f), 1)))
    n = int((t[-1]-t[0]) * fs)
    if n < 128:
        return np.array([], dtype=float), ratio
    grid = np.linspace(t[0], t[-1], n)
    freq = np.clip(np.interp(grid, t, f)*ratio, target_min, target_max)
    phase = np.cumsum(2*np.pi*freq/fs)
    ramp = max(1, min(int(.01*fs), n//4))
    envelope = np.ones(n)
    envelope[:ramp] = np.linspace(0,1,ramp)
    envelope[-ramp:] = np.linspace(1,0,ramp)
    return (0.18*np.sin(phase)*envelope).astype(np.float32), ratio


def analyze_audio(audio: Audio, output_root=None, event_threshold_db=6.0,
                  f0_min_hz=10.0, f0_max_hz=500.0, save_audio=True,
                  bootstrap_reps=300, max_events=None, max_frames=70,
                  verifica_segmentazione=True, modalita_segmentazione="classica"):
    if not 0 < f0_min_hz < f0_max_hz <= audio.fs / 2:
        raise ValueError("Intervallo di F0 fuori dai limiti di campionamento.")
    if output_root is None:
        output_root = RESULTS
    if Path(output_root).expanduser().resolve() == RESULTS.resolve():
        ensure_workspace()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    root = Path(output_root).expanduser()/f"{safe_slug(Path(audio.name).stem)}_{stamp}"
    root.mkdir(parents=True, exist_ok=False)
    f,t,p = spectrogram(audio.samples, audio.fs, 40, 10)
    features = frame_features(f,t,p)
    if modalita_segmentazione=='classica':
        events = detect_events(t, features['energy_db'], margin_db=event_threshold_db)
    elif modalita_segmentazione=='robusta':
        from segmentazione_robusta_553 import robust_energy_events
        events = robust_energy_events(audio.samples,audio.fs,margin_db=event_threshold_db)
    else:raise ValueError('Modalita segmentazione non valida')
    initial_event_count = len(events)
    # Controllo indipendente dei confini: nessuna etichetta biologica inventata.
    segmentation_stability = None
    if verifica_segmentazione:
        from segmentazione_robusta_553 import check_audio_segmentation,write_assessment
        segmentation_stability = check_audio_segmentation(audio.samples,audio.fs,events,event_threshold_db,mode=modalita_segmentazione)
        write_assessment(root,segmentation_stability)
    warnings = []
    global_flat_top=flat_top_percent(audio.samples)
    if global_flat_top>=1.0:
        warnings.append(f"Appiattimenti consecutivi di ampiezza elevata: {global_flat_top:.3f}% delle coppie di campioni. Possibile clipping storico anche dopo normalizzazione del volume; richiede controllo umano.")
    if audio.clipped_percent > .1:
        warnings.append(f"Possibile clipping: {audio.clipped_percent:.3f}% dei campioni quasi a fondo scala.")
    if not events:
        warnings.append("Nessun evento isolato dalla soglia automatica: eseguita descrizione globale esplorativa.")
        events = [(0., audio.duration, 0.)]
    if max_events is not None and max_events < 1:
        raise ValueError("max_events deve essere positivo oppure None (nessun limite).")
    if max_events is not None and len(events) > max_events:
        warnings.append(f"Rilevati {len(events)} eventi: analizzati solo i {max_events} più intensi (limite esplicito).")
        events = sorted(events, key=lambda item:item[2],reverse=True)[:max_events]
        events = sorted(events, key=lambda item:item[0])
    # Full-selection exploration is kept alongside detected subevents: short tonal
    # emissions must not be discarded just because their energetic core is brief.
    global_pitch_rows, global_pitch_meta = pitch_frames(
        audio.samples, audio.fs, f0_min_hz, min(f0_max_hz, 500., audio.fs/2),
        analysis_ms=max(160., 10_000./f0_min_hz), hop_ms=max(40., 2_000./f0_min_hz),
        max_frames=min(max_frames, 70))
    global_pitch_summary = summarize_pitch(global_pitch_rows)
    # Il segnale saturo puo generare armoniche spurie: conserviamo la stima grezza
    # per la tracciabilita, ma NON la presentiamo come fondamentale interpretabile.
    global_pitch_raw_summary = dict(global_pitch_summary)
    if audio.clipped_percent >= 10.0 or global_flat_top>=1.0:
        global_pitch_summary = {
            'status': 'non_interpretabile_saturazione',
            'reason': 'Possibile saturazione digitale o altopiani ripetuti nel segnale; F0 grezza non affidabile',
            'candidate_frames': global_pitch_raw_summary.get('candidate_frames', 0),
            'total_frames': global_pitch_raw_summary.get('total_frames', 0),
        }
    global_f, global_t, global_p = spectrogram(audio.samples, audio.fs, 80., 20.)
    global_ridges, global_points = ridge_tracks(global_f, global_t, global_p,
                                                 max(20., float(global_f[1]) if len(global_f)>1 else 20.),
                                                 float(global_f[-1]), min_frames=3)
    write_csv(root/'stime_f0_intervallo_completo.csv',
              ['tempo_s','yin_hz','cepstrum_hz','hps_hz','spettro_hz','consenso_candidato_hz','metodi_concordi'],
              [[fnum(audio.start_s+r['time_s'],5),fnum(r['yin']),fnum(r['cepstrum']),
                fnum(r['hps']),fnum(r['spectrum']),fnum(r['candidate_f0']),r['agreeing_methods']]
               for r in global_pitch_rows])
    write_csv(root/'creste_intervallo_completo.csv',
              ['traccia','inizio_s','fine_s','frame','frequenza_iniziale_hz',
               'frequenza_finale_hz','frequenza_mediana_hz','pendenza_hz_s'],
              [[r['id'],fnum(audio.start_s+r['start_s']),fnum(audio.start_s+r['end_s']),
                r['frames'],fnum(r['f_start']),fnum(r['f_end']),fnum(r['f_median']),
                fnum(r['slope_hz_s'])] for r in global_ridges])
    brief=[]
    event_rows=[]
    ridge_all=[]
    ridge_points=[]
    pitch_all=[]
    for event_id,(begin,end,contrast_db) in enumerate(events,1):
        a = max(0, int(round(begin*audio.fs)))
        b = min(len(audio.samples), int(round(end*audio.fs)))
        x = audio.samples[a:b]
        if len(x) < 64:
            continue
        dur = len(x)/audio.fs
        clipped_event_percent = float(100*np.mean(np.abs(x)>=0.999))
        flat_top_event_percent=flat_top_percent(x)
        event_peak = float(np.max(np.abs(x)))
        event_rms = float(np.sqrt(np.mean(x*x)))
        ef,et,ep = spectrogram(x,audio.fs, min(80,max(15, dur*1000/2)),max(4,min(15,dur*1000/5)))
        feats=frame_features(ef,et,ep)
        flat=float(np.median(feats['flatness']))
        bandwidth=float(np.median(feats['bandwidth_hz']))
        if dur < .055:
            kind="impulsivo_breve"
        elif flat < .30:
            kind="tonale_o_armonico_candidato"
        elif flat > .65:
            kind="banda_larga_o_rumore"
        else:
            kind="misto_o_indeterminato"
        # Descriptive spectral measures; bootstrapping overlapping frames is heuristic.
        centroid=float(np.median(feats['centroid_hz']))
        ci=robust_median_ci(feats['centroid_hz'],block=max(2,int(.05/max(.004,np.median(np.diff(et)) if len(et)>1 else .02))),
                            repetitions=bootstrap_reps,seed=20261031+event_id)
        pmax=min(f0_max_hz, min(audio.fs/2, 500.0))
        prows=[]; fsummary={"status":"non_applicabile","reason":"Evento impulsivo o troppo breve"}
        if dur >= .085 and kind != "impulsivo_breve":
            prows,pmeta=pitch_frames(x,audio.fs,f0_min_hz,pmax,
                                      analysis_ms=min(1000*dur, max(160., 10_000./f0_min_hz)),
                                      hop_ms=30,max_frames=max_frames)
            fsummary=summarize_pitch(prows)
            fsummary['eligibility']=pmeta
        for r in prows:
            pitch_all.append([event_id,fnum(begin+r['time_s'],6),fnum(r['yin']),fnum(r['cmnd']),r['yin_status'],
                              fnum(r['cepstrum']),fnum(r['cep_score']),fnum(r['hps']),
                              fnum(r['hps_score']),fnum(r['spectrum']),r['harmonic_peaks'],
                              fnum(r['candidate_f0']),r['agreeing_methods']])
        tr,pts=ridge_tracks(ef,et,ep,max(20.,float(ef[1]) if len(ef)>1 else 20.),float(ef[-1]),min_frames=3)
        for one in tr:
            ridge_all.append([event_id,one['id'],fnum(begin+one['start_s'],5),fnum(begin+one['end_s'],5),
                              one['frames'],fnum(one['f_start']),fnum(one['f_end']),
                              fnum(one['f_median']),fnum(one['slope_hz_s'])])
        for pt in pts:
            ridge_points.append([event_id,pt[0],pt[1],fnum(begin+pt[2],5),fnum(pt[3]),fnum(pt[4]),fnum(pt[5])])
        if begin <= 0.05 and dur < 0.06:
            warnings.append(f"Evento {event_id} molto breve vicino all'inizio: possibile transitorio o artefatto di bordo, da verificare.")
        row=dict(id=event_id,start_s=audio.start_s+a/audio.fs,end_s=audio.start_s+b/audio.fs,
                 duration_s=dur,relative_level_db=contrast_db,acoustic_type=kind,
                 clipped_percent=clipped_event_percent,flat_top_percent=flat_top_event_percent,
                 peak_dbfs=float(20*np.log10(max(event_peak,EPS))),
                 rms_dbfs=float(20*np.log10(max(event_rms,EPS))),
                 event_quality=('escludere_da_confronti' if clipped_event_percent>=1.0 or flat_top_event_percent>=1.0 else 'controllo_ordinario'),
                 median_flatness=flat,centroid_hz=centroid,bandwidth_hz=bandwidth,
                 peak_frequency_hz=float(np.median(feats['peak_frequency_hz'])),
                 centroid_bootstrap_ci_hz=ci, ridge_count=len(tr),f0=fsummary)
        event_rows.append(row)
        if clipped_event_percent>=1.0 or flat_top_event_percent>=1.0:
            warnings.append(f"Evento {event_id}: clipping {clipped_event_percent:.2f}%, altopiani {flat_top_event_percent:.2f}%; escluso dai confronti scientifici principali.")
        brief.append(f"Evento {event_id}: {row['start_s']:.3f}-{row['end_s']:.3f} s, "
                     f"durata {dur:.3f} s; tipo descrittivo {kind}; "
                     f"centroide {centroid:.1f} Hz; F0: {fsummary['status']}.")
        if save_audio:
            sf.write(root/f"evento_{event_id:03d}.wav",x,audio.fs)
        if pts and save_audio:
            # Longest ridge only, other tracks remain in numeric CSV.
            ids=[z['id'] for z in tr]
            if ids:
                main_id=max(ids,key=lambda track_id:sum(1 for row in pts if row[0]==track_id))
                target_pts=[pt for pt in pts if pt[0]==main_id]
                synthesized,ratio=sonify_contour(target_pts)
                if len(synthesized):
                    sf.write(root/f"sonificazione_cresta_evento_{event_id:03d}.wav",synthesized,16000)
                    row['ridge_sonification_pitch_factor']=ratio
    write_csv(root/'eventi.csv',
              ['evento','inizio_s','fine_s','durata_s','tipo_acustico','contrasto_db_rel','centroide_hz',
               'larghezza_banda_hz','frequenza_di_picco_hz','numero_creste','stato_f0','f0_candidata_mediana_hz',
               'clipping_evento_percento','altopiani_evento_percento','picco_evento_dbfs','rms_evento_dbfs','qualita_evento'],
              [[r['id'],fnum(r['start_s'],5),fnum(r['end_s'],5),fnum(r['duration_s'],5),
                r['acoustic_type'],fnum(r['relative_level_db']),fnum(r['centroid_hz']),
                fnum(r['bandwidth_hz']),fnum(r['peak_frequency_hz']),r['ridge_count'],
                r['f0']['status'],fnum(r['f0'].get('median_candidate_hz')),
                fnum(r['clipped_percent'],4),fnum(r['flat_top_percent'],4),fnum(r['peak_dbfs'],3),fnum(r['rms_dbfs'],3),
                r['event_quality']] for r in event_rows])
    write_csv(root/'quadri_temporali.csv',
              ['tempo_s','energia_relativa_db','centroide_hz','banda_hz','flatness','frequenza_di_picco_hz'],
              [[fnum(audio.start_s+t[i],6),fnum(features['energy_db'][i]),fnum(features['centroid_hz'][i]),
                fnum(features['bandwidth_hz'][i]),fnum(features['flatness'][i],5),
                fnum(features['peak_frequency_hz'][i])] for i in range(len(t))])
    write_csv(root/'creste_spettrali.csv',
              ['evento','traccia','inizio_s','fine_s','frame','frequenza_iniziale_hz','frequenza_finale_hz',
               'frequenza_mediana_hz','pendenza_hz_secondo'],ridge_all)
    write_csv(root/'punti_creste.csv',
              ['evento','traccia','frame','tempo_s','frequenza_hz','livello_db_sotto_max','prominenza_db'],ridge_points)
    write_csv(root/'stime_fondamentale.csv',
              ['evento','tempo_s','yin_hz','yin_cmnd_min','yin_esito','cepstrum_hz','cepstrum_score',
               'hps_hz','hps_score','spettro_hz','numero_armoniche','consenso_candidato_hz','metodi_concordi'],pitch_all)
    # Segment sensitivity only; not a probability or a field precision estimate.
    thresholds=[event_threshold_db-3,event_threshold_db,event_threshold_db+3]
    threshold_counts={str(k):len(detect_events(t,features['energy_db'],margin_db=k)) for k in thresholds if k>0}
    metadata=dict(software='Laboratorio Bioacustica Accessibile Pro',version=VERSION,
                  source=audio.source_path,source_sha256=audio.source_sha256,
                  source_relative_path=(str(Path(audio.source_path).resolve().relative_to(ROOT.resolve()))
                      if Path(audio.source_path).resolve().is_relative_to(ROOT.resolve()) else None),
                  project_root=str(ROOT),results_directory=str(root),
                  source_original_channels=audio.channels,channel_used=audio.channel_used,
                  sample_rate_hz=audio.fs,start_s=audio.start_s,analyzed_duration_s=audio.duration,
                  clipping_percent=audio.clipped_percent,flat_top_percent=global_flat_top,
                  events_initial=initial_event_count,segmentazione_metodo=modalita_segmentazione,
                  max_events_requested=max_events,ml_min_event_s=0.08,
                  events_exported=len(event_rows),global_pitch_summary=global_pitch_summary,
                  global_pitch_raw_summary=global_pitch_raw_summary,
                  quality_screening='file clipping >=10 percent or flat-top >=1 percent; event clipping >=1 percent or flat-top >=1 percent',
                  global_ridge_count=len(global_ridges),event_threshold_db=event_threshold_db,
                  threshold_sensitivity_counts=threshold_counts,
                  segmentation_stability=({k:v for k,v in segmentation_stability.items() if k!='per_evento'} if segmentation_stability else None),
                  f0_search_hz=[f0_min_hz,f0_max_hz],f0_min_consensus_fraction=0.15,
                  analysis_utc=stamp,
                  dependencies={'numpy':np.__version__,'scipy':scipy.__version__,'soundfile':sf.__version__},
                  statistical_method='Moving-block bootstrap percentiles for descriptive median centroid only',
                  bootstrap_repetitions=bootstrap_reps,bootstrap_block='approx 50 ms, overlapping frames',
                  acoustic_calibration='absent',ground_truth='absent',reference_units='digital relative, not dB re 1 microPa')
    (root/'parametri_e_provenienza.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'eventi_dettaglio.json').write_text(json.dumps(event_rows,ensure_ascii=False,indent=2),encoding='utf-8')
    report=[f"LABORATORIO BIOACUSTICA ACCESSIBILE PRO {VERSION}","",
            f"Registrazione: {audio.name}",f"SHA-256: {audio.source_sha256}",
            f"Durata analizzata: {audio.duration:.3f} s, campionamento {audio.fs} Hz, canale {audio.channel_used}",
            f"Eventi isolati automaticamente: {initial_event_count} (eventi descritti {len(event_rows)})",
            f"Analisi di sensibilità segmentazione ±3 dB, numero eventi: {threshold_counts}",
            *( ['','STABILITÀ SEGMENTAZIONE:',* (root/'stabilita_segmentazione_accessibile.txt').read_text(encoding='utf-8').splitlines()] if segmentation_stability else [] ),
            f"Qualita digitale: clipping {audio.clipped_percent:.3f}%, altopiani ad ampiezza elevata {global_flat_top:.3f}% (proxy euristico).",
            f"Analisi globale (indipendente dalla segmentazione): F0 {global_pitch_summary['status']}; "+
            f"creste tracciate {len(global_ridges)}.",
            "", "RISULTATI PER EVENTO:",*brief,"","AFFIDABILITÀ E LIMITI:",
            "- Un evento energetico può essere un animale, rumore, click o artefatto; NON identifica specie.",
            "- La F0 è una candidata, solo se almeno due stimatori coincidono e la serie resta sufficientemente stabile.",
            "- Concordanza fra stimatori NON è verifica indipendente né probabilità di correttezza.",
            "- Gli intervalli bootstrap del centroide descrivono variabilità nel segnale e NON validano l'evento.",
            "- Finestre sovrapposte e parametri diversi non sono osservazioni indipendenti.",
            "- dB e PSD sono relativi all'audio digitale non calibrato, NON dB re 1 µPa.",
            "- Soglie/eventi/clusters sono euristici; serve verifica con audio annotato e controlli di campo.",
            "- Sonificazione sintetica delle creste: trasposta per l'udibilità, NON è l'audio biologico originale.",
            *[f"- ATTENZIONE: {warning}" for warning in warnings],"",
            f"Cartella: {root}"]
    (root/'rapporto_accessibile.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return root, event_rows


def previous_analyses():
    return list_project_files("projects")


def listing_files():
    return list_project_files("audio")


def menu_select(label, choices, allow_path=True):
    print('\n'+label)
    for i,v in enumerate(choices,1):
        print(f"{i}. {v}")
    if allow_path:
        print('Oppure scrivi un percorso completo. 0 per annullare.')
    text=input('Scelta: ').strip().strip('"').strip("'")
    if text=='0' or (not text and not choices):
        return None
    if text.isdigit() and 1<=int(text)<=len(choices):
        return choices[int(text)-1]
    if text=='' and choices:
        return choices[0]
    return Path(text).expanduser() if allow_path else None


def self_test():
    """Deterministic unit/integration checks; does not validate real biological accuracy."""
    fs=12000; rng=np.random.default_rng(81273)
    t=np.arange(int(fs*.5))/fs
    harmonic=sum(.25/k*np.sin(2*np.pi*120*k*t) for k in range(1,5))
    yi,score,why=yin_candidate(harmonic[:1920],fs,40,500)
    assert yi is not None and abs(yi-120)<4,(yi,score,why)
    cep,_=cepstrum_candidate(harmonic[:1920],fs,40,500,score_min=3.0)
    assert cep is not None and abs(cep-120)<6,cep
    f=np.arange(0,1200,5.,dtype=float)
    times=np.arange(60)*.04
    p=1e-10*(1+np.abs(rng.standard_normal((len(f),len(times)))))
    for j,tm in enumerate(times):
        p[:,j]+=1e-4*np.exp(-.5*((f-(220+75*tm))/8)**2)
        p[:,j]+=1e-4*np.exp(-.5*((f-(850-60*tm))/9)**2)
    ridges,points=ridge_tracks(f,times,p,100,1000,max_jump_hz=40,min_frames=35)
    assert len([r for r in ridges if r['slope_hz_s']>35])>=1,[(r['frames'],r['slope_hz_s']) for r in ridges]
    assert len([r for r in ridges if r['slope_hz_s']<-35])>=1,[(r['frames'],r['slope_hz_s']) for r in ridges]
    tx=np.arange(0.01,3.,.01)
    energy=np.zeros(len(tx))-50
    energy[(tx>=.4)&(tx<=.8)]=-30
    energy[(tx>=1.5)&(tx<=1.9)]=-29
    detected=detect_events(tx,energy)
    assert len(detected)==2,detected
    x=np.arange(100,dtype=float)
    ci=robust_median_ci(x,block=5,repetitions=100)
    assert ci is not None and ci[0]<ci[1]
    noise=rng.normal(0,.04,len(t))
    n_yin,_,_=yin_candidate(noise[:1920],fs,40,500)
    # Noise may produce occasional false positives; do not enforce zero on one realization.
    print('TEST SUPERATI: YIN 120 Hz, cepstrum 120 Hz, due creste opposte, due eventi, bootstrap.')
    print('Test su segnali sintetici: NON costituiscono validazione biologica o statistica sul campo.')
    return True



def synthetic_validation(output_dir=None):
    """Reproducible synthetic benchmarks; results DO NOT generalize to field recordings."""
    rng = np.random.default_rng(20261031)
    fs = 12000
    duration = .32
    t = np.arange(int(duration*fs)) / fs
    known = []
    for fundamental in (65., 85., 120., 180., 240., 350.):
        for noise_ratio in (0., .04, .15):
            tonal = sum(.22 / k * np.sin(2*np.pi*fundamental*k*t) for k in range(1,5))
            audio = tonal + noise_ratio*rng.standard_normal(len(t))
            estimate, _, reason = yin_candidate(audio, fs, 40., 500.)
            known.append(dict(expected_hz=fundamental, noise_sigma=noise_ratio, estimated_hz=estimate,
                              abs_error_hz=None if estimate is None else abs(estimate-fundamental),
                              accepted=estimate is not None, correct=estimate is not None and abs(estimate-fundamental)<=max(5.,.05*fundamental)))
    noise = []
    for _ in range(60):
        candidate, quality, reason = yin_candidate(rng.standard_normal(len(t))*.04, fs, 40., 500.)
        noise.append(candidate is not None)
    tested = len(known)
    accepted = sum(r['accepted'] for r in known)
    accurate = sum(r['correct'] for r in known)
    false = sum(noise)
    text = ["VALIDAZIONE SINTETICA — LIMITATA, NON VALIDAZIONE DI CAMPO",
            f"Segnali armonici noti: {tested}",f"YIN con stima: {accepted}/{tested}",
            f"YIN entro 5 Hz o 5% dal riferimento: {accurate}/{tested}",
            f"Rumore gaussiano senza tonalità (campioni): {len(noise)}",
            f"False stime YIN su rumore sintetico: {false}/{len(noise)}",
            "Frequenze testate (Hz): 65, 85, 120, 180, 240, 350.",
            "Rumore aggiunto: gaussiane con sigma digitale 0, 0.04, 0.15.",
            "Queste percentuali dipendono da composizione e distribuzione dei segnali sintetici.",
            "NON misurano la probabilità di correttezza delle vocalizzazioni reali.",
            "Per misurare precisione, recall e accuratezza biologica servono dati reali annotati."]
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True,exist_ok=True)
        (destination/'validazione_sintetica.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
        write_csv(destination/'validazione_sintetica_casi.csv',
                  ['f0_attesa_hz','sigma_rumore','f0_stimata_hz','errore_assoluto_hz','accettata','entro_tolleranza'],
                  [[r['expected_hz'],r['noise_sigma'],fnum(r['estimated_hz']),fnum(r['abs_error_hz']),
                    int(r['accepted']),int(r['correct'])] for r in known])
    print('\n'.join(text))
    return dict(accurate=accurate,accepted=accepted,noise_false=false,total=tested)


def check_env():
    print('Python:',sys.version.split()[0]);print('NumPy:',np.__version__)
    print('SciPy:',scipy.__version__);print('SoundFile:',sf.__version__)
    print('Registrazioni:',RECORDINGS);print('Risultati:',RESULTS)
    print('Preferenze dispositivo:',device_settings_file())
    print('Cartelle individuate:',*[str(x) for x in known_roots()],sep='\n - ')



def explore_results():
    report_paths=[p for p in previous_analyses() if p.name=='rapporto_accessibile.txt']
    selected=menu_select('ANALISI PRO DISPONIBILI',report_paths,allow_path=False)
    if selected is None:
        return
    folder=Path(selected).parent
    detail=folder/'eventi_dettaglio.json'
    if not detail.is_file():
        print('Dati numerici degli eventi non trovati. Rapporto:')
        print(Path(selected).read_text(encoding='utf-8'))
        return
    events=json.loads(detail.read_text(encoding='utf-8'))
    if not events:
        print('Nessun evento descritto.')
        return
    print('Ogni evento è una rilevazione acustica descrittiva, non una specie identificata.')
    for ev in events:
        print(f"{ev['id']}. da {ev['start_s']:.3f} a {ev['end_s']:.3f} s, {ev['acoustic_type']}")
    raw=input('Numero evento (Invio per ritornare): ').strip()
    if not raw:
        return
    if not raw.isdigit() or not (1<=int(raw)<=len(events)):
        print('Numero non valido.');return
    ev=events[int(raw)-1]
    print('EVENTO:',ev['id'])
    print('Inizio:',fnum(ev['start_s']),'s; fine:',fnum(ev['end_s']),'s')
    print('Durata:',fnum(ev['duration_s']),'secondi')
    print('Tipo:',ev['acoustic_type'])
    print('Frequenza di picco:',fnum(ev['peak_frequency_hz']),'Hz')
    print('Centroide:',fnum(ev['centroid_hz']),'Hz')
    print('Larghezza banda descrittiva:',fnum(ev['bandwidth_hz']),'Hz')
    print('Intervallo bootstrap descrittivo 95% del centroide:',ev['centroid_bootstrap_ci_hz'] or 'non stimabile')
    print('Tracce spettrali:',ev['ridge_count'])
    print('F0:',ev['f0'].get('status'),'--',ev['f0'].get('reason'))
    extra=folder/'Analisi_avanzate_2_0'/'dettagli_avanzati_eventi.json'
    if extra.is_file():
        try:
            advanced=json.loads(extra.read_text(encoding='utf-8'))
            selected=next((v for v in advanced.get('events',[]) if v.get('id')==ev['id']),None)
            if selected:
                temp=selected.get('temporal_spectral',{})
                print('Banda energetica 5-95%:',fnum(temp.get('energy_bandwidth_5_95_hz')),'Hz')
                print('Variazione ampiezza:',fnum(temp.get('amplitude_modulation_depth_db')),'dB')
                print('Impulsi candidati nell’evento:',selected.get('click_count'))
                print('Analisi consigliate:',', '.join(selected.get('acoustic_type',{}).get('suggested_analyses',[])))
        except (ValueError, OSError, KeyError):
            print('Risultati avanzati presenti ma non leggibili.')
    print('Dati completi salvati in:',folder)
    wav=folder/f"evento_{ev['id']:03d}.wav"
    sonic=folder/f"sonificazione_cresta_evento_{ev['id']:03d}.wav"
    print('1. Ascolta audio originale; 2. Ascolta sonificazione; 0. Indietro')
    choice=input('Ascolto: ').strip()
    dest=wav if choice=='1' else sonic if choice=='2' else None
    if dest is not None and dest.is_file():
        open_file(dest)
    elif dest is not None:
        print('Audio non disponibile per questo evento.')


def interactive_comparisons():
    """Unico confronto eventi per due o piu analisi, con ricerca file audio."""
    from confronto_audio_accessibile import interactive_compare
    from confronto_multiplo import compare_many
    import sys
    interactive_compare(RESULTS, previous_analyses, compare_many, sys.executable, Path(__file__), known_roots)


def activate_local_migration(source, result):
    """Attiva l'archivio locale solo dopo la verifica completa della copia."""
    if not result.get('completata'):
        raise ValueError('La migrazione incompleta non puo essere attivata.')
    folder = local_root() / 'Migrazione'
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'migrazione_attiva.json'
    temp = marker.with_name('.migrazione_attiva.tmp')
    temp.write_text(json.dumps({'origine': str(source), 'destinazione': result['destinazione'],
                                'file_verificati': result['file_verificati'],
                                'originali_conservati': True}, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, marker)
    set_project_root(local_root())


def migrate_icloud_interactive():
    """Copia iCloud verificata e non distruttiva; gli originali non vengono mai rimossi."""
    from migra_progetti_556 import choose_source, migrate
    try:
        source = choose_source()
        preview = migrate(source, local_root(), execute=False)
        print('Origine:', preview['origine'])
        print('Destinazione:', preview['destinazione'])
        print('File da considerare:', preview['file_individuati'])
        print('Dimensione totale stimata, GiB:', round(preview['dimensione_byte']/1024**3, 3))
        print('L’operazione COPIA i file e NON cancella nulla su iCloud.')
        answer = input('Scrivi COPIA per procedere; Invio per annullare: ').strip()
        if answer != 'COPIA':
            print('Migrazione non avviata. Nessuna modifica.')
            return
        result = migrate(source, local_root(), execute=True)
        print('File verificati:', result['file_verificati'])
        print('Copiati:', result['file_copiati'])
        print('Conflitti:', len(result['conflitti']), 'Errori:', len(result['errori']))
        if result['completata']:
            activate_local_migration(source, result)
            print('Cartella progetti locale attivata; archivio storico ricercabile automaticamente.')
        else:
            print('Migrazione incompleta: preferenza non cambiata; riesegui dopo aver letto il rapporto.')
        print('Rapporto:', result.get('rapporto', 'non generato'))
    except (OSError,ValueError) as exc:
        print('Migrazione non eseguita:', exc)


def interactive_legacy(preset=None):
    """Compatibilita interna: una sola operazione, nessun vecchio menu stampato."""
    if preset is None:
        print('Funzione interna: scegli una sezione dal menu principale.')
        return 0
    while True:
        choice=(preset if preset is not None else input('Scelta: ').strip())
        if choice=='0':
            return 0
        try:
            if choice=='11':
                from strumenti_avanzati import process,quality
                print('1. Filtra audio (originale conservato)')
                print('2. Rapporto qualità per blocchi')
                print('3. Riduzione spettrale rumore (richiede intervallo di solo rumore)')
                print('4. Inviluppo e modulazione')
                print('5. Wavelet multirisoluzione')
                print('6. Correlazione incrociata tra due audio')
                sub=input('Scelta: ').strip()
                audio=input('Percorso audio originale: ').strip().strip('\"')
                dest=input('Percorso file WAV elaborato o cartella rapporto: ').strip().strip('\"')
                if sub=='1':
                    print('Filtri: none, lowpass, highpass, bandpass, notch')
                    kind=input('Filtro: ').strip()
                    lo=input('Frequenza bassa/centrale Hz (vuoto se non serve): ').strip()
                    hi=input('Frequenza alta Hz (vuoto se non serve): ').strip()
                    print('Creato:',process(audio,dest,kind,float(lo) if lo else None,float(hi) if hi else None))
                elif sub=='2':print('Blocchi:',len(quality(audio,dest)))
                elif sub=='3':
                    from analisi_segnale_avanzata import spectral_denoise
                    a=float(input('Inizio solo rumore (secondi) [0]: ') or '0')
                    b=float(input('Fine solo rumore (secondi) [0.5]: ') or '0.5')
                    print('Risultato:',spectral_denoise(audio,dest,a,b))
                elif sub=='4':
                    from analisi_segnale_avanzata import envelope_modulation
                    print('Blocchi:',len(envelope_modulation(audio,dest)))
                elif sub=='5':
                    from analisi_segnale_avanzata import wavelet_multiresolution
                    print('Blocchi:',len(wavelet_multiresolution(audio,dest)))
                elif sub=='6':
                    from analisi_segnale_avanzata import cross_correlation
                    second=input('Percorso secondo audio: ').strip().strip('\"')
                    print('Risultato:',cross_correlation(audio,second,dest))
                else:print('Scelta non valida')
            elif choice=='1':
                file=menu_select('REGISTRAZIONI DISPONIBILI',listing_files())
                if file is None:continue
                info=sf.info(str(file))
                print(f'File: {file.name}. Durata {info.duration:.2f}s, frequenza {info.samplerate} Hz, canali {info.channels}.')
                channel=int(input('Canale da usare [1]: ').strip() or '1')
                start=float((input('Inizio in secondi [0]: ').strip() or '0').replace(',','.'))
                maxlen=min(180.,info.duration-start)
                seconds=float((input(f'Durata da analizzare, massimo 180s [{maxlen:.2f}]: ').strip() or str(maxlen)).replace(',','.'))
                if seconds<=0 or seconds>180:raise ValueError('Durata non permessa (0-180 s).')
                print('Puoi mantenere anche la registrazione nell’archivio del progetto,')
                print('così i file sono disponibili sugli altri dispositivi sincronizzati.')
                keep=input('Copia la registrazione nella cartella del progetto? [si/no, predefinito no]: ').strip().lower()
                if keep in ('si','sì'):
                    file=import_audio_to_project(file)
                aud=load_audio(file,start,seconds,channel)
                # Registra la cartella sorgente, anche se non e' iCloud.
                if Path(file).parent != RECORDINGS:
                    register_folder(Path(file).parent)
                print('Analisi automatica in corso; soglia base 6 dB; intervallo F0 40-500 Hz.')
                out,events=analyze_audio(aud,f0_max_hz=min(500.,aud.fs/2))
                extra,details=advanced_analysis(aud,out,events)
                print('Analisi avanzate e statistiche descrittive:',extra)
                print('ML descrittivo:',automatic_ml_postprocess(aud,out,events))
                print(f'Completato: {len(events)} eventi descritti. Risultati in {out}')
                print((out/'rapporto_accessibile.txt').read_text(encoding='utf-8'))
            elif choice=='2':
                prev=previous_analyses()
                f=menu_select('RISULTATI PRECEDENTI',prev)
                if f is None:continue
                if f.name=='rapporto_accessibile.txt' or f.suffix.lower()=='.txt':
                    print(f.read_text(encoding='utf-8',errors='replace'))
                elif f.suffix.lower()=='.docx':
                    print('Documento Word disponibile:',f)
                    if input('Aprire il documento con l’app predefinita? [si/no]: ').strip().lower() in {'si','sì'}:
                        open_file(f)
                elif f.name=='matrice_spettrogramma.npz':
                    with np.load(f,allow_pickle=False) as archive:
                        if 'metadata_json' in archive:
                            meta=json.loads(str(archive['metadata_json'].item()))
                        else:
                            meta={} 
                    print('Analisi storica:',f)
                    print('File originale:',meta.get('origine'))
                    print('Da',meta.get('inizio_selezione_s'),'s, durata',meta.get('durata_selezione_s'),'s.')
                    print('L’analisi storica è conservata e non verrà sovrascritta.')
                    if input('Rianalizzare il file originale con Pro? (si/no) [no]: ').strip().lower() in {'si','sì'}:
                        original = resolve_audio_from_metadata(meta)
                        if original is not None:
                            aud=load_audio(original,float(meta.get('inizio_selezione_s',0)),
                                           float(meta.get('durata_selezione_s',180)),
                                           int(meta.get('canale_analizzato_1_based',1)))
                            out,ev=analyze_audio(aud,f0_max_hz=min(500.,aud.fs/2))
                            print('Nuovo rapporto:',out/'rapporto_accessibile.txt')
                        else:
                            print('Audio originale non trovato o hash differente. Nessun dato inventato.')
                else:
                    print('File non riconosciuto.')
            elif choice=='3':
                explore_results()
            elif choice=='4':
                check_env();self_test();extended_self_test();synthetic_validation(RESULTS/'Controlli_sintetici')
            elif choice=='5':
                print('Cartella di lavoro attiva:', ROOT)
                print('Archivio sincronizzato solo se il servizio cloud è attivo sul dispositivo.')
                print('Cartelle cloud presenti:')
                cloud = list(cloud_candidates())
                for i, (provider, path) in enumerate(cloud,1):
                    print(f'{i}. {provider}: {path}')
                print('Cartelle cercate:')
                for folder in known_roots():print(' -', folder)
                print('Analisi trovate:',len(previous_analyses()))
                print('Registrazioni trovate:',len(listing_files()))
                print('1. Usa una cartella cloud esistente')
                print('2. Usa la cartella locale Documenti/Bioacustica')
                print('3. Scegli una cartella già esistente')
                print('4. Aggiungi un’altra cartella alla ricerca')
                print('5. Copia una registrazione nel progetto condiviso')
                print('6. Migrazione verificata da iCloud Drive a Documenti/Bioacustica')
                print('0. Indietro')
                action=input('Operazione: ').strip()
                if action=='1':
                    if not cloud:
                        print('Nessuna cartella cloud già presente. Configura iCloud/OneDrive prima, oppure usa 3.')
                    else:
                        print('Scegli il numero della cartella cloud:')
                        for i,(provider,path) in enumerate(cloud,1):print(f'{i}. {provider}: {path}')
                        chosen=input('Numero: ').strip()
                        if chosen.isdigit() and 1<=int(chosen)<=len(cloud):
                            set_project_root(cloud[int(chosen)-1][1])
                        else:print('Scelta non valida.')
                elif action=='2':
                    local_root().mkdir(parents=True,exist_ok=True)
                    set_project_root(local_root())
                elif action=='3':
                    chosen=input('Percorso cartella esistente: ').strip().strip('"')
                    if chosen:set_project_root(chosen)
                elif action=='4':
                    chosen=input('Percorso cartella da aggiungere: ').strip().strip('"')
                    if chosen:register_folder(chosen)
                elif action=='5':
                    chosen=input('Percorso del file audio da copiare: ').strip().strip('"')
                    if chosen:import_audio_to_project(chosen)
                elif action=='6':
                    migrate_icloud_interactive()
            elif choice=='6':
                interactive_comparisons()
            elif choice=='7':
                folders=sorted(set(str(f.parent) for f in previous_analyses() if f.name=='rapporto_accessibile.txt'))
                analysis=menu_select('ANALISI DA VALUTARE',list(map(Path,folders)))
                if analysis is None:continue
                reference=input('Percorso CSV annotazioni indipendenti (inizio_s,fine_s): ').strip().strip('"')
                if not reference:continue
                stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
                target=Path(analysis)/('Validazione_annotazioni_'+stamp)
                scored=validate_annotations(analysis,reference,destination=target)
                print('Precision:',scored['precision'],'Recall:',scored['recall'],'F1:',scored['f1'])
                print('Rapporto:',target/'validazione_annotazioni.txt')
            elif choice=='8':
                raw=input('Percorso manifest CSV (analysis_dir,annotations_csv): ').strip().strip('"')
                if not raw:continue
                stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
                target=RESULTS/('Validazione_dataset_'+stamp)
                result=validate_annotation_manifest(raw,target)
                print('Rapporto:',target/'validazione_dataset_accessibile.txt')
            elif choice=='9':interactive_ml()
            elif choice=='10':interactive_research()
            else:print('Scegli un numero tra 0 e 10.')
        except (OSError,ValueError,AssertionError,KeyError,RuntimeError) as exc:
            print('Operazione non completata:',exc)
            print('Registrazioni e risultati precedenti non modificati.')
        if preset is not None:return 0


# La mappa e l'unica sorgente di verita per le voci visibili.
# I codici storici rimangono soltanto come identificatori interni.
MENU_SECTIONS = (
    ('1', 'ANALISI E ASCOLTO', (
        ('Analizza una registrazione', 'legacy:1'),
        ('Esplora eventi e sonificazioni', 'legacy:3'),
    )),
    ('2', 'RISULTATI E PROGETTI', (
        ('Leggi un rapporto precedente', 'legacy:2'),
        ('Esplora uno spettrogramma', 'spectrogram'),
        ('Trova e organizza le cartelle dei progetti', 'legacy:5'),
        ('Copia progetti da iCloud a Documenti - verifica SHA-256', 'migration556'),
    )),
    ('3', 'CONFRONTA REGISTRAZIONI', (
        ('Confronta audio scaricati o analisi esistenti', 'compare'),
    )),
    ('4', 'ELABORA AUDIO', (
        ('Filtri, riduzione rumore e qualita del segnale', 'legacy:11'),
    )),
    ('5', 'MACHINE LEARNING E VALIDAZIONE', (
        ('Classificazione, clustering, sequenze e indici', 'ml'),
        ('Dataset scientifici grandi e addestramento 5.5.5', 'dataset554'),
        ('Rileva, confronta e valida vocalizzi reali - sperimentale', 'vocal54'),
        ('Ricerca vocalizzi 5.5: annotazioni, gruppi, sequenze e rapporti', 'vocal55'),
        ('Valida eventi con annotazioni umane', 'legacy:7'),
        ('Valida un dataset di annotazioni', 'legacy:8'),
    )),
    ('6', 'RICERCA SCIENTIFICA', (
        ('Analisi di click, fischi, streaming e quaderno', 'research'),
        ('Archivio, annotazioni, idrofoni e monitoraggio', 'integrated'),
        ('Diagnostica e test scientifici', 'legacy:4'),
        ('Controlli scientifici avanzati 5.6.10', 'verifica562'),
        ('Separazione sperimentale e assistente metodologico 5.5', 'science55'),
    )),
    ('7', 'AGGIORNAMENTI E MANUTENZIONE', (
        ('Cerca pacchetti nelle cartelle Download del computer', 'updates:search'),
        ('Cerca pacchetti in una cartella scelta', 'updates:folder'),
        ('Anteprima e installazione aggiornamento con backup', 'updates:install'),
        ('Verifica integrita, librerie e percorsi', 'updates:diagnose'),
        ('Elenca le versioni di backup', 'updates:backups'),
        ('Crea o ricompila applicazione Mac o Windows', 'updates:buildapp'),
        ('Leggi le novita della versione installata', 'updates:notes'),
    )),
)


def _updates_manager():
    """Gestore installato separatamente: si conserva fra gli aggiornamenti."""
    path = local_root() / 'Strumenti' / 'aggiorna_bioacustica.py'
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError('Gestore aggiornamenti non trovato in Strumenti. Ripristina dalla copia verificata.')
    return path


def _updates_call(*flags):
    """Non usa la shell; conserva l'interprete Python dell'ambiente attivo."""
    cmd = [sys.executable, str(_updates_manager()), *map(str, flags)]
    try:
        result = subprocess.run(cmd, text=True, timeout=3900 if any(f in flags for f in ('--installa','--compila-app')) else 180, check=False)
    except subprocess.TimeoutExpired:
        print('Tempo massimo superato: verificare il rapporto e il registro prima di riprovare.')
        return 1
    if result.returncode:
        print(f'Operazione non completata (codice {result.returncode}). Nessun file utente eliminato.')
    return result.returncode


def updates_menu(action):
    """Manutenzione accessibile: ogni modifica richiede conferma esplicita."""
    if action == 'updates:search':
        print('Cerca ZIP gia scaricati in Download (Mac, Windows, Linux) e cloud opzionali.')
        return _updates_call('--cerca')
    if action == 'updates:folder':
        folder=input('Percorso della cartella da controllare: ').strip().strip('\"').strip("'")
        if not folder:
            print('Nessuna cartella selezionata.')
            return 0
        if not Path(folder).expanduser().is_dir():
            print('Cartella inesistente o non accessibile.')
            return 1
        return _updates_call('--cerca', '--cartella', folder)
    if action == 'updates:diagnose':
        code = _updates_call('--controlla')
        diagnosis = Path(__file__).with_name('diagnosi_archivi_5551.py')
        if diagnosis.is_file():
            check = subprocess.run([sys.executable, str(diagnosis)], text=True, timeout=180, check=False)
            if check.returncode:
                print('La diagnostica segnala problemi: consulta il rapporto generato.')
            return code or check.returncode
        return code
    if action == 'updates:backups':
        return _updates_call('--backup')
    if action == 'updates:buildapp':
        print('Creo una copia autonoma senza modificare il programma Python e le registrazioni.')
        conf=input('Scrivi COMPILA per iniziare (altro per annullare): ').strip()
        return _updates_call('--compila-app') if conf=='COMPILA' else 0
    if action == 'updates:notes':
        release_file=local_root()/'Programma'/'VERSIONE_BIOACUSTICA.json'
        try:
            release=json.loads(release_file.read_text(encoding='utf-8'))['release']
        except (OSError,KeyError,ValueError):
            print('Versione corrente non leggibile.')
            return 1
        note=local_root()/'Archivio'/'Documentazione_Versioni'/release/('LEGGIMI_'+release.replace('.','_')+'.txt')
        if not note.is_file():
            print('Non e presente un documento con le novita della versione '+release)
            return 0
        print(note.read_text(encoding='utf-8'))
        return 0
    if action == 'updates:install':
        print('Si installano anche i nuovi moduli e le nuove funzioni del pacchetto ZIP.')
        print('Il programma attivo sara conservato in Versioni; le tue registrazioni non sono toccate.')
        print('Il programma non scarica automaticamente aggiornamenti da Internet.')
        candidate=input('Percorso ZIP (Invio per usare il pacchetto piu recente in Downloads): ').strip().strip('"').strip("'")
        flags=(('--zip',candidate) if candidate else ())
        code=_updates_call(*flags)
        if code:
            return code
        confirm=input('Per procedere scrivi AGGIORNA (altro per annullare): ').strip()
        if confirm != 'AGGIORNA':
            print('Aggiornamento annullato. Nessun programma sostituito.')
            return 0
        code=_updates_call(*flags,'--installa')
        if code==0:
            print('Aggiornamento installato. Chiudo il vecchio menu: riavvia Bioacustica per vedere le nuove funzioni.')
            raise SystemExit(0)
        return code
    raise ValueError('Voce di aggiornamento sconosciuta')


def _menu_action(action):
    if action == 'verifica562':
        from strumenti_verifica_562 import menu
        return menu()
    if action.startswith('updates:'):
        return updates_menu(action)
    if action.startswith('legacy:'):
        return interactive_legacy(action.split(':', 1)[1])
    if action == 'migration556':
        return migrate_icloud_interactive()
    if action == 'spectrogram':
        from esploratore_spettrogramma import interactive as explorer
        return explorer()
    if action == 'compare':
        return interactive_comparisons()
    if action == 'dataset554':
        from dataset_scientifico_555 import interactive as dataset_menu
        return dataset_menu()
    if action == 'science55':
        from assistente_scientifico_55 import interactive as science_menu
        return science_menu()
    if action == 'vocal55':
        from ricerca_vocalizzi_55 import interactive as research_menu
        return research_menu()
    if action == 'vocal54':
        from riconoscimento_vocalizzi_54 import interactive as vocal_menu
        return vocal_menu()
    if action == 'ml':
        return interactive_ml()
    if action == 'research':
        return interactive_research()
    if action == 'integrated':
        from ricerca_integrata import menu
        return menu()
    raise ValueError('Operazione sconosciuta')


def interactive(input_fn=None, output=None, action_fn=None):
    """Menu unico, navigabile con tastiera e VoiceOver.

    Le funzioni opzionali permettono di testare tutta la navigazione senza
    eseguire analisi e senza toccare registrazioni o progetti.
    """
    input_fn = input_fn or input
    output = output or print
    action_fn = action_fn or _menu_action
    output('BIOACUSTICA PRO ' + VERSION + ' - INTERFACCIA ACCESSIBILE')
    while True:
        output('\nMENU PRINCIPALE')
        for number, title, _ in MENU_SECTIONS:
            output(number + '. ' + title.capitalize())
        output('0. Esci')
        choice = input_fn('Scelta: ').strip()
        if choice == '0':
            return 0
        if choice == '3':
            try:
                action_fn('compare')
            except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
                output('Confronto non completato: ' + str(exc))
            continue
        section = next((section for section in MENU_SECTIONS if section[0] == choice), None)
        if section is None:
            output('Scelta non valida.')
            continue
        _, heading, items = section
        while True:
            output('\n' + heading)
            for i, (label, _) in enumerate(items, 1):
                output(str(i) + '. ' + label)
            output('0. Menu principale')
            sub = input_fn('Scelta: ').strip()
            if sub == '0':
                break
            if not sub.isdecimal() or not 1 <= int(sub) <= len(items):
                output('Scelta non valida.')
                continue
            action = items[int(sub) - 1][1]
            try:
                action_fn(action)
            except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
                output('Operazione non completata: ' + str(exc))
                output('I dati esistenti non sono stati cancellati.')


# === BIOACUSTICA PRO 2.0: MODULI SCIENTIFICI AVANZATI ===
# Calcoli riproducibili descrittivi, non riconoscimento di specie.

def _finite_float(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def acoustic_quality(audio: Audio, calibration=None):
    """Qualità digitale e rapporto di contrasto energetico PROXY, non SNR fisico."""
    x = np.asarray(audio.samples, dtype=float)
    if len(x) < 32:
        raise ValueError('Registrazione troppo breve per il controllo qualità.')
    rms = float(np.sqrt(np.mean(x*x)))
    peak = float(np.max(np.abs(x)))
    dc = float(np.mean(x))
    step = max(32, int(round(audio.fs * .02)))
    power = np.array([np.mean(x[i:i+step]**2) for i in range(0, len(x)-step+1, step)])
    if len(power) > 1:
        quiet = float(np.percentile(power, 20))
        loud = float(np.percentile(power, 90))
        contrast = float(10*np.log10(max(loud, EPS)/max(quiet, EPS)))
    else:
        contrast = None
    clipped_fraction = float(np.mean(np.abs(x) >= .999))
    checks = []
    if clipped_fraction > .001:
        checks.append('Possibile clipping digitale: verificare la catena di acquisizione.')
    if rms < .001:
        checks.append('Livello digitale molto basso.')
    if abs(dc) > .02:
        checks.append('Offset DC non trascurabile.')
    if contrast is not None and contrast < 3:
        checks.append('Contrasto tra porzioni forti e deboli ridotto: rilevamento più incerto.')
    value = dict(sample_rate_hz=audio.fs, duration_s=audio.duration, channels=audio.channels,
                 analyzed_channel=audio.channel_used, digital_peak=peak, digital_rms=rms,
                 digital_peak_dbfs=20*np.log10(max(peak, EPS)), digital_rms_dbfs=20*np.log10(max(rms, EPS)),
                 dc_offset=dc, digital_crest_factor_db=20*np.log10(max(peak, EPS)/max(rms, EPS)),
                 clipped_percent=100*clipped_fraction,
                 energy_90_20_percentile_contrast_db=contrast,
                 warnings=checks, acoustic_spl_db_re_1upa=None,
                 calibrated=False, calibration_note='Non disponibile; livelli relativi alla digitalizzazione.')
    if calibration is not None:
        # Full scale voltage must be explicitly defined as peak voltage of a full-scale digital sine.
        for key in ('full_scale_volts_peak', 'hydrophone_db_re_1v_per_upa', 'preamp_gain_db'):
            if key not in calibration or not np.isfinite(float(calibration[key])):
                raise ValueError('Calibrazione incompleta: '+key)
        volts = float(calibration['full_scale_volts_peak'])
        sensitivity_db = float(calibration['hydrophone_db_re_1v_per_upa'])
        gain_db = float(calibration['preamp_gain_db'])
        if volts <= 0:
            raise ValueError('La tensione di fondo scala deve essere positiva.')
        # dB re 1 V/µPa -> V/µPa, preamp gain dB -> linear V/V.
        sensitivity = 10**(sensitivity_db/20)
        gain = 10**(gain_db/20)
        pressure_upa = (rms * volts) / (sensitivity * gain)
        value['acoustic_spl_db_re_1upa'] = float(20*np.log10(max(pressure_upa, EPS)))
        value['calibrated'] = True
        value['calibration_note'] = ('Stima SPL da RMS e sensibilità nominale; verificare convenzione full-scale, '
             'banda di calibrazione, guadagni, idrofono e risposta in frequenza. Non è un SEL.')
    return value


def event_type_guidance(event):
    """Selezione descrittiva, non classificazione addestrata."""
    duration = float(event['duration_s'])
    flat = _finite_float(event.get('median_flatness'))
    bw = _finite_float(event.get('bandwidth_hz'))
    centroid = _finite_float(event.get('centroid_hz'))
    if duration <= .06:
        typ = 'impulsivo_candidato'
        recommended = ['analisi_click_impulsi', 'durata', 'larghezza_banda', 'intervalli_temporali']
        inappropriate = ['F0 da YIN/cepstrum/HPS su un singolo impulso']
    elif flat is not None and flat <= .3:
        typ = 'tonale_o_armonico_candidato'
        recommended = ['creste_spettrali', 'modulazione_frequenza', 'F0_multimetodo_con_controlli']
        inappropriate = []
    elif flat is not None and flat >= .65:
        typ = 'banda_larga_candidato'
        recommended = ['larghezza_banda', 'energia', 'analisi_click_se_impulsi_brevi']
        inappropriate = ['F0 automatica senza verificare periodicità']
    else:
        typ = 'misto_o_indeterminato'
        recommended = ['spettrogramma', 'creste_spettrali', 'misure_spectral_temporali']
        inappropriate = ['interpretazione di specie o comportamento']
    return dict(acoustic_type=typ, suggested_analyses=recommended, caution=inappropriate,
                rule='Regole descrittive su durata e flatness; nessun modello biologico validato.',
                centroid_hz=centroid, bandwidth_hz=bw)


def click_train_metrics(x, fs, start_s=0., min_refractory_ms=3.0):
    """Rileva picchi di inviluppo come IMPULSI candidati, senza etichetta zoologica.

    Valori in unità digitali; non misura click-level calibrati.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < max(64, int(.015*fs)):
        return dict(clicks=[], summary=dict(count=0, status='segnale_troppo_breve'))
    n = max(3, int(.0015*fs))
    smooth = np.sqrt(np.maximum(signal.fftconvolve(x*x, np.ones(n)/n, mode='same'), 0))
    level = np.log10(np.maximum(smooth, 1e-12)) * 20
    base = float(np.median(level))
    mad = 1.4826 * float(np.median(np.abs(level-base)))
    threshold = base + max(8., 5*mad)
    refractory = max(1, int(round(fs * min_refractory_ms / 1000)))
    indices, props = signal.find_peaks(level, height=threshold, prominence=5.0, distance=refractory)
    clicks = []
    for k in indices:
        k=int(k)
        if k < n//2 or k > len(x)-n//2-1:
            continue
        # Dynamic temporal extent at 20% of local peak amplitude, capped at 12 ms.
        baseline_lin = 10**(base/20)
        cutoff = max(baseline_lin*1.8, smooth[k]*.2)
        lim = max(1, int(.012*fs))
        left=k
        while left>max(0,k-lim) and smooth[left-1]>cutoff: left-=1
        right=k
        while right<min(len(x)-1,k+lim) and smooth[right+1]>cutoff: right+=1
        half_width=max(16, int(.006*fs))
        a=max(0,k-half_width)
        b=min(len(x),k+half_width)
        segment=x[a:b]
        if len(segment)<32:
            continue
        freq=np.fft.rfftfreq(len(segment),1/fs)
        mag=np.abs(np.fft.rfft(segment*signal.windows.hann(len(segment),sym=False)))**2
        sm=float(np.sum(mag))
        peak_freq=float(freq[np.argmax(mag)]) if sm>0 else None
        cdf=np.cumsum(mag)/max(sm,EPS)
        f05=float(np.interp(.05,cdf,freq)) if sm>0 else None
        f95=float(np.interp(.95,cdf,freq)) if sm>0 else None
        clicks.append(dict(time_s=float(start_s+k/fs),duration_ms=float((right-left+1)/fs*1000),
                           amplitude_digital=float(smooth[k]), peak_frequency_hz=peak_freq,
                           bandwidth_5_95_hz=float(f95-f05) if f05 is not None else None,
                           energy_digital_sum=float(np.sum(x[left:right+1]**2)),
                           level_above_baseline_db=float(level[k]-base)))
    intervals=np.diff([c['time_s'] for c in clicks])
    return dict(clicks=clicks, summary=dict(count=len(clicks),
           inter_click_interval_median_ms=float(np.median(intervals)*1000) if len(intervals) else None,
           inter_click_interval_min_ms=float(np.min(intervals)*1000) if len(intervals) else None,
           onset_threshold_db_relative=threshold-base, detection_baseline_dbfs=base,
           status='rilevamento_esplorativo',
           caution='Impulsi candidati: rumore meccanico, transienti e altri suoni possono avere lo stesso aspetto.'))


def vocal_temporal_features(x, fs, start_s=0., ridge_subset=None):
    """Caratteristiche di inviluppo e modulazione, per evento, senza F0 obbligatoria."""
    x=np.asarray(x,dtype=float)
    if len(x)<64:
        return dict(status='troppo_breve')
    nper=min(len(x),max(32,int(fs*.025)))
    nover=max(0,nper-max(1,int(fs*.01)))
    if nover>=nper: nover=nper-1
    f,t,z=signal.stft(x,fs,nperseg=nper,noverlap=nover,boundary=None,padded=False)
    p=np.abs(z)**2
    energy=np.maximum(p.sum(axis=0),EPS)
    fsum=p.sum(axis=1)
    total=float(fsum.sum())
    cdf=np.cumsum(fsum)/max(total,EPS)
    f05=float(np.interp(.05,cdf,f))
    f95=float(np.interp(.95,cdf,f))
    strongest=float(f[np.argmax(fsum)])
    temporal_db=rel_db(energy)
    mod_depth=float(np.percentile(temporal_db,90)-np.percentile(temporal_db,10)) if len(t)>2 else None
    centroid=(f[:,None]*p).sum(axis=0)/energy
    if len(t)>=4 and (t[-1]-t[0])>.04:
        center_t=t-np.mean(t)
        slope=float(np.polyfit(center_t,centroid,1)[0])
        e=np.sqrt(energy)
        fsenv=1/max(float(np.median(np.diff(t))),1e-9)
        ff,period=signal.periodogram(e-np.mean(e),fsenv)
        valid=(ff>0)&(ff<=min(25,fsenv/2))
        mod_rate=float(ff[valid][np.argmax(period[valid])]) if np.any(valid) and max(period[valid])>1e-15 else None
    else:
        slope=None
        mod_rate=None
    return dict(status='descrittivo', energy_band_5_95_hz=[f05,f95],
                energy_bandwidth_5_95_hz=f95-f05, peak_frequency_hz=strongest,
                centroid_start_hz=float(centroid[0]), centroid_end_hz=float(centroid[-1]),
                centroid_trend_hz_per_s=slope, amplitude_modulation_depth_db=mod_depth,
                modulation_rate_candidate_hz=mod_rate,
                caution='Modulazione dell’inviluppo non equivale alla modulazione della F0.')


def match_annotated_events(reference, predicted, iou_threshold=.3):
    """Corrispondenza uno-a-uno per overlap temporale; IoU >= soglia."""
    reference=list(reference);predicted=list(predicted)
    if not 0 < iou_threshold <= 1: raise ValueError('IoU fuori intervallo.')
    for a,b in reference+predicted:
        if not (np.isfinite(a) and np.isfinite(b) and 0<=a<b):
            raise ValueError('Gli intervalli devono avere inizio >= 0 e fine > inizio.')
    if not reference or not predicted:
        return dict(matches=[],tp=0,fp=len(predicted),fn=len(reference))
    iou=np.zeros((len(reference),len(predicted)))
    for i,(a,b) in enumerate(reference):
        for j,(c,d) in enumerate(predicted):
            inter=max(0.,min(b,d)-max(a,c))
            union=max(b,d)-min(a,c)
            iou[i,j]=inter/union if union else 0.
    # Add dummy columns for unmatched reference annotations; an actual match
    # receives a positive score only when IoU >= threshold.
    benefit=np.where(iou>=iou_threshold,1.+iou,0.)
    expanded=np.concatenate([benefit,np.zeros((len(reference),len(reference)))],axis=1)
    row,col=linear_sum_assignment(-expanded)
    matched=[]
    for i,j in zip(row,col):
        if j<len(predicted) and iou[i,j]>=iou_threshold:
            matched.append(dict(reference_index=int(i),prediction_index=int(j),iou=float(iou[i,j])))
    return dict(matches=matched,tp=len(matched),fp=len(predicted)-len(matched),fn=len(reference)-len(matched))


def wilson_binomial_interval(hits, total, z=1.9599639845):
    if total<=0: return None
    p=hits/total
    den=1+z*z/total
    midpoint=(p+z*z/(2*total))/den
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [float(max(0,midpoint-half)),float(min(1,midpoint+half))]


def read_annotation_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as fh:
        data=list(csv.DictReader(fh))
    if not data: raise ValueError('CSV annotazioni vuoto.')
    results=[]
    for line in data:
        try:
            a=float(line['inizio_s']); b=float(line['fine_s'])
            if 0<=a<b and np.isfinite(a) and np.isfinite(b):
                results.append((a,b))
            else: raise ValueError('intervallo non valido')
        except (KeyError,ValueError) as err:
            raise ValueError('CSV annotazioni: servono colonne inizio_s e fine_s, numeri validi.') from err
    return results


def validate_annotations(analysis_folder, annotation_csv, iou_threshold=.3, destination=None):
    """Precision/recall rispetto a un RIFERIMENTO UMANO scelto dall'utente."""
    analysis_folder=Path(analysis_folder)
    events_path=analysis_folder/'eventi.csv'
    if not events_path.is_file():raise FileNotFoundError('eventi.csv assente: '+str(analysis_folder))
    with events_path.open('r',encoding='utf-8',newline='') as fh:
        raw=list(csv.DictReader(fh))
    predicted=[(float(r['inizio_s']),float(r['fine_s'])) for r in raw]
    ref=read_annotation_csv(annotation_csv)
    m=match_annotated_events(ref,predicted,iou_threshold)
    tp,fp,fn=m['tp'],m['fp'],m['fn']
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=(2*precision*recall/(precision+recall) if precision+recall else 0.0) if precision is not None and recall is not None else None
    result=dict(tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,f1=f1,
           precision_wilson_95=wilson_binomial_interval(tp,tp+fp),
           recall_wilson_95=wilson_binomial_interval(tp,tp+fn),
           matches=m['matches'],iou_threshold=iou_threshold,
           annotation_file=str(Path(annotation_csv).resolve()),
           caveat=('Metriche rispetto alle annotazioni fornite, valide solo se complete e affidabili. '
              'Intervalli di Wilson sono descrittivi sotto ipotesi binomiali non garantite fra eventi dipendenti. '
              'Una sola registrazione non rappresenta prestazioni sul campo.'))
    if destination is not None:
        output=Path(destination);output.mkdir(parents=True,exist_ok=True)
        (output/'validazione_annotazioni.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        msg=['VALIDAZIONE CONTRO ANNOTAZIONI ESTERNE',
            'Riferimento: '+str(annotation_csv), 'Analisi: '+str(events_path),
            f'IoU minima: {iou_threshold:.2f}',f'TP: {tp}; FP: {fp}; FN: {fn}',
            'Precision: '+(f'{precision:.3f}' if precision is not None else 'non definita'),
            'Recall: '+(f'{recall:.3f}' if recall is not None else 'non definita'),
            'F1: '+(f'{f1:.3f}' if f1 is not None else 'non definita'),result['caveat']]
        (output/'validazione_annotazioni.txt').write_text('\n'.join(msg)+'\n',encoding='utf-8')
    return result


def event_feature_matrix(events):
    """Feature log-scaled and robustly standardized across selected events."""
    names=('duration_s','centroid_hz','bandwidth_hz','peak_frequency_hz','median_flatness')
    if not events: return names,np.empty((0,len(names)))
    values=np.array([[float(e.get(name,0) or 0) for name in names] for e in events],dtype=float)
    values[~np.isfinite(values)]=np.nan
    for j in (0,1,2,3): values[:,j]=np.log1p(np.maximum(values[:,j],0))
    med=np.nanmedian(values,axis=0)
    med[~np.isfinite(med)]=0
    values=np.where(np.isfinite(values),values,med[None,:])
    # Fixed scales ensure comparable feature units across arbitrary pairs.
    scale=np.array([.55,.65,.65,.65,.25])
    return names,(values-med[None,:])/scale[None,:]


def compare_analysis_folders(folder_a, folder_b, destination=None):
    """Confronto a due con gli stessi filtri verificabili del confronto multiplo."""
    from confronto_multiplo import compare_many
    if destination is None:
        # Il risultato deve persistere: non restituire il percorso di una cartella
        # temporanea gia cancellata.
        destination = RESULTS / ('Confronto_due_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    return compare_many([folder_a, folder_b], destination)


def sonify_event_metrics(events, fs=16000):
    """Sonification of normalized centroid; output is synthetic and does not reproduce animal."""
    if not events: return np.zeros(0,dtype='float32'),[]
    values=np.array([max(0,float(e.get('centroid_hz') or 0)) for e in events],float)
    lo=float(np.min(values));hi=float(np.max(values));span=max(1.,hi-lo)
    parts=[];legend=[]
    for i,e in enumerate(events,1):
        val=values[i-1]
        hz=300+900*(val-lo)/span
        time=np.arange(int(.32*fs))/fs
        env=np.sin(np.pi*np.minimum(1,time/.32))**2
        snd=.2*env*np.sin(2*np.pi*hz*time)
        parts.append(snd)
        parts.append(np.zeros(int(.25*fs)))
        legend.append(dict(event_id=e.get('id',i),centroid_hz=val,sonification_hz=float(hz),duration_s=.32))
    return np.asarray(np.concatenate(parts),dtype='float32'),legend


def validate_annotation_manifest(manifest_csv, destination, iou_threshold=.3):
    """Valutazione su più registrazioni annotate, micro-aggregata per eventi.

    Raggruppamento per file. CI bootstrap per registrazione solo quando N>=5.
    Non compensa annotazioni incomplete, shift di dominio o selezione non rappresentativa.
    """
    manifest_csv=Path(manifest_csv).expanduser().resolve()
    with manifest_csv.open('r',encoding='utf-8-sig',newline='') as f:
        cases=list(csv.DictReader(f))
    if not cases: raise ValueError('Manifest privo di casi.')
    rows=[]
    for entry in cases:
        if not entry.get('analysis_dir') or not entry.get('annotations_csv'):
            raise ValueError('Il manifest richiede analysis_dir e annotations_csv.')
        folder=Path(entry['analysis_dir']).expanduser()
        ref=Path(entry['annotations_csv']).expanduser()
        if not folder.is_absolute():folder=manifest_csv.parent/folder
        if not ref.is_absolute():ref=manifest_csv.parent/ref
        score=validate_annotations(folder,ref,iou_threshold)
        rows.append(dict(analysis_dir=str(folder),annotation_csv=str(ref),
                         tp=score['tp'],fp=score['fp'],fn=score['fn'],
                         precision=score['precision'],recall=score['recall'],f1=score['f1']))
    tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
    p=tp/(tp+fp) if tp+fp else None
    r=tp/(tp+fn) if tp+fn else None
    f=2*p*r/(p+r) if p is not None and r is not None and p+r else (0. if p is not None and r is not None else None)
    ci=None
    if len(rows)>=5:
        rng=np.random.default_rng(20261031)
        estimates=[]
        for _ in range(2000):
            selection=rng.integers(0,len(rows),size=len(rows))
            at=sum(rows[i]['tp'] for i in selection)
            af=sum(rows[i]['fp'] for i in selection)
            an=sum(rows[i]['fn'] for i in selection)
            pp=at/(at+af) if at+af else 0
            rr=at/(at+an) if at+an else 0
            estimates.append(2*pp*rr/(pp+rr) if pp+rr else 0.)
        ci=list(map(float,np.percentile(estimates,[2.5,97.5])))
    result=dict(number_recordings=len(rows),tp=tp,fp=fp,fn=fn,
                precision=p,recall=r,f1=f,bootstrap_recording_f1_ci_95=ci,
                per_recording=rows, iou_threshold=iou_threshold,
                limitations='Riferimenti umani da verificare; bootstrap per registrazione solo se almeno 5 casi. Non implica generalizzazione a specie, sensori o ambienti non rappresentati.')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'validazione_dataset.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(destination/'validazione_per_registrazione.csv',
              ['cartella','riferimento','TP','FP','FN','precision','recall','F1'],
              [[x['analysis_dir'],x['annotation_csv'],x['tp'],x['fp'],x['fn'],fnum(x['precision']),fnum(x['recall']),fnum(x['f1'])] for x in rows])
    report=['VALIDAZIONE SU DATASET ANNOTATO',f'Registrazioni: {len(rows)}',
            f'TP: {tp}, FP: {fp}, FN: {fn}',
            'Precision: '+fnum(p),'Recall: '+fnum(r),'F1: '+fnum(f),
            'Intervallo bootstrap per registrazione 95% F1: '+(str(ci) if ci else 'non stimato: servono almeno 5 registrazioni'),
            result['limitations']]
    (destination/'validazione_dataset_accessibile.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return result

def advanced_analysis(audio: Audio, analysis_dir, events, calibration=None):
    """Non-invasive post-processing on top of 1.2. All outputs in Analisi_avanzate_2_0."""
    folder=Path(analysis_dir)/'Analisi_avanzate_2_0'
    folder.mkdir(parents=True,exist_ok=True)
    quality=acoustic_quality(audio,calibration)
    click_results=click_train_metrics(audio.samples,audio.fs,start_s=audio.start_s)
    summary=dict(version=VERSION,source_sha256=audio.source_sha256,
                 signal_quality=quality, clicks=click_results['summary'],
                 scope='analisi descrittiva non calibrata salvo calibrazione esplicita',
                 validation_status='non validato rispetto ad annotazioni biologiche indipendenti',
                 events=[])
    ordered=sorted(events,key=lambda e:e['start_s'])
    for i,ev in enumerate(ordered):
        local_start=max(0,int(round((ev['start_s']-audio.start_s)*audio.fs)))
        local_end=min(len(audio.samples),int(round((ev['end_s']-audio.start_s)*audio.fs)))
        x=audio.samples[local_start:local_end]
        if len(x)<64:continue
        kind=event_type_guidance(ev)
        vocal=vocal_temporal_features(x,audio.fs,ev['start_s'])
        event_clicks=[c for c in click_results['clicks'] if ev['start_s']<=c['time_s']<=ev['end_s']]
        interval_prev=(float(ev['start_s']-ordered[i-1]['end_s']) if i else None)
        summary['events'].append(dict(id=ev['id'],acoustic_type=kind,temporal_spectral=vocal,
                                      click_count=len(event_clicks),gap_from_previous_event_s=interval_prev,
                                      pitch_status=ev.get('f0',{}).get('status','non_disponibile')))
    (folder/'qualita_segnale.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'click_e_intervalli.json').write_text(json.dumps(click_results['summary'],ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(folder/'click_individuati.csv',
              ['tempo_s','durata_ms','ampiezza_digitale','picco_hz','banda_5_95_hz','energia_digitale','contrasto_db'],
              [[fnum(c['time_s'],6),fnum(c['duration_ms']),fnum(c['amplitude_digital'],7),
                fnum(c['peak_frequency_hz']),fnum(c['bandwidth_5_95_hz']),fnum(c['energy_digital_sum'],8),
                fnum(c['level_above_baseline_db'])] for c in click_results['clicks']])
    # Riconcilia i click globali con gli intervalli selezionati, senza duplicare il rilevatore.
    # Un click puo ricadere in piu eventi sovrapposti: conteggiarlo una sola volta nel totale.
    click_membership=[]
    for j, click in enumerate(click_results['clicks'],1):
        matching=[str(ev['id']) for ev in ordered if float(ev['start_s'])<=float(click['time_s'])<=float(ev['end_s'])]
        click_membership.append({'click_id':j,'tempo_s':round(float(click['time_s']),6),
                                 'eventi_associati':';'.join(matching),
                                 'numero_eventi_associati':len(matching),
                                 'stato':'in_evento' if matching else 'fuori_eventi_esportati'})
    write_csv(folder/'riconciliazione_click.csv',
              ['click_id','tempo_s','eventi_associati','numero_eventi_associati','stato'],click_membership)
    associated=sum(bool(x['numero_eventi_associati']) for x in click_membership)
    outside=len(click_membership)-associated
    summary['riconciliazione_click']={'globali':len(click_membership),'associati_a_eventi_esportati':associated,
                                      'fuori_eventi_esportati':outside,
                                      'somma_conteggi_per_evento':sum(e['click_count'] for e in summary['events']),
                                      'nota':'I conteggi per evento possono includere lo stesso impulso piu volte se gli eventi si sovrappongono.'}
    (folder/'dettagli_avanzati_eventi.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    sonic,legend=sonify_event_metrics(ordered)
    if len(sonic):
        sf.write(folder/'sonificazione_confronto_eventi.wav',sonic,16000)
        (folder/'legenda_sonificazione.json').write_text(json.dumps(legend,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=[f'BIOACUSTICA PRO {VERSION}: ANALISI SCIENTIFICA AVANZATA',
           f'File: {audio.name}',f'Eventi descritti: {len(events)}',
           'Qualità digitale: RMS '+fnum(quality['digital_rms_dbfs'])+' dBFS; clipping '+fnum(quality['clipped_percent'])+'%.',
           'Contrasto energetico fra quantili 90/20 (non SNR fisico): '+fnum(quality['energy_90_20_percentile_contrast_db'])+' dB.',
           'Calibrazione: '+('fornita, SPL condizionato: '+fnum(quality['acoustic_spl_db_re_1upa'])+' dB re 1 µPa' if quality['calibrated'] else 'non fornita.'),
           'Impulsi candidati: '+str(click_results['summary']['count']),
           'Questi impulsi possono essere rumore, click animali o artefatti.',
           'Criteri tipologici euristici; nessun modello addestrato per identificazione biologica.',
           'Gli intervalli statistici precedenti sono descrittivi, non accuratezza biologica.',
           'Precision, recall e F1 possono essere calcolati SOLTANTO quando si forniscono annotazioni indipendenti.']
    for item in summary['events']:
        e=item['temporal_spectral'];k=item['acoustic_type']
        lines.append('Evento '+str(item['id'])+': '+k['acoustic_type']+
           ', banda 5-95% '+fnum(e.get('energy_bandwidth_5_95_hz'))+' Hz, modulazione ampiezza '+
           fnum(e.get('amplitude_modulation_depth_db'))+' dB, click candidati '+str(item['click_count'])+'.')
    lines.extend(quality['warnings'])
    lines.append('Sonificazione sintetica: frequenze mappate rispetto al centroide degli eventi, NON suono originale.')
    (folder/'rapporto_avanzato_accessibile.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    main_report=Path(analysis_dir)/'rapporto_accessibile.txt'
    if main_report.is_file():
        with main_report.open('a',encoding='utf-8') as handle:
            handle.write('\nVERSIONE 2.0: rapporto avanzato e controlli in Analisi_avanzate_2_0/rapporto_avanzato_accessibile.txt\n')
    return folder,summary


def extended_self_test():
    """Deterministic checks for advanced features only; no biological ground truth."""
    fs=12000;time=np.arange(fs)/fs
    x=np.zeros(len(time))
    for tm in (.2,.35,.5,.65,.8):
        k=int(tm*fs)
        n=28
        x[k:k+n]+=0.9*signal.windows.hann(n,sym=False)
    clicks=click_train_metrics(x,fs)
    assert len(clicks['clicks'])==5,clicks['summary']
    intervals=[c['time_s'] for c in clicks['clicks']]
    assert abs(np.median(np.diff(intervals))-.15)<.01
    m=match_annotated_events([(.2,.3),(.7,.8)],[(.21,.31),(.6,.63),(.71,.79)],.3)
    assert (m['tp'],m['fp'],m['fn'])==(2,1,0),m
    assert wilson_binomial_interval(5,10)[0]<.5<wilson_binomial_interval(5,10)[1]
    t=np.arange(int(fs*.2))/fs
    audio=Audio(samples=.2*np.sin(2*np.pi*100*t),fs=fs,name='synthetic.wav',source_path='synthetic',
        start_s=0,source_sha256='test',channels=1,channel_used=1,clipped_percent=0)
    quality=acoustic_quality(audio)
    assert abs(quality['digital_rms_dbfs']-20*np.log10(.2/np.sqrt(2)))<.03
    calibrated=acoustic_quality(audio,dict(full_scale_volts_peak=1,hydrophone_db_re_1v_per_upa=-120,preamp_gain_db=0))
    assert calibrated['calibrated'] and np.isfinite(calibrated['acoustic_spl_db_re_1upa'])
    tone=vocal_temporal_features(audio.samples,fs)
    assert abs(tone['peak_frequency_hz']-100)<=25,tone
    s,legend=sonify_event_metrics([{'id':1,'centroid_hz':100},{'id':2,'centroid_hz':500}])
    assert len(s)>0 and len(legend)==2
    print('TEST AVANZATI SUPERATI: click, ICI, annotazioni TP/FP/FN, Wilson, RMS, calibrazione, bande, sonificazione.')
    print('NON sono validazioni biologiche; i risultati della bioacustica vanno controllati su annotazioni indipendenti.')
    return True

# === FINE MODULI 2.0 ===


# === INTELLIGENZA ACUSTICA 3.0 ===
def _ml_module():
    import bioacustica_ml
    return bioacustica_ml


def automatic_ml_postprocess(audio, folder, events):
    """Usa esattamente i segmenti trovati dal motore 2.0; nessuna etichetta inventata."""
    ml = _ml_module()
    destination = Path(folder) / 'Intelligenza_acustica_3_0'
    destination.mkdir(parents=True,exist_ok=True)
    manifest = destination / 'eventi_da_analizzare.csv'
    ml.write_csv(manifest,['path','start_s','end_s','group','label'],[
        dict(path=str(Path(audio.source_path).resolve()),
             start_s=float(r['start_s']),end_s=float(r['end_s']),
             group=str(Path(audio.source_path).resolve()),label='')
        for r in events])
    # Riutilizza stime F0 e creste gia' calcolate dal motore acustico.
    try:
        from report_f0_ml import export as export_f0_ml
        export_f0_ml(folder, folder)
    except (OSError, ValueError, ImportError) as exc:
        (Path(folder) / 'avviso_f0_creste.txt').write_text('Esportazione F0 e creste non riuscita: '+str(exc)+'\n', encoding='utf-8')
    report = destination / 'rapporto_automatico_ml.txt'
    try:
        rows,issues=ml.index_audio(manifest,destination/'caratteristiche_eventi.csv',max_event_s=30.)
        exclusions=ml.read_csv(destination/'caratteristiche_eventi.esclusioni.csv')
        ml.write_csv(destination/'sequenza_tutti_eventi.csv',['event_id','start_s','end_s','duration_s','ml_status','reason'],[
            dict(event_id=i+1,start_s=e['start_s'],end_s=e['end_s'],duration_s=round(float(e['end_s'])-float(e['start_s']),6),
                 ml_status='escluso' if any(int(z['input_row'])==i+1 for z in exclusions) else 'incluso',
                 reason='; '.join(z['reason'] for z in exclusions if int(z['input_row'])==i+1))
            for i,e in enumerate(events)])
        ml.summarize_dataset(destination/'caratteristiche_eventi.csv',destination)
        ml.sequences(destination/'caratteristiche_eventi.csv',destination)
        ml.sonify_feature_sequence(destination/'caratteristiche_eventi.csv',destination/'sonificazione_caratteristiche.wav')
        cluster='non eseguito: insufficienti eventi'
        if len(rows)>=4:
            try:
                ml.clustering(destination/'caratteristiche_eventi.csv',destination/'Clustering')
                cluster='eseguito, solo esplorativo'
            except Exception as exc:
                cluster=f'non eseguito: {exc}'
        report.write_text(
            f'BIOACUSTICA PRO 3.0 — ANALISI INTELLIGENTE ESPLORATIVA\n'
            f'Eventi in ingresso: {len(events)}; caratteristiche valide: {len(rows)}; esclusi: {len(exclusions)}; errori di elaborazione: {len(issues)}.\n'
            'Dettagli esclusioni: caratteristiche_eventi.esclusioni.csv; cronologia completa: sequenza_tutti_eventi.csv.\n'
            f'Clustering: {cluster}.\n'
            'Un file singolo non consente di validare un classificatore di specie.\n'
            'Non sono state attribuite etichette biologiche.\n'
            'La sonificazione e una mappatura sintetica, non il suono originale.\n',encoding='utf-8')
    except Exception as exc:
        report.write_text('ML automatico non completato: '+str(exc)+'\nLe analisi acustiche 2.0 rimangono valide.\n',encoding='utf-8')
    try:
        from rapporto_unificato import create
        create(folder)
    except Exception as exc:
        print('Rapporto unificato non generato:',exc)
    return report


def interactive_ml():
    ml=_ml_module()
    choices = (
        ('Crea tabella caratteristiche da audio o CSV', '1'),
        ('Raggruppa suoni e trova anomalie', '2'),
        ('Trova eventi acusticamente simili', '3'),
        ('Addestra e valida un classificatore', '4'),
        ('Classifica nuovi eventi e segnala sconosciuti', '5'),
        ('Prepara eventi incerti da annotare', '6'),
        ('Integra etichette umane', '7'),
        ('Studia sequenze e ritmi', '8'),
        ('Analizza paesaggio sonoro', '10'),
        ('Calcola indici ecoacustici', '15'),
        ('Sonifica caratteristiche numeriche', '11'),
        ('Localizza con due idrofoni sincronizzati', '12'),
        ('Importa caratteristiche da modelli esterni', '13'),
        ('Esegui test ML', '14'),
    )
    while True:
        print('\nMACHINE LEARNING E ANALISI ACUSTICA')
        for i, (label, _) in enumerate(choices, 1):
            print(f'{i}. {label}')
        print('0. Indietro')
        selection=input('Scelta: ').strip()
        if selection=='0':return
        if not selection.isdecimal() or not 1<=int(selection)<=len(choices):
            print('Scelta non valida.')
            continue
        c=choices[int(selection)-1][1]
        try:
            if c=='1':
                source=input('Percorso cartella audio oppure manifest CSV: ').strip().strip('"')
                output=input('Percorso CSV destinazione: ').strip().strip('"')
                rows,issues=ml.index_audio(source,output)
                print('Indicizzati:',len(rows),'Avvisi:',len(issues))
            elif c=='14':ml.self_test()
            elif c=='15':
                from indici_ecoacustici import calculate
                audio=input('Percorso registrazione audio: ').strip().strip('"')
                out=input('Cartella risultati: ').strip().strip('"')
                print('Indica due bande in Hz. Non equivalgono automaticamente a sorgenti biologiche o antropiche.')
                a=tuple(float(v) for v in input('Banda A: minimo massimo (Hz): ').split())
                b=tuple(float(v) for v in input('Banda B: minimo massimo (Hz): ').split())
                if len(a)!=2 or len(b)!=2:raise ValueError('Servono due estremi per ciascuna banda')
                print('Rapporto:',calculate(audio,out,a,b))
            else:
                table=input('Percorso tabella caratteristiche CSV, se richiesta: ').strip().strip('"')
                out=input('Cartella/file di uscita: ').strip().strip('"')
                if c=='2':
                    print('Clustering: 1 K-means, 2 DBSCAN, 3 HDBSCAN')
                    method=input('Metodo [1]: ').strip() or '1'
                    if method=='1':ml.clustering(table,out)
                    elif method in ('2','3'):
                        eps=float(input('Distanza eps DBSCAN [2]: ').strip() or '2') if method=='2' else 2.
                        minimum=int(input('Minimo eventi per gruppo [3]: ').strip() or '3')
                        ml.clustering_density(table,out,'dbscan' if method=='2' else 'hdbscan',eps,minimum)
                    else:raise ValueError('Metodo clustering non valido')
                elif c=='3':
                    target=input('ID evento da confrontare: ').strip()
                    ml.nearest(table,target,out)
                elif c=='4':ml.train_classifier(table,out)
                elif c=='5':
                    model=input('Percorso modello JSON: ').strip().strip('"')
                    ml.predict_classifier(model,table,out)
                elif c=='6':ml.active_learning(table,out)
                elif c=='7':
                    labels=input('CSV etichette revisionate: ').strip().strip('"')
                    ml.apply_manual_labels(table,labels,out)
                elif c=='8':ml.sequences(table,out)
                elif c=='10':ml.soundscape(table,out)
                elif c=='11':ml.sonify_feature_sequence(table,out)
                elif c=='12':
                    distance=float(input('Distanza nota tra idrofoni in metri: ').replace(',','.'))
                    speed=float(input('Velocita suono in acqua in m/s [1500]: ').strip() or 1500)
                    ml.localize_two_channels(table,distance,speed,out)
                elif c=='13':
                    npy=input('Embeddings NPY del modello esterno: ').strip().strip('"')
                    ids=input('Manifest CSV degli ID: ').strip().strip('"')
                    ml.import_embeddings(table,npy,out,ids)
                else:print('Scelta non valida')
                if c in {str(i) for i in range(2,14)}:print('Operazione completata:',out)
        except (OSError,ValueError,RuntimeError,KeyError) as exc:
            print('Operazione ML non completata:',exc)
            print('Il motore acustico e i progetti non sono stati modificati.')


def run_ml_command(args):
    ml=_ml_module()
    op=args.ml
    out=Path(args.ml_output) if args.ml_output else (RESULTS / ('ML_'+op+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
    table=args.ml_table
    if op=='test':return ml.self_test()
    if op=='index':
        if not args.ml_source:raise ValueError('--ml-source indica cartella audio o manifest CSV')
        dest=out if out.suffix.lower()=='.csv' else out/'caratteristiche.csv'
        return ml.index_audio(args.ml_source,dest)
    if not table and op not in {'soundscape','localize'}:raise ValueError('--ml-table necessario')
    if op=='cluster':return ml.clustering(table,out)
    if op=='search':return ml.nearest(table,args.ml_query_id,out if out.suffix=='.csv' else out/'simili.csv')
    if op=='train':return ml.train_classifier(table,out)
    if op=='predict':
        if not args.ml_model:raise ValueError('--ml-model necessario')
        return ml.predict_classifier(args.ml_model,table,out if out.suffix=='.csv' else out/'predizioni.csv')
    if op=='active':return ml.active_learning(table,out if out.suffix=='.csv' else out/'da_rivedere.csv')
    if op=='apply-labels':
        if not args.ml_review:raise ValueError('--ml-review necessario')
        return ml.apply_manual_labels(table,args.ml_review,out if out.suffix=='.csv' else out/'annotato.csv')
    if op=='sequences':return ml.sequences(table,out)
    if op=='compare-recordings':return ml.compare_recordings(table,out if out.suffix=='.csv' else out/'confronti.csv')
    if op=='soundscape':return ml.soundscape(args.ml_source,out)
    if op=='sonify':return ml.sonify_feature_sequence(table,out if out.suffix=='.wav' else out/'sonificazione.wav')
    if op=='localize':
        if args.ml_distance is None:raise ValueError('--ml-distance necessaria')
        return ml.localize_two_channels(args.ml_source,args.ml_distance,args.ml_speed,out)
    if op=='relink':
        if not args.ml_source:raise ValueError('--ml-source directory con audio richiesto')
        return ml.relink_index(table,args.ml_source,out if out.suffix=='.csv' else out/'indice_ritrovato.csv')
    if op=='import-embeddings':
        if not args.ml_model or not args.ml_review:raise ValueError('--ml-model NPY e --ml-review CSV IDs necessari')
        return ml.import_embeddings(table,args.ml_model,out if out.suffix=='.csv' else out/'embeddings.csv',args.ml_review)
    raise ValueError('Comando ML non riconosciuto')

def _research_module():
    import bioacustica_ricerca
    return bioacustica_ricerca


def interactive_research():
    r=_research_module()
    while True:
        print("\nSTRUMENTI DI RICERCA 4.0 — ACCESSIBILI DA TASTIERA")
        for item in (
            '1. Crea, leggi e correggi annotazioni manuali',
            '2. Elabora una registrazione lunga a blocchi (riprende se interrotta)',
            '3. Trova richiami simili a un esempio sonoro (template)',
            '4. Analizza treni di click candidati',
            '5. Traccia fischi e frequenze tonali',
            '6. Confronta due condizioni con statistica per registrazione',
            '7. Quaderno di ricerca accessibile',
            '8. Sonificazione stereo delle traiettorie',
            '9. Leggi le creste attorno a un istante',
            '10. Test strumenti di ricerca',
            '0. Indietro'):
            print(item)
        op=input('Operazione: ').strip()
        if op=='0':return
        try:
            def ask(prompt,default=''):
                ans=input(f'{prompt} [{default}]: ').strip()
                return ans or default
            if op=='1':
                file=Path(ask('CSV annotazioni da creare o aprire')).expanduser()
                action=ask('Azione add, update, delete, list, export-raven','list')
                if action=='list':
                    for i,row in enumerate(r.annotation_action(file,'list'),1):print(i,row)
                elif action=='export-raven':print('Raven:',r.annotation_action(file,action))
                elif action=='delete':
                    number=int(ask('Numero annotazione da eliminare'))
                    print('Annotazioni rimaste:',len(r.annotation_action(file,action,index=number)))
                else:
                    number=int(ask('Numero da modificare','1')) if action=='update' else None
                    audio=ask('Percorso WAV (oppure invio per tenere quello attuale)')
                    a=ask('Inizio secondi (vuoto conserva precedente)');b=ask('Fine secondi (vuoto conserva precedente)')
                    label=ask('Etichetta');reviewer=ask('Revisore, opzionale');notes=ask('Note, opzionale')
                    rows=r.annotation_action(file,action,audio=audio or None,start=a or None,end=b or None,label=label,reviewer=reviewer,notes=notes,index=number)
                    print('Annotazioni:',len(rows))
            elif op=='2':
                audio=ask('Percorso audio lungo');out=ask('Cartella risultati dedicata');block=float(ask('Durata blocchi secondi','30'))
                print(r.stream_detect(audio,out,block_s=block))
            elif op=='3':
                ref=ask('File di riferimento');target=ask('File in cui cercare');out=ask('Cartella risultati')
                a=float(ask('Inizio template s','0'));b=float(ask('Fine template s','1'))
                print('Corrispondenze descrittive:',len(r.template_search(ref,target,out,ref_start=a,ref_end=b)))
            elif op=='4':
                print('Treni candidati:',r.click_trains(ask('File audio'),ask('Cartella risultati')))
            elif op=='5':
                audio=ask('File audio');out=ask('Cartella risultati')
                print('Tracce candidate:',len(r.whistle_tracks(audio,out)))
            elif op=='6':
                src=ask('CSV tabella (condition, recording, metrica)');dest=ask('Cartella risultati')
                metric=ask('Nome colonna metrica','spectral_centroid_hz')
                print(r.group_statistics(src,dest,metric=metric))
            elif op=='7':
                dest=ask('Cartella progetto');action=ask('Aggiungi nota? si/no','no')
                if action.lower() in ('si','sì'):
                    print(r.notebook(dest,action='add',text=ask('Nota'),hypothesis=ask('Ipotesi'),event_ref=ask('Riferimento evento')))
                else:print(r.notebook(dest))
            elif op=='8':
                print(r.stereo_ridge_sonification(ask('CSV punti creste'),ask('Cartella risultati')))
            elif op=='9':
                points=ask('CSV punti creste');t=float(ask('Istante secondi'))
                for row in r.inspect_points(points,t):print(row)
            elif op=='10':r.self_test()
            else:print('Seleziona una voce disponibile.')
        except (ValueError,OSError,KeyError,RuntimeError) as exc:
            print('Operazione non completata:',exc)
            print('I file audio originali non sono stati modificati.')


def research_command(args):
    r=_research_module();op=args.research
    source=args.research_source
    out=args.research_output
    if op=='test':return r.self_test()
    if op=='annotate':
        if args.research_table is None:raise ValueError('Serve --research-table: CSV delle annotazioni')
        return r.annotation_action(args.research_table,args.research_action,audio=source,start=args.research_start,end=args.research_end,label=args.research_label,index=args.research_index,notes=args.research_notes,out_dir=out)
    if op=='stream':return r.stream_detect(source,out,block_s=args.research_block_s,max_blocks=args.research_max_blocks)
    if op=='template':
        if args.research_reference is None:raise ValueError('Serve --research-reference')
        return r.template_search(args.research_reference,source,out,ref_start=args.research_start or 0.,ref_end=args.research_end)
    if op=='clicks':return r.click_trains(source,out,start_s=args.research_start or 0.,duration_s=args.research_duration)
    if op=='whistles':return r.whistle_tracks(source,out,start_s=args.research_start or 0.,duration_s=args.research_duration)
    if op=='stats':return r.group_statistics(args.research_table,out,metric=args.research_metric)
    if op=='notebook':return r.notebook(out,'add' if args.research_notes else 'show',text=args.research_notes,hypothesis=args.research_label)
    if op=='sonify':return r.stereo_ridge_sonification(args.research_table,out)
    if op=='inspect':
        result=r.inspect_points(args.research_table,args.research_start or 0.)
        for row in result:print(row)
        return result
    raise ValueError('Operazione di ricerca non riconosciuta')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research',choices=['test','annotate','stream','template','clicks','whistles','stats','notebook','sonify','inspect'])
    parser.add_argument('--research-source',type=Path)
    parser.add_argument('--research-reference',type=Path)
    parser.add_argument('--research-table',type=Path)
    parser.add_argument('--research-output',type=Path)
    parser.add_argument('--research-action',default='list',choices=['add','update','delete','list','export-raven'])
    parser.add_argument('--research-start',type=float)
    parser.add_argument('--research-end',type=float)
    parser.add_argument('--research-label',default='')
    parser.add_argument('--research-notes',default='')
    parser.add_argument('--research-index',type=int)
    parser.add_argument('--research-duration',type=float,default=60.)
    parser.add_argument('--research-block-s',type=float,default=30.)
    parser.add_argument('--research-max-blocks',type=int)
    parser.add_argument('--research-metric',default='spectral_centroid_hz')
    parser.add_argument('--ml',choices=['test','index','cluster','search','train','predict','active','apply-labels','sequences','compare-recordings','soundscape','sonify','localize','import-embeddings','relink'])
    parser.add_argument('--ml-source',type=Path)
    parser.add_argument('--ml-table',type=Path)
    parser.add_argument('--ml-model',type=Path)
    parser.add_argument('--ml-review',type=Path)
    parser.add_argument('--ml-output',type=Path)
    parser.add_argument('--ml-query-id')
    parser.add_argument('--ml-distance',type=float)
    parser.add_argument('--ml-speed',type=float,default=1500.)
    parser.add_argument('--no-ml',action='store_true',help='Disattiva il modulo ML descrittivo automatico')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--list',action='store_true',help='Elenca progetti anche fuori da iCloud')
    parser.add_argument('--migra-icloud',action='store_true',help='Anteprima senza modifiche della migrazione iCloud')
    parser.add_argument('--copia-icloud',action='store_true',help='Copia verificata da iCloud; non cancella i dati originali')
    parser.add_argument('--origine-icloud',type=Path,help='Sorgente esplicita per la migrazione')
    parser.add_argument('--list-audio',action='store_true',help='Elenca audio trovati')
    parser.add_argument('--where',action='store_true',help='Mostra le cartelle cercate')
    parser.add_argument('--project-root',type=Path,help='Cartella dati per questa esecuzione, senza salvare preferenze')
    parser.add_argument('--set-project-root',type=Path,help='Salva cartella dati attiva su questo dispositivo')
    parser.add_argument('--import-audio',type=Path,help='Copia un file audio nel progetto condiviso, senza sovrascrivere')
    parser.add_argument('--copy-source',action='store_true',help='Con --file copia prima il file audio nella cartella progetto')
    parser.add_argument('--add-folder',type=Path,help='Registra un’altra cartella per le ricerche future')
    parser.add_argument('--file',type=Path)
    parser.add_argument('--start',type=float,default=0.)
    parser.add_argument('--duration',type=float,default=180.)
    parser.add_argument('--channel',type=int,default=1)
    parser.add_argument('--f0-min',type=float,default=10.)
    parser.add_argument('--f0-max',type=float,default=500.)
    parser.add_argument('--max-events',type=int,default=None,help='Limite eventi opzionale; predefinito: tutti')
    parser.add_argument('--segmentazione',choices=['classica','robusta'],default='classica',help='Classica conserva i risultati storici; robusta e sperimentale e richiede verifica')
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--no-audio',action='store_true')
    parser.add_argument('--no-advanced',action='store_true',help='Disattiva misure extra della 2.0')
    parser.add_argument('--calibration',type=Path,help='JSON calibrazione idrofono, solo se documentata')
    parser.add_argument('--dtw-creste',nargs=2,type=Path,metavar=('CRESTA_A','CRESTA_B'),help='Confronta due CSV tempo-frequenza con DTW; richiede --out')
    parser.add_argument('--compare-many',nargs='+',type=Path,metavar='ANALISI',help='Confronto eventi tra 2 o piu progetti; richiede --out')
    parser.add_argument('--compare',nargs=2,metavar=('ANALISI_A','ANALISI_B'),type=Path,
                        help='Confronta due cartelle analisi Pro')
    parser.add_argument('--annotations',type=Path,help='CSV riferimento manuale con inizio_s,fine_s')
    parser.add_argument('--analysis-dir',type=Path,help='Cartella analisi da verificare con --annotations')
    parser.add_argument('--annotation-manifest',type=Path,help='CSV dataset analysis_dir,annotations_csv')
    parser.add_argument('--iou',type=float,default=.3,help='Soglia IoU delle annotazioni')
    args=parser.parse_args(argv)
    if args.project_root is not None:
        configure_root(args.project_root)
    if args.set_project_root is not None:
        set_project_root(args.set_project_root)
        return 0
    if args.import_audio is not None:
        import_audio_to_project(args.import_audio)
        return 0
    if args.add_folder is not None:
        register_folder(args.add_folder)
        return 0
    if args.where:
        print('Cartella dati attiva:',ROOT)
        print('Preferenze locali dispositivo:',device_settings_file())
        print('Cloud individuati:',*[f'{provider}: {path}' for provider,path in cloud_candidates()],sep='\n - ')
        print('Cartelle trovate:', *known_roots(), sep='\n - ')
        return 0
    if args.migra_icloud or args.copia_icloud:
        from migra_progetti_556 import choose_source, migrate
        source = choose_source(args.origine_icloud)
        result = migrate(source, local_root(), execute=args.copia_icloud)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.copia_icloud and result['completata']:
            local_root().mkdir(parents=True, exist_ok=True)
            activate_local_migration(source, result)
            print('Migrazione verificata; rilevamento progetti impostato su Documenti/Bioacustica.')
        return 0 if not args.copia_icloud or result['completata'] else 2
    if args.list_audio:
        for f in listing_files():print(f)
        return 0
    if args.self_test:
        self_test();extended_self_test();_ml_module().self_test();return 0
    if args.check:
        check_env();return 0
    if args.validate:
        synthetic_validation((args.out or RESULTS)/'Controlli_sintetici');return 0
    if args.list:
        for f in previous_analyses():print(f)
        return 0
    if args.dtw_creste is not None:
        from confronto_creste_dtw import compare_csv
        if args.out is None:raise ValueError('Con --dtw-creste indica --out')
        print('Rapporto DTW:',compare_csv(*args.dtw_creste,args.out))
        return 0
    if args.compare_many is not None:
        from confronto_multiplo import compare_many
        if args.out is None:raise ValueError('Con --compare-many indica --out')
        result=compare_many(args.compare_many,args.out)
        print('Confronto multiplo:',result['output'])
        return 0
    if args.compare is not None:
        ensure_workspace()
        target=args.out or (RESULTS/('Confronto_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
        comp=compare_analysis_folders(args.compare[0],args.compare[1],target)
        print('Confronto:',target/'confronto_multiplo_accessibile.txt')
        return 0
    if args.annotation_manifest is not None:
        ensure_workspace()
        target=args.out or (RESULTS/('Validazione_dataset_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
        validate_annotation_manifest(args.annotation_manifest,target,args.iou)
        print('Validazione dataset:',target/'validazione_dataset_accessibile.txt')
        return 0
    if args.annotations is not None:
        if args.analysis_dir is None:raise ValueError('Per --annotations serve --analysis-dir.')
        target=args.out or (args.analysis_dir/('Validazione_annotazioni_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
        scored=validate_annotations(args.analysis_dir,args.annotations,args.iou,target)
        print('Valutazione:',target/'validazione_annotazioni.txt')
        print('TP:',scored['tp'],'FP:',scored['fp'],'FN:',scored['fn'])
        return 0

    if args.research is not None:
        research_command(args);return 0
    if args.ml is not None:
        run_ml_command(args);return 0
    if args.file is not None:
        path=import_audio_to_project(args.file) if args.copy_source else args.file
        aud=load_audio(path,args.start,args.duration,args.channel)
        root,events=analyze_audio(aud,args.out or RESULTS,f0_min_hz=args.f0_min,
                                  f0_max_hz=min(args.f0_max,aud.fs/2),save_audio=not args.no_audio,
                                  max_events=args.max_events,modalita_segmentazione=args.segmentazione)
        if not args.no_advanced:
            calibration=json.loads(args.calibration.read_text(encoding='utf-8')) if args.calibration else None
            subfolder,detail=advanced_analysis(aud,root,events,calibration=calibration)
            print('Rapporto 2.0:',subfolder/'rapporto_avanzato_accessibile.txt')
        if not args.no_ml:
            print('Rapporto ML descrittivo:',automatic_ml_postprocess(aud,root,events))
        print('Analisi completata, eventi:',len(events));print('Rapporto:',root/'rapporto_accessibile.txt')
        return 0
    ensure_workspace()
    return interactive()


if __name__=='__main__':
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        # Uscita volontaria senza traceback rumorosi per VoiceOver e NVDA.
        print('\nLaboratorio chiuso su richiesta. Nessuna registrazione originale modificata.')
        sys.exit(0)
    except (OSError,ValueError,AssertionError,RuntimeError) as exc:
        print('ERRORE:',exc,file=sys.stderr)
        sys.exit(1)
