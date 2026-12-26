"""Decomposizione spettrale esplorativa NMF; NON separazione validata di individui."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft

def decompose_wav(source, output_dir, components=2, iterations=100):
    """Esporta componenti spettrali non negative, senza modificare l'originale."""
    if not 2 <= components <= 4 or not 20 <= iterations <= 500:
        raise ValueError('Componenti 2-4; iterazioni 20-500')
    fs, raw = wavfile.read(str(Path(source).expanduser()))
    if raw.ndim not in (1,2) or raw.size == 0 or fs <= 0:
        raise ValueError('WAV non valido')
    if raw.ndim == 2:
        raw = raw.astype(np.float64).mean(axis=1)
    if np.issubdtype(raw.dtype, np.integer):
        x = raw.astype(np.float64) / max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max)
    else:
        x = raw.astype(np.float64)
    if not np.isfinite(x).all() or len(x) < 512:
        raise ValueError('Audio troppo corto o non finito')
    if len(x)/fs > 120:
        raise ValueError('Per sicurezza, analizzare estratti fino a 120 secondi')
    nperseg = min(2048, len(x))
    _, _, z = stft(x, fs=fs, nperseg=nperseg, noverlap=nperseg*3//4)
    v = np.abs(z)
    rng = np.random.default_rng(42)
    w = rng.random((v.shape[0], components)) + 1e-6
    h = rng.random((components, v.shape[1])) + 1e-6
    eps = 1e-10
    for _ in range(iterations):
        h *= (w.T @ v) / (w.T @ w @ h + eps)
        w *= (v @ h.T) / (w @ (h @ h.T) + eps)
        scale = np.maximum(w.sum(axis=0), eps)
        w /= scale
        h *= scale[:,None]
    parts = np.stack([w[:,i,None]*h[None,i,:] for i in range(components)])
    masks = parts / np.maximum(parts.sum(axis=0), eps)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, mask in enumerate(masks, 1):
        _, y = istft(z * mask, fs=fs, nperseg=nperseg, noverlap=nperseg*3//4)
        y = np.clip(y[:len(x)], -1, 1)
        target = out / f'componente_esplorativa_{i}.wav'
        if target.exists():
            raise FileExistsError(f'Non sovrascrivo: {target}')
        wavfile.write(str(target), fs, (y*32767).astype(np.int16))
        paths.append(str(target))
    return {'file_originale':str(source),'componenti':paths,
            'avvertenza':'NMF separa strutture spettrali, NON necessariamente sorgenti o animali. Artefatti e mescolamenti possibili; ascoltare e validare contro dati noti.'}
