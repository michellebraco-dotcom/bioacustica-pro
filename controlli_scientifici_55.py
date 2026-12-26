"""Controlli scientifici aggiuntivi: diagnostica, confronto esplorativo e guida.
Non identifica specie, non separa sorgenti sovrapposte.
"""
from pathlib import Path
import math
import numpy as np
from scipy.io import wavfile
from scipy.stats import permutation_test


def quality_report(path):
    """Diagnostica WAV PCM/float: clipping, silenzi e rumore indicativo."""
    fs, raw = wavfile.read(str(Path(path).expanduser()))
    if fs <= 0 or raw.size == 0:
        raise ValueError('Audio vuoto o frequenza di campionamento non valida')
    if raw.ndim > 2:
        raise ValueError('Formato multicanale non supportato')
    if np.issubdtype(raw.dtype, np.integer):
        scale = max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max)
        x = raw.astype(np.float64) / scale
    else:
        x = raw.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Campioni non finiti')
    mono = x.mean(axis=1) if x.ndim == 2 else x
    absx = np.abs(x)
    clipping = float(np.mean(absx >= 0.999))
    block = max(1, int(fs * 0.1))
    rms = np.array([np.sqrt(np.mean(mono[i:i+block]**2)) for i in range(0, len(mono), block)])
    quiet = float(np.mean(rms < 1e-4))
    return {'file': str(Path(path).expanduser().resolve()), 'durata_s': round(len(mono)/fs, 4),
            'campionamento_hz': int(fs), 'canali': 1 if x.ndim == 1 else x.shape[1],
            'picco_assoluto': float(absx.max()), 'rms': float(np.sqrt(np.mean(mono**2))),
            'percentuale_campioni_vicini_al_limite': round(100*clipping, 3),
            'percentuale_finestre_quasi_silenziose': round(100*quiet, 3),
            'avvisi': (["Possibile clipping: controllare la forma d'onda e il registratore"] if clipping > .001 else []) +
                      (["Molte finestre quasi silenziose"] if quiet > .5 else []),
            'limiti': 'Il clipping digitale e il silenzio non dimostrano da soli un guasto; il rapporto segnale/rumore richiede un riferimento al rumore.'}


def compare_groups(group_a, group_b, repetitions=1999):
    """Confronto esplorativo di misure indipendenti; non per eventi autocorrelati."""
    a, b = np.asarray(group_a, dtype=float), np.asarray(group_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or min(len(a), len(b)) < 3:
        raise ValueError('Servono almeno tre osservazioni indipendenti per gruppo')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Valori non finiti')
    if not 99 <= repetitions <= 99999:
        raise ValueError('Numero di permutazioni fuori intervallo')
    result = permutation_test((a,b), lambda x,y: np.mean(x)-np.mean(y),
                              permutation_type='independent', alternative='two-sided',
                              n_resamples=repetitions, random_state=42)
    return {'n_a':len(a), 'n_b':len(b), 'media_a':float(a.mean()), 'media_b':float(b.mean()),
            'differenza_medie':float(a.mean()-b.mean()), 'p_permutazione':float(result.pvalue),
            'permutazioni_richieste':repetitions,
            'limiti':'Esplorativo: richiede campioni indipendenti e confrontabili. Vocalizzi dello stesso animale o della stessa sessione non sono automaticamente indipendenti; evitare pseudoreplicazione. Il valore p non misura probabilita della ipotesi.'}


def scientific_guidance():
    return ('GUIDA SCIENTIFICA ACCESSIBILE\n'
            '1. Controlla qualita, clipping e durata prima di interpretare i risultati.\n'
            '2. Annota manualmente eventi e incertezze; conserva il file originale.\n'
            '3. Usa gruppi acustici come ipotesi, mai come specie identificate.\n'
            '4. Per confronti statistici, usa unita indipendenti (es. sessioni o individui), non singoli vocalizzi correlati.\n'
            '5. Verifica su registrazioni indipendenti, documenta parametri e errori.\n'
            '6. Separazione di sorgenti sovrapposte: NON implementata o validata in questa versione; non confondere filtraggio con separazione.\n')
