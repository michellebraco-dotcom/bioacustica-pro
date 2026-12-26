"""Esploratore accessibile per le matrici PSD delle prime versioni (compatibilità 0.x)."""
import csv
from pathlib import Path
import numpy as np

def load_matrix(path):
    with np.load(path,allow_pickle=False) as d:
        required={'freq_hz','time_s','psd_fs2_per_hz'}
        if not required.issubset(d.files):raise ValueError('Archivio senza matrice PSD compatibile.')
        f=np.asarray(d['freq_hz'],dtype=float);t=np.asarray(d['time_s'],dtype=float);p=np.asarray(d['psd_fs2_per_hz'],dtype=float)
    if f.ndim!=1 or t.ndim!=1 or p.shape!=(len(f),len(t)) or not len(f) or not len(t):raise ValueError('Dimensioni matrice non valide.')
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(t)) or not np.all(np.isfinite(p)) or np.any(p<0):raise ValueError('Matrice PSD non valida.')
    return f,t,p

def describe(f,t,p,i,lo,hi):
    bins=np.flatnonzero((f>=lo)&(f<=hi))
    if not len(bins):return f'Tempo {t[i]:.4f} s. Nessun bin nella banda scelta.'
    vals=p[bins,i]; k=int(bins[np.argmax(vals)]); total=float(np.sum(vals));center=float(np.dot(f[bins],vals)/total) if total>0 else float('nan')
    db=10*np.log10(max(float(p[k,i]),np.finfo(float).tiny))
    return f'Tempo {t[i]:.4f} secondi. Banda {lo:.1f}-{hi:.1f} Hz. Frequenza dominante {f[k]:.2f} Hz. PSD al picco {p[k,i]:.6g} FS²/Hz; livello {db:.2f} dB riferiti a (1 FS)²/Hz, non dB SPL. Centroide {center:.2f} Hz.'

def explore(path,input_fn=input,output=print):
    f,t,p=load_matrix(Path(path)); i=0;lo=float(f[0]);hi=float(f[-1]);output('ESPLORATORE ACCESSIBILE DELLO SPETTROGRAMMA (matrice storica)')
    output('Comandi: Invio descrive; n/p quadro successivo/precedente; t SECONDI; b MIN MAX; v HZ; g MIN MAX; a banda intera; m annota; h aiuto; q esci.')
    while True:
        try: cmd=input_fn('Esplora> ').strip().lower().replace(',','.')
        except (EOFError,KeyboardInterrupt):return
        if cmd in ('q','esci'):return
        try:
            args=cmd.split()
            if cmd=='h':output('Esempi: t 6.16; b 100 1000; v 440; g 100 200. Valori PSD digitali, non pressione calibrata.');continue
            if cmd=='n':i=min(i+1,len(t)-1)
            elif cmd=='p':i=max(i-1,0)
            elif len(args)==2 and args[0]=='t':i=int(np.argmin(np.abs(t-float(args[1]))))
            elif len(args)==3 and args[0]=='b':
                a,b=map(float,args[1:]);assert f[0]<=a<b<=f[-1];lo,hi=a,b
            elif len(args)==2 and args[0]=='v':
                hz=float(args[1]);assert f[0]<=hz<=f[-1];k=int(np.argmin(abs(f-hz)));val=float(p[k,i]);output(f'Tempo {t[i]:.4f} s, frequenza {f[k]:.2f} Hz, PSD {val:.8g} FS²/Hz, {10*np.log10(max(val,np.finfo(float).tiny)):.2f} dB digitali.');continue
            elif len(args)==3 and args[0]=='g':
                a,b=map(float,args[1:]);assert f[0]<=a<b<=f[-1];indices=np.flatnonzero((f>=a)&(f<=b));
                if len(indices)>150:output(f'{len(indices)} bin: restringi la banda.');continue
                for k in indices:output(f'{f[k]:.2f} Hz: {p[k,i]:.8g} FS²/Hz')
                continue
            elif cmd=='a':lo=float(f[0]);hi=float(f[-1])
            elif cmd=='m':
                label=input_fn('Etichetta: ').strip();note=input_fn('Nota: ').strip()
                if label:
                    target=Path(path).parent/'annotazioni_manual.csv';exists=target.exists()
                    with target.open('a',encoding='utf-8',newline='') as file:
                        w=csv.writer(file)
                        if not exists:w.writerow(['tempo_s','freq_min_hz','freq_max_hz','etichetta_umana','nota'])
                        w.writerow([f'{t[i]:.6f}',lo,hi,label,note])
                    output('Annotazione salvata: '+str(target))
                continue
            elif cmd:output('Comando non riconosciuto. Scrivi h per aiuto.');continue
            output(describe(f,t,p,i,lo,hi))
        except (ValueError,AssertionError,IndexError,OverflowError):output('Parametri non validi. Scrivi h per aiuto.')

def discover_matrices(roots=None, max_files=12000, max_depth=12):
    """Ricerca limitata e senza modifiche nelle cartelle note dei progetti."""
    import os
    if roots is None:
        try:
            from laboratorio_bioacustica_pro import known_roots
            roots = list(known_roots())
        except ImportError:
            roots = [Path.home() / 'Documents' / 'Bioacustica',
                     Path.home() / 'Library' / 'Mobile Documents' / 'com~apple~CloudDocs' / 'Bioacustica']
    found = {}
    inspected = 0
    skip = {'.git', '.venv', '__pycache__', 'node_modules', 'site-packages'}
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        for current, dirs, files in os.walk(root, followlinks=False):
            depth = len(Path(current).relative_to(root).parts)
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith('.')]
            if depth >= max_depth:
                dirs.clear()
            for name in files:
                inspected += 1
                if inspected > max_files:
                    return sorted(found.values(), key=lambda x: str(x).casefold())
                if name.casefold() != 'matrice_spettrogramma.npz':
                    continue
                path = Path(current) / name
                try:
                    resolved = path.resolve()
                    if resolved.is_file():
                        found[str(resolved)] = resolved
                except OSError:
                    continue
    return sorted(found.values(), key=lambda x: str(x).casefold())


def interactive(input_fn=input, output=print, roots=None):
    files = discover_matrices(roots=roots)
    if files:
        output(f'Trovate {len(files)} matrici dello spettrogramma nei progetti.')
        for i, file in enumerate(files, 1):
            output(f'{i}. {file.parent.name} — {file}')
        output('Scrivi il numero della matrice, oppure M per un percorso manuale; 0 per tornare indietro.')
    else:
        output('Nessuna matrice storica trovata nelle cartelle note. Puoi inserire un percorso manuale.')
    try:
        selection = input_fn('Scelta: ').strip()
    except (EOFError, KeyboardInterrupt):
        return
    if selection in ('', '0', 'q'):
        return
    if selection.isdigit() and 1 <= int(selection) <= len(files):
        selected = files[int(selection)-1]
    elif selection.lower() == 'm' or not files:
        try:
            raw = input_fn('Percorso matrice_spettrogramma.npz: ').strip().strip('\"').strip("'")
        except (EOFError, KeyboardInterrupt):
            return
        if not raw:
            return
        selected = Path(raw).expanduser()
    else:
        output('Scelta non valida.')
        return
    try:
        explore(selected, input_fn=input_fn, output=output)
    except (OSError, ValueError, KeyError) as exc:
        output('Impossibile aprire la matrice: ' + str(exc))
