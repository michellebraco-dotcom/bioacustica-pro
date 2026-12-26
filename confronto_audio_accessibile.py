"""Confronto accessibile di >=2 registrazioni o analisi, senza modificare gli originali."""
from pathlib import Path
from datetime import datetime, timezone
import subprocess
import os

AUDIO_EXT={'.wav','.flac','.ogg','.aif','.aiff','.au'}
SKIP={'.venv','__pycache__','node_modules','site-packages','.git'}

def audio_files(roots, max_files=12000, depth=9):
    """Scansione limitata e ordinata, senza seguire collegamenti simbolici."""
    found={};count=0
    for base in roots:
        base=Path(base).expanduser()
        if not base.is_dir():continue
        for current,dirs,files in os.walk(base,followlinks=False):
            d=Path(current);level=len(d.relative_to(base).parts)
            dirs[:]=sorted(x for x in dirs if x not in SKIP and not x.startswith('.')) if level<depth else []
            for name in sorted(files):
                count+=1
                if count>max_files:return sorted(found.values(),key=str)
                p=d/name
                if p.suffix.lower() in AUDIO_EXT and p.is_file():
                    found[str(p.resolve())]=p
    return sorted(found.values(),key=str)

def choose_many(options,label):
    print('\n'+label)
    for i,p in enumerate(options,1):print(f'{i}. {p}')
    print('Digita almeno due numeri separati da virgola, per esempio 1,3,5. 0 annulla.')
    raw=input('Scelta: ').strip()
    if raw=='0':return []
    nums=[v.strip() for v in raw.replace('|',',').split(',') if v.strip()]
    if not nums or any(not v.isdecimal() or not 1<=int(v)<=len(options) for v in nums):
        raise ValueError('Indica soltanto numeri presenti nell’elenco.')
    chosen=list(dict.fromkeys(options[int(n)-1] for n in nums))
    if len(chosen)<2:raise ValueError('Seleziona almeno due elementi differenti.')
    return chosen

def run_analysis(audio,root,python_executable,program_path):
    before={p.resolve() for p in root.iterdir()} if root.exists() else set()
    root.mkdir(parents=True,exist_ok=True)
    cmd=[python_executable,str(program_path),'--file',str(audio),'--out',str(root)]
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=3600)
    if result.returncode:
        raise RuntimeError('Analisi non completata per '+str(audio)+'\n'+(result.stderr or result.stdout)[-1200:])
    created=[p for p in root.iterdir() if p.is_dir() and p.resolve() not in before and (p/'eventi_dettaglio.json').is_file()]
    if len(created)!=1:raise RuntimeError('Impossibile individuare univocamente i risultati di '+str(audio))
    return created[0]

def interactive_compare(results,previous_analyses,compare_many,python_executable,program_path,known_roots):
    while True:
        print('\nCONFRONTO UNIFICATO DI DUE O PIU REGISTRAZIONI')
        print('1. Scegli registrazioni audio, analizzale e confronta gli eventi')
        print('2. Confronta eventi di analisi gia completate')
        print('0. Indietro')
        c=input('Scelta: ').strip()
        if c=='0':return
        try:
            if c=='1':
                home=Path.home();icloud=home/'Library/Mobile Documents/com~apple~CloudDocs'
                roots=list(known_roots())+[home/'Downloads',icloud/'Downloads',icloud/'Bioacustica',home/'Documents/Bioacustica']
                files=audio_files(roots)
                if not files:print('Nessuna registrazione trovata.');continue
                chosen=choose_many(files,'REGISTRAZIONI TROVATE')
                if not chosen:continue
                print('Le registrazioni originali non verranno modificate.')
                print('La prima analisi di ogni file puo richiedere alcuni minuti.')
                if input('Procedere? s per confermare: ').strip().lower()!='s':continue
                work=Path(results)/('Confronto_audio_53_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
                folders=[]
                for i,audio in enumerate(chosen,1):
                    print(f'Analisi {i} di {len(chosen)}: {audio.name}',flush=True)
                    folders.append(run_analysis(audio,work/f'Analisi_{i:03d}',python_executable,program_path))
            elif c=='2':
                folders_all=sorted(set(p.parent for p in previous_analyses() if p.name=='rapporto_accessibile.txt' and (p.parent/'eventi_dettaglio.json').is_file()),key=str)
                if not folders_all:print('Nessuna analisi compatibile trovata.');continue
                folders=choose_many(folders_all,'ANALISI DISPONIBILI')
                if not folders:continue
                work=Path(results)/('Confronto_analisi_53_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
            else:
                print('Scelta non valida.');continue
            report=compare_many(folders,work/'Confronto_unificato')
            print('Confronto completato. Rapporto accessibile:',Path(report['output'])/'confronto_multiplo_accessibile.txt')
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
            print('Confronto non completato:',exc)
            print('Gli audio originali non sono stati modificati.')
