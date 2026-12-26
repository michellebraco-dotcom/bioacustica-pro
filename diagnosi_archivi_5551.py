#!/usr/bin/env python3
"""Diagnostica accessibile/offline di Bioacustica 5.5.8.

NON scarica registrazioni, NON installa librerie, NON modifica versioni esistenti.
"""
from pathlib import Path
import argparse, ast, hashlib, importlib.util, json, os, shutil, sys, tempfile, urllib.request
from datetime import datetime, timezone
from dataset_scientifico_555 import storage_root, storage_path, verify
from scarica_campioni import audio_destination

PACKAGE = Path(__file__).resolve().parent

def audit(network=False):
    report = {
        'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'versione':'5.5.8',
        'piattaforma':sys.platform,
        'python':sys.version.split()[0],
        'nessun_download_automatico':True,
        'avvertenza':'Questo rapporto NON certifica la disponibilita remota, la corretta etichettatura biologica o VoiceOver/NVDA.'
    }
    paths = {
        'programma':PACKAGE,
        'dataset':storage_path('Dataset_Watkins_555'),
        'audio_watkins':storage_path('Dataset_Watkins_555')/'audio',
        'indice':storage_path('Indice_Watkins_555','index'),
        'modello':storage_path('Modello_Watkins_555','model'),
        'campioni':audio_destination('Registrazioni_test'),
        'progetti_migrati':Path.home()/'Documents'/'Bioacustica'/'Archivio_iCloud',
    }
    report['percorsi']={k:str(v) for k,v in paths.items()}
    mark = Path.home()/'Documents'/'Bioacustica'/'Migrazione'/'migrazione_attiva.json'
    report['migrazione_icloud']={'attivata':mark.exists(), 'rapporto':str(mark)}
    report['stato_spazio']={}
    for name,path in paths.items():
        ancestor=path
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor=ancestor.parent
        try:
            usage=shutil.disk_usage(ancestor)
            report['stato_spazio'][name]={
                'volume':str(ancestor), 'libero_gib':round(usage.free/(1024**3),2),
                'scrivibile':bool(os.access(ancestor,os.W_OK))}
        except OSError as exc:
            report['stato_spazio'][name]={'errore':str(exc)}
    report['dipendenze']={name:bool(importlib.util.find_spec(name)) for name in
        ('numpy','scipy','soundfile','sklearn','huggingface_hub','datasets','pywt')}
    syntax_errors=[]
    files=list(PACKAGE.glob('*.py'))
    for p in files:
        try:ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
        except Exception as exc:syntax_errors.append({'file':p.name,'errore':str(exc)})
    report['codice']={'python_file_count':len(files),'errori_sintassi':syntax_errors}
    fingerprints = PACKAGE/'IMPRONTE_SHA256.json'
    installed_fingerprints = PACKAGE/'IMPRONTE_INSTALLAZIONE_55.json'
    f = installed_fingerprints if installed_fingerprints.exists() else fingerprints
    if f.exists():
        expected=json.loads(f.read_text(encoding='utf-8'))
        bad=[]
        for name,digest in expected.items():
            target=PACKAGE/name
            if not target.is_file():bad.append(name+' (mancante)')
            elif hashlib.sha256(target.read_bytes()).hexdigest()!=digest:bad.append(name+' (modificato)')
        report['integrita_programma']={'controllati':len(expected),'problemi':bad}
    else:
        report['integrita_programma']={'errore':'Registro SHA-256 assente'}
    root=paths['dataset']
    if (root/'catalogo_provenienza.csv').exists():
        try: report['dataset_presente']=verify(root)
        except (OSError,ValueError,KeyError) as exc:report['dataset_presente']={'errore':str(exc)}
    else:
        report['dataset_presente']='Nessun dataset WHOI ancora acquisito nella cartella predefinita'
    if network:
        try:
            req=urllib.request.Request('https://huggingface.co/datasets/ivangtorre/watkins-marine-mammal-full-cuts',method='HEAD',headers={'User-Agent':'BioacusticaPro-Diagnostica/1.0'})
            with urllib.request.urlopen(req,timeout=12) as resp:
                report['rete']={'http':resp.status,'raggiungibile':200<=resp.status<400,
                                'nota':'HEAD non verifica la consegna dei WAV.'}
        except Exception as exc:
            report['rete']={'errore':str(exc),'nota':'Rete o sito non raggiungibile tramite richiesta HEAD; download reale non verificato.'}
    return report

def main():
    parser=argparse.ArgumentParser(description='Diagnosi percorsi, spazio, librerie e integrita (offline salvo --rete)')
    parser.add_argument('--rete',action='store_true',help='Controlla solo raggiungibilita della pagina web: non scarica audio')
    parser.add_argument('--out',type=Path,help='Cartella destinazione rapporto (predefinita: Dataset_Scientifici/Diagnostica)')
    opts=parser.parse_args()
    data=audit(opts.rete)
    dest=(opts.out.expanduser().resolve() if opts.out else storage_root()/'Diagnostica')
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=dest,delete=False,prefix='.diagnosi_') as fh:
        file_tmp=Path(fh.name)
        json.dump(data,fh,ensure_ascii=False,indent=2);fh.write('\n')
    os.replace(file_tmp,dest/'diagnosi_archivi.json')
    lines=['BIOACUSTICA PRO — DIAGNOSTICA 5.5.8',
           'Codice: '+str(data['codice']['python_file_count'])+' moduli; '+str(len(data['codice']['errori_sintassi']))+' errori di sintassi',
           'Dipendenze: '+', '.join(f'{k}={"OK" if v else "MANCANTE"}' for k,v in data['dipendenze'].items()),
           'Integrita programma: '+('OK' if not data['integrita_programma'].get('problemi') and not data['integrita_programma'].get('errore') else 'DA CONTROLLARE'),
           'File attivi sotto controllo: '+str(data['integrita_programma'].get('controllati','sconosciuto')),
           'PERCORSI:']
    for key,path in data['percorsi'].items():lines.append('  '+key+': '+path)
    for key,meta in data['stato_spazio'].items():lines.append('SPAZIO '+key+': '+str(meta.get('libero_gib','?'))+' GiB liberi; scrivibile: '+str(meta.get('scrivibile','?')))
    lines+=['Dataset: '+json.dumps(data['dataset_presente'],ensure_ascii=False),
            'Nota: diagnostica offline, salvo richiesta --rete. Test HTTP non dimostra download WAV.']
    (dest/'diagnosi_archivi.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    print('RAPPORTO SALVATO:', dest/'diagnosi_archivi.txt')
    issues=bool(data['codice']['errori_sintassi'] or data['integrita_programma'].get('problemi') or data['integrita_programma'].get('errore'))
    return 1 if issues else 0
if __name__=='__main__':sys.exit(main())
