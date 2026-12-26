#!/usr/bin/env python3
"""Scaricatore campioni bioacustici multi-piattaforma, nessuna libreria esterna."""
import argparse, hashlib, json, os, sys, urllib.request, urllib.error, wave
from pathlib import Path


def audio_destination(value):
    """Posizione persistente dei campioni; non salva i download accanto al codice."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if '..' in path.parts or not path.parts or value in ('.', ''):
        raise ValueError('Cartella campioni relativa non sicura')
    override = os.environ.get('BIOACUSTICA_AUDIO_ROOT', '').strip()
    project = os.environ.get('BIOACUSTICA_HOME', '').strip()
    if override:
        base = Path(override).expanduser()
    elif project:
        base = Path(project).expanduser() / 'Registrazioni'
    else:
        base = Path.home() / 'Documents' / 'Bioacustica' / 'Registrazioni'
    return (base / path).resolve()

def is_audio(path, kind):
    with path.open('rb') as f:
        start=f.read(16)
    if kind=='wav':
        return (start.startswith(b'RIFF') and start[8:12]==b'WAVE') or (start.startswith(b'RF64') and start[8:12]==b'WAVE')
    return start.startswith(b'ID3') or (len(start)>1 and start[0]==255 and (start[1]&224)==224)

def fetch(item, folder, max_mb):
    ext=item['format']
    dest=folder/(item['id']+'.'+ext)
    if dest.exists() and is_audio(dest, ext):
        print('Gia presente:',dest.name)
        return dest,'gia presente'
    tmp=folder/(item['id']+'.part')
    url=item['url']
    req=urllib.request.Request(url,headers={'User-Agent':'Bioacustica-Pro-Testing/1.0 (academic data download)', 'Accept':'*/*'})
    try:
        with urllib.request.urlopen(req, timeout=70) as response, tmp.open('wb') as fh:
            length=response.headers.get('Content-Length')
            if length and int(length)>max_mb*1024*1024:
                raise ValueError('File piu grande del limite: '+length+' byte')
            size=0
            while True:
                block=response.read(1024*512)
                if not block:break
                size+=len(block)
                if size>max_mb*1024*1024:
                    raise ValueError('Scaricamento interrotto: limite dimensione superato')
                fh.write(block)
        if not is_audio(tmp, ext):
            raise ValueError('Il file ricevuto non contiene audio '+ext.upper()+' valido (possibile pagina di errore).')
        tmp.replace(dest)
        return dest,'scaricato'
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

def metadata(path):
    info={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    if path.suffix.lower()=='.wav':
        try:
            with wave.open(str(path),'rb') as wav:
                info.update(sample_rate_hz=wav.getframerate(), channels=wav.getnchannels(),duration_seconds=round(wav.getnframes()/wav.getframerate(),3))
        except (wave.Error,EOFError):
            info['wav_info']='WAV non PCM standard: leggi con soundfile/ffmpeg preservando campionamento'
    return info

def main():
    parser=argparse.ArgumentParser(description='Scarica esempi aperti da NOAA e Zenodo, con crediti e hash')
    parser.add_argument('--list',action='store_true',help='Mostra il catalogo')
    parser.add_argument('--all',action='store_true',help='Scarica tutti i campioni incluso delfino 30 MB e MP3')
    parser.add_argument('--id',action='append',help='Uno o piu ID da scaricare, ripetere --id')
    parser.add_argument('--dest',default='Registrazioni_test',help='Cartella di destinazione')
    parser.add_argument('--max-mb',type=int,default=60,help='Dimensione massima di ogni audio')
    args=parser.parse_args()
    items=json.loads((Path(__file__).parent/'MANIFEST.json').read_text(encoding='utf-8'))['sources']
    if args.list:
        for s in items:print(s['id'], '|',s['name'], '|',s['format'], '|',s['source_page'])
        return 0
    wanted=set(args.id or [])
    ids={s['id'] for s in items}
    if wanted-ids:
        print('ID sconosciuti:', ', '.join(sorted(wanted-ids)),file=sys.stderr)
        return 2
    selected=[s for s in items if (s['id'] in wanted if wanted else (args.all or s['default']))]
    output=audio_destination(args.dest)
    output.mkdir(parents=True,exist_ok=True)
    print('CARTELLA CAMPIONI:', output)
    manifest=[]; failures=[]
    for s in selected:
        print('\nScarico:',s['name'])
        try:
            path,status=fetch(s,output,args.max_mb)
            data={'id':s['id'],'path':str(path.resolve()),'status':status,'source_page':s['source_page'],'source_url':s['url'],'license_note':s['license_note'],'notes':s['notes'],**metadata(path)}
            manifest.append(data)
            print('OK:',path,'|',data.get('duration_seconds','durata non rilevata'),'secondi')
        except Exception as exc:
            failures.append({'id':s['id'],'error':str(exc)})
            print('NON SCARICATO:',exc)
    (output/'file_scaricati_e_crediti.json').write_text(json.dumps({'downloaded':manifest,'errors':failures},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('\nCompletati',len(manifest),'su',len(selected),'. Registro:', output/'file_scaricati_e_crediti.json')
    return 0 if not failures else 1

if __name__=='__main__':raise SystemExit(main())
