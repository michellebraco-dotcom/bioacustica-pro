#!/usr/bin/env python3
"""Bioacustica Pro: aggiornamenti ad assetto fisso (formato 5.5.7).

Questo strumento NON monitora in background le cartelle, NON elimina dati, NON
corregge silenziosamente i checksum di un modulo modificato. Si lancia quando
si riceve un aggiornamento; conserva i dati e fa backup del Programma.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
import unicodedata

BASE = Path.home() / 'Documents' / 'Bioacustica'
APP = BASE / 'Programma'
ARCH = BASE / 'Archivio'
VERS = BASE / 'Versioni'
TOOLS = BASE / 'Strumenti'
DIAG = BASE / 'Diagnostica'
ICLOUD_DOWNLOADS = Path.home() / 'Library/Mobile Documents/com~apple~CloudDocs/Downloads'
MAX_PACKAGE = 100 * 1024 * 1024
ROOT_PREFIX = 'Bioacustica_'
VERSION_RE = re.compile(r'^Bioacustica_(\d+)_(\d+)_(\d+)$')
MANIFEST_INSTALL = 'IMPRONTE_INSTALLAZIONE_55.json'
UPDATER = 'gestore_aggiornamenti_557.py'
EXCLUDED_RUNTIME = {'prepara_versione_55_sicura.py', 'collaudo_completo_55.py', UPDATER}


def hash_file(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def package_data(zip_path: Path):
    """Legge e valida tutti i file contro il registro originale della distribuzione."""
    with zipfile.ZipFile(zip_path) as z:
        members=[i for i in z.infolist() if not i.is_dir()]
        if not members or len(members)>300:
            raise ValueError('Archivio vuoto o con troppi elementi')
        if sum(i.file_size for i in members)>MAX_PACKAGE:
            raise ValueError('Pacchetto troppo grande per il codice; dataset e WAV devono essere separati')
        names=[i.filename for i in members]
        if len(names)!=len(set(names)):
            raise ValueError('Nomi duplicati nello ZIP')
        roots={n.split('/')[0] for n in names}
        if len(roots)!=1:
            raise ValueError('Lo ZIP deve contenere una sola cartella di versione')
        root=next(iter(roots))
        match=VERSION_RE.fullmatch(root)
        if not match:
            raise ValueError('Nome della cartella di versione non riconosciuto')
        files={}
        normalized=set()
        for i in members:
            parts=Path(i.filename).parts
            if len(parts)!=2 or parts[0]!=root or parts[1] in ('.','..') or '\\' in i.filename:
                raise ValueError('Percorso non valido nel pacchetto: '+i.filename)
            if ((i.external_attr >> 16) & 0o170000)==0o120000:
                raise ValueError('Collegamento simbolico non ammesso: '+i.filename)
            name=parts[1]
            key=unicodedata.normalize('NFC',name).casefold()
            if key in normalized or name.endswith((' ','.')) or any(ord(c)<32 or c in '<>:"|?*' for c in name) or re.fullmatch(r'(?i)(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])',name.split('.')[0]):
                raise ValueError('Nome non portabile: '+name)
            normalized.add(key)
            files[name]=z.read(i)
        if 'IMPRONTE_SHA256.json' not in files:
            raise ValueError('Registro SHA-256 sorgente mancante')
        hashes=json.loads(files['IMPRONTE_SHA256.json'].decode('utf-8'))
        if not isinstance(hashes,dict) or set(hashes)!=(set(files)-{'IMPRONTE_SHA256.json'}):
            raise ValueError('Indice SHA-256 incompleto o extra nel pacchetto')
        for name,sha in hashes.items():
            if not isinstance(sha,str) or not re.fullmatch('[a-fA-F0-9]{64}',sha) or hash_bytes(files[name])!=sha.lower():
                raise ValueError('File alterato nel pacchetto: '+name)
        if 'laboratorio_bioacustica_pro.py' not in files or 'MANIFEST.json' not in files:
            raise ValueError('Modulo principale o catalogo campioni mancante')
        return root.replace('_','.',1).replace('_','.'),root,files


def categorize(files):
    runtime={}; tests={}; docs={}
    for name,data in files.items():
        if name=='IMPRONTE_SHA256.json':
            docs[name]=data
        elif name.endswith('.py'):
            if name.startswith('test_') or name=='collaudo_completo_55.py':
                tests[name]=data
            elif name not in EXCLUDED_RUNTIME:
                ast.parse(data.decode('utf-8'),filename=name)
                runtime[name]=data
            else:
                docs[name]=data
        elif name=='MANIFEST.json' or (name.endswith('.csv') and name.startswith('MODELLO_')):
            runtime[name]=data
        elif name.endswith(('.txt','.wav','.csv','.json')):
            if name.endswith('.wav'):tests[name]=data
            else:docs[name]=data
        else:
            docs[name]=data
    if not runtime or 'laboratorio_bioacustica_pro.py' not in runtime:
        raise ValueError('Non è possibile costruire una versione funzionante')
    return runtime,tests,docs


def verify_active():
    """Verifica codice corrente; non si fida di impronte riscritte."""
    if not APP.exists(): return 0,[]
    if not APP.is_dir() or APP.is_symlink():raise ValueError('Programma non è una cartella reale')
    ledger=APP / MANIFEST_INSTALL
    if not ledger.is_file() or ledger.is_symlink():
        raise ValueError('Registro installazione assente: non aggiorno automaticamente un programma non verificabile')
    expected=json.loads(ledger.read_text(encoding='utf-8'))
    if not isinstance(expected,dict):raise ValueError('Registro installazione malformato')
    issues=[]
    for name,sha in expected.items():
        if not isinstance(name,str) or Path(name).name!=name or '/' in name:
            raise ValueError('Percorso irregolare nel registro')
        p=APP/name
        if p.is_symlink() or not p.is_file():issues.append(f'MANCANTE O LINK: {name}')
        elif hash_file(p)!=sha:issues.append(f'ALTERATO: {name}')
    extra=[p.name for p in APP.glob('*.py') if p.name not in expected]
    if extra:issues.append('SCRIPT NON REGISTRATI: '+', '.join(sorted(extra)))
    return len(expected),issues


def write_binary(path:Path,data:bytes):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:f.write(data)
    if hash_file(path)!=hash_bytes(data):
        raise RuntimeError('Copia non verificata: '+str(path))


def version_tuple(root:str):
    m=VERSION_RE.fullmatch(root)
    return tuple(map(int,m.groups()))




# Kit distribuito come documentazione, per compatibilita con il gestore 5.5.9.
BUILD_TOOL_SOURCE = 'STRUMENTO_COMPILA_APP.txt'
BUNDLE_ENTRY_SOURCE = 'AVVIATORE_APP.txt'

def application_destination():
    if sys.platform == 'darwin':
        return BASE/'Applicazioni'/'Bioacustica Pro.app'
    if sys.platform == 'win32':
        return BASE/'Applicazioni'/'BioacusticaPro-Windows'
    return None

def install_compiler_tools(package_files):
    """Conserva i due componenti affidandosi agli SHA-256 dello ZIP verificato."""
    for source, name in ((BUILD_TOOL_SOURCE,'compila_bioacustica.py'),
                         (BUNDLE_ENTRY_SOURCE,'bundle_entry.py')):
        if source in package_files:
            new_data = package_files[source]
            target = TOOLS/'Compilatore_App'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raise ValueError('Compilatore: link simbolico non ammesso')
            write_binary(target,new_data)

def compiler_python():
    """Individua un interprete Python reale, anche partendo dall'app congelata."""
    explicit=os.environ.get('BIOACUSTICA_BUILD_PYTHON')
    options=[Path(explicit).expanduser()] if explicit else []
    # Su entrambe le piattaforme privilegiare gli ambienti dedicati.
    for folder in (BASE/'.venv',Path.home()/'bioacustica'/'.venv'):
        options.extend([folder/'bin'/'python',folder/'Scripts'/'python.exe'])
    if not getattr(sys,'frozen',False): options.append(Path(sys.executable))
    for executable in ('python3','python','py'):
        found=shutil.which(executable)
        if found:options.append(Path(found))
    # Il launcher py può scegliere una versione di Python; restituiamo il vero interprete.
    probe_code="import sys,numpy,scipy,soundfile,sklearn; assert not getattr(sys,'frozen',False); print('BIO_PYTHON='+sys.executable)"
    for candidate in dict.fromkeys(options):
        if candidate.is_file():
            try:
                probe=subprocess.run([str(candidate),'-c',probe_code],capture_output=True,text=True,timeout=30)
                for line in probe.stdout.splitlines():
                    if probe.returncode==0 and line.startswith('BIO_PYTHON='):
                        actual=Path(line.split('=',1)[1])
                        if actual.is_file():return str(actual)
            except (OSError,subprocess.TimeoutExpired):pass
    raise RuntimeError('Ambiente Python reale con librerie scientifiche non disponibile. Impostare BIOACUSTICA_BUILD_PYTHON al percorso del Python dedicato.')

def compile_application():
    """Costruisce e sostituisce l'app solo se binario nuovo collaudato."""
    dest=application_destination()
    if dest is None:
        raise RuntimeError('La compilazione automatica e disponibile su macOS e Windows')
    builder=TOOLS/'Compilatore_App'/'compila_bioacustica.py'
    entry=TOOLS/'Compilatore_App'/'bundle_entry.py'
    if not builder.is_file() or not entry.is_file():
        # Primo passaggio dalla 5.5.9: il gestore vecchio salva il kit nello ZIP.
        stored=VERS/'Pacchetti'/'Bioacustica_5_6_0.zip'
        if not stored.is_file() or stored.is_symlink():
            raise RuntimeError('Kit compilatore mancante e ZIP 5.6.0 di backup assente')
        _,_,resources=package_data(stored)
        install_compiler_tools(resources)
    if not builder.is_file() or not entry.is_file() or builder.is_symlink() or entry.is_symlink():
        raise RuntimeError('Kit compilatore mancante: impossibile procedere')
    _,issues=verify_active()
    if issues:raise RuntimeError('Programma non integro: '+'; '.join(issues))
    python=compiler_python()
    # Non sostituire mai l'app prima che il compilatore verifichi il binario.
    BASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.bio_app_build_',dir=BASE) as temp:
        temp_path=Path(temp)
        staging=temp_path/'Applicazioni'
        args=[python,str(builder),'--programma',str(APP),'--destinazione',str(staging)]
        run=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,timeout=3600)
        if run.returncode:
            raise RuntimeError('Compilazione o prova eseguibile fallita: '+run.stdout[-1800:])
        new=staging/dest.name
        if not new.is_dir() or new.is_symlink():
            raise RuntimeError('Il compilatore non ha prodotto la cartella applicazione attesa')
        dest.parent.mkdir(parents=True,exist_ok=True)
        backup=None
        if dest.exists() or dest.is_symlink():
            if dest.is_symlink() or not dest.is_dir():
                raise RuntimeError('Applicazione esistente non valida: non la sovrascrivo')
            backup=unique_backup(VERS/'Applicazioni','Backup_App_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
            backup.parent.mkdir(parents=True,exist_ok=True)
            dest.rename(backup)
        try:
            # Destinazione finale assente prima di pubblicare la nuova .app / .exe.
            new.rename(dest) # staging e destinazione sono nello stesso volume Bioacustica
        except BaseException:
            # rename non lascia una copia parziale: non cancellare una destinazione
            # eventualmente creata da un altro processo. Conservare il backup.
            if backup and backup.exists() and not dest.exists() and not dest.is_symlink(): backup.rename(dest)
            raise
        return 'APP COMPILATA: '+str(dest)+(('; backup app: '+str(backup)) if backup else '')


def download_folders(extra_folders=()):
    """Cerca cartelle di download native del sistema, cloud opzionali e aggiunte esplicite.

    Nessuna rete, nessuna scansione ricorsiva del disco. I percorsi personalizzati
    si possono fornire con --cartella oppure BIOACUSTICA_UPDATE_DIRS.
    """
    home = Path.home()
    places = [home / 'Downloads']
    if sys.platform == 'darwin':
        places.extend([
            home / 'Library/Mobile Documents/com~apple~CloudDocs/Downloads',
            home / 'Library/Mobile Documents/com~apple~CloudDocs/Download',
        ])
    elif sys.platform.startswith('win'):
        # Windows usa una cartella Downloads nota, anche se spostata su altro disco.
        # Registro: User Shell Folders, GUID Downloads, REG_EXPAND_SZ.
        try:
            import winreg
            key_name = r'Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders'
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_name) as key:
                value, _ = winreg.QueryValueEx(key, '{374DE290-123F-4565-9164-39C4925E467B}')
                if isinstance(value, str) and value.strip():
                    places.append(Path(os.path.expandvars(value)))
        except (ImportError, OSError, ValueError):
            pass
        for label in ('OneDrive', 'OneDriveCommercial', 'OneDriveConsumer'):
            root = os.environ.get(label)
            if root:
                places.append(Path(root) / 'Downloads')
        # iCloud per Windows è facoltativo e non vincola il programma.
        for name in ('iCloudDrive', 'iCloud Drive'):
            places.append(home / name / 'Downloads')
    else:
        # Linux / FreeDesktop XDG_DOWNLOAD_DIR, eventualmente localizzata.
        cfg = home / '.config/user-dirs.dirs'
        try:
            import shlex
            for line in cfg.read_text(encoding='utf-8').splitlines():
                if line.lstrip().startswith('XDG_DOWNLOAD_DIR='):
                    value = line.split('=', 1)[1].strip()
                    fields = shlex.split(value)
                    if len(fields) == 1:
                        places.append(Path(fields[0].replace('$HOME', str(home))))
                    break
        except (OSError, ValueError):
            pass
    explicit = os.environ.get('BIOACUSTICA_UPDATE_DIRS', '')
    if explicit:
        places.extend(Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip())
    places.extend(Path(p).expanduser() for p in extra_folders)
    seen = set()
    output = []
    for place in places:
        try:
            resolved = place.expanduser().resolve(strict=False)
            key = os.path.normcase(str(resolved))
            if key not in seen and resolved.is_dir():
                seen.add(key)
                output.append(resolved)
        except (OSError, RuntimeError):
            continue
    return output


def valid_packages(extra_folders=()):
    """Ogni ZIP è verificato e non solo riconosciuto dal nome."""
    found = []
    seen = set()
    for folder in download_folders(extra_folders):
        for p in sorted((p for p in folder.iterdir() if p.suffix.lower() == '.zip')):
            try:
                key = os.path.normcase(str(p.resolve()))
                if key in seen or p.is_symlink() or not p.is_file():
                    continue
                seen.add(key)
                # Evita di aprire archivi evidentemente troppo grandi.
                if p.stat().st_size > MAX_PACKAGE:
                    continue
                _, root, _ = package_data(p)
                found.append((version_tuple(root), p))
            except (OSError, ValueError, KeyError, zipfile.BadZipFile, json.JSONDecodeError, RuntimeError):
                continue
    return found


def choose_zip(extra_folders=()):
    candidates = valid_packages(extra_folders)
    if not candidates:
        raise ValueError('Nessun ZIP completo trovato nelle cartelle Download. Usa --zip oppure --cartella.')
    best = max(version for version, _ in candidates)
    best_files = [p for version, p in candidates if version == best]
    if len(best_files) > 1:
        raise ValueError('Piu pacchetti della stessa versione: specifica --zip con il percorso esatto')
    return best_files[0]


def unique_backup(root:Path,stem:str):
    p=root/stem
    n=1
    while p.exists():
        p=root/f'{stem}_{n}';n+=1
    return p


def archive_verified(folder:Path,data:dict[str,bytes]):
    """Non sovrascrive vecchi documenti: se il nome esiste, confronta il checksum."""
    if folder.exists() and folder.is_symlink():raise ValueError('Archivio simbolico: '+str(folder))
    for n,b in data.items():
        p=folder/n
        if p.exists() and (p.is_symlink() or not p.is_file() or hash_file(p)!=hash_bytes(b)):
            raise ValueError('Conflitto con un file storico già presente: '+str(p))


def check_layout():
    counts,issues=verify_active()
    required=['Programma','Archivio','Versioni','Strumenti','Archivio_iCloud','Dataset_Scientifici','Registrazioni','Risultati']
    found={n:(BASE/n).is_dir() for n in required}
    return counts,issues,found


def report(lines):
    DIAG.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    p=DIAG/f'aggiornamento_struttura_{stamp}.txt'
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return p


def verifica_firma(zip_path, public_key, signature):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    Ed25519PublicKey.from_public_bytes(Path(public_key).read_bytes()).verify(Path(signature).read_bytes(), bytes.fromhex(hash_file(zip_path)))


def recupera():
    """Ripristino conservativo, esplicito, ripetibile dopo interruzione."""
    journal=BASE/'AGGIORNAMENTO_IN_CORSO.json'
    if not journal.is_file() or journal.is_symlink(): raise ValueError('Registro assente o non valido')
    data=json.loads(journal.read_text(encoding='utf-8'))
    if Path(data['programma'])!=APP: raise ValueError('Programma non corrispondente')
    backup=Path(data['backup']) if data['backup'] else None
    targets={TOOLS/'aggiorna_bioacustica.py',TOOLS/'Compilatore_App'/'compila_bioacustica.py',TOOLS/'Compilatore_App'/'bundle_entry.py'}
    snapshots={Path(k):bytes.fromhex(v) if v is not None else None for k,v in data['strumenti'].items()}
    if set(snapshots)!=targets or any(p.is_symlink() for p in targets|{APP,VERS,TOOLS}): raise ValueError('Percorsi non sicuri')
    if backup is not None and (backup.parent!=VERS or not backup.name.startswith('Backup_Programma_') or backup.is_symlink()): raise ValueError('Backup non valido')
    if backup is not None and not backup.exists():
        # Prima dello spostamento o dopo un ripristino: non toccare il programma.
        if not APP.is_dir(): raise ValueError('Backup e Programma assenti')
        prior=APP/'VERSIONE_BIOACUSTICA.json'
        if prior.exists() and json.loads(prior.read_text()).get('release')==data['release']: raise ValueError('Backup assente, versione nuova attiva: intervento manuale')
    else:
        if APP.exists(): APP.rename(unique_backup(VERS,'Recupero_interrotto'))
        if backup is not None: backup.rename(APP)
    for target,old in snapshots.items():
        if old is not None: write_binary(target,old)
        elif target.exists(): target.rename(unique_backup(VERS,'Strumento_recuperato_'+target.name))
    if APP.exists():
        _,issues=verify_active()
        if issues: raise RuntimeError('Ripristino non verificato: '+str(issues))
    journal.unlink()
    print('Recupero completato; copie conservate in Versioni')


def install(zip_path:Path,assent=False):
    if (BASE/"AGGIORNAMENTO_IN_CORSO.json").exists():raise RuntimeError("Aggiornamento interrotto: consultare il registro prima di proseguire")
    _,root,files=package_data(zip_path)
    release='.'.join(map(str,version_tuple(root)))
    runtime,tests,docs=categorize(files)
    count,issues=verify_active()
    if issues:raise ValueError('Programma precedente non verificato. Aggiornamento sospeso: '+'; '.join(issues))
    if APP.exists():
        historical_code={p.name for p in APP.glob('*.py')}
        no_longer_present=historical_code-set(runtime)
        if no_longer_present:
            raise ValueError('Moduli Python storici non presenti nel nuovo pacchetto: '+', '.join(sorted(no_longer_present))+'; verificare le funzioni prima di aggiornare')
    if APP.exists():
        # blocca installazione della stessa versione senza controllo manuale del pacchetto
        prior=APP/'VERSIONE_BIOACUSTICA.json'
        if prior.is_file():
            current=json.loads(prior.read_text(encoding='utf-8')).get('release','0.0.0')
            if tuple(map(int,current.split('.')))>=version_tuple(root):
                raise ValueError('Versione uguale o più vecchia: non sostituisco Programma')
    doc_dest=ARCH/'Documentazione_Versioni'/release
    test_dest=ARCH/'Test_Versioni'/release
    for p,data in [(doc_dest,docs),(test_dest,tests)]:archive_verified(p,data)
    # Package backup is never used for overwriting existing archives.
    backup_zip=VERS/'Pacchetti'/f'{root}.zip'
    if backup_zip.exists() and (backup_zip.is_symlink() or hash_file(backup_zip)!=hash_file(zip_path)):
        raise ValueError('Pacchetto differente già conservato per questa versione: '+str(backup_zip))
    text=[f'Versione pacchetto: {release}',f'File programma: {len(runtime)}',
          f'Test archiviati: {len(tests)}',f'Documenti archiviati: {len(docs)}',
          f'File programma precedente verificati: {count}',
          'Registrazioni, dataset, Risultati e Archivio_iCloud non verranno modificati',
          'Nessuna cancellazione di contenuti utente',
          f'ZIP originale: {zip_path}']
    if not assent:
        print('\n'.join(text))
        print('Per installare usa --installa; esamina prima il percorso dello ZIP.')
        return None
    # Prepara una installazione completa nella stessa unità del Programma.
    BASE.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.bioagg_',dir=BASE) as tmp:
        stage=Path(tmp)/'Programma'
        stage.mkdir()
        for n,b in runtime.items():write_binary(stage/n,b)
        expected={n:hash_bytes(b) for n,b in runtime.items()}
        write_binary(stage/MANIFEST_INSTALL,(json.dumps(expected,indent=2,ensure_ascii=False)+'\n').encode())
        write_binary(stage/'VERSIONE_BIOACUSTICA.json',(json.dumps({'release':release,'installazione':'pulita','manifest':MANIFEST_INSTALL},ensure_ascii=False,indent=2)+'\n').encode())
        for n,sha in expected.items():
            if hash_file(stage/n)!=sha:raise RuntimeError('File staged alterato: '+n)
        # Copie storiche prima della sostituzione; nessuna modifica al codice attivo.
        # Il backup è già sicuro; le copie archivio sono indipendenti dal programma.
        for dest,contents in ((doc_dest,docs),(test_dest,tests)):
            for n,b in contents.items():
                f=dest/n
                if not f.exists():write_binary(f,b)
        if not backup_zip.exists():
            backup_zip.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(zip_path,backup_zip)
            if hash_file(backup_zip)!=hash_file(zip_path):
                raise RuntimeError('Attenzione: la copia ZIP nel backup non coincide con la sorgente')
        manager=TOOLS/'aggiorna_bioacustica.py'
        targets=[manager,TOOLS/'Compilatore_App'/'compila_bioacustica.py',TOOLS/'Compilatore_App'/'bundle_entry.py']
        if any(p.is_symlink() for p in targets):raise ValueError('Link simbolico negli strumenti')
        snapshots={p:p.read_bytes() if p.exists() else None for p in targets}
        for name in ('Archivio_iCloud','Dataset_Scientifici','Registrazioni','Risultati'):
            (BASE/name).mkdir(exist_ok=True)
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
        old_backup=None
        if APP.exists():
            old_backup=unique_backup(VERS,f'Backup_Programma_{stamp}')
            old_backup.parent.mkdir(parents=True,exist_ok=True)
        journal=BASE/'AGGIORNAMENTO_IN_CORSO.json'
        pending=journal.with_suffix('.tmp')
        with pending.open('x',encoding='utf-8') as jf:
            json.dump({'backup':str(old_backup) if old_backup else None,'programma':str(APP),'release':release,'strumenti':{str(k):v.hex() if v is not None else None for k,v in snapshots.items()}},jf)
            jf.flush();os.fsync(jf.fileno())
        os.replace(pending,journal)
        try:
            if old_backup: APP.rename(old_backup)
            stage.rename(APP)
            _,newissues=verify_active()
            if newissues:raise RuntimeError('Verifica dopo installazione fallita: '+'; '.join(newissues))
            write_binary(manager,files[UPDATER])
            install_compiler_tools(files)
        except BaseException:
            # Non eliminare contenuti utente: sposta la versione fallita in Versioni.
            if APP.exists() and (old_backup is None or old_backup.exists()):
                broken=unique_backup(VERS,'Aggiornamento_non_riuscito_'+stamp)
                APP.rename(broken)
            if old_backup and old_backup.exists():old_backup.rename(APP)
            for target,old in snapshots.items():
                if old is not None:write_binary(target,old)
                elif target.exists():target.rename(unique_backup(VERS,"Strumento_non_riuscito_"+target.name))
            journal.unlink()
            raise
        journal.unlink()
        text+=['RISULTATO: AGGIORNAMENTO RIUSCITO',f'Backup programma: {old_backup}',
               f'Gestore futuri aggiornamenti: {manager}',f'Programma attivo: {APP}']
        # Compila solo se l'utente aveva gia scelto di usare un'app compilata.
        # Una prima compilazione si avvia con --compila-app o dal menu 7.
        existing=application_destination()
        if existing is not None and existing.exists():
            try:
                text.append(compile_application())
            except Exception as exc:
                text.append('APP NON AGGIORNATA: '+str(exc))
                text.append("L'app precedente resta disponibile; il programma Python e aggiornato.")
        elif existing is not None:
            text.append('APP NON PRESENTE: prima compilazione facoltativa dal menu 7')
        p=report(text)
        print('BIOACUSTICA: AGGIORNAMENTO RIUSCITO')
        for msg in text:
            if msg.startswith(('APP COMPILATA','APP NON AGGIORNATA','APP NON PRESENTE')):
                print(msg)
        print(f'Nuova cartella principale: {APP}')
        print(f'Vecchia versione conservata: {old_backup}')
        print(f'Archivio test: {test_dest}')
        print(f'Archivio documentazione: {doc_dest}')
        print(f'Rapporto: {p}')
        return p


def search_local_packages(extra_folders=()):
    """Elenca ZIP validi in cartelle native, cloud opzionali e cartelle scelte."""
    current = None
    installed = APP / 'VERSIONE_BIOACUSTICA.json'
    if installed.is_file():
        try:
            value = json.loads(installed.read_text(encoding='utf-8')).get('release','')
            v = tuple(map(int, value.split('.')))
            if len(v) == 3:
                current = v
        except (OSError, ValueError, TypeError):
            pass
    print('Versione installata:', '.'.join(map(str,current)) if current else 'non determinata')
    folders = download_folders(extra_folders)
    print('Ricerca locale: cartelle Download del sistema, eventuali cloud e cartelle scelte.')
    print('Non scarica e non controlla aggiornamenti su Internet.')
    for folder in folders:
        print('Cartella:', folder)
    found = valid_packages(extra_folders)
    if not found:
        print('Nessun pacchetto valido trovato localmente.')
        return 0
    for version,path in sorted(found,reverse=True):
        state = ('PIU RECENTE' if current and version>current else
                 'GIA INSTALLATO O PRECEDENTE' if current else 'VERSIONE NON CONFRONTABILE')
        print('.'.join(map(str,version)),state,':',path)
    return 0


def list_backups():
    print('Versioni conservate (nessun ripristino automatico):')
    if not VERS.exists():
        print('Nessun backup trovato.')
        return 0
    entries=sorted((p for p in VERS.glob('Backup_Programma_*') if p.is_dir() and not p.is_symlink()),reverse=True)
    if not entries:print('Nessun backup trovato.')
    for item in entries:print(item)
    return 0


def main():
    ap=argparse.ArgumentParser(description='Gestore aggiornamenti Bioacustica: struttura fissa, backup e integrità')
    ap.add_argument('--zip',type=Path,help='Percorso completo dello ZIP in qualunque cartella')
    ap.add_argument('--cartella',action='append',type=Path,default=[],help='Cartella personalizzata da esplorare; ripetibile')
    ap.add_argument('--installa',action='store_true',help='Conferma l’aggiornamento dopo i controlli')
    ap.add_argument('--controlla',action='store_true',help='Verifica struttura e codice corrente senza installare nulla')
    ap.add_argument('--cerca',action='store_true',help='Elenca i pacchetti disponibili localmente, senza Internet')
    ap.add_argument('--backup',action='store_true',help='Elenca le vecchie versioni conservate')
    ap.add_argument('--compila-app',action='store_true',help='Crea o sostituisce app autonoma (Mac/Windows) dopo controllo')
    ap.add_argument('--recupera',action='store_true',help='Ripristina esplicitamente un aggiornamento interrotto')
    ap.add_argument('--chiave-pubblica',type=Path)
    ap.add_argument('--firma',type=Path)
    args=ap.parse_args()
    try:
        if args.recupera: recupera(); return 0
        if args.installa and (BASE/'AGGIORNAMENTO_IN_CORSO.json').exists():
            recupera()
            print('Ripristino completato. Riesaminare il pacchetto prima di installare.')
            return 0
        if args.cerca:return search_local_packages(args.cartella)
        if args.backup:return list_backups()
        if args.compila_app:
            print(compile_application())
            return 0
        if args.controlla:
            count,issues,found=check_layout()
            lines=['CONTROLLO STRUTTURA BIOACUSTICA',f'File attivi verificati: {count}',
                   f'Problemi: {len(issues)}']+issues+[f'{k}: {"PRESENTE" if v else "NON PRESENTE"}' for k,v in found.items()]
            print('\n'.join(lines))
            print('Rapporto:',report(lines))
            return 1 if issues else 0
        package=(args.zip.expanduser().resolve() if args.zip else choose_zip(args.cartella))
        if not package.is_file():raise ValueError('ZIP inesistente: '+str(package))
        if args.chiave_pubblica or args.firma:
            if not (args.chiave_pubblica and args.firma): raise ValueError('Servono chiave pubblica fidata e firma')
            verifica_firma(package,args.chiave_pubblica,args.firma)
        else: print('ATTENZIONE: autenticità del pacchetto non verificata')
        install(package,args.installa)
        return 0
    except Exception as exc:
        print('STOP DI SICUREZZA:',exc,file=sys.stderr)
        return 2

if __name__=='__main__':raise SystemExit(main())
