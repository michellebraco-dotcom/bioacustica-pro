"""Protezioni per riprese concorrenti, spazio disco e diagnostica accessibile.

Solo libreria standard. Il blocco usa il lock del sistema operativo sul
descrittore aperto (fcntl su macOS/Linux, msvcrt su Windows): se il processo
termina o si interrompe, il sistema rilascia il blocco anche se il piccolo
file .lock resta sul disco. Il file residuo non viene cancellato
automaticamente e non blocca una ripresa successiva.
"""
import json, os, platform, shutil, socket, time
from contextlib import contextmanager
from pathlib import Path

MARGINE_MINIMO_BYTE = 16 * 1024 * 1024


class ErroreProtezione(RuntimeError):
    codice = "PROTEZIONE"

    def __init__(self, messaggio, *, percorso=None, dettaglio=None):
        self.percorso = str(percorso) if percorso is not None else None
        self.dettaglio = dettaglio
        super().__init__(messaggio)

    def diagnostica(self):
        return diagnostica_interruzione(self.codice, percorso=self.percorso,
                                        dettaglio=self.dettaglio or str(self))


class AnalisiInCorsoError(ErroreProtezione):
    codice = "BLOCCO_ATTIVO"


class SpazioDiscoError(ErroreProtezione):
    codice = "SPAZIO_INSUFFICIENTE"


def _testo_byte(n):
    n = float(n)
    for unita in ("byte", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unita == "TiB":
            return f"{n:.1f} {unita}" if unita != "byte" else f"{int(n)} byte"
        n /= 1024
    return f"{n:.1f} TiB"


def _parent_esistente(path):
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    while not p.exists():
        if p.parent == p:
            break
        p = p.parent
    return p if p.is_dir() else p.parent


def verifica_spazio(percorso, byte_richiesti, *, margine_byte=MARGINE_MINIMO_BYTE,
                    descrizione="operazione"):
    """Rifiuta prima di scrivere se lo spazio libero prudente non basta.

    Restituisce un dizionario con stima, margine e spazio libero. La stima
    è dichiarata come tale: non promette che altri programmi non consumino
    spazio durante l'operazione, perciò va richiamata anche durante lavori
    lunghi.
    """
    richiesti = max(0, int(byte_richiesti))
    margine = max(0, int(margine_byte))
    cartella = _parent_esistente(percorso)
    libero = shutil.disk_usage(cartella).free
    necessario = richiesti + margine
    esito = dict(percorso=str(percorso), cartella_verificata=str(cartella),
                 byte_stimati=richiesti, margine_byte=margine,
                 byte_necessari=necessario, byte_liberi=int(libero),
                 sufficiente=libero >= necessario)
    if libero < necessario:
        raise SpazioDiscoError(
            f"Spazio disco insufficiente per {descrizione}: stimati "
            f"{_testo_byte(richiesti)}, margine {_testo_byte(margine)}, "
            f"liberi {_testo_byte(libero)} in {cartella}. "
            "Nessun nuovo dato è stato scritto da questo controllo; "
            "libera spazio o scegli un altro disco, poi riprendi con lo "
            "stesso checkpoint. Non cancellare checkpoint, CSV parziale o "
            "database SQLite per fare spazio.",
            percorso=percorso, dettaglio=json.dumps(esito, ensure_ascii=False))
    return esito


def stima_byte_csv_finestre(finestre, canali=1):
    """Stima prudente: ogni finestra potrebbe produrre una riga evento."""
    finestre = max(0, int(finestre)); canali = max(1, int(canali))
    return 4096 + finestre * (512 + 160 * canali)


def stima_byte_sqlite_somiglianze(finestre_totali, canali_massimi=1,
                                  dimensione_attuale=0):
    """Stima firme+indice e riserva per corrispondenze.

    Le corrispondenze possono crescere in modo quadratico nel caso peggiore;
    riservare sempre quel massimo renderebbe inutilizzabili cataloghi normali.
    Perciò qui si stimano firme e indice con margine ampio e una riserva
    proporzionale, mentre il chiamante ricontrolla lo spazio durante il
    calcolo in base alla crescita reale del database.
    """
    finestre = max(0, int(finestre_totali)); canali = max(1, int(canali_massimi))
    firme = finestre * canali * 1536
    riserva = max(64 * 1024 * 1024, firme, int(dimensione_attuale))
    return 1024 * 1024 + firme + riserva


def stima_byte_stream(blocchi, eventi_per_blocco_stimati=1000):
    blocchi = max(0, int(blocchi))
    return 1024 * 1024 + blocchi * (4096 + max(0, int(eventi_per_blocco_stimati)) * 128)


def _acquisisci(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        # msvcrt richiede almeno un byte nel file.
        if os.fstat(fd).st_size == 0:
            os.write(fd, b" ")
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _rilascia(fd):
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def blocco_esclusivo(percorso_lock, descrizione="analisi"):
    """Impedisce a due processi di lavorare sullo stesso checkpoint.

    Il file .lock può restare dopo la fine: è solo il punto di appoggio del
    blocco del sistema operativo e contiene metadati dell'ultimo processo.
    Non va cancellato mentre un'analisi è attiva. Se un processo è morto,
    il blocco è già rilasciato dal sistema e la ripresa può acquisirlo senza
    cancellare nulla.
    """
    lock = Path(percorso_lock).expanduser().resolve()
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            _acquisisci(fd)
        except OSError as e:
            info = ""
            try:
                info = lock.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
            dettaglio = info or "metadati del processo non leggibili"
            raise AnalisiInCorsoError(
                f"Analisi già in corso per {descrizione}: un altro processo "
                f"detiene il blocco esclusivo {lock}. Non avviare una seconda "
                "ripresa sullo stesso checkpoint e non cancellare il file "
                ".lock mentre l'altra analisi è attiva. Attendi che finisca, "
                "oppure chiudi quel processo; poi riprova la ripresa. "
                f"Informazioni registrate: {dettaglio}",
                percorso=lock, dettaglio=dettaglio) from e
        metadati = dict(descrizione=descrizione, pid=os.getpid(),
                        host=socket.gethostname(), sistema=platform.system(),
                        inizio_epoch=time.time())
        try:
            os.ftruncate(fd, 0); os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, (json.dumps(metadati, ensure_ascii=False) + "\n").encode("utf-8"))
            os.fsync(fd)
        except OSError:
            # I metadati aiutano la diagnosi, ma il blocco è già acquisito.
            pass
        try:
            yield lock
        finally:
            _rilascia(fd)
    finally:
        os.close(fd)


_ISTRUZIONI = {
    "BLOCCO_ATTIVO": [
        "Non avviare una seconda copia sulla stessa analisi.",
        "Attendi la fine dell'altro processo oppure chiudilo in modo normale.",
        "Non cancellare il file .lock, il checkpoint o i file parziali mentre l'altra analisi è attiva.",
        "Quando l'altro processo è chiuso, ripeti la stessa ripresa: un file .lock residuo da solo non blocca.",
    ],
    "SPAZIO_INSUFFICIENTE": [
        "Libera spazio sul disco indicato oppure scegli una cartella su un altro disco per una nuova analisi.",
        "Non cancellare checkpoint, CSV parziale, stato JSON o database SQLite: servono per riprendere senza perdere il lavoro confermato.",
        "Dopo aver liberato spazio, riprendi indicando esattamente lo stesso checkpoint o percorso CSV.",
    ],
    "CSV_INTERROTTO": [
        "Conserva insieme CSV finale se presente, CSV parziale e file .stato.json.",
        "Riprendi con lo stesso audio, stesso percorso CSV e stessi parametri.",
        "Se finale e parziale differiscono, il programma rifiuta senza sovrascrivere: conserva entrambi e segnala i tre percorsi nella diagnosi.",
    ],
    "SQLITE_RIPRENDIBILE": [
        "Conserva il database checkpoint .sqlite3 e non modificarlo con altri programmi.",
        "Riprendi con la stessa cartella audio, stessa soglia, stessa banda e stesso checkpoint.",
        "Se catalogo o parametri sono cambiati, usa un nuovo checkpoint invece di forzare quello vecchio.",
    ],
    "STREAM_RIPRENDIBILE": [
        "Conserva l'intera cartella di uscita, inclusi stream_config.json, stream_checkpoint.json e i CSV dei blocchi.",
        "Riprendi con lo stesso audio, stessa cartella e stessi parametri.",
        "Se la configurazione è diversa, usa una nuova cartella senza sovrascrivere i dati precedenti.",
    ],
    "CHECKPOINT_INCOMPATIBILE": [
        "Controlla di aver indicato lo stesso audio o catalogo, gli stessi parametri e lo stesso checkpoint dell'analisi interrotta.",
        "Non rinominare o modificare i file del checkpoint per forzare la ripresa.",
        "Se vuoi parametri diversi, avvia una nuova analisi con un nuovo percorso o checkpoint.",
    ],
    "GENERICO": [
        "Conserva checkpoint, file parziali e file di stato senza modificarli.",
        "Annota codice, messaggio e percorso mostrati qui sotto.",
        "Riprova la ripresa con gli stessi parametri solo dopo aver risolto la causa indicata dal messaggio.",
    ],
}


def diagnostica_interruzione(codice="GENERICO", *, percorso=None, dettaglio=None,
                             stato=None):
    """Diagnostica testuale lineare, leggibile con screen reader."""
    codice = str(codice or "GENERICO").upper()
    if codice not in _ISTRUZIONI:
        codice = "GENERICO"
    righe = [f"Diagnostica interruzione. Codice: {codice}."]
    if stato:
        righe.append(f"Stato: {stato}.")
    if percorso:
        righe.append(f"Percorso interessato: {percorso}.")
    if dettaglio:
        righe.append(f"Dettaglio: {dettaglio}")
    righe.append("Cosa fare, in ordine:")
    righe.extend(f"{i}. {testo}" for i, testo in enumerate(_ISTRUZIONI[codice], 1))
    righe.append("Nessuna istruzione qui richiede di guardare colori, icone o posizioni sullo schermo.")
    return dict(codice=codice, stato=stato, percorso=str(percorso) if percorso else None,
                dettaglio=dettaglio, istruzioni=list(_ISTRUZIONI[codice]),
                testo="\n".join(righe))
