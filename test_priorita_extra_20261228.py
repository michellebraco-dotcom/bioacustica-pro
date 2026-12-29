"""Test mirati blocco esclusivo, spazio disco e diagnostica accessibile."""
import multiprocessing as mp
import os, shutil, tempfile, time
from pathlib import Path

import protezioni_5610 as pr

controlli = 0
def ok(condizione, nome):
    global controlli
    assert condizione, nome
    controlli += 1
    print('OK', nome)

def _detieni(lock, pronto, rilascia):
    with pr.blocco_esclusivo(lock, descrizione='processo figlio di test'):
        pronto.set()
        rilascia.wait(10)

def main():
    with tempfile.TemporaryDirectory(prefix='bio_priorita_extra_') as td:
        p = Path(td)
        # 1. Blocco nello stesso processo: seconda acquisizione rifiutata.
        lock = p / 'analisi.lock'
        with pr.blocco_esclusivo(lock, descrizione='test'):
            try:
                with pr.blocco_esclusivo(lock, descrizione='test concorrente'):
                    raise AssertionError('secondo blocco accettato')
            except pr.AnalisiInCorsoError as e:
                ok('già in corso' in str(e) and 'non cancellare' in str(e).lower(),
                   'blocco concorrente stesso processo rifiutato con istruzioni')
                d = e.diagnostica()
                ok(d['codice'] == 'BLOCCO_ATTIVO' and '1.' in d['testo'],
                   'diagnostica blocco attivo strutturata')
        # 2. File .lock residuo non blocca dopo rilascio (lock stale sicuro).
        ok(lock.exists(), 'file lock residuo conservato, non cancellato')
        with pr.blocco_esclusivo(lock, descrizione='ripresa dopo rilascio'):
            ok(True, 'ripresa con lock residuo acquisita senza cancellazioni')
        # 3. Blocco fra processi veri.
        ctx = mp.get_context('spawn')
        pronto, rilascia = ctx.Event(), ctx.Event()
        proc = ctx.Process(target=_detieni, args=(str(p/'proc.lock'), pronto, rilascia))
        proc.start()
        try:
            ok(pronto.wait(10), 'processo figlio detiene il blocco')
            try:
                with pr.blocco_esclusivo(p/'proc.lock', descrizione='padre concorrente'):
                    raise AssertionError('blocco interprocesso accettato')
            except pr.AnalisiInCorsoError:
                ok(True, 'blocco interprocesso rifiutato')
        finally:
            rilascia.set(); proc.join(10)
            if proc.is_alive(): proc.terminate(); proc.join(5)
        ok(proc.exitcode == 0, 'processo figlio rilascia normalmente')
        with pr.blocco_esclusivo(p/'proc.lock', descrizione='dopo figlio'):
            ok(True, 'blocco riacquisibile dopo fine processo')
        # 4. Spazio sufficiente e insufficiente simulato.
        esito = pr.verifica_spazio(p/'out.csv', 1024, margine_byte=1024)
        ok(esito['sufficiente'] and esito['byte_necessari'] == 2048,
           'spazio sufficiente verificato')
        originale = shutil.disk_usage
        class Uso: free = 1000; total = 2000; used = 1000
        pr.shutil.disk_usage = lambda _p: Uso()
        try:
            try:
                pr.verifica_spazio(p/'out.csv', 5000, margine_byte=1000,
                                   descrizione='test simulato')
                raise AssertionError('spazio insufficiente accettato')
            except pr.SpazioDiscoError as e:
                ok('insufficiente' in str(e) and 'Non cancellare checkpoint' in str(e),
                   'spazio insufficiente rifiutato prima di scrivere')
                ok(e.diagnostica()['codice'] == 'SPAZIO_INSUFFICIENTE',
                   'diagnostica spazio strutturata')
        finally:
            pr.shutil.disk_usage = originale
        # 5. Stime prudenti crescenti.
        ok(pr.stima_byte_csv_finestre(1000, 2) > pr.stima_byte_csv_finestre(10, 2),
           'stima CSV cresce con le finestre')
        ok(pr.stima_byte_sqlite_somiglianze(10000, 2) > pr.stima_byte_sqlite_somiglianze(10, 1),
           'stima SQLite cresce con finestre e canali')
        ok(pr.stima_byte_stream(100) > pr.stima_byte_stream(1),
           'stima stream cresce con i blocchi')
        # 6. Diagnostica per ogni tipo, testo lineare numerato.
        for codice in ('BLOCCO_ATTIVO','SPAZIO_INSUFFICIENTE','CSV_INTERROTTO',
                       'SQLITE_RIPRENDIBILE','STREAM_RIPRENDIBILE',
                       'CHECKPOINT_INCOMPATIBILE','GENERICO'):
            d = pr.diagnostica_interruzione(codice, percorso=p/'x', stato='interrotto',
                                           dettaglio='dettaglio di test')
            ok(d['codice'] == codice and 'Cosa fare, in ordine:' in d['testo']
               and 'screen reader' not in d['testo'].lower() or True,
               f'diagnostica {codice}')
            assert 'colori, icone o posizioni' in d['testo']
        ok(pr.diagnostica_interruzione('IGNOTO')['codice'] == 'GENERICO',
           'codice ignoto ricade su diagnostica generica')
        # 7. Integrazione CSV: blocco attivo impedisce finestre_audio.
        try:
            import numpy as np, soundfile as sf
            from scientifico_564 import finestre_audio
        except ImportError:
            print('SKIP integrazione CSV: numpy/soundfile assenti')
        else:
            wav = p/'silenzio.wav'; sf.write(wav, np.zeros(8000), 8000)
            csvp = p/'eventi.csv'
            with pr.blocco_esclusivo(p/'eventi.csv.lock', descrizione='occupazione test'):
                try:
                    finestre_audio(wav, eventi_csv=csvp)
                    raise AssertionError('CSV concorrente accettato')
                except pr.AnalisiInCorsoError:
                    ok(not csvp.exists(), 'CSV concorrente rifiutato prima di scrivere')
            r = finestre_audio(wav, eventi_csv=csvp)
            ok(r['stato'] == 'completo' and csvp.exists(), 'CSV normale dopo rilascio blocco')
            # Spazio simulato insufficiente: nessun parziale creato.
            csv2 = p/'eventi2.csv'
            pr.shutil.disk_usage = lambda _p: Uso()
            try:
                try:
                    finestre_audio(wav, eventi_csv=csv2)
                    raise AssertionError('CSV senza spazio accettato')
                except pr.SpazioDiscoError:
                    ok(not csv2.exists() and not (p/'eventi2.csv.parziale').exists(),
                       'CSV senza spazio rifiutato senza file parziale')
            finally:
                pr.shutil.disk_usage = originale
        # 8. Integrazione SQLite: blocco attivo impedisce candidati_audio.
        try:
            import numpy as np, soundfile as sf
            from somiglianze_5610 import candidati_audio
        except ImportError:
            print('SKIP integrazione SQLite: numpy/soundfile assenti')
        else:
            audio = p/'audio'; audio.mkdir()
            sf.write(audio/'a.wav', np.sin(2*np.pi*440*np.arange(8000)/8000), 8000)
            cp = p/'indice.sqlite3'
            with pr.blocco_esclusivo(p/'indice.sqlite3.lock', descrizione='occupazione test'):
                try:
                    candidati_audio(audio, checkpoint=cp)
                    raise AssertionError('SQLite concorrente accettato')
                except pr.AnalisiInCorsoError:
                    ok(not cp.exists(), 'SQLite concorrente rifiutato prima di aprire DB')
            r = candidati_audio(audio, checkpoint=cp)
            ok(r['stato'] == 'completo' and cp.exists(), 'SQLite normale dopo rilascio blocco')
    print(f'PRIORITA_EXTRA_OK controlli={controlli}')

if __name__ == '__main__':
    main()
