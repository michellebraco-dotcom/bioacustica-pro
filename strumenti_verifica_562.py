"""Controlli audio, split ML e Parquet, senza modificare i dati originali."""
import argparse,csv,json,time,sqlite3
from pathlib import Path
from collections import defaultdict,Counter
from controllo_audio_561 import analizza
from scientifico_564 import atomic_text, finestre_audio, catalogo_csv, audit_parquet, spettro_test

def wav(path,banda=15000,secondi=None):
    start=time.perf_counter();r=analizza(path,banda,secondi)
    r['tempo_secondi']=round(time.perf_counter()-start,4)
    warnings=[]
    if not r['banda_completa']:warnings.append('Frequenze sopra Nyquist non misurabili')
    for c in r['per_canale']:
        if c['campioni_prossimi_al_clipping']:warnings.append('Possibile clipping canale '+str(c['canale']))
        if c['silenzio_probabile']:warnings.append('Silenzio probabile canale '+str(c['canale']))
    for c in r['correlazioni']:
        if c['correlazione'] < -.9:warnings.append('Canali in opposizione di fase: non mediare in mono')
    r['avvertenze']=warnings
    return r

def split(path,gruppo='gruppo',partizione='split',etichetta='specie'):
    gruppi=defaultdict(set);n=Counter();etichette=Counter();total=0
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,strict=True)
        headers=reader.fieldnames or []
        if len(set(headers))!=len(headers) or not {gruppo,partizione}.issubset(headers):raise ValueError('Intestazioni CSV non valide')
        for i,row in enumerate(reader,2):
            if None in row or any(v is None for v in row.values()):raise ValueError(f'Riga CSV incompleta o extra: {i}')
            g=row[gruppo].strip();s=row[partizione].strip()
            if not g or not s:raise ValueError(f'Gruppo o split assente: {i}')
            gruppi[g].add(s);n[s]+=1;etichette[row.get(etichetta,'')]+=1;total+=1
    if not total:raise ValueError('CSV vuoto')
    overlap={g:sorted(s) for g,s in gruppi.items() if len(s)>1}
    return {'righe':total,'gruppi':len(gruppi),'split':dict(n),'etichette':dict(etichette),
            'gruppi_condivisi':overlap,'nota':'Assenza di overlap non dimostra indipendenza biologica'}

def parquet(path):
    try:import pyarrow.parquet as pq
    except ImportError as exc:raise RuntimeError('Per il Parquet serve pyarrow') from exc
    p=Path(path);f=pq.ParquetFile(p)
    return {'file':p.name,'byte':p.stat().st_size,'righe':f.metadata.num_rows,
            'gruppi_righe':f.num_row_groups,'schema':str(f.schema),'nota':'Solo metadati, non valida etichette'}

def testo(value, livello=0):
    prefix='  '*livello
    if isinstance(value,dict):return '\n'.join(prefix+str(k).replace('_',' ')+': '+(str(v) if not isinstance(v,(dict,list)) else '\n'+testo(v,livello+1)) for k,v in value.items())
    if isinstance(value,list):return '\n'.join(testo(v,livello) for v in value) or prefix+'Nessuno'
    return prefix+str(value)

def report(result,path):
    return atomic_text(path,'BIOACUSTICA 5.6.10 - RAPPORTO DESCRITTIVO\n'+testo(result)+'\n')

from scientifico_566 import candidati_audio, specie_escluse
from scientifico_565 import valida_ml, duplicati, benchmark, vulnerabilita

def menu():
    while True:
        print('CONTROLLO SCIENTIFICO - 1 WAV, 2 SPLIT CSV, 3 PARQUET, 4 QUALITA TEMPORALE, 5 CATALOGO CSV, 6 AUDIT PARQUET, 7 TEST SPETTRALE, 8 VALIDAZIONE ML, 9 DUPLICATI PCM, 10 BENCHMARK, 11 AUDIT DIPENDENZE, 12 SOMIGLIANZE AUDIO, 13 SPECIE ESCLUSE, 14 DIAGNOSTICA LOCALE, 15 ESPORTA COPPIE DA CHECKPOINT, 0 INDIETRO')
        x=input('Scelta: ').strip()
        if x=='0':return
        try:
            p=input('Percorso cartella WAV: ' if x=='12' else 'Percorso file: ').strip().strip('"') if x not in ('7','11','14') else ''
            if x=='12':
                cp=input('Percorso checkpoint .sqlite3 (nuovo o da riprendere, Invio per automatico): ').strip().strip('"') or None
                budget=int(input('Finestra di lavoro: massimo finestre audio in questa sessione (Invio: 20000): ') or '20000')
                r=candidati_audio(p,limite=budget,checkpoint=cp)
            elif x=='4':
                csv_path=input('Percorso CSV per tutti gli eventi (Invio per solo riepilogo): ').strip().strip('"') or None
                resume=bool(csv_path and input('Riprendere un CSV parziale già esistente? s/n: ').strip().lower()=='s')
                r=finestre_audio(p,eventi_csv=csv_path,riprendi=resume)
            elif x=='14':
                from diagnostica_5610 import diagnosi
                r=diagnosi()
            elif x=='15':
                from somiglianze_5610 import esporta_candidati
                r={'csv':esporta_candidati(p,input('Nuovo percorso CSV: ').strip().strip('"'))}
            else: r=wav(p) if x=='1' else split(p) if x=='2' else parquet(p) if x=='3' else catalogo_csv(p) if x=='5' else audit_parquet(p,input('Colonne metadati separate da virgola: ').split(',')) if x=='6' else spettro_test() if x=='7' else valida_ml(p) if x=='8' else duplicati(p) if x=='9' else benchmark(p) if x=='10' else vulnerabilita() if x=='11' else specie_escluse(p) if x=='13' else None
            if r is None:print('Scelta non valida');continue
            print(testo(r))
            if input('Salvare nuovo rapporto? s/n: ').strip().lower()=='s':
                dest=input('Cartella analisi esistente (Invio per percorso libero): ').strip().strip('"')
                if dest:
                    from datetime import datetime
                    from rapporto_unificato import create
                    root=Path(dest)
                    if not root.is_dir(): raise ValueError('Cartella analisi inesistente')
                    target=root/'Controlli_scientifici'/('controllo_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.txt')
                    print('Salvato',report(r,target)); print('Rapporto unificato aggiornato:',create(root))
                else: print('Salvato',report(r,input('Nuovo percorso .txt: ').strip().strip('"')))
        except KeyboardInterrupt:
            from protezioni_5610 import diagnostica_interruzione
            print('Controllo interrotto.')
            print(diagnostica_interruzione('GENERICO',dettaglio='Interruzione da tastiera durante il controllo.')['testo'])
        except (OSError,ValueError,RuntimeError,csv.Error,ImportError,sqlite3.Error) as e:
            print('Controllo non completato:',e)
            from protezioni_5610 import ErroreProtezione, diagnostica_interruzione
            if isinstance(e,ErroreProtezione):
                print(e.diagnostica()['testo'])
            else:
                print(diagnostica_interruzione('GENERICO',dettaglio=str(e))['testo'])

def main():
    p=argparse.ArgumentParser();p.add_argument('azione',choices=['wav','split','parquet']);p.add_argument('file')
    p.add_argument('--rapporto');a=p.parse_args()
    r={'wav':wav,'split':split,'parquet':parquet}[a.azione](a.file)
    print(testo(r))
    if a.rapporto:report(r,a.rapporto)
if __name__=='__main__':main()
