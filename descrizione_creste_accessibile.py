"""Descrizione testuale accessibile delle creste gia calcolate, senza rianalizzare audio."""
import csv
from pathlib import Path

def _num(value):
    try:
        x=float(value)
        return x if __import__('math').isfinite(x) else None
    except (TypeError, ValueError): return None

def _load(path):
    try:
        with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    except (OSError, UnicodeError, csv.Error): return []

def describe(root, limit=20):
    root=Path(root)
    event_rows=_load(root/'creste_spettrali.csv')
    global_rows=_load(root/'creste_intervallo_completo.csv')
    rows=event_rows if event_rows else global_rows
    scope='per evento' if event_rows else 'intervallo completo'
    if not rows: return 'Nessun dato tabellare sulle creste disponibile.'
    result=[f'Creste spettrali: {len(rows)} tracce ({scope}).',
            'Le tracce sono candidate spettrali: non equivalgono a vocalizzazioni, individui o armoniche confermate.']
    good=[]
    for r in rows:
        start=_num(r.get('inizio_s'));end=_num(r.get('fine_s'))
        f1=_num(r.get('frequenza_iniziale_hz'));f2=_num(r.get('frequenza_finale_hz'))
        med=_num(r.get('frequenza_mediana_hz'))
        slope=_num(r.get('pendenza_hz_secondo',r.get('pendenza_hz_s')))
        if None in (start,end,f1,f2) or end<start or min(f1,f2)<0:continue
        good.append((r,start,end,f1,f2,med,slope))
    result.append(f'Tracce con dati temporali e frequenze validi: {len(good)} su {len(rows)}.')
    if len(good)>limit:result.append(f'Descrizioni individuali limitate alle prime {limit} tracce in ordine di esportazione; tutte restano nei CSV.')
    for i,(r,start,end,f1,f2,med,slope) in enumerate(good[:limit],1):
        delta=f2-f1
        if abs(delta)<max(2.,0.02*max(f1,f2)):trend='approssimativamente stabile agli estremi'
        else:trend='crescente' if delta>0 else 'decrescente'
        prefix=f"Evento {r['evento']}, " if r.get('evento') else ''
        s=f"{prefix}cresta {r.get('traccia') or i}: da {f1:.1f} a {f2:.1f} Hz, inizio {start:.3f} s, fine {end:.3f} s, durata {end-start:.3f} s; andamento {trend}"
        if med is not None:s+=f'; frequenza mediana {med:.1f} Hz'
        if slope is not None:s+=f'; pendenza stimata {slope:.1f} Hz/s'
        result.append(s+'.')
    result.append('Andamento basato sulle frequenze iniziale e finale: non descrive necessariamente ogni oscillazione interna.')
    result.append('Relazioni armoniche: non valutate automaticamente; rapporti di frequenza interi da soli non dimostrano una sorgente comune.')
    return '\n'.join(result)
