#!/usr/bin/env python3
"""Confronto DTW esplorativo di due traiettorie tempo-frequenza; non identifica specie."""
import csv,math,json,os,tempfile
from pathlib import Path
import numpy as np

def load_curve(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as fh:
        reader=csv.DictReader(fh)
        fields=reader.fieldnames or []
        def find(names):
            for n in names:
                if n in fields:return n
            raise ValueError('Manca colonna tempo/frequenza. Colonne disponibili: '+str(fields))
        tc=find(('tempo_s','time_s','t_s','time','tempo','time_seconds'))
        fc=find(('frequenza_hz','frequency_hz','freq_hz','frequency','hz'))
        rows=[(float(r[tc]),float(r[fc])) for r in reader]
    if len(rows)<3 or not all(math.isfinite(t) and math.isfinite(f) and f>0 for t,f in rows):
        raise ValueError('Servono almeno tre punti validi con frequenze positive')
    a=np.array(rows,dtype=float)
    if np.any(np.diff(a[:,0])<=0):raise ValueError('Tempi non strettamente crescenti')
    return a

def normalized_curve(curve,points=128):
    t=curve[:,0];u=(t-t[0])/(t[-1]-t[0]);grid=np.linspace(0,1,points)
    return np.interp(grid,u,curve[:,1])

def dtw_distance(a,b,band=24):
    """DTW a finestra Sakoe-Chiba, costo in semitoni, media lungo il cammino."""
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    n,m=len(a),len(b)
    if not n or not m or np.any(a<=0) or np.any(b<=0):raise ValueError('Frequenze non valide')
    band=max(int(band),abs(n-m))
    costs=np.full((n+1,m+1),np.inf);steps=np.zeros((n+1,m+1),dtype=int);costs[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-band),min(m,i+band)+1):
            choices=((costs[i-1,j],steps[i-1,j]),(costs[i,j-1],steps[i,j-1]),(costs[i-1,j-1],steps[i-1,j-1]))
            val,count=min(choices,key=lambda z:z[0])
            if math.isfinite(val):
                costs[i,j]=val+abs(12*math.log2(a[i-1]/b[j-1]));steps[i,j]=count+1
    if not steps[n,m]:raise ValueError('Allineamento impossibile')
    return float(costs[n,m]/steps[n,m])

def compare_csv(first,second,output):
    a=load_curve(first);b=load_curve(second)
    x=normalized_curve(a);y=normalized_curve(b)
    d=dtw_distance(x,y)
    out=Path(output).expanduser();out.mkdir(parents=True,exist_ok=True)
    data={'csv_a':str(first),'csv_b':str(second),'punti_a':len(a),'punti_b':len(b),
          'durata_a_s':float(a[-1,0]-a[0,0]),'durata_b_s':float(b[-1,0]-b[0,0]),
          'distanza_dtw_semitoni':d,'punti_ricampionati':128,'banda_dtw':24,
          'avvertenza':'Distanza descrittiva, non probabilita o prova di identita biologica. Confrontare creste omologhe e bande compatibili.'}
    for filename,content in [('confronto_creste_dtw.json',json.dumps(data,ensure_ascii=False,indent=2)),
        ('confronto_creste_dtw_accessibile.txt',
        f"CONFRONTO TRAIETTORIE DTW\nPunti: {len(a)} e {len(b)}\nDurate: {data['durata_a_s']:.3f} e {data['durata_b_s']:.3f} secondi\nDistanza media DTW: {d:.4f} semitoni\nValori minori indicano maggiore somiglianza della frequenza nel tempo.\n{data['avvertenza']}\n")]:
        tmp=None
        try:
            with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=out,delete=False) as fh:
                tmp=Path(fh.name);fh.write(content)
            os.replace(tmp,out/filename)
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)
    return out/'confronto_creste_dtw_accessibile.txt'
