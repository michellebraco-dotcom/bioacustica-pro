"""Gate operativo condiviso fra addestramento, esclusione delle specie e predizione."""
import numpy as np

def partitions(x,y,g):
    from sklearn.model_selection import GroupShuffleSplit
    expected=set(y)
    if min((len(set(g[y==k])) for k in expected),default=0)<4: return None
    for a,b in GroupShuffleSplit(n_splits=80,test_size=.4,random_state=42).split(x,y,g):
        if set(y[a])!=expected or set(y[b])!=expected or min(len(set(g[a][y[a]==k])) for k in expected)<2: continue
        if len(set(g[b]))<2: continue
        for c,d in GroupShuffleSplit(n_splits=30,test_size=.5,random_state=43).split(x[b],y[b],g[b]):
            c,d=b[c],b[d]
            if set(y[c])==expected and set(y[d])==expected:
                assert not(set(g[a])&set(g[c]) or set(g[a])&set(g[d]) or set(g[c])&set(g[d]))
                return a,c,d
    return None

def fit_gate(x,y,g,a,c,pipe):
    m=pipe().fit(x[a],y[a])
    imp,sc,cl=[v for _,v in m.steps]
    z=sc.transform(imp.transform(x[a]))
    centers=np.array([z[y[a]==k].mean(0) for k in cl.classes_])
    scales=np.array([np.maximum(z[y[a]==k].std(0),.05) for k in cl.classes_])
    gate=dict(imputer_medians=imp.statistics_.tolist(),scaler_mean=sc.mean_.tolist(),
        scaler_scale=sc.scale_.tolist(),coefficients=cl.coef_.tolist(),intercepts=cl.intercept_.tolist(),
        centers=centers.tolist(),scales=scales.tolist(),train_groups=len(set(g[a])),calibration_groups=len(set(g[c])))
    pr,dist=gate_scores(x[c],list(cl.classes_),gate)
    # Bonferroni: split the nominal 5% refusal budget across the two gates.
    # Empirical calibration, no conformal or population-level guarantee.
    gate.update(probability=float(np.quantile(pr.max(1),.025,method='lower')),
                distance=float(np.quantile(dist,.975,method='higher')),
                nominal_combined_refusal=.05,calibration_events=len(c))
    gate['calibration_refusal']=float(refused(pr,dist,gate).mean())
    return gate,list(cl.classes_)

def gate_scores(x,classes,gate):
    n=x.shape[1]; k=len(classes)
    med,mean,scale,coef,inter,centers,scales=[np.asarray(gate[v],float) for v in
        ('imputer_medians','scaler_mean','scaler_scale','coefficients','intercepts','centers','scales')]
    if (med.shape!=(n,) or mean.shape!=(n,) or scale.shape!=(n,) or centers.shape!=(k,n)
        or scales.shape!=(k,n) or coef.shape not in ([(1,n),(2,n)] if k==2 else [(k,n)])
        or inter.shape!=(coef.shape[0],) or not all(np.isfinite(v).all() for v in (med,mean,scale,coef,inter,centers,scales))
        or (scale<=0).any() or (scales<=0).any()): raise ValueError('Parametri open-set non validi')
    with np.errstate(over='ignore',invalid='ignore'):
        z=(np.where(np.isfinite(x),x,med)-mean)/scale
        s=z@coef.T+inter
        if not np.isfinite(z).all() or not np.isfinite(s).all(): raise ValueError('Overflow numerico nel modello')
        if k==2 and s.shape[1]==1:
            p=1/(1+np.exp(-np.clip(s[:,0],-80,80))); pr=np.column_stack((1-p,p))
        else:
            exp=np.exp(np.clip(s-s.max(1,keepdims=True),-80,80)); pr=exp/exp.sum(1,keepdims=True)
        ix=pr.argmax(1); dist=np.sqrt(np.mean(((z-centers[ix])/scales[ix])**2,axis=1))
    if not np.isfinite(dist).all(): raise ValueError('Distanze non finite')
    return pr,dist

def refused(pr,dist,gate,threshold=None):
    low=float(gate['probability']); high=float(gate['distance'])
    if not 0<=low<=1 or not np.isfinite(high) or high<0: raise ValueError('Calibrazione open-set non valida')
    if threshold is not None:
        low=float(threshold)
        if not .5<=low<1: raise ValueError('Soglia valida nell intervallo [0.5,1)')
    return (pr.max(1)<low)|(dist>high)

def metrics(x,y,g,classes,gate):
    pr,dist=gate_scores(x,classes,gate); r=refused(pr,dist,gate)
    correct=np.asarray(classes)[pr.argmax(1)]==y
    return dict(n_noti=len(y),gruppi_test=len(set(g)),rifiuto_noti=float(r.mean()),
        copertura=float((~r).mean()),accuratezza_accettati=float(correct[~r].mean()) if (~r).any() else None,
        accuratezza_noti_inclusi_rifiuti=float((correct&~r).mean()),
        accuratezza_noti=float(np.mean([correct[y==k].mean() for k in set(y)])),
        per_classe={str(k):dict(n=int((y==k).sum()),copertura=float((~r[y==k]).mean()),
                               corrette_e_accettate=float((correct[y==k]&~r[y==k]).mean())) for k in sorted(set(y))})

def evaluate(x,y,g,pipe):
    """Il modello salvato è esattamente il modello testato, senza riaddestramento."""
    split=partitions(x,y,g)
    if split is None: return None,dict(stato='non_valutabile',motivo='Servono almeno quattro gruppi per classe e tre partizioni disgiunte con tutte le classi')
    a,c,d=split; gate,classes=fit_gate(x,y,g,a,c,pipe)
    report=dict(stato='valutato_internamente',gruppi_train=sorted(set(g[a])),gruppi_calibrazione=sorted(set(g[c])),
        gruppi_test_id=sorted(set(g[d])),soglia_probabilita=gate['probability'],soglia_distanza=gate['distance'],
        rifiuto_calibrazione=gate['calibration_refusal'],**metrics(x[d],y[d],g[d],classes,gate),
        nota='Test interno su gruppi non usati per fit o soglie; nessuna validazione biologica esterna. Punteggi non calibrati come probabilità.')
    return gate,report

def leave_one_class_out(x,y,g,pipe):
    out=[]; omitted=[]
    for unknown in sorted(set(y)):
        u=y==unknown
        known=np.flatnonzero(~u & ~np.isin(g,g[u]))
        if len(set(y[known]))<2 or set(y[known])!=set(y)-{unknown}: omitted.append(str(unknown)); continue
        part=partitions(x[known],y[known],g[known])
        if part is None: omitted.append(str(unknown)); continue
        a,c,d=[known[i] for i in part]
        gate,classes=fit_gate(x,y,g,a,c,pipe)
        pu,du=gate_scores(x[u],classes,gate); ru=refused(pu,du,gate)
        out.append(dict(specie_esclusa=str(unknown),n_sconosciuti=int(u.sum()),gruppi_sconosciuti=len(set(g[u])),
          gruppi_train=len(set(g[a])),gruppi_calibrazione=len(set(g[c])),rifiuto_calibrazione=gate['calibration_refusal'],
          soglia_probabilita=gate['probability'],soglia_distanza=gate['distance'],rifiuto_sconosciuti=float(ru.mean()),
          **metrics(x[d],y[d],g[d],classes,gate)))
    return dict(prove=out,specie_non_valutabili=omitted,nota='Esclusione per specie con lo stesso gate operativo; gruppi disgiunti, specie esclusa mai usata nella taratura. Non è conferma biologica.')
