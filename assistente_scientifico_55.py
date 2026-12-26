"""Assistente scientifico locale, deterministico, senza modelli linguistici o rete."""
import math

def advise(question, metrics=None):
    """Suggerimenti metodologici basati su parole chiave e misure fornite."""
    q = question.casefold().strip()
    if not q:
        raise ValueError('Inserire una domanda o un obiettivo')
    m = metrics or {}
    lines = ['ASSISTENTE SCIENTIFICO - SUPPORTO METODOLOGICO (NON DIAGNOSI AUTOMATICA)']
    if any(k in q for k in ('specie','classific','riconosc')):
        lines.append('Per attribuire una specie servono etichette affidabili, registrazioni indipendenti e una matrice di confusione. Una somiglianza non prova identita biologica.')
    if any(k in q for k in ('separ','sovrappost','sorgent')):
        lines.append('La decomposizione NMF produce componenti spettrali, non individui isolati. Verificare con segnali di riferimento e ascolto; evitare conclusioni sulle sorgenti.')
    if any(k in q for k in ('confront','statistic','differenz','ipotes')):
        lines.append('Definire prima ipotesi, unita indipendente, variabile di risposta e fattori confondenti. Evitare pseudoreplicazione tra vocalizzi della stessa sessione.')
    if any(k in q for k in ('rumor','qualit','clipping','registr')):
        lines.append('Controllare clipping, rumore, frequenza di campionamento, banda utile, idrofono e condizioni di registrazione.')
    if not len(lines)>1:
        lines.append('Specificare obiettivo, specie/ipotesi, tipo di registrazione, unita di campionamento e annotazioni disponibili.')
    if 'percentuale_campioni_vicini_al_limite' in m:
        v = float(m['percentuale_campioni_vicini_al_limite'])
        if not math.isfinite(v) or v<0 or v>100: raise ValueError('Clipping non valido')
        if v>0.1: lines.append('ATTENZIONE: quota di campioni vicini al limite elevata; verificare possibile saturazione.')
    lines.append('I suggerimenti sono regole esplicite, non inferenze di un modello scientifico addestrato. Confermare con esperti e letteratura.')
    return '\n'.join(lines)

def interactive():
    from separazione_sperimentale_55 import decompose_wav
    while True:
        print('\nSTRUMENTI SCIENTIFICI 5.5\n1. Decomposizione spettrale sperimentale WAV\n2. Assistente metodologico accessibile\n0. Indietro')
        choice = input('Scelta: ').strip()
        if choice == '0': return
        try:
            if choice == '1':
                src = input('Percorso WAV originale: ').strip().strip('"')
                dest = input('Cartella nuova per componenti: ').strip().strip('"')
                n = int(input('Numero componenti (2-4, invio=2): ').strip() or '2')
                result = decompose_wav(src,dest,n)
                for path in result['componenti']: print('Creato:',path)
                print(result['avvertenza'])
            elif choice == '2':
                print(advise(input('Domanda scientifica: ')))
            else: print('Scelta non valida')
        except (OSError, ValueError, ImportError) as exc:
            print('Operazione non completata:',exc)
