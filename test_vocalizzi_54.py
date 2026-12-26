import csv
import tempfile
from pathlib import Path
from riconoscimento_vocalizzi_54 import extract,compare,evaluate,save_report
base=Path(__file__).resolve().parent
result=extract(base/'balena_campione_test.wav')
assert result['eventi']
assert all(0<=e['inizio_s']<e['fine_s'] for e in result['eventi'])
comparison=compare(result,[result])
assert len(comparison['confronti'])==len(result['eventi'])
assert all(m['corrispondenze'][0]['somiglianza_descrittiva']==1.0 for m in comparison['confronti'])
with tempfile.TemporaryDirectory() as temp:
    ann=Path(temp)/'annotazioni.csv'
    with ann.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['inizio_s','fine_s'])
        for e in result['eventi']:writer.writerow([e['inizio_s'],e['fine_s']])
    metrics=evaluate(result,ann)
    assert metrics['f1']==1.0
    # Nessuna sovrapposizione: F1 deve essere zero, non un valore assente.
    ann.write_text('inizio_s,fine_s\n1000,1001\n', encoding='utf-8')
    assert evaluate(result,ann)['f1']==0.0
    out=Path(temp)/'rapporto.json'
    save_report(result,out)
    assert out.exists()
    try:save_report(result,out)
    except FileExistsError:pass
    else:raise AssertionError('Non deve sovrascrivere')
print('TEST 5.4 SUPERATI: rilevamento, confronto, validazione, salvataggio senza sovrascrittura')
