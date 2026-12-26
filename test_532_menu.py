"""Test non interattivo dei percorsi del menu accessibile."""
import io,contextlib
from unittest.mock import patch
import laboratorio_bioacustica_pro as app

def drive(keys):
    calls=[]
    with patch('builtins.input',side_effect=keys),patch.object(app,'interactive_comparisons',side_effect=lambda:calls.append('confronto')),patch.object(app,'interactive_legacy',side_effect=lambda x:calls.append(x)),patch.object(app,'interactive_ml',side_effect=lambda:calls.append('ml')):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            app.interactive()
    return calls,out.getvalue()

calls,out=drive(['3','0'])
assert calls==['confronto']
assert 'Analisi automatica completa di una registrazione' not in out
assert out.count('MENU PRINCIPALE')==2
calls,out=drive(['1','1','0','4','1','0','5','1','0','6','3','0','0'])
assert calls==['1','11','ml','4'],calls
assert 'MENU STORICO' not in out
calls,out=drive(['2','0','0'])
assert calls==[] and 'RISULTATI E PROGETTI' in out
print('5.3.2 MENU: confronto diretto, sezioni 1/2/4/5/6, navigazione indietro e assenza menu storico OK')
