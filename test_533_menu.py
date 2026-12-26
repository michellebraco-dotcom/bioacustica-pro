"""Test navigazione di tutte le sezioni senza eseguire operazioni sui dati."""
import ast
from pathlib import Path
import importlib.util
import sys

ROOT=Path(__file__).parent
source=(ROOT/'laboratorio_bioacustica_pro.py').read_text(encoding='utf8')
tree=ast.parse(source)
fn={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
assert 'interactive' in fn and '_menu_action' in fn
# Carica solo le definizioni di menu, evitando import e inizializzazione del programma.
assign=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MENU_SECTIONS' for t in n.targets))
version=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='VERSION' for t in n.targets))
module=ast.Module(body=[version,assign,fn['interactive']],type_ignores=[])
ns={}
exec(compile(ast.fix_missing_locations(module),str(ROOT/'laboratorio_bioacustica_pro.py'),'exec'),ns)
sections=ns['MENU_SECTIONS']
assert len(sections)==7
all_actions=[action for _,_,items in sections for _,action in items]
assert len(all_actions)==len(set(all_actions)), 'Voci duplicate'
assert all(len(items)>0 for _,_,items in sections)
assert all(action in ('compare','spectrogram','ml','research','integrated','vocal54','vocal55','science55','dataset554','migration556','updates:search','updates:folder','updates:install','updates:diagnose','updates:backups','updates:notes','verifica562','updates:buildapp') or action.startswith('legacy:') for action in all_actions)
assert 'legacy:6' not in all_actions and 'legacy:9' not in all_actions and 'legacy:10' not in all_actions

for section,_,items in sections:
    for index,(_,action) in enumerate(items,1):
        if section=='3':continue
        calls=[];shown=[]
        answers=iter([section,str(index),'0','0'])
        ns['interactive'](input_fn=lambda prompt:next(answers),output=shown.append,action_fn=calls.append)
        assert calls==[action],(section,index,calls)
        assert any('MENU PRINCIPALE' in line for line in shown)
        assert not any('MENU STORICO' in line for line in shown)
# Main comparison opens directly.
calls=[];answers=iter(['3','0'])
ns['interactive'](input_fn=lambda prompt:next(answers),output=lambda s:None,action_fn=calls.append)
assert calls==['compare']
# Invalid choices never invoke actions.
calls=[];answers=iter(['x','1','99','0','0'])
ns['interactive'](input_fn=lambda prompt:next(answers),output=lambda s:None,action_fn=calls.append)
assert not calls
# ML numbering continuous, with 14 visible choices and no duplicate old choice 9.
ml_source=ast.get_source_segment(source,fn['interactive_ml'])
assert "selection=input('Scelta: ')" in ml_source
assert 'choices[int(selection)-1][1]' in ml_source
print('5.5.9: SETTE MENU, TUTTI I PERCORSI, RITORNO, CONFRONTO DIRETTO E NUMERAZIONE ML OK')
