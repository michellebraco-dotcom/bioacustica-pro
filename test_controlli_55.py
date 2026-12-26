from pathlib import Path
from controlli_scientifici_55 import quality_report, compare_groups, scientific_guidance
p=Path(__file__).parent/'balena_campione_test.wav'
r=quality_report(p)
assert r['durata_s']>0 and r['campionamento_hz']>0
s=compare_groups([1,2,3,4],[5,6,7,8],199)
assert 0<=s['p_permutazione']<=1
assert 'NON implementata' in scientific_guidance()
print('TEST CONTROLLI SCIENTIFICI 5.5 SUPERATO')
