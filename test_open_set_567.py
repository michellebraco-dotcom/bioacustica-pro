import csv,tempfile
from pathlib import Path
from scientifico_566 import specie_escluse
with tempfile.TemporaryDirectory() as t:
 p=Path(t)/'features.csv'
 with p.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['specie','gruppo','f_x','f_y'])
  for k in range(3):
   for g in range(20):
    for j in range(3):w.writerow([str(k),f'{k}-{g}',k*10+g*.01,j*.02])
 r=specie_escluse(p);assert len(r['prove'])==3;assert all(x['rifiuto_sconosciuti']>=.9 for x in r['prove']);print(r)
