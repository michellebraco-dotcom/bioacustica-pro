from pathlib import Path
import tempfile,csv,sys
sys.path.insert(0,str(Path(__file__).parent))
from rapporto_unificato import create
from report_f0_ml import export
with tempfile.TemporaryDirectory() as td:
    root=Path(td); ml=root/'Intelligenza_acustica_3_0'; ml.mkdir()
    (root/'rapporto_accessibile.txt').write_text('Acustica completa',encoding='utf-8')
    (ml/'rapporto_automatico_ml.txt').write_text('Clustering esplorativo',encoding='utf-8')
    (ml/'rapporto_sequenze.txt').write_text('Sequenze analizzate',encoding='utf-8')
    with (root/'stime_fondamentale.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['evento','tempo_s','consenso_candidato_hz','metodi_concordi']);w.writerow([1,0.2,150,3])
    with (ml/'caratteristiche_eventi.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','centroid']);w.writerow([1,123])
    export(root,root)
    assert (root/'rapporto_f0_e_creste.txt').exists()
    assert not (ml/'rapporto_f0_e_creste.txt').exists()
    text=create(root).read_text(encoding='utf-8')
    for expected in ['Acustica completa','Clustering esplorativo','Sequenze analizzate','150','centroid: 123','ALLEGATO INTEGRALE']:
        assert expected in text,expected
    print('OK: F0 fuori dal ML, dati integrali nel rapporto unificato')
