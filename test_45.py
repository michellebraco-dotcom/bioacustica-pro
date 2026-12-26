from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import numpy as np
from confronto_creste_dtw import dtw_distance,compare_csv

def main():
    t=np.linspace(0,1,80);a=500+500*t
    assert dtw_distance(a,a)<1e-9
    assert dtw_distance(a,2*a)>10
    with TemporaryDirectory() as td:
        root=Path(td)
        for name,tt in [('a',np.linspace(0,1,80)),('b',np.linspace(0,2,120))]:
            with (root/(name+'.csv')).open('w',newline='') as fh:
                w=csv.writer(fh);w.writerow(['tempo_s','frequenza_hz'])
                w.writerows(zip(tt,500+500*tt/tt[-1]))
        report=compare_csv(root/'a.csv',root/'b.csv',root/'out')
        assert report.exists()
        assert '0.0000' in report.read_text()
    print('4.5: DTW identico, trasposizione, tempi diversi, rapporto accessibile OK')
if __name__=='__main__':main()
