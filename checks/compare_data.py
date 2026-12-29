"""Compare regenerated numerical outputs to the distributed references."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "fig1": "map_G one_percent_lines",
    "fig2": "panel_b panel_b_idps panel_a_gapped panel_e_A",
    "fig3": "points curves finite_size limit ratios",
    "fig4": "panel_a_infidelity panel_b_sine_eigs panel_c_entropy",
    "figS1": "panel_cd_lines panel_cd_paths",
    "figS2": "panel_a_gapped panel_d spectra/panel_e_A spectra/panel_e_B spectra/panel_e_C",
    "figS5": "finite_size limit ep_law",
    "tables": "S2 S3_numeric",
}

def compare(new, slow=True):
    ref = ROOT / "data"
    def numbers(a,b,limit):
        if a.shape!=b.shape or not np.array_equal(np.isnan(a),np.isnan(b)) or np.isinf(a).any() or np.isinf(b).any():
            raise ValueError(f"{name}: shapes or nonfinite values")
        mask=~np.isnan(a)
        if not mask.all():
            print(name, "matching excluded entries", int((~mask).sum()))
        err=float(np.max(abs(a[mask]-b[mask])))
        if err>limit:
            raise ValueError(f"{name}: {err} exceeds {limit}")
        return err
    for folder,files in FILES.items():
        worst=0
        count=0
        for stem in files.split():
            name=f"{folder}/{stem}.csv"
            def read(base):
                with (base/name).open() as f:
                    rows=list(csv.reader(line for line in f if not line.startswith("#")))
                start=1 if stem=="S3_numeric" else 0
                return rows[0], [row[:start] for row in rows[1:]], np.array([row[start:] for row in rows[1:]],float)
            h,k,x=read(ref)
            hh,kk,y=read(new)
            if h!=hh or k!=kk: raise ValueError(name)
            worst=max(worst,numbers(x,y,2e-9))
            count+=len(x)
        print(folder,count,"CSV rows, max absolute difference",worst)
    for name in ("figS1/panel_cd_points.json","fig3/meta.json","figS5/meta.json"):
        a,b=[json.loads((d/name).read_text()) for d in (ref,new)]
        for key in (("c","d") if "points" in name else ("two_zeta_r0",)):
            if a[key]!=b[key]: raise ValueError((name,key))
    if not slow: return
    for name in ("figS3/threeband.npz","figS6/results.npz","figS6/sweep.npz"):
        with np.load(ref/name) as a, np.load(new/name) as b:
            if set(a.files)!=set(b.files): raise ValueError(name)
            worst=0
            for key in a.files:
                x,y=a[key],b[key]
                if key=="rows":
                    x,y=[z[np.lexsort((z[:,1],z[:,0]))] for z in (x,y)]
                    if len(x)!=42 or len(np.unique(x[:,:2],axis=0))!=42 or not np.array_equal(x[:,:2],y[:,:2]):
                        raise ValueError("Mismatched three-band parameter grid")
                    print("S3 entropy",numbers(x[:,3],y[:,3],1e-9),
                          "scaled residual",numbers(x[:,5],y[:,5],1e-7))
                    x,y=[np.delete(z,5,axis=1) for z in (x,y)]
                worst=max(worst,numbers(x,y,1e-9))
            print(name,len(a.files),"arrays, max absolute difference (scaled residual separate)",worst)

if __name__=="__main__":
    compare(Path(sys.argv[1]),"--quick" not in sys.argv)
