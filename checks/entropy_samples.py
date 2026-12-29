"""Recompute small blocks directly from the Bloch matrices. No plotting inputs used."""
import json
import sys
from pathlib import Path
import math
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from models import point, entropy_ev, breaks_for
import idplib as L

def load(stem):
    return json.loads((root/"data/inputs"/(stem+".json")).read_text())

def check_scan(name):
    records=load(name)
    selected=[v for v in records.values() if v["ell"]==128 and v["x"] in (0,1,8)]
    errors=[]
    for v in selected:
        fresh,_=point(v["model"],v["r0"],v["ell"],v["x"]/v["ell"])
        errors.append(abs(fresh["S"]-v["S"]))
    print(name,len(errors),"max absolute entropy error",max(errors),flush=True)
    if len(errors)!={"scanA":18,"scanM":78}[name] or max(errors)>1e-8:
        raise ValueError(name)

def check_tables():
    for path in ("A_r050","B","C"):
        table=load("S_table_"+path)
        errors=[]
        ell=64
        j=table["ell"].index(ell)
        for i,k in enumerate(table["kstar"]):
            if k==0: continue
            hk,_=getattr(L,"path_"+path[0])(k)
            fresh=entropy_ev(hk,ell,breaks_for(hk,0,k),k0=0,ks=k)[0]
            reference=table["S"][j][i] if path.startswith("A") else table["S"][i][j]
            errors.append(abs(fresh-reference))
        if path.startswith("A"):
            _,params=L.path_A(0)
            for i,q in enumerate(table["q"]):
                params["Dl"]=-2*math.cosh(q)
                def hk(k): return L.saw_block(k,**params)
                fresh=entropy_ev(hk,ell,breaks_for(hk,0,0),k0=0)[0]
                errors.append(abs(fresh-table["S_gapped"][j][i]))
        print(path,len(errors),"max absolute entropy error",max(errors),flush=True)
        if max(errors)>1e-8: raise ValueError(path)

if __name__=="__main__":
    check_tables()
    check_scan("scanA")
    check_scan("scanM")
