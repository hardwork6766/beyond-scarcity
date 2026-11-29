import csv, math, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for i in range(1,8):
    src=ROOT/'experiments'/f'BS-{i:02}'
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'run'; shutil.copytree(src,d)
        name='smoke.csv' if i==1 else 'feedback.csv' if i==2 else 'results.csv'
        script='feedback.py' if i==2 else 'sim.py' if i in (3,4,5) else 'engine.py'
        args=['--repeats','5','--steps','200','--output',name] if i==1 else []
        (d/name).unlink()
        subprocess.run([sys.executable,script,*args],cwd=d,check=True)
        def read(p):
            with p.open() as f: return list(csv.DictReader(f))
        a,b=read(src/name),read(d/name)
        def eq(x,y):
            try: return math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-10)
            except ValueError: return x==y
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(eq(x[k],y[k]) for k in x) for x,y in zip(a,b)), f'BS-{i:02} mismatch'
        print(f'BS-{i:02}: verified {len(a)} rows')
