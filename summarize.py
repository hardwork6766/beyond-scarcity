import csv, statistics as s
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
keys=[['M','C','A','kind'],['capacity','beta','memory'],['cost','governance','capacity'],['entry','shock'],['entry','target','lock'],['tech','growth','redundancy','barrier'],['mode','transfer','shock']]
out=['# Archived results by condition','', 'Cells report mean ± sample standard deviation; descriptive only. Independent unit: run.','']
for i,ks in enumerate(keys,1):
 d=root/'experiments'/f'BS-{i:02}'; f=next(d.glob('*.csv'))
 with f.open() as h: rows=list(csv.DictReader(h))
 groups=defaultdict(list)
 for r in rows: groups[tuple(r[k] for k in ks)].append(r)
 metrics=[k for k in rows[0] if k not in ks+['seed']]
 out += [f'## BS-{i:02} — {len(rows)} runs','', '| '+' | '.join(ks+['n']+metrics)+' |','| '+' | '.join(['---']*(len(ks)+1+len(metrics)))+' |']
 for k,g in sorted(groups.items()):
  vals=[]
  for m in metrics:
   x=[float(r[m]) for r in g]; vals.append(f'{s.mean(x):.5g} ± {s.stdev(x):.4g}')
  out.append('| '+' | '.join(list(k)+[str(len(g))]+vals)+' |')
 out.append('')
(root/'RESULTS.md').write_text('\n'.join(out),encoding='utf-8')
