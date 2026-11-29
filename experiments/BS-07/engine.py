import numpy as np, csv,itertools
from pathlib import Path
# 256 agents, four levels of groups of four; matched shocks
rows=[]
for seed in range(30):
 r=np.random.default_rng(seed); willingness=r.uniform(0,1,256); shock=r.random(256); nodefail=r.random(64)
 for mode,t,s in itertools.product(['central','federated'],[.1,.3,.6,.9],[0,.25,.5]):
  active=shock>=s
  contribution=t*active*(1 if mode=='central' else willingness>=.3)
  # same resources, coordination cost and technology; central uses one hub, federation 64 local hubs
  before=contribution.sum()*.95
  if mode=='central': after=before*(nodefail[0]>=s)
  else: after=(contribution.reshape(64,4).sum(1)*(nodefail>=s)).sum()*.95
  rows.append(dict(seed=seed,mode=mode,transfer=t,shock=s,potential=before,output=after,retained=1-contribution.mean(),retention=after/before if before else 0))
with open(Path(__file__).with_name('results.csv'),'w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for m in ['central','federated']:
 for s in [0,.25,.5]:
  a=[x for x in rows if x['mode']==m and x['transfer']==.3 and x['shock']==s];print(m,s,*[round(np.mean([x[k] for x in a]),3) for k in ['potential','output','retained','retention']])
