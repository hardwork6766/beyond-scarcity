import numpy as np, csv,itertools
from pathlib import Path
# Fixed communities; one-dimensional preferences; no intrinsic regime preference.
def run(seed, cost, governance, capacity):
 r=np.random.default_rng(seed); n=100; k=5
 pref=r.random(n); founders=r.random(k); rules=founders.copy(); membership=np.full(n,-1); moves=0; outside=0
 for t in range(60):
  for i in r.permutation(n):
   counts=np.bincount(membership[membership>=0],minlength=k)
   old=membership[i]
   if old>=0: counts[old]-=1
   if old<0: pass
   utility=0.65-np.abs(pref[i]-rules)+0.12*np.log1p(counts)-0.0
   utility[counts>=capacity]=-np.inf
   utility-=cost*(np.arange(k)!=old)*(old>=0)
   scores=np.r_[utility,0.45-cost*(old>=0)]+r.gumbel(0,.12,k+1)
   new=int(np.argmax(scores)); new=new if new<k else -1
   moves+=new!=old; membership[i]=new
  if governance=='median':
   for j in range(k):
    p=pref[membership==j]
    if len(p): rules[j]=np.median(p)
  if t>=30: outside+=np.mean(membership<0)
 counts=np.bincount(membership[membership>=0],minlength=k)
 return dict(seed=seed,cost=cost,governance=governance,capacity=capacity,outside=outside/30,largest=counts.max()/n,fit=np.mean([abs(pref[i]-rules[j]) for i,j in enumerate(membership) if j>=0]) if counts.sum() else np.nan,moves=moves/(n*60),drift=np.mean(abs(rules-founders)))
if __name__=='__main__':
 rows=[run(s,c,g,b) for s,c,g,b in itertools.product(range(8),[0,.35],['founder','median'],[25,100])]
 with open(Path(__file__).with_name('results.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
