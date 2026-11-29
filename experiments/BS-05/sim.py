import numpy as np, csv, itertools
from pathlib import Path
# Exploratory model: inherited effort rule, governance, exit penalty.
def run(seed, entry, target, lock):
 r=np.random.default_rng(seed); n=80; T=100
 pref=r.random(n); member=np.full(n,-1); games={}; gid=0; births=0; hist=[]
 for t in range(T):
  if t==50: pref=(pref+.4)%1
  for i in r.permutation(n):
   old=member[i]; ids=list(games); counts=dict(zip(*np.unique(member[member>=0],return_counts=True)))
   penalty=games[old][2] if old>=0 else 0
   # founding copies incumbent rules with mutation, or draws initial rules
   parent=games[old] if old>=0 else (games[ids[r.integers(len(ids))]] if ids else (pref[i],int(r.integers(2)),lock))
   effort=float(np.clip(parent[0]+r.normal(0,.15),0,1)); gov=parent[1] if r.random()>.1 else 1-parent[1]
   scores=[.35-penalty,.65-abs(pref[i]-effort)-entry-penalty]
   scores += [.65-abs(pref[i]-games[j][0])+.10*np.log1p(counts[j]-(j==old))+.25*min(1,counts[j]*games[j][0]/target)-(penalty if j!=old else 0) for j in ids]
   k=int(np.argmax(np.array(scores)+r.gumbel(0,.12,len(scores))))
   if k==1: new=gid; gid+=1; births+=1; games[new]=[effort,gov,lock]
   else: new=-1 if k==0 else ids[k-2]
   member[i]=new
   if old>=0 and old!=new and not np.any(member==old): del games[old]
  output=0; successes=0; mismatch=0; regret=0; collective=0
  for j,g in games.items():
   ix=np.flatnonzero(member==j)
   if g[1]: g[0]=float(np.median(pref[ix]))
   output+=len(ix)*g[0]; successes+=len(ix)*g[0]>=target; mismatch+=np.abs(pref[ix]-g[0]).sum(); collective+=len(ix)*g[1]
  for i,j in enumerate(member):
   if j>=0: regret+=max(0,abs(pref[i]-games[j][0])-min([abs(pref[i]-g[0]) for g in games.values()]+[.30]))
  hist.append([output/n,successes,mismatch/max(1,(member>=0).sum()),regret/n,collective/n,len(games),(member>=0).mean()])
 vals=np.mean(hist[-20:],axis=0)
 return dict(seed=seed,entry=entry,target=target,lock=lock,births=births,**dict(zip(['output','successes','mismatch','regret','collective','games','participation'],vals)))
if __name__=='__main__':
 rows=[run(s,e,t,l) for s,e,t,l in itertools.product(range(6),[0,.4],[5,20],[0,.35])]
 with open(Path(__file__).with_name('results.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
