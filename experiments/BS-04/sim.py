import numpy as np, csv,itertools
from pathlib import Path

def run(seed, entry, shock):
 r=np.random.default_rng(seed); n=100; T=100
 pref=r.random(n); membership=np.full(n,-1); games={}; nextid=0; births=deaths=0; history=[]; pre=set(); post_new=0
 for t in range(T):
  if t==50:
   pre=set(games)
   if shock: pref=(pref+.4)%1
  for i in r.permutation(n):
   old=membership[i]; ids=list(games); counts={j:0 for j in ids}
   for j in membership:
    if j>=0: counts[j]+=1
   if old>=0: counts[old]-=1
   scores=[.45,.65-entry]
   scores += [.65-abs(pref[i]-games[j])+.12*np.log1p(counts[j]) for j in ids]
   choice=int(np.argmax(np.array(scores)+r.gumbel(0,.12,len(scores))))
   if choice==1:
    new=nextid; nextid+=1; games[new]=pref[i]; births+=1
   else: new=-1 if choice==0 else ids[choice-2]
   membership[i]=new
   if old>=0 and old!=new and counts[old]==0: del games[old]; deaths+=1
  active=membership>=0; counts=np.unique(membership[active],return_counts=True)[1]; fit=np.array([abs(pref[i]-games[j]) if j>=0 else 1 for i,j in enumerate(membership)])
  # Net experienced utility, excluding one-time creation costs.
  counts_final=dict(zip(*np.unique(membership,return_counts=True)))
  utility=np.array([.65-abs(pref[i]-games[j])+.12*np.log(max(1,counts_final[j])) if j>=0 else .45 for i,j in enumerate(membership)])
  history.append(dict(t=t,participation=active.mean(),largest=max(counts,default=0)/n,games=len(games),utility=utility.mean(),mismatch=fit.mean(),survival=len(pre.intersection(games))/max(1,len(pre))))
 def avg(key,a,b): return float(np.mean([x[key] for x in history[a:b]]))
 return dict(seed=seed,entry=entry,shock=shock,births=births,deaths=deaths,pre_utility=avg('utility',40,50),early_utility=avg('utility',50,55),late_utility=avg('utility',90,100),late_participation=avg('participation',90,100),late_largest=avg('largest',90,100),late_games=avg('games',90,100),survival=history[-1]['survival'])
if __name__=='__main__':
 rows=[run(s,e,h) for s,e,h in itertools.product(range(4),[0,.25,.6],[False,True])]
 with open(Path(__file__).with_name('results.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
