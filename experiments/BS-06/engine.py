import numpy as np
import csv,itertools
# Paired shocks and preferences across all treatments.
def run(seed,tech,growth,redundancy,barrier):
 r=np.random.default_rng(seed); n=120; k=6; T=100
 skill=np.arange(n)%k; r.shuffle(skill)
 pref=r.uniform(0,1,(T,n)); shock=r.random((T,n)); retain=r.random((T,n))
 # Persistent loss of willingness after cycle 50 in two specialties.
 pref[50:,skill<2]*=.35
 target=8*(tech if growth else 1)
 out=[]
 for t in range(T):
  willing=pref[t]>.4; available=shock[t]>.05
  forced=(~willing)&(retain[t]<barrier)&available
  active=(willing&available)|forced
  capacity=np.bincount(skill,weights=active,minlength=k)*tech
  # Cross-training pools a fraction of capacity; pooling incurs 10% loss.
  pool=capacity.sum()*redundancy*.9/k
  effective=capacity*(1-redundancy)+pool
  output=min(target,effective.min()); effort=active.sum()
  out.append([output/target,forced.sum()/n,effort/n,output*k/(max(1,effort)*tech)])
 a=np.array(out); pre=a[30:50].mean(0); post=a[70:].mean(0)
 return [seed,tech,growth,redundancy,barrier,*pre,*post]
if __name__=='__main__':
 with open('results.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['seed','tech','growth','redundancy','barrier']+[p+'_'+m for p in ['pre','post'] for m in ['completion','forced','effort','efficiency']]); w.writerows(run(s,*x) for x in itertools.product([1,3],[0,1],[0,.5],[0,.5]) for s in range(30))
