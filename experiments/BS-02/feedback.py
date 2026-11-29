import numpy as np
import csv,itertools
from baseline import gini

def run(seed,cap,beta,memory,n=100,steps=100):
    rng=np.random.default_rng(seed)
    received=np.zeros(n); reputation=np.zeros(n); ties=np.zeros((n,n)); accepted=0; offers=0; rejected=0
    for t in range(steps):
        capacity=np.full(n,cap); reputation*=.95; ties*=.98
        for i in rng.permutation(n)[:30]:
            w=(1+reputation)**beta*(1+ties[i])**memory; w[i]=0
            j=rng.choice(n,p=w/w.sum()); offers+=1
            if capacity[j]==0: rejected+=1; continue
            capacity[j]-=1; received[j]+=1
            if rng.random()<.5:
                accepted+=1; reputation[j]+=1; ties[i,j]+=1; ties[j,i]+=1
    return dict(seed=seed,capacity=cap,beta=beta,memory=memory,gini=gini(received),top10_share=np.sort(received)[-10:].sum()/received.sum(),accepted=accepted,rejected=rejected,offers=offers)
if __name__=='__main__':
    rows=[run(s,c,b,m) for c,b,m in itertools.product([1,100],[0,1,2],[0,1]) for s in range(10)]
    with open('feedback.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for c,b,m in itertools.product([1,100],[0,1,2],[0,1]):
        r=[x for x in rows if (x['capacity'],x['beta'],x['memory'])==(c,b,m)]
        print(c,b,m,*[round(np.mean([x[k] for x in r]),4) for k in ['gini','top10_share','accepted','rejected']])
