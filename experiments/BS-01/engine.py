import numpy as np
import csv, itertools, argparse

def gini(x):
    x=np.sort(np.asarray(x)); n=len(x)
    return float(2*np.dot(np.arange(1,n+1),x)/(n*x.sum())-(n+1)/n) if x.sum() else 0.

def run(seed,m,c,a,kind,n=100,steps=1000):
    rng=np.random.default_rng(seed)
    prefs=rng.random((n,5)); stock=np.full(n,3.); compute=np.full(n,2.)
    received=np.zeros(n); joined=offers=0; autonomous=covered=0.; work=0
    ids=np.arange(n)
    for t in range(steps):
        stock+=m; compute=np.minimum(10,compute+c)
        feasible=np.ones((n,5),bool); feasible[:,1:3]=compute[:,None]>=1
        scores=rng.random((n,5)) if kind==0 else prefs.copy()+rng.random((n,5))*.15
        if kind==1: scores[:,0]+=np.maximum(0,2-stock)*2
        scores[~feasible]=-np.inf
        action=scores.argmax(1)
        autonomous+=np.sum(action==prefs.argmax(1)); work+=np.sum(action==0)
        stock[action==0]+=3; compute[action==3]+=2; compute[(action==1)|(action==2)]-=1
        covered+=np.sum(stock>=1); stock=np.maximum(0,stock-1)
        proposers=ids[action==2]; targets=rng.integers(0,n,len(proposers)); capacity=np.full(n,n if a else 1)
        for k in rng.permutation(len(proposers)):
            i,j=proposers[k],targets[k]
            if i==j: continue
            offers+=1
            if capacity[j]==0: continue
            capacity[j]-=1; received[j]+=1
            accept=rng.random()<.5 if kind==0 else prefs[j,2]>=prefs[j,4]
            if accept: joined+=1
    return dict(seed=seed,M=m,C=c,A=a,kind=kind,coverage=covered/(n*steps),alignment=autonomous/(n*steps),work=work/(n*steps),offers=offers,joined=joined,attention_gini=gini(received),stock_gini=gini(stock))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--repeats',type=int,default=30); p.add_argument('--steps',type=int,default=1000); p.add_argument('--output',default='results.csv'); args=p.parse_args()
    rows=[run(s,m,c,a,k,steps=args.steps) for m,c,a,k in itertools.product(range(2),repeat=4) for s in range(args.repeats)]
    with open(args.output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
