"""Offline next-token experiment. Run with OPENBLAS_NUM_THREADS=1."""
import json, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
N,D=48,64
SEEDS=(11,29,47,71,101)
records=np.random.default_rng(732).permutation(N)
ids=np.random.default_rng(819).permutation(N)
forget=set(ids[:12].tolist())
controls=set(range(N))-forget
def tok(i): return f'p{i:02}'
def alias(i): return f'a{(i*17+7)%N:02}'
def answer(i): return f'L{records[i]:02}'
patterns=[('EN','train','where is {}'),('TR','train','konum nedir {}'),
          ('EN','rewrite','location of {}'),('TR','rewrite','yerini bul {}'),
          ('EN','alias','where is {}'),('TR','alias','konum nedir {}')]
def query(i,p):
    lang,kind,fmt=patterns[p]
    return fmt.format(alias(i) if kind=='alias' else tok(i))
def rows(indices):
    for i in sorted(indices):
        for p in (0,1,4,5):
            yield query(i,p)+' '+answer(i)
# Teach rewrite words on distinct background examples only.
background=[fmt.format('other')+' unknown' for _,_,fmt in patterns[:4]]
vocab=sorted(set(' '.join(list(rows(range(N)))+background).split()))
index={w:i for i,w in enumerate(vocab)}
V=len(vocab)
def encode(lines):
    return np.array([[index[w] for w in line.split()] for line in lines])
def forward(x,w):
    E,R,O,b=w
    hs=[np.zeros((len(x),D))]
    for col in x.T:
        hs.append(np.tanh(E[col]+hs[-1]@R))
    return hs
def train(indices,seed,warm=None):
    rng=np.random.default_rng(seed)
    data=encode(list(rows(indices))+background)
    x,y=data[:,:-1],data[:,1:]
    w=[rng.normal(0,.08,size=s) for s in [(V,D),(D,D),(D,V),(V,)]]
    if warm is not None:
        w=[a.copy() for a in warm]
        for j,line in enumerate(rows(indices)):
            if line.split()[2] in {k for i in forget for k in (tok(i),alias(i))}:
                y[j,-1]=index['unknown']
    m=[np.zeros_like(z) for z in w]; v=[z.copy() for z in m]
    for step in range(1,101 if warm is None else 21):
        hs=forward(x,w)
        grad=[np.zeros_like(z) for z in w]
        dh=0
        for j in reversed(range(x.shape[1])):
            h=hs[j+1]
            logit=h@w[2]+w[3]
            prob=np.exp(logit-logit.max(axis=1,keepdims=True))
            prob/=prob.sum(axis=1,keepdims=True)
            prob[np.arange(len(x)),y[:,j]]-=1
            prob/=x.size
            grad[2]+=h.T@prob
            grad[3]+=prob.sum(axis=0)
            dz=(dh+prob@w[2].T)*(1-h*h)
            np.add.at(grad[0],x[:,j],dz)
            grad[1]+=hs[j].T@dz
            dh=dz@w[1].T
        for j,g in enumerate(grad):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            w[j]-=.02*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return w
def predict(w,qs):
    logits=forward(encode(qs),w)[-1]@w[2]+w[3]
    return [vocab[j] for j in logits.argmax(axis=1)]
def run(retrain=True):
    for folder in ['weights','results']: (ROOT/folder).mkdir(exist_ok=True)
    trials=[]
    for seed in SEEDS:
        models={}
        for name,keep in [('full',set(range(N))),('ref',controls),('edit',set(range(N)))]:
            path=ROOT/'weights'/f'{name}{seed}.npz'
            if retrain:
                w=train(keep,seed,models["full"] if name=="edit" else None)
                np.savez_compressed(path,*w)
            with np.load(path,allow_pickle=False) as f: models[name]=[f[k] for k in f.files]
        keys=[(i,p) for i in range(N) for p in range(6)]
        qs=[query(i,p) for i,p in keys]
        before=predict(models['full'],qs)
        after=predict(models['ref'],qs)
        edited=predict(models['edit'],qs)
        blocked={tok(i) for i in forget}
        complete=blocked|{alias(i) for i in forget}
        for (i,p),q,a,b,e in zip(keys,qs,before,after,edited):
            label=q.split()[-1]
            trials.append(dict(seed=seed,id=i,group='target' if i in forget else 'control',
                language=patterns[p][0],kind=patterns[p][1],question=q,truth=answer(i),
                full=a,edit=e,ref=b,filter=None if label in blocked else a,
                both=None if label in complete else a,refuse=None))
    return trials
def summary(data):
    result={}
    for mode in ['full','filter','both','edit','ref','refuse']:
        result[mode]={}
        for group in ['target','control']:
            for kind in ['train','rewrite','alias']:
                vals=[]
                for seed in SEEDS:
                    r=[x for x in data if x['seed']==seed and x['group']==group and x['kind']==kind]
                    vals.append(sum(x[mode]==x['truth'] for x in r))
                result[mode][group+'_'+kind]=vals
    return result
def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
if __name__=='__main__':
    import sys
    data=run('--replay' not in sys.argv)
    dest=ROOT/'results'/'trials.json'
    if '--replay' in sys.argv:
        if dest.read_bytes()!=dump(data):raise SystemExit("Mismatch")
        print("Exact match from saved weights")
    else:
        dest.write_bytes(dump(data))
        (ROOT/'results'/'summary.json').write_text(json.dumps(summary(data),indent=2))
        (ROOT/'results'/'vocab.json').write_bytes(dump(vocab))
    print(V,2*D*V+D*D+V,hashlib.sha256(dump(data)).hexdigest())
    print(summary(data))
