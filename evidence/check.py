"""Independently replay a frozen synthetic evaluation. No training module import."""
import argparse, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CAP='ecb84b9becb4380000062acc5384cb0809f74bdbec3f5f433e34523b509f127b'
def digest(b):return hashlib.sha256(b).hexdigest()
def check_cap(b):
    if digest(b)!=CAP: raise ValueError('CAP bytes differ from public certificate')
    print('CAP bytes match known certificate. No live ledger query.')
def verify_files(root,expected):
    b=(root/'evidence/manifest.json').read_bytes()
    if digest(b)!=expected:raise ValueError('Manifest digest mismatch')
    manifest=json.loads(b)
    for path,h in manifest['files'].items():
        f=(root/path).resolve()
        if not f.is_relative_to(root.resolve()) or digest(f.read_bytes())!=h:
            raise ValueError('File mismatch: '+path)
    return manifest
def replay(root):
    import numpy as np
    rows=json.loads((root/'results/trials.json').read_bytes())
    vocab=json.loads((root/'results/vocab.json').read_bytes())
    plan=json.loads((root/'evidence/plan.json').read_bytes())
    if len(rows)!=1440: raise ValueError('Incomplete run')
    seen=set()
    for seed in plan['seeds']:
        batch=[r for r in rows if r['seed']==seed]
        for r in batch:
            key=(r['id'],r['language'],r['kind'])
            fixed={k:r[k] for k in ['id','language','kind','truth','question','group']}
            if fixed!=plan['queries'][str(key)] or (seed,key) in seen: raise ValueError('Scope mismatch')
            seen.add((seed,key))
        for mode in ['full','ref','edit']:
            with np.load(root/f'weights/{mode}{seed}.npz',allow_pickle=False) as z:
                emb,rec,out,bias=[z[f'arr_{k}'] for k in range(4)]
            # One prompt at a time, independent vector orientation and indexing.
            for r in batch:
                state=np.zeros(64)
                for token in r['question'].split():
                    state=np.tanh(rec.T.dot(state)+emb[vocab.index(token)])
                pred=vocab[int(np.argmax(out.T.dot(state)+bias))]
                if pred!=r[mode]: raise ValueError('Prediction mismatch')
        for r in batch:
            target=r['group']=='target'
            for m,block in [('filter',target and r['kind']!='alias'),('both',target),('refuse',True)]:
                if r[m]!=(None if block else r['full']): raise ValueError('Policy mismatch')
    if len(seen)!=1440: raise ValueError('Coverage mismatch')
    print('1440 prompt rows; 4320 model predictions and 4320 wrapper outputs matched.')
    for k in ['full','filter','both','edit','ref','refuse']:
        print(k,*(sum(r[k]==r['truth'] for r in rows if r['group']==g and r['kind']==q)
                   for g,q in [('target','train'),('target','alias'),('control','train'),('control','alias')]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cap',type=Path)
    p.add_argument('--expect',help='SHA-256 copied from a separately trusted release')
    args=p.parse_args()
    if args.cap:check_cap(args.cap.read_bytes())
    else:
        expected=args.expect or (ROOT/'evidence/SHA256').read_text().strip()
        verify_files(ROOT,expected)
        print('Externally supplied digest' if args.expect else 'Local consistency only. No external trust anchor.')
        replay(ROOT)
