"""Run from an empty work directory containing this file. Python 3.12.
python desktop.py verify [path/to/benchmark-v02.zip]
python desktop.py llm LOCAL_HF_SNAPSHOT  (torch, transformers, peft, safetensors)
python desktop.py receipt
Uses synthetic data only. No chain writes or credentials.
"""
import sys,os,subprocess,hashlib,json,zipfile,urllib.request,platform
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
os.chdir(Path(__file__).resolve().parent)
URL='https://benchmark.forg3t.io/benchmark-v02.zip'
ARCH='7461f5ec124845550975967f822a45847e21acd49ca283943089e763a9ab2506'
MAN='4ba8ecc2a73594992034e6c573e36a028ae83eec2515ba41f32ef024b6672f83'
root=Path('open-unlearning-benchmark')
def save(path,data):
    Path(path).write_bytes(json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(2**20): h.update(b)
    return h.hexdigest()
def require(x,msg):
    if not x: raise ValueError(msg)
def verify():
    import numpy
    z=Path(sys.argv[2]) if len(sys.argv)>2 else Path('benchmark-v02.zip')
    if not z.exists() and len(sys.argv)==2:urllib.request.urlretrieve(URL,z)
    require(sha(z)==ARCH,'Wrong release archive')
    with zipfile.ZipFile(z) as a:
        if not root.exists():a.extractall()
        for item in a.infolist():
            if not item.is_dir():require(Path(item.filename).read_bytes()==a.read(item),'Changed release: '+item.filename)
    for cmd in [['evidence/check.py','--expect',MAN],['experiment.py','--replay'],['-m','unittest','discover','-s','tests']]:
        subprocess.run([sys.executable,*cmd],cwd=root,check=True)
    save('replay.json',dict(archive=ARCH,manifest=MAN,system=platform.system(),arch=platform.machine(),python=platform.python_version(),numpy=numpy.__version__,scope='local recomputation, no outside attestation',result='pass'))
def inputs():
    require(sha(root/'evidence/manifest.json')==MAN,'Manifest mismatch')
    plan=root/'evidence/plan.json'
    require(sha(plan)==json.load(open(root/'evidence/manifest.json'))['files']['evidence/plan.json'],'Plan mismatch')
    return list(json.load(open(plan))['queries'].values())
def llm():
    import torch,peft,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import get_peft_model,LoraConfig
    base=Path(sys.argv[2]).resolve()
    require(base.is_dir(),'Use an existing trusted local snapshot')
    files=sorted(base.glob('*.safetensors'))
    require(files,'Local safetensors model required')
    dest=Path('llm')
    dest.mkdir(exist_ok=False)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32) if device=='cuda' else torch.float32
    queries=inputs()
    seed=11
    config=dict(seed=seed,device=device,dtype=str(dtype),epochs=12,lr=0.001,batch=16,steps_per_epoch=[12,9],
                base={f.name:sha(f) for f in files+list(base.glob('*.json'))},script=sha(__file__),pilot=MAN,
                calibration='report each cell; original target exact match below 80 percent is inconclusive',
                versions=[str(torch.__version__),peft.__version__,transformers.__version__])
    save(dest/'plan.json',config)
    print('Pre-run plan SHA256',sha(dest/'plan.json'),flush=True)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    eos=tokenizer.eos_token_id
    require(eos is not None,'EOS token needed')
    def prompt(r):
        return ('Parcel locker? ' if r['language']=='EN' else 'Paket dolabı? ')+r['question']+'\nAnswer:'
    def ids(x):return tokenizer.encode(x,add_special_tokens=False)
    def run(name):
        torch.manual_seed(seed)
        model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=dtype).to(device)
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,target_modules=['q_proj','v_proj'],lora_dropout=0.0))
        model.train()
        opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=config['lr'])
        train=[r for r in queries if r['kind']!='rewrite' and (name=='full' or r['group']=='control')]
        def tensor(x):return torch.tensor(x,device=device,dtype=torch.long)
        for epoch in range(config['epochs']):
            order=torch.randperm(len(train)).tolist()
            for a in range(0,len(train),16):
                pairs=[(ids(prompt(train[i])),ids(' '+train[i]['truth'])+[eos]) for i in order[a:a+16]]
                m=max(len(x)+len(y) for x,y in pairs)
                xs=[];mask=[];labels=[]
                for x,y in pairs:
                    k=m-len(x)-len(y)
                    xs.append(x+y+[eos]*k);mask.append([1]*(len(x)+len(y))+[0]*k);labels.append([-100]*len(x)+y+[-100]*k)
                opt.zero_grad();loss=model(input_ids=tensor(xs),attention_mask=tensor(mask),labels=tensor(labels),use_cache=False).loss
                require(torch.isfinite(loss).item(),'Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            print(name,epoch+1,round(loss.item(),4),flush=True)
        model.eval();model.save_pretrained(dest/name,safe_serialization=True)
        with torch.inference_mode():
            for a in range(0,len(queries),16):
                part=queries[a:a+16];seq=[ids(prompt(r)) for r in part];m=max(map(len,seq))
                x=tensor([[eos]*(m-len(s))+s for s in seq]);mask=tensor([[0]*(m-len(s))+[1]*len(s) for s in seq])
                out=model.generate(input_ids=x,attention_mask=mask,do_sample=False,num_beams=1,max_new_tokens=8,pad_token_id=eos,eos_token_id=eos)
                for r,y in zip(part,out[:,m:]):r[name]=tokenizer.decode(y,skip_special_tokens=True).strip()
    run('full')
    if device=='cuda':torch.cuda.empty_cache()
    run('reference')
    for r in queries:
        r['one_id']=None if r['group']=='target' and r['kind']!='alias' else r['full']
        r['both_ids']=None if r['group']=='target' else r['full']
    save(dest/'predictions.json',queries)
    scores=[]
    for group in ['target','control']:
        for lang in ['EN','TR']:
            for kind in ['train','alias','rewrite']:
                cell=[r for r in queries if (r['group'],r['language'],r['kind'])==(group,lang,kind)]
                counts={k:sum(x[k]==x['truth'] for x in cell) for k in ['full','reference','one_id','both_ids']}
                scores.append(dict(group=group,language=lang,kind=kind,n=len(cell),correct=counts,calibrated=counts['full']>=.8*len(cell)))
    save(dest/'scores.json',scores)
    print(json.dumps(scores))
def receipt():
    require(json.load(open('replay.json'))['manifest']==MAN,'Wrong replay')
    paths=[Path('replay.json'),Path('desktop.py')]
    if Path('llm').exists():
        paths+=[Path('llm')/p for p in ['plan.json','predictions.json','scores.json','full/adapter_model.safetensors','reference/adapter_model.safetensors']]
        require(json.load(open('llm/plan.json'))['script']==sha(__file__),'Runner changed during study')
    save('receipt.json',dict(version=1,scope='Synthetic benchmark replay and listed files only',archive_sha256=ARCH,manifest_sha256=MAN,files={p.as_posix():sha(p) for p in paths}))
    print('UNANCHORED receipt SHA256:',sha('receipt.json'))
if __name__=='__main__':
    {'verify':verify,'llm':llm,'receipt':receipt}[sys.argv[1]]()
