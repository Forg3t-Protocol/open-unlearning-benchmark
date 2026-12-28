"""Python 3.12.
python desktop.py verify [path/to/benchmark-v02.zip]   replay the pinned 0.2 archive
python desktop.py llm LOCAL_HF_SNAPSHOT                 run the LoRA study (torch, transformers, peft, safetensors)
python desktop.py receipt                               digest of the published evidence files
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
def llm():
    """The preregistered study: llm/PREREG.md, llm/study.py."""
    subprocess.run([sys.executable,'llm/study.py','run',str(Path(sys.argv[2]).resolve()),'llm/run'],check=True)
def receipt():
    """One digest over everything a reader needs to repeat the checks. The digest is what goes on chain."""
    paths=[Path(p) for p in ['evidence/manifest.json','proof/src/lib.cairo','proof/src/table.cairo','proof/main.executable.json',
        'proof/check_proofs.py','proof/proofs.json','llm/PREREG.md','llm/study.py','llm/results/run.json','llm/results/trials.json',
        'llm/results/scores.json','llm/results/adapters.json']]
    doc=dict(version=2,scope='Files of this repository; proof/proofs.json lists the proof files',files={p.as_posix():sha(p) for p in paths})
    save('receipt.json',doc)
    print('receipt SHA256:',sha('receipt.json'))
if __name__=='__main__':
    {'verify':verify,'llm':llm,'receipt':receipt}[sys.argv[1]]()
