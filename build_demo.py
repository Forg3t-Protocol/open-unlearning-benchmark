from experiment import ROOT,np,json
data={}
for k in ['full','edit','ref']:
    with np.load(ROOT/f'weights/{k}11.npz') as w:data[k]=[w[n].tolist() for n in w.files]
s=(ROOT/'demo.template').read_text()
for tag,path in [('HASH','evidence/SHA256'),('ROWS','results/trials.json'),('VOC','results/vocab.json')]:
    s=s.replace('__'+tag+'__',(ROOT/path).read_text().strip())
(ROOT/'index.html').write_text(s.replace('__WEIGHTS__',json.dumps(data,separators=(',',':'))))
