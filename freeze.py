"""Create a post-run manifest. This is not a preregistration."""
from experiment import ROOT, SEEDS, dump, query, answer, patterns, forget, summary
from evidence.check import digest
import json
qs={}
for i in range(48):
    for p,(lang,kind,_) in enumerate(patterns):
        qs[str((i,lang,kind))]=dict(id=i,language=lang,kind=kind,question=query(i,p),
            truth=answer(i),group='target' if i in forget else 'control')
plan={'seeds':SEEDS,'queries':qs,'status':'post hoc','metric':'exact next-token match'}
(ROOT/'evidence/plan.json').write_bytes(dump(plan))
files=['experiment.py','freeze.py','evidence/plan.json','evidence/check.py','requirements.txt']
files+=sorted(str(f.relative_to(ROOT)) for d in ['weights','results'] for f in (ROOT/d).iterdir() if f.is_file())
doc={'version':'0.2','claim':'offline replay only','files':{f:digest((ROOT/f).read_bytes()) for f in files}}
b=dump(doc)
(ROOT/'evidence/manifest.json').write_bytes(b)
(ROOT/'evidence/SHA256').write_text(digest(b)+'\n')
print(digest(b))
