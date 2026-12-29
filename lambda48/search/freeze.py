from data import *
scores={}
for path in ['a.log','evolve.log','second.log']:
    for line in Path(path).read_text().splitlines():
        i,tr,va,w=line.split()
        scores[bytes.fromhex(w)]=float(tr)*5+float(va)
entry=max(scores,key=scores.get)
assert len(entry)==48 and entry[0]==77
print('candidates',len(scores),'chosen on training split',scores[entry]/6,entry,flush=True)
Path('classifier.lm').write_bytes(entry)
