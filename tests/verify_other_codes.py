"""Checks every read on the frames without DataMatrix codes against what was really drawn there. These frames hold QR and
linear codes as clutter, whose contents are not in the manifest, so the frames are generated again from their seed.
usage: verify_other_codes.py <corpus>:<seed> ...   (needs <corpus>/other.txt, see REPORT.md section 10)"""
import json, sys, os, shutil, collections, tempfile, numpy as np
from multiprocessing import Pool
import generate_24mp_dataset as g, zxingcpp
def one(a):
    j,ref=a; seen=[]; orig=zxingcpp.create_barcode
    def cb(*x,**k): b=orig(*x,**k); seen.append((str(b.format),bytes(b.bytes).hex())); return b
    g.zxingcpp.create_barcode=cb
    try: r=g.build_frame(j)
    finally: g.zxingcpp.create_barcode=orig
    p=os.path.join(j[0],'frames',r['file']); same=open(p,'rb').read()==open(ref+r['file'],'rb').read(); os.remove(p); return r['file'],seen,same
if __name__=='__main__':
    T=tempfile.mkdtemp(); os.makedirs(T+'/frames'); n=collections.Counter()
    for d,seed in ((a.rsplit(':',1)[0],int(a.rsplit(':',1)[1])) for a in sys.argv[1:]):
        cache=f'{d}/other_truth.json'                              # drawn contents; delete it to generate the frames again
        if os.path.exists(cache): truth=json.load(open(cache))
        else:
            J=[(T,i,seed,*j) for i,j in enumerate(g.plan(np.random.default_rng(seed)))]
            with Pool(8) as P: R=P.map(one,[(j,f'{d}/frames/') for j in J if j[3]=='neg'])
            truth={f:s for f,s,_ in R}; n['frames identical']+=sum(x[2] for x in R); n['frames']+=len(R); json.dump(truth,open(cache,'w'))
        got=collections.defaultdict(list)
        for l in open(f'{d}/other.txt'):
            r=l.rstrip('\n').split('\t')
            if r[1]=='FP': got[r[2]].append(r[-1])
        for f,v in got.items():
            t=[h for _,h in truth[f]]
            for h in v: n['reads']+=1; n['WRONG']+=h not in t; 
            n['reported twice']+=len(v)-len(set(v))
            for h in v:
                if h not in t: print(d,f,bytes.fromhex(h))
    shutil.rmtree(T); print(dict(n))
