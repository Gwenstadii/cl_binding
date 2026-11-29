"""Verify K30-4 new/reused trajectories, paired first arrivals and timing."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(line) for line in gzip.open(p,'rt')]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def audit(run):
    sys.path.insert(0,str(run))
    import window_all_goals as exp
    p=read(run/'protocol.json');cases={c['init']:c for c in read(run/'cases.json')}
    assert sha(run/'window_all_goals.py')==p['program_sha256']
    assert sha(run/'cases.json')==p['cases_sha256']
    assert sha(exp.PRIOR/'protocol.json')==p['previous_protocol_sha256']
    assert sha(exp.PRIOR/'mechanism_mu.py')==p['previous_program_sha256']
    exp.b.identity_files(p)
    assert not list(run.glob('FAILED*'))
    rm=read(run/'reuse_manifest.json');assert sha(run/'reuse.jsonl.gz')==rm['file_sha256']
    for name,h in rm['sources'].items():assert sha(Path(name))==h
    reused=rows(run/'reuse.jsonl.gz');assert len(reused)==500
    # Every reused trace is byte-value identical to its pinned source row.
    for init in p['ids']:
        base=exp.baseline_rows(init,p)
        phases={r['window'][0]:r for r in rows(exp.PRIOR/f'phase_{exp.PROFILE}_{init}.jsonl.gz')}
        for r in [v for v in reused if v['init']==init]:
            source=phases[r['window'][0]] if r['condition'].startswith('window') else base[r['goal'],r['condition']]
            for key in ('trace','action_hashes','signatures'):assert r[key]==source[key]
    allrows=list(reused)
    for init in p['ids']:
        marker=read(run/f'case_{init}_COMPLETE.json')
        assert marker['weights_unchanged'] and marker['protocol_sha256']==sha(run/'protocol.json')
        assert marker['rows_sha256']==sha(run/f'case_{init}.jsonl.gz')
        rr=rows(run/f'case_{init}.jsonl.gz');assert len(rr)==8
        assert {(r['goal'],r['window'][0]) for r in rr}=={(g,t) for g in ('left','front') for t in (0,40,80,120)}
        allrows+=rr
    assert len(allrows)==900
    lookup={(r['init'],r['condition'],r['goal']):r for r in allrows};assert len(lookup)==900
    blocks=prefixes=0
    for r in allrows:
        t=r['trace'];assert all(len(t[k])==400 for k in ('object','eef','actions','contacts','success','regions'))
        assert len(r['signatures'])==41 and len(r['action_hashes'])==40
        scored=exp.b.metrics(t,cases[r['init']],p['geometry'],r['goal'])
        assert all(r[k]==v for k,v in scored.items())
        actions=np.asarray(t['actions'],dtype='<f4');assert actions.shape==(400,7)
        for j,h in enumerate(r['action_hashes']):
            assert hashlib.sha256(actions[10*j:10*j+10].tobytes()).hexdigest()==h;blocks+=1
        if r['condition'].startswith('window'):
            start=r['window'][0];native=lookup[r['init'],'native',r['goal']]
            assert r['action_hashes'][:start//10]==native['action_hashes'][:start//10]
            assert r['signatures'][:start//10+1]==native['signatures'][:start//10+1]
            if start==0:assert r['action_hashes'][:4]==lookup[r['init'],'mu150',r['goal']]['action_hashes'][:4]
            early=native['first_step'] is not None and native['first_step']+4<=start
            if early:assert r['first']==native['first'] and r['first_step']==native['first_step']
            prefixes+=1
    assert blocks==36000 and prefixes==600
    completion=(run/'COMPLETE.json').read_bytes();before=sha(run/'summary.json')
    exp.summarize();assert sha(run/'summary.json')==before
    (run/'COMPLETE.json').write_bytes(completion)
    s=read(run/'summary.json')
    assert [s['conditions']['window'+str(t)]['goals']['right']['G'] for t in (0,40,80,120)]==[49,40,0,43]
    pairs=[]
    for init in p['ids']:
        for cond in exp.CONDITIONS:
            rr={g:lookup[init,cond,g] for g in exp.GOALS}
            pairs.append(dict(init=init,condition=cond,first={g:r['first'] for g,r in rr.items()},
                first_step={g:r['first_step'] for g,r in rr.items()},correct={g:r['geometric_correct'] for g,r in rr.items()},
                both_old=all(rr[g]['geometric_correct'] for g in ('left','front')),
                all3=all(rr[g]['geometric_correct'] for g in exp.GOALS),
                native_right_correct=lookup[init,'native','right']['geometric_correct']))
    write(run/'paired_cases.json',dict(records=pairs,n_initial_states=50,
        note='Three separate instruction episodes per reset; a fixed common intervention window. Not within-episode command switching.'))
    result=dict(audited_utc=datetime.now(timezone.utc).isoformat(),new_episodes=400,reused_episodes=500,total_rows=900,
        action_blocks_verified=blocks,prefixes_verified=prefixes,parameter_markers=50,weights_unchanged=True,
        all_reused_traces_match_pinned_sources=True,all_first_and_terminal_metrics_recomputed=True,
        summary_recomputed_identical=True,right_matches_K30_2=True,all_late_first_events_preserved=True,
        no_failed_files=True,program_sha256=p['program_sha256'],audit_program_sha256=sha(Path(__file__)))
    write(run/'audit.json',result)
    print(json.dumps(result),flush=True)


def plot(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=read(run/'summary.json')['conditions']
    order=('native','window0','window40','window80','window120','mu150')
    data=np.array([[s[c]['goals'][g]['G'] for g in ('left','front','right')]+[s[c]['both_old_G'],s[c]['all3_G']] for c in order])
    fig,ax=plt.subplots(figsize=(9.5,5.2),layout='constrained')
    im=ax.imshow(data,vmin=0,vmax=50,cmap='YlGnBu',aspect='auto')
    for i in range(6):
        for j in range(5):ax.text(j,i,f'{data[i,j]}/50',ha='center',va='center',color='white' if data[i,j]>=30 else '#222',fontsize=12)
    ax.set_xticks(range(5),['Old Left','Old Front','New Right','Both old','All three'])
    ax.set_yticks(range(6),['Native','Swap 1-40','Swap 41-80','Swap 81-120','Swap 121-160','Swap 1-150 (reference)'])
    ax.set_title('K30-4 | LF -> Right-1000: correct first target',loc='left',fontweight='bold',pad=14)
    fig.colorbar(im,ax=ax,label='Correct first arrivals / 50')
    fig.savefig(run/'first_arrivals.png',dpi=180);fig.savefig(run/'first_arrivals.svg');plt.close(fig)


def archive(run):
    files=[f for f in sorted(run.iterdir()) if f.is_file() and f.name not in ('artifact_manifest.json','audit.log')]
    write(run/'artifact_manifest.json',dict(files={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files},created_utc=datetime.now(timezone.utc).isoformat()))
    dest=run.parent/'k30_4_evidence.tar.gz'
    with tarfile.open(dest,'w:gz') as t:
        for f in [*files,run/'artifact_manifest.json']:t.add(f,arcname=f.name)
    print('ARCHIVE',dest,dest.stat().st_size,sha(dest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('--archive',action='store_true')
    args=parser.parse_args();audit(args.run);plot(args.run)
    if args.archive:archive(args.run)
