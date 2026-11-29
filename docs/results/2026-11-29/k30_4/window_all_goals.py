"""K30-4: fixed mean-swap windows, all three LF->Right instructions."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RUN=Path(__file__).resolve().parent
PRIOR=Path('/home/lzx/cl_binding/.server/k30_2_mu_mechanism_20261129_01')
sys.path.insert(0,str(PRIOR))
import mechanism_mu as m
import numpy as np
import torch

b=m.b
PROFILE='lf_right_1000'
GOALS=('left','front','right')
BOUNDARIES=(0,40,80,120)
CONDITIONS=('native','mu150','window0','window40','window80','window120')
read,write,sha,rows=m.read,m.write,m.sha,m.rows


def baseline_rows(init,p):
    path=m.SOURCE/f'case_{PROFILE}_{init}.jsonl.gz'
    marker=read(m.SOURCE/f'case_{PROFILE}_{init}_COMPLETE.json')
    assert marker['sha256']==sha(path) and marker['weights_unchanged']
    assert marker['protocol_sha256']==p['source_protocol_sha256']
    return {(r['goal'],r['arm']):r for r in rows(path) if r['arm'] in ('native','mu150')}


def prepare():
    assert not (RUN/'protocol.json').exists()
    old=read(PRIOR/'protocol.json')
    assert read(PRIOR/'COMPLETE.json')['phase_episodes']==400
    p=dict(name='K30-4',status='locked',created_utc=datetime.now(timezone.utc).isoformat(),
        question='Can a common fixed mean-swap window recover both old targets while retaining new Right first arrival?',
        profiles={PROFILE:old['profiles'][PROFILE]},ids=old['ids'],goals=list(GOALS),boundaries=list(BOUNDARIES),
        geometry=old['geometry'],horizon=400,window_length=40,stop_on_success=False,
        formula='muP(obs,x,t) + [vF(real_instruction,obs,x,t)-muF(obs,x,t)]',
        reference_goals=['left','front'],residual_gain=1,projection=False,gating=False,new_training_steps=0,
        initial_states='same50 starts800-849 and exact per-start action noise seeds as K30-2',
        primary=['first correct geometric region per goal','both old goals correct on same initial state','all3 goals correct on same initial state'],
        auxiliary=['final400_success','hold45of50','ever'],
        first_definition='first unique region for5 consecutive steps, book lift>0.03m; later correction cannot undo an earlier wrong first',
        joint_definition='same reset evaluated in three separate full-instruction episodes; one identical time window for all3; no oracle goal-specific windows',
        planned_new_episodes=400,planned_reused_episodes=500,total_rows=900,
        reuse='Right4x50 K30-2 phase episodes; native andmu150 for3x50x2 from K25-factorial50; exact identity required',
        source_protocol_sha256=old['source_protocol_sha256'],source_program_sha256=old['source_program_sha256'],
        previous_protocol_sha256=sha(PRIOR/'protocol.json'),previous_program_sha256=sha(PRIOR/'mechanism_mu.py'),
        cases_sha256=old['cases_sha256'],program_sha256=sha(__file__))
    b.identity_files(p)
    write(RUN/'cases.json',read(PRIOR/'cases.json'))
    assert sha(RUN/'cases.json')==p['cases_sha256']
    write(RUN/'protocol.json',p)
    reused=[];sources={}
    for init in p['ids']:
        base=baseline_rows(init,p)
        assert len(base)==6
        case=next(c for c in read(RUN/'cases.json') if c['init']==init)
        path=m.SOURCE/f'case_{PROFILE}_{init}.jsonl.gz'
        sources[str(path)]=sha(path)
        for (goal,arm),r in base.items():
            assert len(r['trace']['actions'])==400
            scored=b.metrics(r['trace'],case,p['geometry'],goal)
            assert all(r[k]==v for k,v in scored.items())
            reused.append(dict(profile=PROFILE,init=init,goal=goal,condition=arm,
                trace=r['trace'],signatures=r['signatures'],action_hashes=r['action_hashes'],**scored,
                provenance=dict(kind='reused',path=str(path),sha256=sha(path),arm=arm)))
        path=PRIOR/f'phase_{PROFILE}_{init}.jsonl.gz'
        marker=read(PRIOR/f'{PROFILE}_{init}_COMPLETE.json')
        assert marker['weights_unchanged'] and marker['protocol_sha256']==p['previous_protocol_sha256']
        assert marker['files'][path.name]==sha(path)
        sources[str(path)]=sha(path)
        for r in rows(path):
            assert r['goal']=='right' and r['window'][0] in BOUNDARIES and r['window'][1]-r['window'][0]==40
            scored=b.metrics(r['trace'],case,p['geometry'],'right')
            assert all(r[k]==v for k,v in scored.items())
            reused.append(dict(profile=PROFILE,init=init,goal='right',condition='window'+str(r['window'][0]),
                window=r['window'],trace=r['trace'],signatures=r['signatures'],action_hashes=r['action_hashes'],**scored,
                provenance=dict(kind='reused',path=str(path),sha256=sha(path),window=r['window'])))
    assert len(reused)==500
    with gzip.open(RUN/'reuse.jsonl.gz','xt',compresslevel=5) as f:
        for r in reused:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    write(RUN/'reuse_manifest.json',dict(episodes=500,sources=sources,file_sha256=sha(RUN/'reuse.jsonl.gz'),protocol_sha256=sha(RUN/'protocol.json')))
    print('PREPARED new400 reused500 total900',flush=True)


def preflight():
    p=read(RUN/'protocol.json');case=read(RUN/'cases.json')[0]
    lab=b.load(PROFILE,p);lab.profile=PROFILE
    before=b.fingerprint(lab);base=baseline_rows(case['init'],p);checks=[]
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for goal in GOALS:
                for boundary in (0,80):
                    obs,sig=m.replay(lab,case,base[goal,'native'],boundary)
                    aa=lab.rt.physical(m.chunk(lab,obs,case,goal,boundary//10,'native'))
                    hh=hashlib.sha256(np.clip(aa[:10],-1,1).astype(np.float32).tobytes()).hexdigest()
                    assert hh==base[goal,'native']['action_hashes'][boundary//10]
                    pre=b.prefixes(lab,obs,lab.real_text[goal],'whole400')
                    x=lab.rt.noise(case['seed'],boundary//10);t=torch.ones(1,device=x.device)
                    assert torch.equal(m.field(lab,pre,x,t,'swap'),b.field(lab,pre,lab.real_text[goal],'mu400',x,t,defaultdict(list)))
                    if boundary==0:
                        controls=lab.rt.physical(m.chunk(lab,obs,case,goal,0,'swap'))
                        hh=hashlib.sha256(np.clip(controls[:10],-1,1).astype(np.float32).tobytes()).hexdigest()
                        assert hh==base[goal,'mu150']['action_hashes'][0]
                    checks.append(dict(goal=goal,boundary=boundary,native_hash_match=True,swap_field_match=True))
    finally:lab.ctx.env.close()
    assert before==b.fingerprint(lab)
    write(RUN/'PREFLIGHT.json',dict(checked_utc=datetime.now(timezone.utc).isoformat(),checks=checks,
        initial_swap_matches_mu150_all3=True,weights_unchanged=True,protocol_sha256=sha(RUN/'protocol.json')))
    print('PREFLIGHT PASSED',flush=True)


def episode(lab,case,goal,start,base):
    obs=m.reset(lab,case);tr=m.init_trace(obs,lab);hashes=[];sigs=[b.ref.old.timing.signature(lab,obs)]
    began=time.monotonic()
    for block in range(40):
        mode='swap' if start<=10*block<start+40 else 'native'
        controls=lab.rt.physical(m.chunk(lab,obs,case,goal,block,mode))
        obs,h=m.step_block(lab,obs,controls,10*block,case,tr)
        hashes.append(h);sigs.append(b.ref.old.timing.signature(lab,obs))
    assert hashes[:start//10]==base[goal,'native']['action_hashes'][:start//10]
    assert sigs[:start//10+1]==base[goal,'native']['signatures'][:start//10+1]
    if start==0:assert hashes[:4]==base[goal,'mu150']['action_hashes'][:4]
    return dict(profile=PROFILE,init=case['init'],goal=goal,condition='window'+str(start),window=[start,start+40],
        trace=tr,action_hashes=hashes,signatures=sigs,**b.metrics(tr,case,lab.ctx.geometry,goal),
        seconds=time.monotonic()-began,provenance=dict(kind='new',program_sha256=sha(__file__)))


def worker(init):
    torch.set_num_threads(2);p=read(RUN/'protocol.json')
    assert sha(__file__)==p['program_sha256'] and sha(PRIOR/'mechanism_mu.py')==p['previous_program_sha256']
    case=next(c for c in read(RUN/'cases.json') if c['init']==init)
    base=baseline_rows(init,p);lab=b.load(PROFILE,p);lab.profile=PROFILE;before=b.fingerprint(lab)
    dest=RUN/f'case_{init}.jsonl.gz';assert not dest.exists()
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),gzip.open(dest,'xt',compresslevel=5) as f:
            for goal in ('left','front'):
                for start in BOUNDARIES:
                    r=episode(lab,case,goal,start,base)
                    f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');f.flush()
                    print('EPISODE',init,goal,start,r['first'],r['geometric_correct'],round(r['seconds'],1),flush=True)
    finally:lab.ctx.env.close()
    assert before==b.fingerprint(lab)
    write(RUN/f'case_{init}_COMPLETE.json',dict(init=init,episodes=8,weights_unchanged=True,weights_fingerprints=before,
        protocol_sha256=sha(RUN/'protocol.json'),rows_sha256=sha(dest)))


def summarize():
    p=read(RUN/'protocol.json');rm=read(RUN/'reuse_manifest.json')
    assert sha(RUN/'reuse.jsonl.gz')==rm['file_sha256']
    rr=rows(RUN/'reuse.jsonl.gz')
    for init in p['ids']:
        mark=read(RUN/f'case_{init}_COMPLETE.json')
        assert mark['weights_unchanged'] and mark['rows_sha256']==sha(RUN/f'case_{init}.jsonl.gz')
        rr+=rows(RUN/f'case_{init}.jsonl.gz')
    assert len(rr)==900
    lookup={(r['init'],r['condition'],r['goal']):r for r in rr};assert len(lookup)==900
    result={}
    for cond in CONDITIONS:
        out=dict(goals={},both_old_ids=[],all3_ids=[])
        for goal in GOALS:
            rs=[lookup[i,cond,goal] for i in p['ids']]
            dist=Counter('none' if not r['first'] else r['first'][0] if len(r['first'])==1 else 'ambiguous:'+','.join(r['first']) for r in rs)
            gained=[r['init'] for r in rs if r['geometric_correct'] and not lookup[r['init'],'native',goal]['geometric_correct']]
            lost=[r['init'] for r in rs if not r['geometric_correct'] and lookup[r['init'],'native',goal]['geometric_correct']]
            low=int(cond[6:]) if cond.startswith('window') else 0
            before=[];before_correct=[];risk=[]
            for r in rs:
                native=lookup[r['init'],'native',goal]
                early=bool(native['first_step'] is not None and native['first_step']+4<=low)
                (before if early else risk).append(r)
                if early and native['geometric_correct']:before_correct.append(r)
                if early:assert r['first']==native['first'] and r['first_step']==native['first_step']
            out['goals'][goal]=dict(n=50,G=sum(r['geometric_correct'] for r in rs),T=sum(r['final400_success'] for r in rs),
                H=sum(r['hold45of50'] for r in rs),E=sum(r['ever'][goal] for r in rs),first_distribution=dict(dist),
                correct_ids=[r['init'] for r in rs if r['geometric_correct']],gained_ids=gained,lost_ids=lost,
                retained_native_correct_ids=[r['init'] for r in rs if r['geometric_correct'] and lookup[r['init'],'native',goal]['geometric_correct']],
                any_first_before_window=len(before),correct_first_before_window=len(before_correct),at_risk_n=len(risk),
                at_risk_G=sum(r['geometric_correct'] for r in risk))
        for init in p['ids']:
            if all(lookup[init,cond,g]['geometric_correct'] for g in ('left','front')):out['both_old_ids'].append(init)
            if all(lookup[init,cond,g]['geometric_correct'] for g in GOALS):out['all3_ids'].append(init)
        out['both_old_G']=len(out['both_old_ids']);out['all3_G']=len(out['all3_ids'])
        out['old_total_G']=sum(out['goals'][g]['G'] for g in ('left','front'))
        result[cond]=out
    write(RUN/'summary.json',dict(status='complete',profile=PROFILE,new_episodes=400,reused_episodes=500,total_rows=900,
        primary='G: correct first unique geometric region; allcounts/50 except old_total_G/100',conditions=result,protocol_sha256=sha(RUN/'protocol.json')))
    write(RUN/'COMPLETE.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),new_episodes=400,reused_episodes=500,total_rows=900))


def controller():
    p=read(RUN/'protocol.json');assert read(RUN/'PREFLIGHT.json')['protocol_sha256']==sha(RUN/'protocol.json')
    b.identity_files(p);assert sha(m.SOURCE/'factorial50.py')==p['source_program_sha256']
    pending=[i for i in p['ids'] if not (RUN/f'case_{i}_COMPLETE.json').exists()];live=[];began=time.time()
    write(RUN/'STARTED.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),new_episodes=400,reused_episodes=500))
    try:
        while pending or live:
            for gpu in (0,1):
                while pending and sum(v[3]==gpu for v in live)<4:
                    init=pending.pop(0);log=(RUN/f'worker_{init}.log').open('a')
                    proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker','--init',str(init)],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)})
                    live.append((proc,log,init,gpu));print('START',init,gpu,proc.pid,flush=True)
            for item in list(live):
                proc,log,init,gpu=item
                if proc.poll() is None:continue
                live.remove(item);log.close();assert proc.returncode==0 and (RUN/f'case_{init}_COMPLETE.json').exists(),(init,proc.returncode)
            done=[read(f) for f in RUN.glob('case_*_COMPLETE.json')]
            write(RUN/'status.json',dict(running=True,pid=os.getpid(),elapsed_seconds=time.time()-began,
                workers=len(live),pending=len(pending),completed_units=len(done),new_episodes=sum(v['episodes'] for v in done)))
            time.sleep(3)
        summarize();write(RUN/'status.json',dict(running=False,complete=True,**read(RUN/'COMPLETE.json')))
    finally:
        for proc,log,_,_ in live:
            if proc.poll() is None:proc.terminate();proc.wait()
            log.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','preflight','worker','controller','summarize'));parser.add_argument('--init',type=int)
    args=parser.parse_args()
    try:
        if args.mode=='prepare':prepare()
        elif args.mode=='preflight':preflight()
        elif args.mode=='worker':worker(args.init)
        elif args.mode=='controller':controller()
        else:summarize()
    except BaseException as error:
        import traceback
        write(RUN/f'FAILED_{args.mode}_{args.init}.json',dict(error=str(error),traceback=traceback.format_exc()));raise
