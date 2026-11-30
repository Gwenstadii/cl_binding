"""K31: can learned mean drift redirect competent old-task control?"""
import argparse,gzip,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
RUN=Path(__file__).resolve().parent
PREVIOUS=Path('/home/lzx/cl_binding/.server/k30_3_learning_decomposition_20261129_01')
sys.path.insert(0,str(PREVIOUS))
import learning_decomposition as e
import numpy as np
import torch
m,b=e.m,e.b
read,write,sha,rows=e.read,e.write,e.sha,m.rows
PROFILE='lf_right_1000'
GOALS=('left','front')
MODES=('parent','mean_update','residual_update','native')
e.MODES=MODES

def prepare():
    assert not (RUN/'protocol.json').exists()
    old=read(PREVIOUS/'protocol.json')
    p=dict(name='K31',created_utc=datetime.now(timezone.utc).isoformat(),profiles=old['profiles'],
        ids=list(range(800,850)),geometry=old['geometry'],cases_sha256=old['cases_sha256'],
        source_protocol_sha256=old['source_protocol_sha256'],source_program_sha256=old['source_program_sha256'],
        k303_program_sha256=sha(PREVIOUS/'learning_decomposition.py'),mechanism_program_sha256=sha(m.__file__),
        program_sha256=sha(__file__),goals=list(GOALS),modes=list(MODES),boundary=80,micro_steps=30,
        parent_qualification='100 new parent-native full400 episodes, all50 peroldgoal; no sample filtering during execution',
        source_layers=['own_parent_native80','LR_new_native80','LF_new_native80'],
        primary_subset='own parent full400 G correct AND stable grasp AND no first at80; also separately report locally parent old-progress>Right-progress',
        criterion='at30 Right progress minus requested-old progress changes from negative under parent to positive under mean_update; separately report all-target Right margin',
        factorial=dict(parent='muP+rP(q)',mean_update='muF+rP(q)',residual_update='muP+rF(q)',native='muF+rF(q)'),
        parent_episodes=100,banks=300,branches=1200,residual_gain=1,new_training_steps=0,projection=False,gating=False,
        limitation='30step motion/competition sufficiency, not full-episode Right placement success or location of stored neural modules')
    b.identity_files(p);write(RUN/'cases.json',read(PREVIOUS/'cases.json'));assert sha(RUN/'cases.json')==p['cases_sha256']
    write(RUN/'protocol.json',p);print('PREPARED',flush=True)

def parent_episode(lab,case,goal):
    obs=m.reset(lab,case);tr=m.init_trace(obs,lab);hh=[];sig=[b.ref.old.timing.signature(lab,obs)]
    for block in range(40):
        controls=lab.rt.physical(lab.native('R',lab.real_text[goal],obs,case['seed'],block))
        obs,h=m.step_block(lab,obs,controls,10*block,case,tr);hh.append(h);sig.append(b.ref.old.timing.signature(lab,obs))
    return dict(goal=goal,init=case['init'],trace=tr,action_hashes=hh,signatures=sig,**b.metrics(tr,case,lab.ctx.geometry,goal))

def worker(init):
    torch.set_num_threads(2);p=read(RUN/'protocol.json')
    assert sha(__file__)==p['program_sha256'] and sha(e.__file__)==p['k303_program_sha256'] and sha(m.__file__)==p['mechanism_program_sha256']
    case=next(c for c in read(RUN/'cases.json') if c['init']==init)
    lab=b.load(PROFILE,p);lab.profile=PROFILE;original=lab.spec;before=b.fingerprint(lab)
    dest=RUN/f'case_{init}.jsonl.gz';assert not dest.exists();raw={}
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),gzip.open(dest,'xt',compresslevel=5) as f:
            parents={}
            for goal in GOALS:
                r=parent_episode(lab,case,goal);parents[goal]=r
                f.write(json.dumps(dict(kind='parent400',**r),separators=(',',':'))+'\n');f.flush()
                print('PARENT',init,goal,r['geometric_correct'],flush=True)
            common={owner:m.source_rows(owner,init,p)['native'] for owner in m.PROFILES}
            for goal in GOALS:
                lab.spec=dict(original,goals=[goal])
                sources=[('parent_'+goal,'parent_native',parents[goal]),('lr_front_1000','native',common['lr_front_1000']),('lf_right_1000','new_native',common['lf_right_1000'])]
                for owner,arm,source in sources:
                    fields={};r=e.probe(lab,case,source,owner,arm,80,fields)
                    if arm=='parent_native':assert r['branches']['parent']['action_hashes']==source['action_hashes'][8:11]
                    r.update(kind='probe',parent_full_G=parents[goal]['geometric_correct'],parent_full_T=parents[goal]['final400_success'])
                    for k,v in fields.items():raw[goal+'_'+k]=v
                    f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');f.flush()
                    print('BANK',init,goal,owner,flush=True)
            np.savez_compressed(RUN/f'fields_{init}.npz',**raw)
    finally:lab.ctx.env.close()
    assert before==b.fingerprint(lab)
    write(RUN/f'case_{init}_COMPLETE.json',dict(init=init,parent_episodes=2,banks=6,branches=24,weights_unchanged=True,
        fingerprints=before,protocol_sha256=sha(RUN/'protocol.json'),files={f.name:sha(f) for f in [dest,RUN/f'fields_{init}.npz']}))

def summarize():
    p=read(RUN/'protocol.json');rr=[]
    for init in p['ids']:
        mark=read(RUN/f'case_{init}_COMPLETE.json');assert mark['weights_unchanged']
        for name,h in mark['files'].items():assert sha(RUN/name)==h
        rr+=rows(RUN/f'case_{init}.jsonl.gz')
    parents=[r for r in rr if r['kind']=='parent400'];probes=[r for r in rr if r['kind']=='probe'];assert len(parents)==100 and len(probes)==300
    groups=[]
    for goal in GOALS:
        for owner in ['parent_'+goal,'lr_front_1000','lf_right_1000']:
            rs=[r for r in probes if r['goal']==goal and r['source_profile']==owner]
            qualified=[r for r in rs if r['status']['stable_grasp'] and not r['status']['pre_first'] and (r['parent_full_G'] if owner.startswith('parent_') else True)]
            local=[r for r in qualified if score(r,'parent',30)<0]
            for label,ss in [('all',rs),('qualified',qualified),('parent_old_advantage',local)]:
                if not ss:continue
                med=lambda vs:float(np.median(list(vs)))
                out=dict(goal=goal,source=owner,subset=label,n=len(ss),ids=[r['init'] for r in ss],steps={})
                for step in (10,20,30):
                    modes={}
                    for mode in MODES:
                        snaps=[r['branches'][mode]['snapshots'][str(step)] for r in ss]
                        modes[mode]=dict(old_progress_mm=med(s['progress_xy_m'][goal] for s in snaps)*1000,
                            right_progress_mm=med(s['progress_xy_m']['right'] for s in snaps)*1000,
                            right_minus_old_mm=med(score(r,mode,step) for r in ss)*1000,
                            right_all_margin_mm=med(s['progress_xy_m']['right']-max(v for g,v in s['progress_xy_m'].items() if g!='right') for s in snaps)*1000,
                            contacts=sum(s['contacts']==3 for s in snaps),right_preference=sum(score(r,mode,step)>0 for r in ss),
                            paired_right_minus_old_change_mm=med(score(r,mode,step)-score(r,'parent',step) for r in ss)*1000,
                            flips_from_parent_old_to_right=sum(score(r,'parent',step)<0 and score(r,mode,step)>0 for r in ss))
                    out['steps'][str(step)]=modes
                groups.append(out)
    write(RUN/'summary.json',dict(groups=groups,parent_qualification={g:{k:sum(r[k] for r in parents if r['goal']==g) for k in ['geometric_correct','final400_success','hold45of50']} for g in GOALS},
        parent_episodes=100,banks=300,branches=1200,protocol_sha256=sha(RUN/'protocol.json')))
    write(RUN/'COMPLETE.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),parent_episodes=100,banks=300,branches=1200))

def score(r,mode,step):
    s=r['branches'][mode]['snapshots'][str(step)]['progress_xy_m'];return s['right']-s[r['goal']]

def controller():
    p=read(RUN/'protocol.json');b.identity_files(p);pending=list(p['ids']);live=[];begin=time.time()
    write(RUN/'STARTED.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    try:
        while pending or live:
            for gpu in (0,1):
                while pending and sum(x[3]==gpu for x in live)<4:
                    i=pending.pop(0);log=(RUN/f'worker_{i}.log').open('a')
                    proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker','--init',str(i)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)})
                    live.append((proc,log,i,gpu))
            for item in list(live):
                proc,log,i,gpu=item
                if proc.poll() is None:continue
                live.remove(item);log.close();assert proc.returncode==0 and (RUN/f'case_{i}_COMPLETE.json').exists(),(i,proc.returncode)
            marks=[read(f) for f in RUN.glob('case_*_COMPLETE.json')]
            write(RUN/'status.json',dict(running=True,elapsed_seconds=time.time()-begin,workers=len(live),pending=len(pending),complete_units=len(marks)))
            time.sleep(3)
        summarize();write(RUN/'status.json',dict(running=False,complete=True,**read(RUN/'COMPLETE.json')))
    finally:
        for proc,log,_,_ in live:
            if proc.poll() is None:proc.terminate();proc.wait()
            log.close()

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('mode',choices=['prepare','worker','controller','summarize']);pa.add_argument('--init',type=int);args=pa.parse_args()
    try:
        if args.mode=='prepare':prepare()
        elif args.mode=='worker':worker(args.init)
        elif args.mode=='controller':controller()
        else:summarize()
    except BaseException as error:
        import traceback
        write(RUN/f'FAILED_{args.mode}_{args.init}.json',dict(error=str(error),traceback=traceback.format_exc()));raise
