"""K30-2 causal analysis of mean replacement, no repair search or training."""
import argparse,gzip,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
RUN=Path(__file__).resolve().parent
SOURCE=Path('/home/lzx/cl_binding/.server/k25_factorial50_20261126_01')
sys.path.insert(0,str(SOURCE))
import factorial50 as b
import numpy as np
import torch
PROFILES=('lr_front_1000','lf_right_1000')
BOUNDARIES=(0,40,80,120)
MODES=('native','swap','meanF','meanP','translation','rotation_gripper','padding')

def read(p):return b.read(p)
def write(p,v):b.write(p,v)
def sha(p):return b.sha(p)
def rows(p):return list(b.rows(p))

def prepare():
    assert not (RUN/'protocol.json').exists()
    source=read(SOURCE/'protocol.json');complete=read(SOURCE/'COMPLETE.json')
    assert complete['total']==9000 and sha(SOURCE/'summary.json')==complete['summary_sha256']
    p=dict(name='K30-2',status='locked',created_utc=datetime.now(timezone.utc).isoformat(),
        question='Why LF->Right new Right loses first-target success under mu replacement, whereas LR->Front new Front retains it?',
        profiles={k:source['profiles'][k] for k in PROFILES},ids=source['ids'],probe_ids=list(range(800,810)),
        boundaries=list(BOUNDARIES),probe_source_profiles=list(PROFILES),probe_source_policies=['native','mu150'],
        probe_modes=list(MODES),micro_steps=30,horizon=400,phase_window_length=40,
        geometry=source['geometry'],source_protocol_sha256=sha(SOURCE/'protocol.json'),cases_sha256=sha(SOURCE/'cases.json'),
        source_program_sha256=sha(SOURCE/'factorial50.py'),program_sha256=sha(__file__),
        training_steps=0,residual_gain=1,projection=False,task_group_gating=False,
        phase_new_episodes=400,micro_new_branches=2240,common_input_banks=320,
        probe='same raw observation and same initial noise at t=1; raw normalized norms compared within each model, physical displacements compared across models',
        missing='No new model, learned gate, gain search, paraphrase extension or12k checkpoint in this mechanism batch')
    b.identity_files(p);write(RUN/'cases.json',read(SOURCE/'cases.json'));write(RUN/'protocol.json',p)
    print('PREPARED',400,2240,320,flush=True)

def source_rows(profile,init,p):
    path=SOURCE/f'case_{profile}_{init}.jsonl.gz';marker=read(SOURCE/f'case_{profile}_{init}_COMPLETE.json')
    assert marker['sha256']==sha(path) and marker['weights_unchanged']
    assert marker['protocol_sha256']==p['source_protocol_sha256']
    goal=p['profiles'][profile]['goals'][-1]
    chosen={r['arm']:r for r in rows(path) if r['goal']==goal and r['arm'] in ('native','mu150')}
    assert set(chosen)=={'native','mu150'}
    for r in chosen.values():assert len(r['trace']['actions'])==400
    return chosen

def reset(lab,case):
    obs=b.ref.old.base.sr.reset(lab.ctx,case);assert lab.ctx.signature(obs)==case['signature'];return obs

def replay(lab,case,source,boundary):
    obs=reset(lab,case)
    for block in range(boundary//10):
        obs,_=lab.execute(obs,np.asarray(source['trace']['actions'][10*block:10*block+10],dtype=np.float32),10*block,case['z0'],None)
    sig=b.ref.old.timing.signature(lab,obs)
    assert sig==source['signatures'][boundary//10],('replay',case['init'],boundary)
    return obs,sig

def values(lab,pre,x,t):
    f=[lab.rt.query('F',pre['F',g],x,t).float() for g in 'AB']
    actual=lab.rt.query('F',pre['F','Q'],x,t)
    parent=[lab.rt.query('R',pre['R',g],x,t).float() for g in 'AB']
    mf=(f[0]+f[1])/2;mp=(parent[0]+parent[1])/2
    return actual,mp,mf,f,parent

def field(lab,pre,x,t,mode):
    actual,mp,mf,_,_=values(lab,pre,x,t)
    if mode=='native':return actual
    if mode=='meanF':return mf.to(actual.dtype)
    if mode=='meanP':return mp.to(actual.dtype)
    corrected=mp+(actual.float()-mf)
    if mode=='swap':return corrected.to(actual.dtype)
    out=actual.float().clone()
    sl={'translation':slice(0,3),'rotation_gripper':slice(3,7),'padding':slice(7,32)}[mode]
    out[...,sl]=corrected[...,sl]
    return out.to(actual.dtype)

def chunk(lab,obs,case,goal,block,mode):
    text=lab.real_text[goal]
    if mode=='native':return lab.native('F',text,obs,case['seed'],block)
    pre=b.prefixes(lab,obs,text,'whole400')
    return lab.rt.integrate(lambda x,t:field(lab,pre,x,t,mode),lab.rt.noise(case['seed'],block),10)[...,:7]

def init_trace(obs,lab):
    return dict(start=dict(object=obs[lab.ctx.obj].tolist(),eef=obs['robot0_eef_pos'].tolist()),
                object=[],eef=[],contacts=[],success=[],regions=[],actions=[])

def step_block(lab,obs,controls,start,case,trace):
    actual=np.clip(controls[:10],-1,1).astype(np.float32)
    obs,events=lab.execute(obs,controls,start,case['z0'],None)
    for row,action in zip(events,actual,strict=True):
        for k,v in [('object','obj'),('eef','eef')]:trace[k].append(row[v])
        trace['contacts'].append(int(row['c1'])+2*int(row['c2']))
        trace['success'].append(sum(1<<j for j,g in enumerate(b.GOALS) if row['pred'][g]))
        trace['regions'].append(sum(1<<j for j,g in enumerate(b.GOALS) if g in row['hits']))
        trace['actions'].append(action.tolist())
    return obs,hashlib.sha256(actual.tobytes()).hexdigest()

def phase(lab,case,start,ref):
    goal=lab.spec['goals'][-1];obs=reset(lab,case);tr=init_trace(obs,lab);hashes=[];signatures=[b.ref.old.timing.signature(lab,obs)]
    began=time.monotonic()
    for block in range(40):
        mode='swap' if start<=10*block<start+40 else 'native'
        controls=lab.rt.physical(chunk(lab,obs,case,goal,block,mode))
        obs,h=step_block(lab,obs,controls,10*block,case,tr);hashes.append(h);signatures.append(b.ref.old.timing.signature(lab,obs))
    assert hashes[:start//10]==ref['native']['action_hashes'][:start//10]
    assert signatures[:start//10+1]==ref['native']['signatures'][:start//10+1]
    if start==0:assert hashes[:4]==ref['mu150']['action_hashes'][:4]
    m=b.metrics(tr,case,lab.ctx.geometry,goal)
    native_step=ref['native']['first_step'];native_target_first=ref['native']['first']==[goal]
    return dict(profile=lab.profile,init=case['init'],goal=goal,window=[start,start+40],trace=tr,action_hashes=hashes,signatures=signatures,
        **m,native_target_first_before_window=bool(native_target_first and native_step+4<=start),
        native_baseline={k:ref['native'][k] for k in ['geometric_correct','final400_success','hold45of50','ever','first','first_step']},
        mean150_baseline={k:ref['mu150'][k] for k in ['geometric_correct','final400_success','hold45of50','ever','first','first_step']},
        seconds=time.monotonic()-began)

def norm(x):return float(np.linalg.norm(x))
def cosine(a,c):return float(np.sum(a*c)/max(norm(a)*norm(c),1e-30))
def probe(lab,case,source,boundary,source_profile,source_arm,raw):
    goal=lab.spec['goals'][-1];obs,sig=replay(lab,case,source,boundary)
    pre=b.prefixes(lab,obs,lab.real_text[goal],'whole400');x=lab.rt.noise(case['seed'],boundary//10);t=torch.ones(1,device=x.device)
    actual,mp,mf,f,parent=values(lab,pre,x,t)
    arrays={k:v[0].float().cpu().numpy() for k,v in [('vN',actual),('muF',mf),('muP',mp),('F_A',f[0]),('F_B',f[1])]}
    delta=arrays['muF']-arrays['muP'];resid=arrays['vN']-arrays['muF'];post=arrays['muP']+resid
    ident=f'{source_profile}_{source_arm}_{boundary}'
    for key,v in arrays.items():raw[ident+'_'+key]=v
    raw[ident+'_x0']=x[0].float().cpu().numpy()
    diag={}
    for label,sl in [('executed10',slice(0,10)),('full50',slice(0,50))]:
        rr,dd,vv,uu=[v[sl,:7] for v in [resid,delta,arrays['vN'],post]]
        diag[label]=dict(rN_norm=norm(rr),removed_mean_norm=norm(dd),rN_over_removed=norm(rr)/max(norm(dd),1e-30),
            cos_rN_removed=cosine(rr,dd),native_norm=norm(vv),swapped_norm=norm(uu),cos_swapped_native=cosine(uu,vv),
            residual_over_native=norm(rr)/max(norm(vv),1e-30),removed_by_channel={name:norm(dd[:,s]) for name,s in [('translation',slice(0,3)),('rotation',slice(3,6)),('gripper',slice(6,7))]})
    # Same-input algebra/component gates, before any physical branch.
    swapped=field(lab,pre,x,t,'swap');expected=b.field(lab,pre,lab.real_text[goal],'mu400',x,t,defaultdict(list))
    assert torch.equal(swapped,expected)
    for name,sl in [('translation',slice(0,3)),('rotation_gripper',slice(3,7)),('padding',slice(7,32))]:
        partial=field(lab,pre,x,t,name)
        assert torch.equal(partial[...,sl],swapped[...,sl])
    begin=np.asarray(obs[lab.ctx.obj]);centers={g:np.asarray(lab.ctx.geometry[g]['centre']) for g in b.GOALS}
    bit=1<<b.GOALS.index(goal)
    status=dict(pre_native_success=bool(lab.ctx.flags()[goal]),pre_any_success=any(lab.ctx.flags().values()),
                pre_first= b.ref.old.spec.scoring.movement(source['trace']['regions'],0,boundary)['first'],
                stable_grasp=boundary>=5 and all(c==3 for c in source['trace']['contacts'][boundary-5:boundary]) and
                    all(v[2]-case['z0']>.03 for v in source['trace']['object'][boundary-5:boundary]))
    branches={}
    for mode in MODES:
        now,sig2=replay(lab,case,source,boundary);assert sig2==sig
        tr=init_trace(now,lab);action_hashes=[];snaps={}
        for j in range(3):
            controls=lab.rt.physical(chunk(lab,now,case,goal,boundary//10+j,mode))
            now,h=step_block(lab,now,controls,boundary+10*j,case,tr);action_hashes.append(h)
            end=np.asarray(now[lab.ctx.obj]);progress={g:float(np.linalg.norm(begin[:2]-c[:2])-np.linalg.norm(end[:2]-c[:2])) for g,c in centers.items()}
            snaps[str(10*(j+1))]=dict(book_displacement=(end-begin).tolist(),eef=now['robot0_eef_pos'].tolist(),progress_xy_m=progress,
                target_margin_m=progress[goal]-max(v for g,v in progress.items() if g!=goal),
                relative_target_progress=progress[goal]/max(float(np.linalg.norm(begin[:2]-centers[goal][:2])),1e-6),
                contacts=tr['contacts'][-1],native_goal=bool(tr['success'][-1]&bit))
        if mode=='native':assert action_hashes[0]==source['action_hashes'][boundary//10] if source_profile==lab.profile and source_arm=='native' else True
        branches[mode]=dict(snapshots=snaps,trace=tr,action_hashes=action_hashes,
            target_ever=any(v&bit for v in tr['success']))
    return dict(profile=lab.profile,init=case['init'],goal=goal,source_profile=source_profile,source_arm=source_arm,boundary=boundary,
                x0_sha256=hashlib.sha256(x[0].float().cpu().numpy().tobytes()).hexdigest(),
                signature=sig,status=status,first_euler_diagnostics=diag,branches=branches)

def worker(profile,init):
    torch.set_num_threads(2);p=read(RUN/'protocol.json');assert sha(__file__)==p['program_sha256']
    case=next(c for c in read(RUN/'cases.json') if c['init']==init)
    lab=b.load(profile,p);lab.profile=profile;before=b.fingerprint(lab);ref=source_rows(profile,init,p)
    stem=f'{profile}_{init}';phasefile=RUN/f'phase_{stem}.jsonl.gz';probefile=RUN/f'probe_{stem}.jsonl.gz'
    assert not phasefile.exists()
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),gzip.open(phasefile,'xt',compresslevel=5) as f:
            for start in BOUNDARIES:
                r=phase(lab,case,start,ref);f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');f.flush()
                print('PHASE',profile,init,start,r['geometric_correct'],r['final400_success'],round(r['seconds'],1),flush=True)
            banks=0;raw={}
            if init in p['probe_ids']:
                with gzip.open(probefile,'xt',compresslevel=5) as pf:
                    for owner in PROFILES:
                        sources=source_rows(owner,init,p)
                        for source_arm,source in sources.items():
                            for boundary in BOUNDARIES:
                                r=probe(lab,case,source,boundary,owner,source_arm,raw)
                                pf.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');pf.flush();banks+=1
                                print('PROBE',profile,init,owner,source_arm,boundary,flush=True)
                assert banks==16
                np.savez_compressed(RUN/f'fields_{stem}.npz',**raw)
    finally:lab.ctx.env.close()
    assert before==b.fingerprint(lab)
    files=[phasefile]+([probefile,RUN/f'fields_{stem}.npz'] if init in p['probe_ids'] else [])
    write(RUN/f'{stem}_COMPLETE.json',dict(profile=profile,init=init,phase_episodes=4,banks=banks,micro_branches=banks*len(MODES),
        weights_unchanged=True,weights_fingerprints=before,protocol_sha256=sha(RUN/'protocol.json'),files={f.name:sha(f) for f in files}))

def summarize():
    p=read(RUN/'protocol.json');phase_rows=[];probe_rows=[]
    for profile in PROFILES:
        for init in p['ids']:
            m=read(RUN/f'{profile}_{init}_COMPLETE.json');assert m['weights_unchanged']
            for path,h in m['files'].items():assert sha(RUN/path)==h
            phase_rows+=rows(RUN/f'phase_{profile}_{init}.jsonl.gz')
            if init in p['probe_ids']:probe_rows+=rows(RUN/f'probe_{profile}_{init}.jsonl.gz')
    assert len(phase_rows)==400 and len(probe_rows)==320
    paired=defaultdict(dict)
    for r in probe_rows:paired[r['init'],r['source_profile'],r['source_arm'],r['boundary']][r['profile']]=r
    assert len(paired)==160
    for v in paired.values():
        a,c=[v[pr] for pr in PROFILES]
        assert a['signature']==c['signature'] and a['x0_sha256']==c['x0_sha256']
    probe_summary=[]
    med=lambda seq:float(np.median(list(seq)))
    for pr in PROFILES:
        for owner in PROFILES:
            for arm in ['native','mu150']:
                for boundary in BOUNDARIES:
                    rs=[r for r in probe_rows if (r['profile'],r['source_profile'],r['source_arm'],r['boundary'])==(pr,owner,arm,boundary)]
                    assert len(rs)==10
                    group=dict(profile=pr,source_profile=owner,source_arm=arm,boundary=boundary,n_initial_states=10,
                        pre_goal_success=sum(r['status']['pre_native_success'] for r in rs),stable_grasp=sum(r['status']['stable_grasp'] for r in rs),
                        norms={key:med(r['first_euler_diagnostics']['executed10'][key] for r in rs) for key in ['rN_over_removed','cos_rN_removed','cos_swapped_native','residual_over_native']},branches={})
                    for mode in MODES:
                        group['branches'][mode]={}
                        for step in ['10','30']:
                            group['branches'][mode][step]=dict(
                                target_progress_m=med(r['branches'][mode]['snapshots'][step]['progress_xy_m'][r['goal']] for r in rs),
                                margin_m=med(r['branches'][mode]['snapshots'][step]['target_margin_m'] for r in rs),
                                paired_margin_change_m=med(r['branches'][mode]['snapshots'][step]['target_margin_m']-r['branches']['native']['snapshots'][step]['target_margin_m'] for r in rs),
                                both_contacts=sum(r['branches'][mode]['snapshots'][step]['contacts']==3 for r in rs))
                    probe_summary.append(group)
    write(RUN/'probe_summary.json',dict(common_state_noise_pairs=160,groups=probe_summary,unit='10 paired physical initial states per fixed source/profile/phase stratum; groups share states, not independent replicates'))
    result={}
    for profile in PROFILES:
        result[profile]={}
        for boundary in BOUNDARIES:
            rs=[r for r in phase_rows if r['profile']==profile and r['window'][0]==boundary];assert len(rs)==50
            goal=rs[0]['goal'];out={k:sum(r[k] for r in rs) for k in ['geometric_correct','final400_success','hold45of50']}
            out.update(n=50,ever=sum(r['ever'][goal] for r in rs),already_first_before_window=sum(r['native_target_first_before_window'] for r in rs))
            out['paired_vs_native']={k:dict(gained=[r['init'] for r in rs if r[k] and not r['native_baseline'][k]],lost=[r['init'] for r in rs if not r[k] and r['native_baseline'][k]]) for k in ['geometric_correct','final400_success']}
            result[profile][str(boundary)]=out
    write(RUN/'summary.json',dict(status='complete',phase=result,phase_episodes=400,probe_banks=320,micro_branches=2240,protocol_sha256=sha(RUN/'protocol.json')))
    write(RUN/'COMPLETE.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),phase_episodes=400,probe_banks=320,micro_branches=2240))
    report=['# K30-2：机制分析首批完成','', '这里只检验μ替换，不引入门控、缩放或投影。G/T/H是几何首达、400步放置和最后50步45步保持。各/50。','',
            '| 模型 | 只换μ窗口 | G | T | H | E | 原生首达已早于窗口 |','|---|---|---:|---:|---:|---:|---:|']
    for profile,v in result.items():
        for low,r in v.items():report.append(f'|{profile}|{low}–{int(low)+40}|{r["geometric_correct"]}|{r["final400_success"]}|{r["hold45of50"]}|{r["ever"]}|{r["already_first_before_window"]}|')
    report+=['','完整共同输入响应、2240个30步分叉及原始场张量均在本目录。阶段表不单独确证根因；需要按同状态、抓取状态和源轨迹分层验收。']
    (RUN/'K30-2-auto.md').write_text('\n'.join(report)+'\n')

def controller():
    p=read(RUN/'protocol.json');b.identity_files(p);assert sha(SOURCE/'factorial50.py')==p['source_program_sha256']
    pending=[(pr,i) for i in p['ids'] for pr in PROFILES];live=[];begin=time.time()
    write(RUN/'STARTED.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),phase_episodes=400,micro_branches=2240))
    try:
        while pending or live:
            for gpu in (0,1):
                while pending and sum(item[3]==gpu for item in live)<4:
                    profile,init=pending.pop(0);log=(RUN/f'worker_{profile}_{init}.log').open('a')
                    proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker','--profile',profile,'--init',str(init)],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)})
                    live.append((proc,log,(profile,init),gpu));print('START',profile,init,gpu,proc.pid,flush=True)
            for item in list(live):
                proc,log,key,gpu=item
                if proc.poll() is None:continue
                live.remove(item);log.close();assert proc.returncode==0 and (RUN/f'{key[0]}_{key[1]}_COMPLETE.json').exists(),(key,proc.returncode)
            done=[read(f) for f in RUN.glob('*_COMPLETE.json')]
            write(RUN/'status.json',dict(running=True,pid=os.getpid(),elapsed_seconds=time.time()-begin,workers=len(live),pending_workers=len(pending),
                completed_units=len(done),phase_episodes=sum(m['phase_episodes'] for m in done),micro_branches=sum(m['micro_branches'] for m in done)))
            time.sleep(3)
        summarize();write(RUN/'status.json',dict(running=False,complete=True,**read(RUN/'COMPLETE.json')))
    finally:
        for proc,log,_,_ in live:
            if proc.poll() is None:proc.terminate();proc.wait()
            log.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','worker','controller','summarize']);parser.add_argument('--profile');parser.add_argument('--init',type=int)
    args=parser.parse_args()
    try:
        if args.mode=='prepare':prepare()
        elif args.mode=='worker':worker(args.profile,args.init)
        elif args.mode=='controller':controller()
        else:summarize()
    except BaseException as error:
        import traceback
        write(RUN/f'FAILED_{args.mode}_{args.profile}_{args.init}.json',dict(error=str(error),traceback=traceback.format_exc()));raise
