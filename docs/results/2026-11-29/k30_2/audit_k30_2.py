import json,gzip,hashlib,sys,tarfile,math
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import numpy as np
r=Path('/home/lzx/cl_binding/.server/k30_2_mu_mechanism_20261129_01');src=r.parent/'k25_factorial50_20261126_01'
sys.path.insert(0,str(src));import factorial50 as b
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in gzip.open(p,'rt')]
p=read(r/'protocol.json');cases={c['init']:c for c in read(r/'cases.json')};s=read(r/'summary.json')
assert sha(r/'mechanism_mu.py')==p['program_sha256'] and sha(r/'protocol.json')==s['protocol_sha256']
assert sha(src/'protocol.json')==p['source_protocol_sha256'] and sha(r/'cases.json')==p['cases_sha256']
assert not list(r.glob('FAILED*'))
phase=[];probes=[];blocks=0;prefixes=0;fields={};inputs=defaultdict(dict);risk={};subgroups=[]
for profile in p['profiles']:
    for init in p['ids']:
        marker=read(r/f'{profile}_{init}_COMPLETE.json');assert marker['weights_unchanged'] and marker['protocol_sha256']==sha(r/'protocol.json')
        for name,h in marker['files'].items():assert sha(r/name)==h
        goal=p['profiles'][profile]['goals'][-1]
        baselines={v['arm']:v for v in rows(src/f'case_{profile}_{init}.jsonl.gz') if v['goal']==goal and v['arm'] in ['native','mu150']}
        for v in rows(r/f'phase_{profile}_{init}.jsonl.gz'):
            tr=v['trace'];m=b.metrics(tr,cases[init],p['geometry'],goal)
            assert all(v[k]==value for k,value in m.items())
            aa=np.asarray(tr['actions'],dtype='<f4');assert aa.shape==(400,7)
            for k,h in enumerate(v['action_hashes']):assert hashlib.sha256(aa[k*10:k*10+10].tobytes()).hexdigest()==h;blocks+=1
            low=v['window'][0]
            assert v['action_hashes'][:low//10]==baselines['native']['action_hashes'][:low//10]
            assert v['signatures'][:low//10+1]==baselines['native']['signatures'][:low//10+1]
            if low==0:assert v['action_hashes'][:4]==baselines['mu150']['action_hashes'][:4]
            for kind in ['native','mu150']:
                key='native_baseline' if kind=='native' else 'mean150_baseline'
                assert all(v[key][k]==baselines[kind][k] for k in v[key])
            before=baselines['native']['first_step'];v['any_first_before_window']=before is not None and before+4<=low
            phase.append(v);prefixes+=1
        if init not in p['probe_ids']:continue
        raw=np.load(r/f'fields_{profile}_{init}.npz')
        for v in rows(r/f'probe_{profile}_{init}.jsonl.gz'):
            key=(init,v['source_profile'],v['source_arm'],v['boundary']);inputs[key][profile]=v
            ident=f'{v["source_profile"]}_{v["source_arm"]}_{v["boundary"]}'
            assert sha(r/f'fields_{profile}_{init}.npz')==marker['files'][f'fields_{profile}_{init}.npz']
            x=raw[ident+'_x0'];assert hashlib.sha256(x.tobytes()).hexdigest()==v['x0_sha256']
            mf,mp,vn=[raw[ident+'_'+k] for k in ['muF','muP','vN']]
            assert np.array_equal(mf,(raw[ident+'_F_A']+raw[ident+'_F_B'])/2)
            rr=(vn-mf)[:10,:7];dd=(mf-mp)[:10,:7]
            ratio=float(np.linalg.norm(rr))/max(float(np.linalg.norm(dd)),1e-30)
            assert abs(ratio-v['first_euler_diagnostics']['executed10']['rN_over_removed'])<1e-6
            starts=[]
            for mode,br in v['branches'].items():
                t=br['trace'];assert all(len(t[k])==30 for k in ['actions','object','eef','regions','success','contacts'])
                starts.append(t['start']);actions=np.asarray(t['actions'],dtype='<f4')
                for k,h in enumerate(br['action_hashes']):assert hashlib.sha256(actions[k*10:k*10+10].tobytes()).hexdigest()==h;blocks+=1
                for step in ['10','20','30']:
                    sn=br['snapshots'][step];begin=np.asarray(t['start']['object']);end=np.asarray(t['object'][int(step)-1])
                    assert np.allclose(sn['book_displacement'],end-begin,rtol=0,atol=1e-12)
                    progress={g:float(np.linalg.norm(begin[:2]-np.asarray(geom['centre'])[:2])-np.linalg.norm(end[:2]-np.asarray(geom['centre'])[:2])) for g,geom in p['geometry'].items()}
                    assert all(abs(sn['progress_xy_m'][g]-value)<1e-12 for g,value in progress.items())
                    assert abs(sn['target_margin_m']-(progress[goal]-max(value for g,value in progress.items() if g!=goal)))<1e-12
            assert all(t==starts[0] for t in starts)
            probes.append(v)
        raw.close()
assert len(phase)==400 and len(probes)==320 and blocks==22720 and len(inputs)==160
for v in inputs.values():
    a,c=v.values();assert a['signature']==c['signature'] and a['x0_sha256']==c['x0_sha256']
for pr in p['profiles']:
    risk[pr]={}
    for boundary in p['boundaries']:
        rr=[v for v in phase if v['profile']==pr and v['window'][0]==boundary]
        assert len(rr)==50
        for k in ['geometric_correct','final400_success','hold45of50']:assert sum(v[k] for v in rr)==s['phase'][pr][str(boundary)][k]
        at=[v for v in rr if not v['any_first_before_window']]
        risk[pr][str(boundary)]=dict(n=50,already_any_first=50-len(at),at_risk_n=len(at),at_risk_native_G=sum(v['native_baseline']['geometric_correct'] for v in at),at_risk_treated_G=sum(v['geometric_correct'] for v in at),first_distribution={g:sum((not v['first']) if g=='none' else v['first']==[g] for v in rr) for g in [*b.GOALS,'none']})
for pr in p['profiles']:
    for owner in p['profiles']:
        for arm in p['probe_source_policies']:
            for boundary in p['boundaries']:
                rs=[v for v in probes if (v['profile'],v['source_profile'],v['source_arm'],v['boundary'])==(pr,owner,arm,boundary)]
                for label,ss in [('all',rs),('grasped_predecision',[v for v in rs if v['status']['stable_grasp'] and not v['status']['pre_first']])]:
                    if not ss:continue
                    br={}
                    for mode in p['probe_modes']:
                        def snap(v,m):return v['branches'][m]['snapshots']['30']
                        delta=[snap(v,mode)['target_margin_m']-snap(v,'native')['target_margin_m'] for v in ss]
                        br[mode]=dict(median_margin_mm=float(np.median([snap(v,mode)['target_margin_m'] for v in ss]))*1000,
                            paired_delta_margin_mm=float(np.median(delta))*1000,delta_negative=sum(d<0 for d in delta),
                            median_target_progress_mm=float(np.median([snap(v,mode)['progress_xy_m'][v['goal']] for v in ss]))*1000,
                            median_displacement_m=np.median([snap(v,mode)['book_displacement'] for v in ss],axis=0).tolist(),
                            both_contacts=sum(snap(v,mode)['contacts']==3 for v in ss))
                    subgroups.append(dict(profile=pr,source_profile=owner,source_arm=arm,boundary=boundary,subset=label,n=len(ss),branches=br))
audit=dict(audited_utc=datetime.now(timezone.utc).isoformat(),phase_episodes=400,probe_banks=320,micro_branches=2240,paired_state_noise_banks=160,action_blocks_verified=blocks,prefix_checks=400,unit_markers=100,parameter_checks_passed=True,all_summary_counts_recomputed=True,raw_field_identities_checked=True,micro_progress_recomputed=True,no_failure_files=True)
for name,data in [('audit.json',audit),('at_risk.json',risk),('probe_subgroups.json',subgroups)]:
    (r/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
files=[]
for pattern in ['*.json','phase_*.jsonl.gz','probe_*.jsonl.gz','fields_*.npz','*.log','mechanism_mu.py','K30-2-auto.md','audit_k30_2.py']:
    files.extend(r.glob(pattern))
files=sorted(f for f in set(files) if f.name not in ['artifact_manifest.json','audit_run.log']);manifest={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files}
(r/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(r/'evidence.tar.gz','w:gz') as tar:
    for f in [*files,r/'artifact_manifest.json']:tar.add(f,arcname=f.name)
print(json.dumps(audit));print('ARCHIVE_BYTES',(r/'evidence.tar.gz').stat().st_size)
