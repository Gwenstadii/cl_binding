"""Recompute K30-3 physical, field and paired-learning attribution evidence."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rows(p): return [json.loads(line) for line in gzip.open(p,'rt')]


def stats(seq, seed):
    a=np.asarray(seq,dtype=np.float64)*1000
    rng=np.random.default_rng(seed)
    boot=a[rng.integers(0,len(a),size=(5000,len(a)))]
    return dict(n=len(a),paired_median_mm=float(np.median(a)),paired_mean_mm=float(np.mean(a)),
                median_bootstrap95_mm=np.quantile(np.median(boot,axis=1),[.025,.975]).tolist(),
                mean_bootstrap95_mm=np.quantile(np.mean(boot,axis=1),[.025,.975]).tolist(),
                positive=int(sum(a>0)),negative=int(sum(a<0)))


def main(run):
    sys.path.insert(0,str(run))
    import learning_decomposition as exp
    p=read(run/'protocol.json')
    assert sha(run/'learning_decomposition.py')==p['program_sha256']
    assert sha(run/'cases.json')==p['cases_sha256']
    assert not list(run.glob('FAILED*'))
    exp.b.identity_files(p)
    cases={c['init']:c for c in read(run/'cases.json')}
    allrows=[];paired=defaultdict(dict);blocks=0;fieldchecks=0;maxerror=0
    for pr in exp.PROFILES:
        for init in p['ids']:
            marker=read(run/f'{pr}_{init}_COMPLETE.json')
            assert marker['weights_unchanged'] and marker['protocol_sha256']==sha(run/'protocol.json')
            for name,h in marker['files'].items(): assert sha(run/name)==h
            rs=rows(run/f'probe_{pr}_{init}.jsonl.gz')
            assert len(rs)==marker['banks']==len(exp.sources(init))
            assert {(r['source_profile'],r['source_arm'],r['boundary']) for r in rs}==set(exp.sources(init))
            raw=np.load(run/f'fields_{pr}_{init}.npz')
            for r in rs:
                ident=f'{r["source_profile"]}_{r["source_arm"]}_{r["boundary"]}'
                arrays={key:raw[ident+'_euler_'+key] for key in ('R_A','R_B','R_Q','F_A','F_B','F_Q')}
                assert all(a.shape==(10,10,7) for a in arrays.values())
                t=raw[ident+'_euler_t'].ravel()
                assert np.allclose(t,1-np.arange(10)*.1,atol=2e-6,rtol=0)
                assert np.array_equal(raw[ident+'_euler_x'][0],raw[ident+'_x0'][:10,:7])
                assert hashlib.sha256(raw[ident+'_x0'].tobytes()).hexdigest()==r['x0_sha256']
                for k,a in arrays.items(): assert np.array_equal(a[0],raw[ident+'_full0_'+k][:10,:7])
                for when,data in [('all_euler',arrays),('first_euler',{k:a[:1] for k,a in arrays.items()})]:
                    computed=exp.field_stats(data)
                    for channel,metrics in computed.items():
                        for key,value in metrics.items(): assert abs(value-r['field_diagnostics'][when][channel][key])<1e-6
                assert r['field_diagnostics']['native_parent_integration_bitwise']
                mp=(arrays['R_A']+arrays['R_B'])/2;mf=(arrays['F_A']+arrays['F_B'])/2
                error=np.max(np.abs((mf-mp)+((arrays['F_Q']-mf)-(arrays['R_Q']-mp))-(arrays['F_Q']-arrays['R_Q'])))
                maxerror=max(maxerror,float(error));assert error<2e-6
                fieldchecks+=10
                assert set(r['branches'])==set(p['modes'])
                starts=[]
                for mode,br in r['branches'].items():
                    tr=br['trace'];starts.append(tr['start'])
                    assert all(len(tr[k])==30 for k in ['object','eef','actions','contacts','success','regions'])
                    actions=np.asarray(tr['actions'],dtype='<f4')
                    assert actions.shape==(30,7) and np.max(np.abs(actions))<=1
                    for j,h in enumerate(br['action_hashes']):
                        assert hashlib.sha256(actions[10*j:10*j+10].tobytes()).hexdigest()==h
                        blocks+=1
                    begin=np.asarray(tr['start']['object'])
                    for step in (10,20,30):
                        snap=br['snapshots'][str(step)];end=np.asarray(tr['object'][step-1])
                        assert np.allclose(end-begin,snap['book_displacement'],atol=1e-12,rtol=0)
                        pp={}
                        for goal,geom in p['geometry'].items():
                            c=np.asarray(geom['centre']);axis=(c[:2]-begin[:2])/max(np.linalg.norm(c[:2]-begin[:2]),1e-12)
                            pp[goal]=float(np.linalg.norm(begin[:2]-c[:2])-np.linalg.norm(end[:2]-c[:2]))
                            assert abs(pp[goal]-snap['progress_xy_m'][goal])<1e-12
                            assert abs(float((end[:2]-begin[:2])@axis)-snap['directed_displacement_m'][goal])<1e-12
                        assert abs(snap['target_margin_m']-(pp[r['goal']]-max(v for g,v in pp.items() if g!=r['goal'])))<1e-12
                        assert snap['contacts']==tr['contacts'][step-1]
                        assert snap['native_goal']==bool(tr['success'][step-1]&(1<<exp.b.GOALS.index(r['goal'])))
                assert all(v==starts[0] for v in starts)
                paired[init,r['source_profile'],r['source_arm'],r['boundary']][pr]=r
                allrows.append(r)
            raw.close()
    assert len(allrows)==320 and len(paired)==160 and blocks==7680 and fieldchecks==3200
    for pair in paired.values():
        a,c=pair.values()
        assert a['signature']==c['signature'] and a['x0_sha256']==c['x0_sha256']
        assert a['branches']['native']['trace']['start']==c['branches']['native']['trace']['start']
    completion=(run/'COMPLETE.json').read_bytes()
    before=sha(run/'summary.json');exp.summarize();assert sha(run/'summary.json')==before
    (run/'COMPLETE.json').write_bytes(completion)
    groups=[]
    keys=sorted({(r['profile'],r['source_profile'],r['source_arm'],r['boundary']) for r in allrows})
    for key in keys:
        rr=[r for r in allrows if (r['profile'],r['source_profile'],r['source_arm'],r['boundary'])==key]
        for label,rs in [('all',rr),('grasped_predecision',[r for r in rr if r['status']['stable_grasp'] and not r['status']['pre_first']])]:
            if not rs: continue
            out=dict(zip(('profile','source_profile','source_arm','boundary'),key),subset=label,n=len(rs),ids=[r['init'] for r in rs],effects={},bias={})
            for step in ('10','20','30'):
                effects=defaultdict(list)
                for r in rs:
                    y=[r['branches'][mode]['snapshots'][step]['progress_xy_m'][r['goal']] for mode in ('parent','mean_update','residual_update','native')]
                    parent,mean,residual,late=y
                    values=dict(total=late-parent,mean_on_parent=mean-parent,mean_on_late_residual=late-residual,
                        residual_on_parent=residual-parent,residual_on_late_mean=late-mean,
                        mean_symmetric=((mean-parent)+(late-residual))/2,
                        residual_symmetric=((residual-parent)+(late-mean))/2,interaction=late-mean-residual+parent)
                    assert abs(values['mean_symmetric']+values['residual_symmetric']-values['total'])<1e-12
                    for name,value in values.items(): effects[name].append(value)
                out['effects'][step]={name:stats(values,30152026+j) for j,(name,values) in enumerate(effects.items())}
                out['bias'][step]={mode:dict(
                    displacement_mean_mm=(np.mean([r['branches'][mode]['snapshots'][step]['book_displacement'] for r in rs],axis=0)*1000).tolist(),
                    displacement_median_mm=(np.median([r['branches'][mode]['snapshots'][step]['book_displacement'] for r in rs],axis=0)*1000).tolist(),
                    progress_mean_mm={g:float(np.mean([r['branches'][mode]['snapshots'][step]['progress_xy_m'][g] for r in rs]))*1000 for g in exp.b.GOALS},
                    progress_median_mm={g:float(np.median([r['branches'][mode]['snapshots'][step]['progress_xy_m'][g] for r in rs]))*1000 for g in exp.b.GOALS},
                    both_contacts=sum(r['branches'][mode]['snapshots'][step]['contacts']==3 for r in rs)) for mode in p['modes']}
            groups.append(out)
    write(run/'learning_attribution.json',dict(groups=groups,unit='mm of book XY progress toward requested new goal',
        uncertainty='5000 paired-state bootstrap resamples per fixed source/model/subset. Does not estimate training-seed uncertainty. Source strata share initial states.',
        decomposition='Symmetric allocation is average effect over both backgrounds; both conditional effects and interaction also reported.'))
    audit=dict(audited_utc=datetime.now(timezone.utc).isoformat(),banks=320,source_state_noise_pairs=160,
        physical_branches=2560,action_blocks_verified=blocks,euler_field_inputs_verified=fieldchecks,
        parameter_markers=100,parameter_checks=True,all_physical_snapshots_recomputed=True,
        summary_recomputed_identical=True,max_field_identity_error=maxerror,
        native_parent_paths_verified_bitwise=True,no_failed_files=True,
        program_sha256=p['program_sha256'],audit_program_sha256=sha(Path(__file__)))
    write(run/'audit.json',audit)
    print(json.dumps(audit),flush=True)
    return allrows


def archive(run):
    files=[f for f in sorted(run.iterdir()) if f.is_file() and f.name not in ('artifact_manifest.json','audit.log')]
    manifest={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files}
    write(run/'artifact_manifest.json',dict(files=manifest,created_utc=datetime.now(timezone.utc).isoformat()))
    dest=run.parent/'k30_3_evidence.tar.gz'
    with tarfile.open(dest,'w:gz') as tf:
        for f in [*files,run/'artifact_manifest.json']:tf.add(f,arcname=f.name)
    print('ARCHIVE',dest,dest.stat().st_size,sha(dest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('--archive',action='store_true')
    args=parser.parse_args();main(args.run)
    if args.archive: archive(args.run)
