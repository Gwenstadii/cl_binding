"""K31 raw-trajectory, response identity and matched-input audit."""
import argparse,gzip,hashlib,json,sys,tarfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def rows(p):return [json.loads(l) for l in gzip.open(p,'rt')]
def main(run):
 sys.path.insert(0,str(run));import k31_old_drift as x
 p=read(run/'protocol.json');assert sha(run/'k31_old_drift.py')==p['program_sha256']
 assert not list(run.glob('FAILED*'));x.b.identity_files(p)
 cases={c['init']:c for c in read(run/'cases.json')};blocks=banks=0;allprobes=[]
 for init in p['ids']:
  mark=read(run/f'case_{init}_COMPLETE.json');assert mark['weights_unchanged'] and mark['protocol_sha256']==sha(run/'protocol.json')
  for name,h in mark['files'].items():assert sha(run/name)==h
  rr=rows(run/f'case_{init}.jsonl.gz');parents={r['goal']:r for r in rr if r['kind']=='parent400'}
  assert len(parents)==2;raw=np.load(run/f'fields_{init}.npz');inputs={}
  for r in rr:
   if r['kind']=='parent400':
    scored=x.b.metrics(r['trace'],cases[init],p['geometry'],r['goal']);assert all(r[k]==v for k,v in scored.items());branches=[r];length=400
   else:
    banks+=1;allprobes.append(r);branches=list(r['branches'].values());length=30
    ident=r['goal']+'_'+r['source_profile']+'_'+r['source_arm']+'_80'
    arrays={k:raw[ident+'_euler_'+k] for k in ('R_A','R_B','R_Q','F_A','F_B','F_Q')}
    assert all(a.shape==(10,10,7) for a in arrays.values())
    assert np.array_equal(arrays['R_Q'],arrays['R_A' if r['goal']=='left' else 'R_B'])
    assert np.array_equal(arrays['F_Q'],arrays['F_A' if r['goal']=='left' else 'F_B'])
    mp=(arrays['R_A']+arrays['R_B'])/2;mf=(arrays['F_A']+arrays['F_B'])/2
    dm=(mf-mp)[0,:,:3];rp=(arrays['R_Q']-mp)[0,:,:3];rf=(arrays['F_Q']-mf)[0,:,:3]
    r['residual_geometry']=dict(cos_parent_residual_mean_drift=x.m.cosine(rp,dm),cos_late_residual_mean_drift=x.m.cosine(rf,dm),
     late_over_parent_residual_norm=float(np.linalg.norm(rf))/max(float(np.linalg.norm(rp)),1e-30),mean_drift_over_parent_residual_norm=float(np.linalg.norm(dm))/max(float(np.linalg.norm(rp)),1e-30))
    for when,data in [('all_euler',arrays),('first_euler',{k:v[:1] for k,v in arrays.items()})]:
     got=x.e.field_stats(data)
     for ch,values in got.items():
      for key,v in values.items():assert abs(v-r['field_diagnostics'][when][ch][key])<1e-6
    assert hashlib.sha256(raw[ident+'_x0'].tobytes()).hexdigest()==r['x0_sha256']
    if r['source_arm']=='parent_native':assert r['branches']['parent']['action_hashes']==parents[r['goal']]['action_hashes'][8:11]
    else:
     key=r['source_profile'];inputs.setdefault(key,[]).append(r)
     # Both old queries use exactly the K30-3 new-Right common raw input/noise.
     prev=next(v for v in rows(x.PREVIOUS/f'probe_lf_right_1000_{init}.jsonl.gz') if v['source_profile']==key and v['source_arm']=='native' and v['boundary']==80)
     assert prev['signature']==r['signature'] and prev['x0_sha256']==r['x0_sha256']
   starts=[]
   for br in branches:
    t=br['trace'];assert all(len(t[k])==length for k in ('object','actions','eef','contacts','success','regions'))
    aa=np.asarray(t['actions'],dtype='<f4')
    for j,h in enumerate(br['action_hashes']):assert hashlib.sha256(aa[j*10:j*10+10].tobytes()).hexdigest()==h;blocks+=1
    if r['kind']=='probe':
     starts.append(t['start']);begin=np.asarray(t['start']['object'])
     for step in (10,20,30):
      sn=br['snapshots'][str(step)];end=np.asarray(t['object'][step-1]);assert np.allclose(end-begin,sn['book_displacement'],atol=1e-12,rtol=0)
      for g,geom in p['geometry'].items():
       c=np.asarray(geom['centre']);prog=float(np.linalg.norm(begin[:2]-c[:2])-np.linalg.norm(end[:2]-c[:2]));assert abs(prog-sn['progress_xy_m'][g])<1e-12
   if starts:assert all(s==starts[0] for s in starts)
  for pair in inputs.values():assert len(pair)==2 and pair[0]['signature']==pair[1]['signature'] and pair[0]['x0_sha256']==pair[1]['x0_sha256']
  raw.close()
 assert banks==300 and blocks==7600
 before=sha(run/'summary.json');completion=(run/'COMPLETE.json').read_bytes();x.summarize();assert before==sha(run/'summary.json');(run/'COMPLETE.json').write_bytes(completion)
 sufficient=[]
 for goal in x.GOALS:
  for owner in ['parent_'+goal,'lr_front_1000','lf_right_1000']:
   ss=[r for r in allprobes if r['goal']==goal and r['source_profile']==owner and r['status']['stable_grasp'] and not r['status']['pre_first'] and (r['parent_full_G'] if owner.startswith('parent_') else True)]
   def snap(r,mode):return r['branches'][mode]['snapshots']['30']['progress_xy_m']
   oldgood=[r for r in ss if snap(r,'parent')[goal]>0 and x.score(r,'parent',30)<0]
   modes={}
   for mode in x.MODES:
    ids=[r['init'] for r in oldgood if snap(r,mode)['right']>0 and x.score(r,mode,30)>0]
    full=[r['init'] for r in oldgood if snap(r,mode)['right']>max(v for g,v in snap(r,mode).items() if g!='right') and snap(r,mode)['right']>0]
    changes=np.array([x.score(r,mode,30)-x.score(r,'parent',30) for r in oldgood])*1000
    ci=[]
    if len(changes):
     rng=np.random.default_rng(310030);boot=changes[rng.integers(0,len(changes),size=(5000,len(changes)))];ci=np.quantile(np.median(boot,axis=1),[.025,.975]).tolist()
    held=[r['init'] for r in oldgood if r['branches'][mode]['snapshots']['30']['contacts']==3]
    modes[mode]=dict(strong_old_to_right_ids=ids,n_strong=len(ids),right_beats_all_ids=full,n_right_beats_all=len(full),both_contact_ids=held,n_both_contact=len(held),n_strong_with_contact=len(set(ids)&set(held)),paired_advantage_change_median_mm=float(np.median(changes)) if len(changes) else None,bootstrap95_mm=ci)
   contrasts={}
   for label,left,right in [('mean_on_parent','mean_update','parent'),('mean_on_late_residual','native','residual_update'),('residual_on_parent','residual_update','parent'),('residual_on_late_mean','native','mean_update')]:
    vs=np.array([x.score(r,left,30)-x.score(r,right,30) for r in oldgood])*1000
    contrasts[label]=dict(paired_median_mm=float(np.median(vs)) if len(vs) else None,positive=int(sum(vs>0)),negative=int(sum(vs<0)))
   geom={key:float(np.median([r['residual_geometry'][key] for r in oldgood])) for key in oldgood[0]['residual_geometry']} if oldgood else {}
   terminal=[r for r in oldgood if r['parent_full_T']]
   ts=dict(n=len(terminal),modes={mode:sum(snap(r,mode)['right']>0 and x.score(r,mode,30)>0 for r in terminal) for mode in x.MODES})
   sufficient.append(dict(goal=goal,source=owner,qualified_n=len(ss),parent_old_positive_and_preferred_n=len(oldgood),ids=[r['init'] for r in oldgood],modes=modes,contrasts=contrasts,first_euler_translation_geometry=geom,parent_terminal_success_sensitivity=ts))
 write(run/'sufficiency.json',dict(groups=sufficient,criterion='Parent has positive old-target progress and old>Right; hybrid has positive Right progress and Right>old. Right>all other goals reported separately.',uncertainty='5000 state bootstrap draws conditional on parent-control qualification, not independent training seeds'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 for ax,goal in zip(axs,x.GOALS):
  group=next(g for g in sufficient if g['goal']==goal and g['source']=='parent_'+goal)
  ss=[r for r in allprobes if r['goal']==goal and r['source_profile']=='parent_'+goal and r['init'] in group['ids']]
  if not ss:ax.text(.5,.5,'No qualified parent controls',ha='center');continue
  data=np.array([[x.score(r,mode,30)*1000 for mode in x.MODES] for r in ss])
  for y in data:ax.plot(range(4),y,color='#acb1b8',alpha=.3,lw=.6)
  ax.plot(range(4),np.median(data,axis=0),'o-',color='#246b88',lw=2,ms=7)
  ax.axhline(0,color='#333',lw=.8);ax.set_xticks(range(4),['Parent','Mean updated','Residual updated','Late'])
  ax.set_title(f'Old {goal.capitalize()} | qualified n={len(ss)}',loc='left');ax.set_ylabel('Right progress - old-goal progress (mm)');ax.grid(axis='y',alpha=.15)
 fig.suptitle('K31 | Mean drift on competent parent-task states',fontweight='bold')
 fig.savefig(run/'old_to_right.png',dpi=180);fig.savefig(run/'old_to_right.svg');plt.close(fig)
 result=dict(audited_utc=datetime.now(timezone.utc).isoformat(),parent_episodes=100,banks=300,branches=1200,action_blocks_verified=blocks,
  fields_verified=3000,parent_replay_exact=True,old_and_new_K303_common_inputs_match=True,weights_unchanged=True,
  all_metrics_recomputed=True,summary_recomputed_identical=True,program_sha256=p['program_sha256'],audit_program_sha256=sha(Path(__file__)))
 write(run/'audit.json',result);print(json.dumps(result),flush=True)
 files=[f for f in sorted(run.iterdir()) if f.is_file() and f.name not in ('artifact_manifest.json','audit.log')]
 write(run/'artifact_manifest.json',dict(files={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files}))
 dest=run.parent/'k31_evidence.tar.gz'
 with tarfile.open(dest,'w:gz') as tf:
  for f in [*files,run/'artifact_manifest.json']:tf.add(f,arcname=f.name)
 print('ARCHIVE',dest,dest.stat().st_size,sha(dest),flush=True)
if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('run',type=Path);main(pa.parse_args().run)
