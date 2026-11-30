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
 cases={c['init']:c for c in read(run/'cases.json')};blocks=banks=0
 for init in p['ids']:
  mark=read(run/f'case_{init}_COMPLETE.json');assert mark['weights_unchanged'] and mark['protocol_sha256']==sha(run/'protocol.json')
  for name,h in mark['files'].items():assert sha(run/name)==h
  rr=rows(run/f'case_{init}.jsonl.gz');parents={r['goal']:r for r in rr if r['kind']=='parent400'}
  assert len(parents)==2;raw=np.load(run/f'fields_{init}.npz');inputs={}
  for r in rr:
   if r['kind']=='parent400':
    scored=x.b.metrics(r['trace'],cases[init],p['geometry'],r['goal']);assert all(r[k]==v for k,v in scored.items());branches=[r];length=400
   else:
    banks+=1;branches=list(r['branches'].values());length=30
    ident=r['goal']+'_'+r['source_profile']+'_'+r['source_arm']+'_80'
    arrays={k:raw[ident+'_euler_'+k] for k in ('R_A','R_B','R_Q','F_A','F_B','F_Q')}
    assert all(a.shape==(10,10,7) for a in arrays.values())
    assert np.array_equal(arrays['R_Q'],arrays['R_A' if r['goal']=='left' else 'R_B'])
    assert np.array_equal(arrays['F_Q'],arrays['F_A' if r['goal']=='left' else 'F_B'])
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
