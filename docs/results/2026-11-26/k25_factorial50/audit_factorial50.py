import gzip,hashlib,json,struct,sys,math
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
R=Path('/home/lzx/cl_binding/.server/k25_factorial50_20261126_01')
sys.path.insert(0,str(R.parent/'k25_parallel_20261123_01'))
import v_timing_protocol as scoring
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=read(R/'protocol.json');s=read(R/'summary.json');done=read(R/'COMPLETE.json')
assert sha(R/'summary.json')==done['summary_sha256']
assert sha(R/'protocol.json')==s['protocol_sha256'] and sha(R/'factorial50.py')==p['source_sha256']
assert sha(R/'cases.json')==p['cases_sha256']
cases={c['init']:c for c in read(R/'cases.json')};manifest={};endpoints=[];prefixes=0
assert len(cases)==50 and len({c['signature']['sim'] for c in cases.values()})==50
counts={'new_online_complete400':0,'reused_complete400':0};results={};pairs={};cohorts={}
metric=('geometric_correct','final400_success','hold45of50')
for profile,cp in p['profiles'].items():
    record={}
    for i in p['ids']:
        file=R/f'case_{profile}_{i}.jsonl.gz';marker=file.with_name(file.name.replace('.jsonl.gz','_COMPLETE.json'));m=read(marker)
        assert sha(file)==m['sha256'] and m['weights_unchanged'] and m['protocol_sha256']==sha(R/'protocol.json')
        manifest[file.name]=dict(sha256=sha(file),bytes=file.stat().st_size);manifest[marker.name]=dict(sha256=sha(marker),bytes=marker.stat().st_size)
        rows=[json.loads(l) for l in gzip.open(file,'rt')];assert len(rows)==m['episodes']==9*len(cp['goals'])
        resetsha=hashlib.sha256(json.dumps(cases[i]['signature'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        local={}
        for r in rows:
            arm,g=r['arm'],r['goal'];t=r['trace'];key=(i,arm,g)
            assert key not in record and r['profile']==profile and r['init']==i and r['seed']==cases[i]['seed'] and r['alpha']==cp['alpha']
            assert all(len(t[k])==400 for k in ['object','eef','contacts','success','regions','actions'])
            xyz=np.asarray(t['object']);assert xyz.shape==(400,3) and np.isfinite(xyz).all()
            action=np.asarray(t['actions'],dtype=np.float32);assert action.shape==(400,7) and np.isfinite(action).all() and np.max(np.abs(action))<=1
            assert len(r['signatures'])==41 and len(r['action_hashes'])==40 and r['signatures'][0]==resetsha
            for b in range(40):assert hashlib.sha256(action[b*10:b*10+10].astype('<f4').tobytes()).hexdigest()==r['action_hashes'][b]
            masks=np.zeros(400,dtype=np.int32);lift=xyz[:,2]-cases[i]['z0']>.03
            for j,g0 in enumerate(scoring.SITES):
                region=p['geometry'][g0];ext=np.abs(np.asarray(region['rotation']))@np.asarray(region['half_size'])
                inside=lift & np.all(np.abs(xyz[:,:2]-np.asarray(region['centre'])[:2])<=ext[:2],axis=1)
                masks[inside]|=1<<j
            assert masks.tolist()==t['regions']
            movement=scoring.movement(t['regions']);assert r['first']==movement['first'] and r['first_step']==movement['first_step']
            bit=1<<scoring.SITES.index(g);native=[bool(v&bit) for v in t['success']]
            final=native[-1];h=final and sum(native[-50:])>=45
            actual=dict(geometric_correct=movement['first']==[g],final400_success=final,hold45of50=h)
            assert all(r[k]==v for k,v in actual.items()) and r['final50_count']==sum(native[-50:])
            assert r['ever'][g]==any(native) and r['terminal'][g]==final
            mode=r['provenance']['mode'];counts[mode]+=1
            ep=dict(profile=profile,init=i,arm=arm,goal=g,**actual,ever=any(native),first=r['first'],first_step=r['first_step'],first_native_step=next((k+1 for k,v in enumerate(native) if v),None),final50_count=sum(native[-50:]),provenance=r['provenance'])
            record[key]=ep;endpoints.append(ep);local[arm,g]=r
        for method in ['mu','scale','whole','parallel']:
            for g in cp['goals']:
                a,b=local[method+'150',g],local[method+'400',g]
                assert a['action_hashes'][:15]==b['action_hashes'][:15] and a['signatures'][:16]==b['signatures'][:16]
                for key in ['object','eef','contacts','success','regions','actions']:assert a['trace'][key][:150]==b['trace'][key][:150]
                prefixes+=1
    def aggregate(ids,metrics_=metric):
        out={}
        for arm in p['arms']:
            per={g:{k:sum(record[i,arm,g][k] for i in ids) for k in metrics_}|{'n':len(ids)} for g in cp['goals']}
            joint={label:{k:sum(all(record[i,arm,g][k] for g in gs) for i in ids) for k in metrics_} for label,gs in [('old',cp['old']),('all',cp['goals'])]}
            out[arm]=dict(per_goal=per,joint=joint)
        return out
    results[profile]=aggregate(p['ids']);assert results[profile]==s['results'][profile]
    cohorts[profile]={label:aggregate(ids,(*metric,'ever')) for label,ids in [('historical20',range(800,820)),('added30',range(820,850))]}
    pairs[profile]={}
    for a,b in [('mu150','native'),('scale150','native'),('whole150','mu150'),('parallel150','whole150'),('mu400','native'),('scale400','native'),('whole400','mu400'),('parallel400','whole400')]:
        pairs[profile][a+'_vs_'+b]={g:{k:dict(gained=[i for i in p['ids'] if record[i,a,g][k] and not record[i,b,g][k]],lost=[i for i in p['ids'] if not record[i,a,g][k] and record[i,b,g][k]]) for k in metric} for g in cp['goals']}
    print('AUDITED',profile,len(record),flush=True)
assert len(endpoints)==9000 and counts=={'new_online_complete400':7800,'reused_complete400':1200} and prefixes==4000
assert len(list(R.glob('worker_*_COMPLETE.json')))==60 and not list(R.glob('FAILED*'))
for f in R.glob('worker_*_COMPLETE.json'):assert read(f)['weights_unchanged']
audit=dict(audited_utc=datetime.now(timezone.utc).isoformat(),episodes=9000,complete_cases=300,workers=60,counts=counts,window_prefix_pairs=prefixes,action_blocks_verified=360000,all_summary_counts_recomputed=True,all_condition_goal_n=50,geometry_recomputed=True,reset_signatures_verified=True,no_failures=True,raw_trace_bytes=sum(v['bytes'] for k,v in manifest.items() if k.endswith('.gz')))
def write(name,value):(R/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
write('audit.json',audit);write('paired_changes.json',pairs);write('cohorts.json',cohorts);write('trajectory_manifest.json',manifest)
with gzip.open(R/'endpoints.jsonl.gz','wt') as f:
    for r in endpoints:f.write(json.dumps(r,separators=(',',':'))+'\n')
print(json.dumps(audit),flush=True)
