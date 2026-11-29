"""Offline old/new policy assembly from existing trajectories, not new rollouts."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'docs/results/2026-11-26/k25_factorial50'
DEST = ROOT/'docs/results/2026-11-29/k30_plan'
METRICS = ('geometric_correct', 'final400_success', 'hold45of50', 'ever')


def run():
    protocol = json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    with gzip.open(SOURCE/'endpoints.jsonl.gz', 'rt') as f:
        rows = [json.loads(line) for line in f]
    keyed = {(r['profile'],r['init'],r['arm'],r['goal']):r for r in rows}
    assert len(keyed) == len(rows) == 9000
    result=[]
    for profile, config in protocol['profiles'].items():
        new_goal = next(g for g in config['goals'] if g not in config['old'])
        for arm in ('whole150','parallel150','whole400','parallel400'):
            assembled={};actual={}
            for metric in METRICS:
                assembled[metric]=[i for i in protocol['ids'] if
                    all(keyed[profile,i,arm,g][metric] for g in config['old']) and
                    keyed[profile,i,'native',new_goal][metric]]
                actual[metric]=[i for i in protocol['ids'] if
                    all(keyed[profile,i,arm,g][metric] for g in config['goals'])]
            native_new={metric:sum(keyed[profile,i,'native',new_goal][metric] for i in protocol['ids']) for metric in METRICS}
            result.append(dict(profile=profile,old_policy=arm,new_policy='native',new_goal=new_goal,n=50,
                assembled_all_counts={k:len(v) for k,v in assembled.items()},assembled_all_ids=assembled,
                original_all_counts={k:len(v) for k,v in actual.items()},native_new_counts=native_new,
                assembled_old_G_and_new_E=sum(all(keyed[profile,i,arm,g]['geometric_correct'] for g in config['old']) and
                    keyed[profile,i,'native',new_goal]['ever'] for i in protocol['ids'])))
    payload=dict(status='completed_offline_reanalysis',mode='oracle_task_group_policy_assembly',new_rollouts=0,new_policy_forwards=0,
        meaning='Choose existing repaired-policy episodes for old requests and existing native-F episodes for the new request. Uses ground-truth task group; no learned readout demonstrated. Not an optimal-performance upper bound.',
        sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (SOURCE/'protocol.json',SOURCE/'endpoints.jsonl.gz')},
        results=result)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'oracle_reanalysis.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for r in result:
        print(r['profile'],r['old_policy'],'T/E',r['assembled_all_counts']['final400_success'],r['assembled_all_counts']['ever'])


if __name__ == '__main__':
    run()
