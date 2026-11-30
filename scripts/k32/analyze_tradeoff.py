"""Post-hoc K32 fixed-input diagnostics; never refit maps or run a policy.

Requires the locally archived full response arrays and fitted map JSON files.
The resulting branch swaps are velocity-field calculations, not robot rollouts.
"""
import argparse
from pathlib import Path
import json
import hashlib
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k32_math as math


def analyze(run):
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    protocol = read(run/'protocol.json')
    fit_marker = read(run/'FIT_COMPLETE.json')
    sources = {'protocol.json': sha(run/'protocol.json')}
    for name in ('old_only', 'joint'):
        assert sha(run/f'map_{name}.json') == fit_marker['maps'][name]
        sources[f'map_{name}.json'] = sha(run/f'map_{name}.json')
    maps = {name: np.asarray(read(run/f'map_{name}.json')['weights'], dtype=float)
            for name in ('old_only', 'joint')}
    scores = {split: {arm: math.empty_scores() for arm in maps}
              for split in ('train', 'validation', 'historical_test')}
    variants = ('old_mu_old_d', 'joint_mu_old_d', 'old_mu_joint_d', 'joint_mu_joint_d',
                'parent_mu_old_d', 'parent_mu_joint_d')
    swaps = {name: math.empty_scores() for name in variants}
    mu_stats = {name: dict(dot=0., correction2=0., required2=0.) for name in maps}
    feature_squares = {g: np.zeros(65) for g in ('old','new')}
    feature_rows = dict(old=0,new=0)
    for split, ids in protocol['split'].items():
        for init in ids:
            marker = read(run/f'calibration_{init}_COMPLETE.json')
            assert marker['protocol_sha256'] == sources['protocol.json']
            assert sha(run/f'calibration_{init}.npz') == marker['fields_sha256']
            sources[f'calibration_{init}.npz'] = marker['fields_sha256']
            with np.load(run/f'calibration_{init}.npz', allow_pickle=False) as arrays:
                for bank in marker['banks']:
                    fields = {key: arrays[bank['key']+'_'+key]
                              for key in ('F_A', 'F_B', 'F_N', 'P_A', 'P_B')}
                    mf = (fields['F_A'].astype(float)+fields['F_B'])/2
                    mp = (fields['P_A'].astype(float)+fields['P_B'])/2
                    mu = {name: mf@w[:32]+w[64] for name, w in maps.items()}
                    if split == 'historical_test':
                        required = (mp-mf)[:,:10,:7]
                        for name in maps:
                            correction = (mu[name]-mf)[:,:10,:7]
                            mu_stats[name]['dot'] += float(np.sum(correction*required))
                            mu_stats[name]['correction2'] += float(np.sum(correction**2))
                            mu_stats[name]['required2'] += float(np.sum(required**2))
                    for goal in 'ABN':
                        residual = fields['F_'+goal].astype(float)-mf
                        if split == 'train':
                            group = 'new' if goal == 'N' else 'old'
                            x = np.concatenate((mf,residual,np.ones((*mf.shape[:-1],1))),axis=-1).reshape(-1,65)
                            feature_squares[group] += np.sum(x*x,axis=0)
                            feature_rows[group] += len(x)
                        d = {name: residual@w[32:64] for name, w in maps.items()}
                        for name in maps:
                            math.add_scores(scores[split][name], fields, goal, mu[name]+d[name])
                        if split != 'historical_test':
                            continue
                        predictions = dict(old_mu_old_d=mu['old_only']+d['old_only'],
                            joint_mu_old_d=mu['joint']+d['old_only'],
                            old_mu_joint_d=mu['old_only']+d['joint'],
                            joint_mu_joint_d=mu['joint']+d['joint'],
                            parent_mu_old_d=mp+d['old_only'],
                            parent_mu_joint_d=mp+d['joint'])
                        for name, prediction in predictions.items():
                            math.add_scores(swaps[name], fields, goal, prediction)
    for name, row in mu_stats.items():
        row['projection_on_required_mean_correction'] = row['dot']/max(row['required2'],1e-30)
        row['cosine_with_required_mean_correction'] = row['dot']/max(np.sqrt(row['correction2']*row['required2']),1e-30)
    completed = {split: {arm: math.finish_scores(s) for arm,s in arms.items()}
                 for split,arms in scores.items()}
    original = read(run/'fit.json')
    for arm in maps:
        for group in ('old', 'new'):
            assert np.isclose(completed['historical_test'][arm][group]['execute7']['relative_l2'],
                              original['stages'][arm]['historical_test']['aggregate'][group]['execute7']['relative_l2'],
                              rtol=1e-12, atol=1e-12)
    old_scale = np.maximum(np.sqrt(feature_squares['old']/feature_rows['old']),1e-8)
    joint_scale = np.maximum(np.sqrt((feature_squares['old']/feature_rows['old']+
                                     feature_squares['new']/feature_rows['new'])/2),1e-8)
    old_scale[-1] = joint_scale[-1] = 1
    return dict(scope='Post-hoc analysis of frozen K32 maps and saved common inputs; no refit, no new simulator episodes',
        inference_limit='Branch swaps below are velocity-field counterfactuals on historical test inputs, not physical causal interventions',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        verified_input_sha256=sources, original_test_errors_reproduced=True,
        fixed_map_scores=completed,
        same_input_branch_swaps={name: math.finish_scores(s) for name,s in swaps.items()},
        mean_correction_geometry=mu_stats,
        input_rms_scaling=dict(old_only=old_scale.tolist(),joint=joint_scale.tolist(),
                               joint_over_old= (joint_scale/old_scale).tolist(),
                               note='Scales are computed from groups participating in each fit; effective raw-coordinate ridge penalties are not identical'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    result = analyze(args.run)
    path = args.run/'posthoc_tradeoff.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(
        split_errors={s:{a:{g:r[g]['execute7']['relative_l2'] for g in ('old','new')}
                          for a,r in arms.items()} for s,arms in result['fixed_map_scores'].items()},
        branch_swaps={a:{g:r[g]['execute7']['relative_l2'] for g in ('old','new')}
                      for a,r in result['same_input_branch_swaps'].items()},
        mean_geometry=result['mean_correction_geometry']),indent=2))
