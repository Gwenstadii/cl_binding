"""Independent integrity/score audit and figures for a completed K32 run."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def audit(run):
    sys.path.insert(0, str(run))
    import k32 as exp
    p = read(run/'protocol.json')
    exp.validate_program(p)
    exp.b.identity_files(p)
    assert not list(run.glob('FAILED*'))
    assert sha(run/'calibration_cases.json') == p['calibration_cases_sha256']
    assert sha(run/'pilot_cases.json') == p['pilot_cases_sha256']
    assert sha(run/'historical_case_inventory.json') == p['historical_case_inventory_sha256']
    for stage in ('collect', 'evaluate'):
        for lane in range(8):
            assert read(run/f'{stage}_lane_{lane}_COMPLETE.json')['weights_unchanged']
    cal = read(run/'calibration_cases.json')
    pilot = read(run/'pilot_cases.json')
    known = set()
    for path, expected in read(run/'historical_case_inventory.json').items():
        assert sha(Path(path)) == expected
        known.update(r.get('signature', {}).get('sim') for r in read(Path(path)) if isinstance(r, dict))
    assert len({c['signature']['sim'] for c in pilot}) == 20
    assert not any(c['signature']['sim'] in known for c in pilot)
    assert set(p['split']['train']).isdisjoint(p['split']['validation'])
    assert set(p['split']['train']).isdisjoint(p['split']['historical_test'])
    assert set(p['split']['validation']).isdisjoint(p['split']['historical_test'])
    drivers, bank_count, euler_count, observed_states = Counter(), 0, 0, set()
    for case in cal:
        init = case['init']
        marker = read(run/f'calibration_{init}_COMPLETE.json')
        assert marker['fields_sha256'] == sha(run/f'calibration_{init}.npz')
        assert marker['protocol_sha256'] == sha(run/'protocol.json') and marker['native_paths_exact']
        for path, expected in marker['sources'].items():
            assert sha(Path(path)) == expected
        assert len(marker['banks']) == 15
        with np.load(run/f'calibration_{init}.npz', allow_pickle=False) as arrays:
            for bank in marker['banks']:
                assert bank['native_path_exact']
                observed_states.add(bank['signature'])
                for key in ('F_A','F_B','F_N','P_A','P_B','x'):
                    value = arrays[bank['key']+'_'+key]
                    assert value.shape == (10,50,32) and np.isfinite(value).all()
                assert arrays[bank['key']+'_t'].shape == (10,1)
                drivers[bank['driver']] += 1
                bank_count += 1
                euler_count += 10
    assert bank_count == 750 and euler_count == 7500
    moments = exp.math.empty_moments()
    for _, fields in exp.banks_for(p['split']['train']):
        exp.math.add_moments(moments, fields)
    fit = read(run/'fit.json')
    fit_marker = read(run/'FIT_COMPLETE.json')
    assert sha(run/'fit.json') == fit_marker['fit_sha256']
    for arm in ('old_only','joint'):
        model = read(run/f'map_{arm}.json')
        assert fit_marker['maps'][arm] == sha(run/f'map_{arm}.json')
        weights = exp.math.solve(moments, model['ridge'], arm == 'joint').astype(np.float32)
        np.testing.assert_array_equal(weights, np.asarray(model['weights'], dtype=np.float32))
        result = exp.scores_for(p['split']['historical_test'], weights.astype(float))
        assert result == fit['stages'][arm]['historical_test']
        candidates = fit['stages'][arm]['candidates']
        assert model['ridge'] == min(candidates, key=lambda v:v['score'])['ridge']
    case_map = {c['init']:c for c in pilot}
    allrows, blocks, learned = [], 0, 0
    for case in pilot:
        path = run/f'pilot_{case["init"]}.jsonl.gz'
        marker = read(run/f'pilot_{case["init"]}_COMPLETE.json')
        assert sha(path) == marker['rows_sha256'] and marker['protocol_sha256'] == sha(run/'protocol.json')
        records = list(exp.rows(path))
        assert len(records) == 12
        assert {(r['arm'],r['goal']) for r in records} == {(a,g) for a in exp.ARMS for g in exp.GOALS}
        for row in records:
            trace = row['trace']
            assert all(len(trace[k]) == 400 for k in ('object','eef','actions','success','contacts','regions'))
            assert len(row['signatures']) == 41 and len(row['action_hashes']) == 40
            result = exp.b.metrics(trace, case_map[row['init']], p['geometry'], row['goal'])
            assert all(row[k] == v for k,v in result.items())
            bit = 1 << exp.b.GOALS.index(row['goal'])
            assert row['E'] == any(value & bit for value in trace['success'])
            actions = np.asarray(trace['actions'], dtype='<f4')
            assert actions.shape == (400,7) and np.isfinite(actions).all()
            for block, expected in enumerate(row['action_hashes']):
                assert hashlib.sha256(actions[10*block:10*block+10].tobytes()).hexdigest() == expected
                blocks += 1
            if row['arm'] in ('old_only','joint'):
                assert row['queries'].get('R_velocity_queries',0) == 0
                learned += 1
            allrows.append(row)
    assert len(allrows) == 240 and blocks == 9600 and learned == 120
    summary_sha = sha(run/'summary.json')
    exp.summarize()
    assert sha(run/'summary.json') == summary_sha
    lookup = {(r['init'],r['arm'],r['goal']):r for r in allrows}
    rng = np.random.default_rng(20261130)
    draws = rng.integers(0,20,size=(5000,20))
    paired = {}
    for arm in exp.ARMS[1:]:
        paired[arm] = {}
        for name, goals, metric in [('old_joint_G',exp.GOALS[:2],'geometric_correct'),
                                    ('new_E',('right',),'E'),('new_G',('right',),'geometric_correct'),
                                    ('all3_E',exp.GOALS,'E'),('all3_T',exp.GOALS,'final400_success')]:
            delta = np.asarray([int(all(lookup[c['init'],arm,g][metric] for g in goals))-
                                int(all(lookup[c['init'],'native',g][metric] for g in goals)) for c in pilot])
            paired[arm][name] = dict(difference=float(delta.mean()),
                ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                gains=int(np.sum(delta>0)),losses=int(np.sum(delta<0)))
    write(run/'paired_uncertainty.json', dict(method='5000 paired initial-state bootstrap, fixed policies/maps; no training-seed uncertainty',
                                             comparisons=paired))
    branch_errors = {}
    alpha = p['profiles'][exp.PROFILE]['alpha']
    for arm in exp.ARMS:
        weights = np.asarray(read(run/f'map_{arm}.json')['weights']) if arm in ('old_only','joint') else None
        energies = dict(mean_error2=0., difference_error2=0., old_pair_average_error2=0.)
        for _, fields in exp.banks_for(p['split']['historical_test']):
            mf = (fields['F_A'].astype(float)+fields['F_B'])/2
            mp = (fields['P_A'].astype(float)+fields['P_B'])/2
            df = (fields['F_A'].astype(float)-fields['F_B'])/2
            dp = (fields['P_A'].astype(float)-fields['P_B'])/2
            if weights is None:
                predicted_mean = mp if arm == 'fixed' else mf
                predicted_difference = (alpha if arm == 'fixed' else 1.)*df
            else:
                predicted_mean = mf@weights[:32]+weights[64]
                predicted_difference = df@weights[32:64]
            em = (predicted_mean-mp)[:,:10,:7]
            ed = (predicted_difference-dp)[:,:10,:7]
            mean_error, difference_error = float(np.sum(em*em)), float(np.sum(ed*ed))
            pair_error = float((np.sum((em+ed)**2)+np.sum((em-ed)**2))/2)
            assert np.isclose(mean_error+difference_error,pair_error,rtol=1e-10,atol=1e-8)
            energies['mean_error2'] += mean_error
            energies['difference_error2'] += difference_error
            energies['old_pair_average_error2'] += pair_error
        total = max(energies['old_pair_average_error2'],1e-30)
        branch_errors[arm] = dict(**energies,mean_error_fraction=energies['mean_error2']/total,
                                  difference_error_fraction=energies['difference_error2']/total)
    write(run/'branch_errors.json',dict(scope='Historical test inputs; all10 Euler, first10 positions x7',
          identity='Average squared A/B error = mean squared error + half-difference squared error',
          warning='Output reconstruction error allocation, not physical causal contribution or semantic information percentage',
          conditions=branch_errors))
    write(run/'audit.json', dict(audited_utc=datetime.now(timezone.utc).isoformat(),
        calibration_banks=bank_count, full_euler_inputs=euler_count, driver_counts=dict(drivers),
        distinct_calibration_observation_signatures=len(observed_states),
        episodes=len(allrows), action_blocks_verified=blocks, learned_episodes_without_P_queries=learned,
        model_files_and_runtime_pins_verified=True, frozen_parameters_verified=True,
        map_coefficients_recomputed_exact=True, historical_test_metrics_recomputed=True,
        pilot_initial_states_disjoint_from_registered_history=True, all_pilot_metrics_recomputed=True,
        summary_recomputed_identical=True, no_failed_files=True, audit_program_sha256=sha(Path(__file__))))


def plot(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = read(run/'summary.json')['conditions']
    arms = ('native','fixed','old_only','joint')
    data = np.array([[summary[a]['joint']['old']['G'],summary[a]['per_goal']['right']['G'],
                      summary[a]['per_goal']['right']['E'],summary[a]['joint']['all3']['E'],
                      summary[a]['joint']['all3']['T']] for a in arms])
    fig, ax = plt.subplots(figsize=(10,4.6),layout='constrained')
    ax.imshow(data,cmap='YlGnBu',vmin=0,vmax=20,aspect='auto')
    for i in range(4):
        for j in range(5):
            ax.text(j,i,f'{data[i,j]}/20',ha='center',va='center',fontsize=12,
                    color='white' if data[i,j]>=13 else '#222')
    ax.set_xticks(range(5),['Both old G','New Right G','New Right E','All three E','All three T'])
    ax.set_yticks(range(4),['Native F','Online parent mean','Learned: old only','Learned: old + new'])
    ax.set_title('K32: two learned response maps, 20 fresh paired initial states',pad=15)
    fig.savefig(run/'k32_results.png',dpi=180)
    fig.savefig(run/'k32_results.svg')
    plt.close(fig)


def package(run):
    excluded = {'artifact_manifest.json', 'audit.log'}
    write(run/'artifact_manifest.json', {p.name:dict(size=p.stat().st_size,sha256=sha(p))
          for p in sorted(run.iterdir()) if p.is_file() and p.name not in excluded})
    archive = run.parent/(run.name+'_evidence.tar.gz')
    with tarfile.open(archive,'w:gz') as handle:
        for path in sorted(run.iterdir()):
            if path.is_file() and path.name != 'audit.log':
                handle.add(path,arcname=path.name)
    print(json.dumps(dict(archive=str(archive),size=archive.stat().st_size,sha256=sha(archive))),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    audit(args.run)
    plot(args.run)
    package(args.run)
