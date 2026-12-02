"""K32: frozen-policy two-map feasibility, complete Euler fields then 240 rollouts.

Deploy beside k32_math.py in a new server run directory. Historical runtime
dependencies and model files are reused read-only and pinned in protocol.json.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
SERVER = Path('/home/lzx/cl_binding/.server')
PREVIOUS = SERVER / 'k30_3_learning_decomposition_20261129_01'
K31 = SERVER / 'k31_old_drift_20261130_02'
sys.path.insert(0, str(PREVIOUS))
import learning_decomposition as historical
import k32_math as math

m, b = historical.m, historical.b
read, write, sha, rows = b.read, b.write, b.sha, b.rows
PROFILE = 'lf_right_1000'
GOALS = ('left', 'front', 'right')
ARMS = ('native', 'fixed', 'old_only', 'joint')
BOUNDARIES = (0, 40, 80, 120, 200)


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_program(p):
    for name, expected in p['programs'].items():
        assert sha(RUN / name) == expected, name
    for name, expected in p['runtime_dependencies'].items():
        assert sha(Path(name)) == expected, name


def prepare():
    assert not (RUN / 'protocol.json').exists()
    previous = read(PREVIOUS / 'protocol.json')
    p = dict(name='K32', created_utc=now(), profiles={PROFILE: previous['profiles'][PROFILE]},
             geometry=previous['geometry'], calibration_ids=list(range(800, 850)),
             split=dict(train=list(range(800, 830)), validation=list(range(830, 840)),
                        historical_test=list(range(840, 850))),
             calibration_sources=['parent_left', 'parent_front', 'native_right'],
             boundaries=list(BOUNDARIES), path_driver='(init+source_index+boundary_index)%3, F_A/F_B/F_N',
             calibration_banks=750, calibration_euler_inputs=7500,
             full_fields='All10 Euler steps, all50 positions, all32 channels; F_A/F_B/F_N/P_A/P_B/x/t',
             source_scope='Historical 50 starts; parent old trajectories from K31, new F trajectory from K25-factorial50',
             formula='T_mu(muF)+T_d(vF(real_q)-muF); T_mu affine32->32, T_d linear32->32, shared over50 positions',
             parameters=2080, targets='P_A/P_B for old canonical queries; unchanged F_N for new query',
             objective='Old group and new group equally weighted for joint; old_only uses old group only; ridge on correction from identity',
             ridge_candidates=list(math.RIDGES), new_task_weight=1.,
             selection='Validation relativeL2^2 old, plus new for joint; first10 positions x7; historical_test never selects',
             padding='Full32 correction; output channels fit independently; validation selection uses executed7, padding errors separate',
             arms=list(ARMS), goals=list(GOALS), horizon=400, intervention_steps=150,
             planned_episodes=240, pilot_ids=list(range(3200, 3220)), stop_on_success=False,
             pilot_seed_rule='reset202611300+candidate; noise2026113000+107*accepted_index',
             primary=['old_joint_G', 'new_E/G and paired loss versus native', 'all3_joint_E/G'],
             auxiliary=['per_goal_T/H', 'old/all jointT/H', 'new success retention/gains/losses'],
             screening_gate=dict(old_joint_G_min=14, old_joint_G_gap_to_fixed_max=2,
                                 new_G_losses_max=2, new_E_losses_max=2),
             gate_note='Sample engineering screen only; not statistical non-inferiority; no automatic larger experiment',
             frozen_backbone_and_action_expert=True, policy_training_steps=0, paraphrases=False,
             programs={n: sha(RUN / n) for n in ('k32.py', 'k32_math.py')},
             runtime_dependencies={str(Path(module.__file__)): sha(Path(module.__file__))
                                   for module in (historical, m, b, b.ref, b.ref.old, b.ref.old.base)},
             source_protocol_sha256=sha(PREVIOUS / 'protocol.json'))
    b.identity_files(p)
    cases = read(PREVIOUS / 'cases.json')
    assert sha(PREVIOUS / 'cases.json') == previous['cases_sha256']
    write(RUN / 'calibration_cases.json', cases)
    p['calibration_cases_sha256'] = sha(RUN / 'calibration_cases.json')
    known, inventory = set(), {}
    for path in sorted(SERVER.glob('*/cases.json')):
        if path.stat().st_size > 4_000_000:
            continue
        try:
            records = read(path)
            if not isinstance(records, list):
                continue
            signatures = [r.get('signature', {}).get('sim') for r in records if isinstance(r, dict)]
            signatures = [s for s in signatures if isinstance(s, str)]
            if signatures:
                known.update(signatures)
                inventory[str(path)] = sha(path)
        except (ValueError, TypeError, AttributeError):
            continue
    assert all(c['signature']['sim'] in known for c in cases)
    ctx = b.ref.old.original.k21.km.Ctx('scene2')
    fresh = []
    try:
        assert ctx.geometry == p['geometry']
        for candidate in range(200):
            seed = 202611300 + candidate
            np.random.seed(seed)
            ctx.env.seed(seed)
            ctx.env.reset()
            case = dict(init=3200+len(fresh), state=np.asarray(ctx.env.get_sim_state(), dtype=np.float64).tolist(),
                        reset_seed=seed, seed=2026113000+107*len(fresh))
            obs = b.ref.old.base.sr.reset(ctx, case)
            signature = ctx.signature(obs)
            if any(ctx.flags().values()) or signature['sim'] in known:
                continue
            known.add(signature['sim'])
            case.update(signature=signature, z0=float(obs[ctx.obj][2]), book_start=obs[ctx.obj].tolist())
            fresh.append(case)
            if len(fresh) == 20:
                break
    finally:
        ctx.env.close()
    assert len(fresh) == 20
    write(RUN / 'pilot_cases.json', fresh)
    write(RUN / 'historical_case_inventory.json', inventory)
    p['pilot_cases_sha256'] = sha(RUN / 'pilot_cases.json')
    p['historical_case_inventory_sha256'] = sha(RUN / 'historical_case_inventory.json')
    p['deduplication_scope'] = 'All available top-level .server/*/cases.json lists with sim signatures, plus within K32; not all possible historical states'
    write(RUN / 'protocol.json', p)
    print('PREPARED calibration750 banks; pilot240 episodes', flush=True)


def load_lab(p):
    validate_program(p)
    lab = b.load(PROFILE, p)
    lab.profile = PROFILE
    return lab


def source_rows(init, p):
    parents_path = K31 / f'case_{init}.jsonl.gz'
    marker = read(K31 / f'case_{init}_COMPLETE.json')
    assert marker['files'][parents_path.name] == sha(parents_path) and marker['weights_unchanged']
    parents = {r['goal']: r for r in rows(parents_path) if r['kind'] == 'parent400'}
    new_path = m.SOURCE / f'case_{PROFILE}_{init}.jsonl.gz'
    new_marker = read(m.SOURCE / f'case_{PROFILE}_{init}_COMPLETE.json')
    assert new_marker['sha256'] == sha(new_path) and new_marker['weights_unchanged']
    new = next(r for r in rows(new_path) if r['goal'] == 'right' and r['arm'] == 'native')
    return [('parent_left', parents['left']), ('parent_front', parents['front']), ('native_right', new)], {
        str(parents_path): sha(parents_path), str(new_path): sha(new_path)}


def collect_bank(lab, obs, case, boundary, driver):
    prefixes = {(role, key): lab.rt.prefix(role, obs, lab.real_text[goal])
                for role, keys in [('F', 'ABN'), ('R', 'AB')]
                for key, goal in zip(keys, GOALS)}
    saved = defaultdict(list)

    def velocity(x, t):
        fields = {role+'_'+key: lab.rt.query(role, prefix, x, t)
                  for (role, key), prefix in prefixes.items()}
        for key, value in fields.items():
            saved[key.replace('R_', 'P_')].append(value[0].float().cpu().numpy().copy())
        saved['x'].append(x[0].float().cpu().numpy().copy())
        saved['t'].append(t.float().cpu().numpy().copy())
        return fields['F_' + driver]

    generated = lab.rt.integrate(velocity, lab.rt.noise(case['seed'], boundary//10), 10)[..., :7]
    direct = lab.native('F', lab.real_text[GOALS['ABN'.index(driver)]], obs, case['seed'], boundary//10)
    assert torch.equal(generated, direct), (case['init'], boundary, driver)
    result = {key: np.stack(values) for key, values in saved.items()}
    assert all(value.shape == (10, 50, 32) for key, value in result.items() if key != 't')
    assert all(np.isfinite(value).all() for value in result.values())
    return result


def collect(lane):
    torch.set_num_threads(2)
    p = read(RUN / 'protocol.json')
    lab = load_lab(p)
    before = b.fingerprint(lab)
    cases = read(RUN / 'calibration_cases.json')[lane::8]
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for case in cases:
                init = case['init']
                assert not (RUN / f'calibration_{init}_COMPLETE.json').exists()
                sources, bindings = source_rows(init, p)
                raw, banks = {}, []
                for source_index, (source, trace) in enumerate(sources):
                    obs = m.reset(lab, case)
                    for block in range(21):
                        assert b.ref.old.timing.signature(lab, obs) == trace['signatures'][block]
                        if block*10 in BOUNDARIES:
                            boundary_index = BOUNDARIES.index(block*10)
                            driver = 'ABN'[(init+source_index+boundary_index) % 3]
                            ident = f'b{len(banks):02d}'
                            fields = collect_bank(lab, obs, case, block*10, driver)
                            for key, value in fields.items():
                                raw[ident+'_'+key] = value
                            banks.append(dict(key=ident, source=source, boundary=block*10, driver=driver,
                                              signature=b.ref.old.timing.signature(lab, obs), native_path_exact=True))
                        if block < 20:
                            obs, _ = lab.execute(obs, np.asarray(trace['trace']['actions'][10*block:10*block+10],
                                                                 dtype=np.float32), block*10, case['z0'], None)
                path = RUN / f'calibration_{init}.npz'
                np.savez_compressed(path, **raw)
                write(RUN / f'calibration_{init}_COMPLETE.json', dict(init=init, banks=banks,
                      fields_sha256=sha(path), sources=bindings, protocol_sha256=sha(RUN / 'protocol.json'),
                      frozen_fingerprints=before, native_paths_exact=True))
                print('COLLECT', init, len(banks), flush=True)
    finally:
        lab.ctx.env.close()
    assert b.fingerprint(lab) == before
    write(RUN / f'collect_lane_{lane}_COMPLETE.json', dict(weights_unchanged=True, fingerprints=before))


def banks_for(ids):
    for init in ids:
        marker = read(RUN / f'calibration_{init}_COMPLETE.json')
        path = RUN / f'calibration_{init}.npz'
        assert marker['fields_sha256'] == sha(path)
        assert marker['protocol_sha256'] == sha(RUN / 'protocol.json')
        with np.load(path, allow_pickle=False) as arrays:
            for bank in marker['banks']:
                yield bank, {key: arrays[bank['key']+'_'+key]
                             for key in ('F_A', 'F_B', 'F_N', 'P_A', 'P_B')}


def scores_for(ids, weights=None, baseline=None):
    scores = math.empty_scores()
    phases = defaultdict(math.empty_scores)
    alpha = read(RUN / 'protocol.json')['profiles'][PROFILE]['alpha']
    for bank, fields in banks_for(ids):
        for goal in 'ABN':
            if baseline == 'native':
                prediction = fields['F_'+goal]
            elif baseline == 'fixed':
                prediction = (fields['P_A'].astype(float)+fields['P_B'])/2 + alpha*(
                    fields['F_'+goal].astype(float)-(fields['F_A'].astype(float)+fields['F_B'])/2)
            else:
                prediction = math.predict(fields, goal, weights)
            math.add_scores(scores, fields, goal, prediction)
            math.add_scores(phases[str(bank['boundary'])], fields, goal, prediction)
    return dict(aggregate=math.finish_scores(scores), by_boundary={k: math.finish_scores(v) for k, v in phases.items()})


def fit():
    p = read(RUN / 'protocol.json')
    validate_program(p)
    assert all(read(RUN / f'collect_lane_{lane}_COMPLETE.json')['weights_unchanged'] for lane in range(8))
    moments = math.empty_moments()
    for _, fields in banks_for(p['split']['train']):
        math.add_moments(moments, fields)
    result = dict(created_utc=now(), protocol_sha256=sha(RUN/'protocol.json'),
                  parameters=2080, stages={}, training_moment_rows={g: r['n'] for g, r in moments.items()})
    for arm in ('old_only', 'joint'):
        candidates = []
        for ridge in math.RIDGES:
            weights = math.solve(moments, ridge, arm == 'joint')
            validation = scores_for(p['split']['validation'], weights)
            value = validation['aggregate']['old']['execute7']['relative_l2']**2
            if arm == 'joint':
                value += validation['aggregate']['new']['execute7']['relative_l2']**2
            candidates.append((value, ridge, weights, validation))
        value, ridge, weights, validation = min(candidates, key=lambda r: r[0])
        assert np.isfinite(weights).all()
        model = dict(arm=arm, weights=weights.astype(np.float32).tolist(), shape=[65, 32], ridge=ridge,
                     protocol_sha256=sha(RUN/'protocol.json'), train_ids=p['split']['train'],
                     validation_ids=p['split']['validation'], historical_test_used_for_selection=False,
                     formula='[muF,eF,1] @ W; first32 rows T_mu, next32 T_d, last row mu bias')
        write(RUN / f'map_{arm}.json', model)
        result['stages'][arm] = dict(ridge=ridge, validation_selection_score=value,
            candidates=[dict(ridge=r[1], score=r[0]) for r in candidates], validation=validation,
            historical_test=scores_for(p['split']['historical_test'], np.asarray(model['weights'], dtype=float)),
            model_sha256=sha(RUN/f'map_{arm}.json'), spectral_norm_mu=float(np.linalg.norm(weights[:32], 2)),
            spectral_norm_d=float(np.linalg.norm(weights[32:64], 2)))
        print('FIT', arm, ridge, result['stages'][arm]['historical_test']['aggregate'], flush=True)
    for baseline in ('native', 'fixed'):
        result['stages'][baseline] = dict(historical_test=scores_for(p['split']['historical_test'], baseline=baseline))
    write(RUN / 'fit.json', result)
    write(RUN / 'FIT_COMPLETE.json', dict(fit_sha256=sha(RUN/'fit.json'), maps={arm:sha(RUN/f'map_{arm}.json')
                                                                           for arm in ('old_only', 'joint')}))


def map_tensor(lab, arm):
    marker = read(RUN / 'FIT_COMPLETE.json')
    assert marker['maps'][arm] == sha(RUN/f'map_{arm}.json')
    model = read(RUN / f'map_{arm}.json')
    assert model['protocol_sha256'] == sha(RUN/'protocol.json')
    return torch.tensor(model['weights'], dtype=torch.float32, device='cuda')


def chunk(lab, case, obs, goal, block, arm, matrices, counter):
    if arm == 'native':
        counter['F_native_chunks'] += 1
        return lab.native('F', lab.real_text[goal], obs, case['seed'], block)
    text = lab.real_text[goal]
    reference = [lab.real_text[g] for g in GOALS[:2]]
    roles = 'FR' if arm == 'fixed' else 'F'
    prefixes = {(role, q): lab.rt.prefix(role, obs, q)
                for role in roles for q in dict.fromkeys([*reference, text] if role == 'F' else reference)}

    def velocity(x, t):
        values = {}
        for (role, q), prefix in prefixes.items():
            values[role, q] = lab.rt.query(role, prefix, x, t)
            counter[role+'_velocity_queries'] += 1
        value = values['F', text]
        mean = (values['F', reference[0]].float()+values['F', reference[1]].float())/2
        residual = value.float()-mean
        if arm == 'fixed':
            mean_p = (values['R', reference[0]].float()+values['R', reference[1]].float())/2
            output = mean_p+lab.alpha*residual
        else:
            with torch.autocast('cuda', enabled=False):
                features = torch.cat((mean, residual, torch.ones_like(mean[..., :1])), dim=-1)
                output = features @ matrices[arm]
        assert torch.isfinite(output).all(), (case['init'], goal, arm, block)
        counter['max_response_abs'] = max(counter['max_response_abs'], float(output.abs().max()))
        return output.to(value.dtype)
    return lab.rt.integrate(velocity, lab.rt.noise(case['seed'], block), 10)[..., :7]


def preflight():
    p = read(RUN/'protocol.json')
    lab = load_lab(p)
    case = read(RUN/'calibration_cases.json')[0]
    before = b.fingerprint(lab)
    matrices = {arm: map_tensor(lab, arm) for arm in ('old_only', 'joint')}
    checks = []
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for goal in GOALS:
                obs = m.reset(lab, case)
                direct = lab.native('F', lab.real_text[goal], obs, case['seed'], 0)
                assert torch.equal(direct, chunk(lab, case, obs, goal, 0, 'native', matrices, defaultdict(int)))
                pre = b.prefixes(lab, obs, lab.real_text[goal], 'whole400')
                reference = lab.rt.integrate(lambda x,t: b.field(lab, pre, lab.real_text[goal], 'whole400', x, t, defaultdict(list)),
                                             lab.rt.noise(case['seed'], 0), 10)[..., :7]
                assert torch.equal(reference, chunk(lab, case, obs, goal, 0, 'fixed', matrices, defaultdict(int)))
                for arm in ('old_only', 'joint'):
                    counts = defaultdict(int)
                    value = chunk(lab, case, obs, goal, 0, arm, matrices, counts)
                    assert counts['R_velocity_queries'] == 0 and torch.isfinite(value).all()
                checks.append(dict(goal=goal, native_exact=True, fixed_exact=True, learned_parent_queries=0))
    finally:
        lab.ctx.env.close()
    assert before == b.fingerprint(lab)
    write(RUN/'PREFLIGHT.json', dict(checked_utc=now(), checks=checks, weights_unchanged=True,
                                    protocol_sha256=sha(RUN/'protocol.json')))


def episode(lab, case, goal, arm, matrices):
    began = time.monotonic()
    obs = m.reset(lab, case)
    trace = m.init_trace(obs, lab)
    hashes, signatures = [], [b.ref.old.timing.signature(lab, obs)]
    counter = defaultdict(int)
    for block in range(40):
        active = arm if block < 15 else 'native'
        controls = lab.rt.physical(chunk(lab, case, obs, goal, block, active, matrices, counter))
        obs, action_hash = m.step_block(lab, obs, controls, 10*block, case, trace)
        hashes.append(action_hash)
        signatures.append(b.ref.old.timing.signature(lab, obs))
    bit = 1 << b.GOALS.index(goal)
    if arm in ('old_only', 'joint'):
        assert counter['R_velocity_queries'] == 0
    return dict(init=case['init'], goal=goal, arm=arm, text=lab.real_text[goal], seed=case['seed'],
                trace=trace, action_hashes=hashes, signatures=signatures, queries=dict(counter),
                E=any(v & bit for v in trace['success']), seconds=time.monotonic()-began,
                **b.metrics(trace, case, lab.ctx.geometry, goal))


def evaluate(lane):
    torch.set_num_threads(2)
    p = read(RUN/'protocol.json')
    assert read(RUN/'PREFLIGHT.json')['weights_unchanged']
    lab = load_lab(p)
    before = b.fingerprint(lab)
    matrices = {arm: map_tensor(lab, arm) for arm in ('old_only', 'joint')}
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for case in read(RUN/'pilot_cases.json')[lane::8]:
                path = RUN / f'pilot_{case["init"]}.jsonl.gz'
                assert not path.exists()
                with gzip.open(path, 'xt', compresslevel=5) as handle:
                    for arm in ARMS:
                        for goal in GOALS:
                            result = episode(lab, case, goal, arm, matrices)
                            handle.write(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
                            handle.flush()
                            print('RESULT', case['init'], arm, goal, int(result['geometric_correct']),
                                  int(result['E']), int(result['final400_success']), round(result['seconds'], 2), flush=True)
                write(RUN/f'pilot_{case["init"]}_COMPLETE.json', dict(init=case['init'], episodes=12,
                      rows_sha256=sha(path), protocol_sha256=sha(RUN/'protocol.json'), fingerprints=before))
    finally:
        lab.ctx.env.close()
    assert before == b.fingerprint(lab)
    write(RUN/f'evaluate_lane_{lane}_COMPLETE.json', dict(weights_unchanged=True, fingerprints=before))


def summarize():
    p = read(RUN/'protocol.json')
    allrows = []
    for init in p['pilot_ids']:
        path = RUN/f'pilot_{init}.jsonl.gz'
        marker = read(RUN/f'pilot_{init}_COMPLETE.json')
        assert marker['rows_sha256'] == sha(path)
        allrows.extend(rows(path))
    lookup = {(r['init'], r['arm'], r['goal']): r for r in allrows}
    assert len(lookup) == len(allrows) == 240
    names = dict(G='geometric_correct', E='E', T='final400_success', H='hold45of50')
    conditions = {}
    for arm in ARMS:
        per = {}
        for goal in GOALS:
            selected = [lookup[i,arm,goal] for i in p['pilot_ids']]
            per[goal] = {name: sum(bool(r[key]) for r in selected) for name, key in names.items()}
            per[goal]['first_targets'] = {g: sum(r['first'] == [g] for r in selected) for g in b.GOALS}
            per[goal]['first_targets']['none_or_nonunique'] = sum(len(r['first']) != 1 for r in selected)
        joint = {label: {name: sum(all(lookup[i,arm,g][key] for g in goals) for i in p['pilot_ids'])
                         for name,key in names.items()}
                 for label,goals in [('old',GOALS[:2]),('all3',GOALS)]}
        new_pairs = {name: {label: [i for i in p['pilot_ids'] if predicate(bool(lookup[i,'native','right'][key]),
                                                                                     bool(lookup[i,arm,'right'][key]))]
                           for label,predicate in [('retained',lambda a,c:a and c),('lost',lambda a,c:a and not c),
                                                   ('gained',lambda a,c:not a and c)]}
                     for name,key in names.items()}
        conditions[arm] = dict(per_goal=per, joint=joint, new_paired_ids=new_pairs)
    joint = conditions['joint']
    gate = dict(old_joint_G=joint['joint']['old']['G'] >= 14,
                old_gap_to_fixed=joint['joint']['old']['G'] >= conditions['fixed']['joint']['old']['G']-2,
                new_G_losses=len(joint['new_paired_ids']['G']['lost']) <= 2,
                new_E_losses=len(joint['new_paired_ids']['E']['lost']) <= 2)
    write(RUN/'summary.json', dict(conditions=conditions, screening=dict(checks=gate, passed=all(gate.values())),
          episodes=240, independent_pilot_initial_states=20, calibration_initial_states=50,
          calibration_banks=750, protocol_sha256=sha(RUN/'protocol.json')))


def run_pool(mode, count):
    pending, live = list(range(count)), []
    began = time.time()
    try:
        while pending or live:
            for gpu in (0, 1):
                while pending and sum(item[3] == gpu for item in live) < 4:
                    lane = pending.pop(0)
                    log = (RUN/f'{mode}_lane_{lane}.log').open('x')
                    process = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), mode, '--lane', str(lane)],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '2'})
                    live.append((process, log, lane, gpu))
            for item in list(live):
                process, log, lane, gpu = item
                if process.poll() is None:
                    continue
                live.remove(item)
                log.close()
                assert process.returncode == 0, (mode, lane, process.returncode)
            write(RUN/'status.json', dict(stage=mode, workers=len(live), pending_lanes=len(pending),
                  elapsed_seconds=time.time()-began,
                  calibration_units=len(list(RUN.glob('calibration_*_COMPLETE.json'))),
                  pilot_units=len(list(RUN.glob('pilot_*_COMPLETE.json')))))
            time.sleep(3)
    finally:
        for process, log, _, _ in live:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()


def controller():
    p = read(RUN/'protocol.json')
    validate_program(p)
    b.identity_files(p)
    write(RUN/'STARTED.json', dict(pid=os.getpid(), started_utc=now()))
    run_pool('collect', 8)
    write(RUN/'status.json', dict(stage='fit', started_utc=now()))
    fit()
    preflight()
    run_pool('evaluate', 8)
    summarize()
    assert all(read(RUN/f'evaluate_lane_{lane}_COMPLETE.json')['weights_unchanged'] for lane in range(8))
    write(RUN/'COMPLETE.json', dict(completed_utc=now(), summary_sha256=sha(RUN/'summary.json'),
          fit_sha256=sha(RUN/'fit.json'), episodes=240, calibration_banks=750, weights_unchanged=True))
    write(RUN/'status.json', dict(stage='complete', **read(RUN/'COMPLETE.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare','collect','fit','preflight','evaluate','summarize','controller'])
    parser.add_argument('--lane', type=int)
    args = parser.parse_args()
    try:
        globals()[args.mode](args.lane) if args.mode in ('collect','evaluate') else globals()[args.mode]()
    except BaseException as error:
        import traceback
        write(RUN/f'FAILED_{args.mode}_{args.lane}.json', dict(error=str(error), traceback=traceback.format_exc(), utc=now()))
        raise
