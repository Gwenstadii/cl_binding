"""K30-3: paired before/after learning decomposition; diagnostic, no repair search."""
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

RUN = Path(__file__).resolve().parent
PREVIOUS = Path('/home/lzx/cl_binding/.server/k30_2_mu_mechanism_20261129_01')
sys.path.insert(0, str(PREVIOUS))
import mechanism_mu as m
import numpy as np
import torch

b = m.b
PROFILES = m.PROFILES
MODES = ('parent', 'mean_update', 'residual_update', 'native',
         'meanP', 'meanF', 'parentA', 'parentB')
read, write, sha = m.read, m.write, m.sha


def sources(init):
    out = [(owner, 'native', 80) for owner in PROFILES]
    if init < 810:
        out += [(owner, 'native', boundary) for owner in PROFILES for boundary in (40, 120)]
        out += [(owner, 'mu150', 80) for owner in PROFILES]
    return out


def prepare():
    assert not (RUN/'protocol.json').exists()
    prior = read(PREVIOUS/'protocol.json')
    assert read(PREVIOUS/'COMPLETE.json')['micro_branches'] == 2240
    p = dict(name='K30-3', status='locked', created_utc=datetime.now(timezone.utc).isoformat(),
             question='Where does newly useful target motion arise: mean change or conditional residual change?',
             profiles=prior['profiles'], ids=list(range(800, 850)), sensitivity_ids=list(range(800, 810)),
             geometry=prior['geometry'], source_protocol_sha256=prior['source_protocol_sha256'],
             source_program_sha256=prior['source_program_sha256'], previous_program_sha256=sha(PREVIOUS/'mechanism_mu.py'),
             previous_protocol_sha256=sha(PREVIOUS/'protocol.json'), program_sha256=sha(__file__),
             cases_sha256=sha(m.SOURCE/'cases.json'),
             modes=list(MODES), micro_steps=30, primary_boundary=80,
             primary_sources='both native source profiles; all50 pre-existing starts, no outcome filtering',
             sensitivity_sources='first10 starts: native40/120 and mu15080, both source profiles',
             identity='vF(N)-vP(N)=(muF-muP)+(rF(N)-rP(N)); rP is parent response to unseen new prompt minus parent old mean',
             factorial=dict(parent='muP+rP', mean_update='muF+rP', residual_update='muP+rF', native='muF+rF'),
             physical_attribution='paired 2x2 effects, both context-specific effects and symmetric allocation; interaction retained',
             field_probe='all6 responses at same x,t along all10 nativeF Euler inputs; executed10x7 saved at every Euler, full50x32 at first Euler',
             denoising_steps=10, executed_actions_per_chunk=10, chunk_horizon=50,
             residual_gain=1, projection=False, gating=False, new_training_steps=0,
             limitations='Two fixed training chains; no randomized training-order or task-mixture intervention. Local30-step effects are not400-step success rates.')
    p['source_states'] = sum(len(sources(i)) for i in p['ids'])
    p['model_input_banks'] = p['source_states']*2
    p['micro_branches'] = p['model_input_banks']*len(MODES)
    assert (p['source_states'], p['model_input_banks'], p['micro_branches']) == (160, 320, 2560)
    b.identity_files(p)
    write(RUN/'cases.json', read(m.SOURCE/'cases.json'))
    assert sha(RUN/'cases.json') == p['cases_sha256']
    write(RUN/'protocol.json', p)
    print('PREPARED', p['source_states'], p['model_input_banks'], p['micro_branches'], flush=True)


def prefixes(lab, obs, goal):
    p = b.prefixes(lab, obs, lab.real_text[goal], 'whole400')
    p['R', 'Q'] = lab.rt.prefix('R', obs, lab.real_text[goal])
    return p


def fields(lab, pre, x, t):
    return {role+'_'+key: lab.rt.query(role, pre[role, key], x, t)
            for role in ('R', 'F') for key in ('A', 'B', 'Q')}


def compose(v, mode):
    if mode == 'native': return v['F_Q']
    if mode == 'parent': return v['R_Q']
    if mode == 'parentA': return v['R_A']
    if mode == 'parentB': return v['R_B']
    mp = (v['R_A'].float()+v['R_B'].float())/2 if mode != 'meanF' else None
    mf = (v['F_A'].float()+v['F_B'].float())/2 if mode != 'meanP' else None
    if mode == 'meanP': return mp.to(v['R_A'].dtype)
    if mode == 'meanF': return mf.to(v['F_A'].dtype)
    if mode == 'mean_update': return (mf+(v['R_Q'].float()-mp)).to(v['R_Q'].dtype)
    if mode == 'residual_update': return (mp+(v['F_Q'].float()-mf)).to(v['F_Q'].dtype)
    raise ValueError(mode)


NEEDED = dict(native=('F_Q',), parent=('R_Q',), parentA=('R_A',), parentB=('R_B',),
              meanP=('R_A', 'R_B'), meanF=('F_A', 'F_B'),
              mean_update=('F_A', 'F_B', 'R_A', 'R_B', 'R_Q'),
              residual_update=('F_A', 'F_B', 'R_A', 'R_B', 'F_Q'))


def chunk(lab, obs, case, goal, block, mode):
    if mode in ('native', 'parent'):
        return lab.native('F' if mode == 'native' else 'R', lab.real_text[goal], obs, case['seed'], block)
    pre = prefixes(lab, obs, goal)
    def callback(x, t):
        v = {k: lab.rt.query(k[0], pre[k[0], k[2]], x, t) for k in NEEDED[mode]}
        return compose(v, mode)
    return lab.rt.integrate(callback, lab.rt.noise(case['seed'], block), 10)[..., :7]


def field_stats(arrays):
    mp = (arrays['R_A']+arrays['R_B'])/2
    mf = (arrays['F_A']+arrays['F_B'])/2
    rp, rf = arrays['R_Q']-mp, arrays['F_Q']-mf
    dm, dr, dv = mf-mp, rf-rp, arrays['F_Q']-arrays['R_Q']
    assert np.allclose(dm+dr, dv, atol=2e-6, rtol=2e-6)
    out = {}
    for name, sl in [('translation', slice(0, 3)), ('effective7', slice(0, 7))]:
        a, c, v = [z[..., sl].astype(np.float64).ravel() for z in (dm, dr, dv)]
        den = max(float(v@v), 1e-30)
        out[name] = dict(mean_update_norm=float(np.linalg.norm(a)), residual_update_norm=float(np.linalg.norm(c)),
                         total_change_norm=float(np.linalg.norm(v)), mean_share_of_total_change=float(a@v/den),
                         residual_share_of_total_change=float(c@v/den), cosine_mean_residual=m.cosine(a, c),
                         rP_norm=float(np.linalg.norm(rp[..., sl])), rF_norm=float(np.linalg.norm(rf[..., sl])))
    return out


def field_probe(lab, obs, case, goal, block, ident, raw):
    pre = prefixes(lab, obs, goal)
    x0 = lab.rt.noise(case['seed'], block)
    series = defaultdict(list)
    errors = []
    def callback(x, t):
        v = fields(lab, pre, x, t)
        if not series:
            for k, a in v.items(): raw[ident+'_full0_'+k] = a[0].float().cpu().numpy()
            raw[ident+'_x0'] = x0[0].float().cpu().numpy()
        for k, a in v.items(): series[k].append(a[0, :10, :7].float().cpu().numpy())
        series['x'].append(x[0, :10, :7].float().cpu().numpy())
        series['t'].append(t.float().cpu().numpy())
        # Existing K30-2 swap must be exactly the residual-update factorial cell.
        assert torch.equal(compose(v, 'residual_update'), m.field(lab, pre, x, t, 'swap'))
        mp, mf = [(v[r+'_A'].float()+v[r+'_B'].float())/2 for r in ('R', 'F')]
        err = ((mf-mp)+((v['F_Q'].float()-mf)-(v['R_Q'].float()-mp))-(v['F_Q'].float()-v['R_Q'].float())).abs().max().item()
        assert err < 2e-6
        errors.append(err)
        return v['F_Q']
    result = lab.rt.integrate(callback, x0, 10)[..., :7]
    assert len(errors) == 10 and torch.equal(result, chunk(lab, obs, case, goal, block, 'native'))
    # Parent direct mode also follows the unchanged parent integration path.
    parent = lab.rt.integrate(lambda x,t: lab.rt.query('R', pre['R','Q'], x,t), x0, 10)[..., :7]
    assert torch.equal(parent, chunk(lab, obs, case, goal, block, 'parent'))
    arrays = {k: np.stack(v) for k, v in series.items()}
    for k, v in arrays.items(): raw[ident+'_euler_'+k] = v
    return dict(all_euler=field_stats(arrays), max_identity_error=max(errors),
                first_euler=field_stats({k:v[:1] for k,v in arrays.items()}),
                native_parent_integration_bitwise=True), hashlib.sha256(x0[0].float().cpu().numpy().tobytes()).hexdigest()


def probe(lab, case, source, owner, arm, boundary, raw):
    goal = lab.spec['goals'][-1]
    obs, sig = m.replay(lab, case, source, boundary)
    ident = f'{owner}_{arm}_{boundary}'
    diag, noise_hash = field_probe(lab, obs, case, goal, boundary//10, ident, raw)
    begin = np.asarray(obs[lab.ctx.obj])
    centers = {g: np.asarray(lab.ctx.geometry[g]['centre']) for g in b.GOALS}
    axes = {g: (c[:2]-begin[:2])/max(np.linalg.norm(c[:2]-begin[:2]), 1e-12) for g,c in centers.items()}
    status = dict(pre_first=b.ref.old.spec.scoring.movement(source['trace']['regions'], 0, boundary)['first'],
                  pre_native_success=bool(lab.ctx.flags()[goal]),
                  stable_grasp=all(c == 3 for c in source['trace']['contacts'][boundary-5:boundary]) and
                  all(v[2]-case['z0'] > .03 for v in source['trace']['object'][boundary-5:boundary]))
    branches = {}
    for mode in MODES:
        now, check = m.replay(lab, case, source, boundary)
        assert check == sig
        tr = m.init_trace(now, lab)
        hashes, snaps = [], {}
        for j in range(3):
            controls = lab.rt.physical(chunk(lab, now, case, goal, boundary//10+j, mode))
            now, h = m.step_block(lab, now, controls, boundary+10*j, case, tr)
            hashes.append(h)
            end = np.asarray(now[lab.ctx.obj])
            progress = {g: float(np.linalg.norm(begin[:2]-c[:2])-np.linalg.norm(end[:2]-c[:2])) for g,c in centers.items()}
            snaps[str(10*(j+1))] = dict(book_displacement=(end-begin).tolist(), progress_xy_m=progress,
                target_margin_m=progress[goal]-max(v for g,v in progress.items() if g != goal),
                directed_displacement_m={g:float((end[:2]-begin[:2])@axis) for g,axis in axes.items()},
                contacts=tr['contacts'][-1], native_goal=bool(lab.ctx.flags()[goal]))
        if mode == 'native' and owner == lab.profile and arm == 'native':
            assert hashes[0] == source['action_hashes'][boundary//10]
        branches[mode] = dict(trace=tr, action_hashes=hashes, snapshots=snaps)
    return dict(profile=lab.profile, init=case['init'], goal=goal, source_profile=owner, source_arm=arm,
                boundary=boundary, signature=sig, x0_sha256=noise_hash, status=status,
                field_diagnostics=diag, branches=branches)


def worker(profile, init):
    torch.set_num_threads(2)
    p = read(RUN/'protocol.json')
    assert sha(__file__) == p['program_sha256']
    assert sha(PREVIOUS/'mechanism_mu.py') == p['previous_program_sha256']
    case = next(c for c in read(RUN/'cases.json') if c['init'] == init)
    lab = b.load(profile, p)
    lab.profile = profile
    before = b.fingerprint(lab)
    raw, count = {}, 0
    dest = RUN/f'probe_{profile}_{init}.jsonl.gz'
    assert not dest.exists()
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), gzip.open(dest, 'xt', compresslevel=5) as f:
            source_cache = {owner:m.source_rows(owner, init, p) for owner in PROFILES}
            for owner, arm, boundary in sources(init):
                began = time.monotonic()
                r = probe(lab, case, source_cache[owner][arm], owner, arm, boundary, raw)
                f.write(json.dumps(r, separators=(',', ':'), allow_nan=False)+'\n')
                f.flush()
                count += 1
                print('BANK', profile, init, owner, arm, boundary, round(time.monotonic()-began, 1), flush=True)
        np.savez_compressed(RUN/f'fields_{profile}_{init}.npz', **raw)
    finally:
        lab.ctx.env.close()
    assert before == b.fingerprint(lab) and count == len(sources(init))
    files = [dest, RUN/f'fields_{profile}_{init}.npz']
    write(RUN/f'{profile}_{init}_COMPLETE.json', dict(profile=profile, init=init, banks=count,
          branches=count*len(MODES), weights_unchanged=True, weights_fingerprints=before,
          protocol_sha256=sha(RUN/'protocol.json'), files={f.name:sha(f) for f in files}))


def summarize():
    p = read(RUN/'protocol.json')
    rs = []
    for pr in PROFILES:
        for init in p['ids']:
            marker = read(RUN/f'{pr}_{init}_COMPLETE.json')
            assert marker['weights_unchanged'] and marker['protocol_sha256'] == sha(RUN/'protocol.json')
            for name, h in marker['files'].items(): assert sha(RUN/name) == h
            rs += m.rows(RUN/f'probe_{pr}_{init}.jsonl.gz')
    assert len(rs) == 320 and sum(len(r['branches']) for r in rs) == 2560
    pairs = defaultdict(dict)
    for r in rs: pairs[r['init'], r['source_profile'], r['source_arm'], r['boundary']][r['profile']] = r
    assert len(pairs) == 160
    for pair in pairs.values():
        a, c = pair.values()
        assert a['signature'] == c['signature'] and a['x0_sha256'] == c['x0_sha256']
    med = lambda seq: float(np.median(list(seq)))
    groups = []
    for key in sorted({(r['profile'],r['source_profile'],r['source_arm'],r['boundary']) for r in rs}):
        group = [r for r in rs if (r['profile'],r['source_profile'],r['source_arm'],r['boundary']) == key]
        for label, subset in [('all',group), ('grasped_predecision',[r for r in group if r['status']['stable_grasp'] and not r['status']['pre_first']])]:
            if not subset: continue
            out = dict(zip(('profile','source_profile','source_arm','boundary'), key), subset=label, n=len(subset), ids=[r['init'] for r in subset], physical={}, fields={})
            for step in ('10','20','30'):
                v = {}
                for mode in MODES:
                    snaps = [r['branches'][mode]['snapshots'][step] for r in subset]
                    v[mode] = dict(target_progress_mm=med(s['progress_xy_m'][r['goal']] for s,r in zip(snaps,subset))*1000,
                        margin_mm=med(s['target_margin_m'] for s in snaps)*1000,
                        book_displacement_mm=np.median([s['book_displacement'] for s in snaps],axis=0).tolist(),
                        progress_each_mm={g:med(s['progress_xy_m'][g] for s in snaps)*1000 for g in b.GOALS},
                        both_contacts=sum(s['contacts']==3 for s in snaps),
                        native_goal=sum(s['native_goal'] for s in snaps))
                    v[mode]['book_displacement_mm']=[x*1000 for x in v[mode]['book_displacement_mm']]
                attribution={}
                for metric in ('target_progress', 'margin', 'directed_displacement'):
                    effects=defaultdict(list)
                    for r in subset:
                        def y(mode):
                            s=r['branches'][mode]['snapshots'][step]
                            return s['progress_xy_m'][r['goal']] if metric=='target_progress' else s['target_margin_m'] if metric=='margin' else s['directed_displacement_m'][r['goal']]
                        parent, mean, residual, late = [y(mode) for mode in MODES[:4]]
                        values=dict(total=late-parent, mean_on_parent=mean-parent, mean_on_late_residual=late-residual,
                                    residual_on_parent=residual-parent, residual_on_late_mean=late-mean,
                                    mean_symmetric=((mean-parent)+(late-residual))/2,
                                    residual_symmetric=((residual-parent)+(late-mean))/2,
                                    interaction=late-mean-residual+parent)
                        assert abs(values['total']-values['mean_symmetric']-values['residual_symmetric'])<1e-12
                        for name,value in values.items(): effects[name].append(value)
                    attribution[metric] = {name:dict(paired_median_mm=med(values)*1000,
                        positive=sum(v>0 for v in values), negative=sum(v<0 for v in values)) for name,values in effects.items()}
                out['physical'][step] = dict(branches=v, attribution=attribution)
            for when in ('first_euler','all_euler'):
                out['fields'][when]={channel:{name:med(r['field_diagnostics'][when][channel][name] for r in subset)
                                              for name in subset[0]['field_diagnostics'][when][channel]} for channel in ('translation','effective7')}
            groups.append(out)
    write(RUN/'summary.json', dict(status='complete', groups=groups, model_input_banks=320, micro_branches=2560,
          paired_source_states=160, protocol_sha256=sha(RUN/'protocol.json'),
          warning='All effects paired before summarizing. Median allocations need not sum to median total. Source strata share physical initial states.'))
    write(RUN/'COMPLETE.json', dict(completed_utc=datetime.now(timezone.utc).isoformat(), banks=320, branches=2560))


def controller():
    p = read(RUN/'protocol.json')
    b.identity_files(p)
    assert sha(m.SOURCE/'factorial50.py') == p['source_program_sha256']
    pending = [(pr,i) for i in p['ids'] for pr in PROFILES if not (RUN/f'{pr}_{i}_COMPLETE.json').exists()]
    live = []
    began = time.time()
    write(RUN/'STARTED.json', dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(), banks=320, branches=2560))
    try:
        while pending or live:
            for gpu in (0,1):
                while pending and sum(item[3]==gpu for item in live)<4:
                    pr,init=pending.pop(0)
                    log=(RUN/f'worker_{pr}_{init}.log').open('a')
                    proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker','--profile',pr,'--init',str(init)],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)})
                    live.append((proc,log,(pr,init),gpu))
                    print('START',pr,init,gpu,proc.pid,flush=True)
            for item in list(live):
                proc,log,key,gpu=item
                if proc.poll() is None: continue
                live.remove(item);log.close()
                assert proc.returncode==0 and (RUN/f'{key[0]}_{key[1]}_COMPLETE.json').exists(),(key,proc.returncode)
            done=[read(f) for f in RUN.glob('*_COMPLETE.json')]
            write(RUN/'status.json',dict(running=True,pid=os.getpid(),elapsed_seconds=time.time()-began,
                workers=len(live),pending_workers=len(pending),completed_units=len(done),banks=sum(v['banks'] for v in done),branches=sum(v['branches'] for v in done)))
            time.sleep(3)
        summarize()
        write(RUN/'status.json',dict(running=False,complete=True,**read(RUN/'COMPLETE.json')))
    finally:
        for proc,log,_,_ in live:
            if proc.poll() is None: proc.terminate();proc.wait()
            log.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','worker','controller','summarize'))
    parser.add_argument('--profile');parser.add_argument('--init',type=int)
    args=parser.parse_args()
    try:
        if args.mode=='prepare': prepare()
        elif args.mode=='worker': worker(args.profile,args.init)
        elif args.mode=='controller': controller()
        else: summarize()
    except BaseException as error:
        import traceback
        write(RUN/f'FAILED_{args.mode}_{args.profile}_{args.init}.json',dict(error=str(error),traceback=traceback.format_exc()))
        raise
