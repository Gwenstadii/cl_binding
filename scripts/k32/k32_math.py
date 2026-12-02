"""Small, deterministic response-map regression; no simulator dependency."""
import numpy as np

RIDGES = (1e-6, 1e-4, 1e-2, 1.0)
GOALS = ('A', 'B', 'N')


def examples(fields, goal):
    mean = (fields['F_A'].astype(np.float64) + fields['F_B']) / 2
    value = fields['F_' + goal].astype(np.float64)
    target = value if goal == 'N' else fields['P_' + goal].astype(np.float64)
    x = np.concatenate((mean, value - mean, np.ones((*mean.shape[:-1], 1))), axis=-1)
    return x.reshape(-1, 65), target.reshape(-1, 32), value.reshape(-1, 32)


def empty_moments():
    return {group: dict(xx=np.zeros((65, 65)), xy=np.zeros((65, 32)), n=0)
            for group in ('old', 'new')}


def add_moments(moments, fields):
    for goal in GOALS:
        x, target, native = examples(fields, goal)
        row = moments['new' if goal == 'N' else 'old']
        row['xx'] += x.T @ x
        row['xy'] += x.T @ (target - native)
        row['n'] += len(x)


def solve(moments, ridge, joint):
    groups = ('old', 'new') if joint else ('old',)
    xx = sum(moments[g]['xx'] / moments[g]['n'] for g in groups) / len(groups)
    xy = sum(moments[g]['xy'] / moments[g]['n'] for g in groups) / len(groups)
    scale = np.maximum(np.sqrt(np.diag(xx)), 1e-8)
    scale[-1] = 1
    penalty = np.eye(65) * ridge
    penalty[-1, -1] = 0
    delta = np.linalg.solve(xx / scale[:, None] / scale[None, :] + penalty,
                            xy / scale[:, None]) / scale[:, None]
    identity = np.zeros((65, 32))
    identity[:32] = np.eye(32)
    identity[32:64] = np.eye(32)
    return identity + delta


def predict(fields, goal, weights):
    x, _, _ = examples(fields, goal)
    return (x @ weights).reshape(fields['F_' + goal].shape)


def empty_scores():
    return {group: {region: dict(error2=0., target2=0., n=0)
                    for region in ('execute7', 'all7', 'padding')}
            for group in ('old', 'new')}


def add_scores(scores, fields, goal, prediction):
    target = fields['F_N'] if goal == 'N' else fields['P_' + goal]
    group = scores['new' if goal == 'N' else 'old']
    for region, positions, channels in [('execute7', slice(0, 10), slice(0, 7)),
                                         ('all7', slice(None), slice(0, 7)),
                                         ('padding', slice(None), slice(7, 32))]:
        y = target[:, positions, channels].astype(np.float64)
        error = prediction[:, positions, channels].astype(np.float64) - y
        group[region]['error2'] += float(np.sum(error * error))
        group[region]['target2'] += float(np.sum(y * y))
        group[region]['n'] += int(y.size)


def finish_scores(scores):
    return {g: {region: dict(**row, relative_l2=float(np.sqrt(row['error2'] /
                                      max(row['target2'], 1e-30))),
                            rmse=float(np.sqrt(row['error2'] / max(row['n'], 1))))
                for region, row in group.items()} for g, group in scores.items()}
