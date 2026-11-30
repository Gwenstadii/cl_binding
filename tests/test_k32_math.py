import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1] / 'scripts/k32/k32_math.py'
spec = importlib.util.spec_from_file_location('k32_math', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ResponseMapTests(unittest.TestCase):
    def fields(self):
        rng = np.random.default_rng(32)
        f = {key: rng.normal(size=(10, 50, 32)) for key in ('F_A', 'F_B', 'F_N')}
        f.update(P_A=f['F_A'].copy(), P_B=f['F_B'].copy())
        return f

    def test_identity_targets_need_no_correction(self):
        f = self.fields()
        moments = m.empty_moments()
        m.add_moments(moments, f)
        w = m.solve(moments, 1e-4, True)
        for g in m.GOALS:
            np.testing.assert_allclose(m.predict(f, g, w), f['F_' + g], atol=1e-12)

    def test_moments_match_direct_balanced_ridge(self):
        f = self.fields()
        f['P_A'] += .3
        f['P_B'] -= .2
        moments = m.empty_moments()
        m.add_moments(moments, f)
        w = m.solve(moments, .01, True)
        xs, ys = [], []
        for g in m.GOALS:
            x, y, native = m.examples(f, g)
            factor = np.sqrt((.5 if g == 'N' else .25) / len(x))
            xs.append(x * factor)
            ys.append((y - native) * factor)
        x, y = np.concatenate(xs), np.concatenate(ys)
        scale = np.maximum(np.sqrt(np.sum(x*x, axis=0)), 1e-8)
        scale[-1] = 1
        a = x / scale
        penalty = np.eye(65) * .01
        penalty[-1, -1] = 0
        delta = np.linalg.solve(a.T@a + penalty, a.T@y) / scale[:, None]
        np.testing.assert_allclose(w[:32] - np.eye(32), delta[:32], atol=1e-11)
        np.testing.assert_allclose(w[32:64] - np.eye(32), delta[32:64], atol=1e-11)
        np.testing.assert_allclose(w[64], delta[64], atol=1e-11)

    def test_new_identity_is_scored_separately(self):
        f = self.fields()
        scores = m.empty_scores()
        m.add_scores(scores, f, 'N', f['F_N'])
        m.add_scores(scores, f, 'A', f['P_A'] + 1)
        result = m.finish_scores(scores)
        self.assertEqual(result['new']['execute7']['relative_l2'], 0)
        self.assertAlmostEqual(result['old']['execute7']['rmse'], 1)


if __name__ == '__main__':
    unittest.main()
