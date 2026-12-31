"""M8: приёмка переноса ``cases/case1`` на v2 — критерии §9 (RELEASE_v2).

Источник истины: ``RELEASE_v2.md`` §9 (п.1–4, 6), §5.6.5, §6.4.8; эталон —
``math/numerics/case1_reference.py``; сборка — ``cases/case1/case1_v2.py``
(TODO: только v2-API), приёмка — ``cases/case1/case1_acceptance.py``.

Проверки (для ОБЕИХ моделей — линейной A и нелинейной В):

  §9.1 порядок ``p∈[1.8,2.2]`` по ``x,y,z`` на ``m=20,40,80,160`` (номинал 2.00);
       сверка модели A с эталонными ``max|Δz|``, данными ``case1_reference.py``
       и ЖИВЫМ пересчётом эталона (Ньютон);
  §9.2 невязка связки ``max_k|R(z_k)|≤1e-12`` на каждом слое;
  §9.3 smoke (B=F=0) ``||e||∞≤1e-13``; углы ``N(T0)-x0(S1)=0``, ``z(T0)-y0(S0)=0``
       (аналитика) + ЧИСЛЕННАЯ проверка угловых узлов решённой сетки;
  §9.4 результат не зависит от порядка ``add_dynamics`` (порог ``1e-11``);
  §9.6 ``LinkingVariable.peek`` непадающий, ``at`` строгий.

Ускорение для CI: ``CASCADOC_M8_FAST=1`` → ``m=(20,40,80)`` (без 160).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
sys.path.insert(0, os.path.join(_HERE, '..', 'cases', 'case1'))

import unittest

import numpy as np

import case1_acceptance as acc
from case1_v2 import MODELS, S0, S1, T0, T1, solve, errors, coupling_residual
from cascadoc_new import Point, LinkingVariable

FAST = os.environ.get('CASCADOC_M8_FAST') == '1'
MS = (20, 40, 80) if FAST else (20, 40, 80, 160)
MODELS_ALL = ('A', 'В')


class TestM8Order(unittest.TestCase):
    """§9.1 — наблюдаемый порядок сходимости на m=20..160."""

    @classmethod
    def setUpClass(cls):
        cls.data = {}
        for model in MODELS_ALL:
            cls.data[model] = {}
            for m in MS:
                sys, mesh = solve(model, m)
                ex, ey, ez = errors(model, sys, mesh)
                cls.data[model][m] = dict(sys=sys, mesh=mesh, e=(ex, ey, ez))

    def _orders(self, model):
        e = {m: self.data[model][m]['e'] for m in MS}
        out = []
        for m1, m2 in zip(MS, MS[1:]):
            out.extend(np.log2(e[m1][k] / e[m2][k]) for k in range(3))
        return out

    def test_order_two_linear_A(self):
        for p in self._orders('A'):
            self.assertTrue(1.8 <= p <= 2.2, f"A: p={p:.3f} вне [1.8,2.2]")

    def test_order_two_nonlinear_V(self):
        for p in self._orders('В'):
            self.assertTrue(1.8 <= p <= 2.2, f"В: p={p:.3f} вне [1.8,2.2]")

    def test_all_groups_converged(self):
        for model in MODELS_ALL:
            for m in MS:
                res = self.data[model][m]['sys'].last_group_results
                self.assertTrue(res, f'{model}/m={m}: нет SCC-групп')
                self.assertTrue(all(r.converged for r in res),
                                f'{model}/m={m}: не сошлось')

    def test_linear_A_matches_reference_dz(self):
        for m, ref in acc.REF_DZ_A.items():
            if m not in self.data['A']:
                continue
            ez = self.data['A'][m]['e'][2]
            self.assertLessEqual(abs(ez - ref), 0.05 * ref,
                                 f'A: max|Δz|(m={m})={ez:.3e} vs {ref:.3e}')

    def test_matches_live_reference_source(self):
        """Живой пересчёт max|Δz| эталоном ``case1_reference.py`` (Ньютон)."""
        ref = acc._load_reference()
        ms = (20, 40, 80)
        for model in MODELS_ALL:
            live = acc.live_reference_errors(ref, model, ms=ms)
            for m in ms:
                if m not in self.data[model]:
                    continue
                ez = self.data[model][m]['e'][2]
                ref_ez = live[m][2]
                self.assertLessEqual(
                    abs(ez - ref_ez), 0.05 * abs(ref_ez),
                    f'{model}: m={m} v2 {ez:.3e} vs live ref {ref_ez:.3e}')

    def test_model_data_matches_reference_source(self):
        ref = acc._load_reference()
        for s, t in ((0.3, 0.4), (0.7, 0.2)):
            self.assertAlmostEqual(MODELS['A']['x'](s, t), ref.A_x(s, t), places=13)
            self.assertAlmostEqual(MODELS['A']['z'](t), ref.A_z(t), places=13)
            self.assertAlmostEqual(MODELS['В']['y'](s, t), ref.C_y(s, t), places=13)
            self.assertAlmostEqual(MODELS['В']['z'](t), ref.C_z(t), places=13)


class TestM8Residual(unittest.TestCase):
    """§9.2 — невязка связки ``max_k|R(z_k)|≤1e-12``."""

    def test_coupling_residual_all_layers(self):
        for model in MODELS_ALL:
            for m in MS:
                sys, mesh = solve(model, m)
                r = coupling_residual(model, sys, mesh)
                self.assertLessEqual(r, 1e-12,
                                     f'{model}/m={m}: max|R|={r:.3e} > 1e-12')


class TestM8SmokeAndAngles(unittest.TestCase):
    """§9.3 — smoke (B=F=0) и угловая согласованность."""

    def test_smoke_machine_precision(self):
        worst = 0.0
        for m in (20, 40, 80):
            sys, mesh = acc._build_smoke(m)
            sys.solve(mesh)
            for node in mesh.nodes_center:
                s, t = node.point
                xn, yn = node['X']
                worst = max(worst, abs(xn - (s + t)), abs(yn - (t - s)))
                if s == S0 and node['Z_numeric'] is not None:
                    worst = max(worst, abs(float(node['Z_numeric']) - t))
        self.assertLessEqual(worst, 1e-13, f'smoke ||e||∞={worst:.3e}')

    def test_angular_consistency(self):
        for model in MODELS_ALL:
            d = MODELS[model]
            self.assertAlmostEqual(d['N'](T0) - d['x0'](S1), 0.0, places=14)
            self.assertAlmostEqual(d['z'](T0) - d['y0'](S0), 0.0, places=14)

    def test_numerical_corners_on_solved_grid(self):
        """ЧИСЛЕННЫЕ углы: угловые узлы решённой сетки == данным (аудит #4)."""
        worst = 0.0
        for model in MODELS_ALL:
            for m in MS:
                sys, mesh = solve(model, m)
                w, _ = acc.numerical_corner_defect(model, mesh)
                worst = max(worst, w)
        self.assertLessEqual(worst, 1e-13, f'численные углы max={worst:.3e}')


class TestM8OrderIndependence(unittest.TestCase):
    """§9.4 — результат не зависит от порядка ``add_dynamics``."""

    def test_independent_of_add_dynamics_order(self):
        for model in MODELS_ALL:
            s1, m1 = acc._build_ordered(model, 40, 'pde_first'); s1.solve(m1)
            s2, m2 = acc._build_ordered(model, 40, 'ode_first'); s2.solve(m2)
            z1, z2 = acc._z_layer(s1, m1), acc._z_layer(s2, m2)
            self.assertEqual(set(z1), set(z2))
            dmax = max(abs(z1[k] - z2[k]) for k in z1)
            self.assertLessEqual(dmax, 1e-11, f'{model}: max|Δz|={dmax:.3e}')


class TestM8Peek(unittest.TestCase):
    """§9.6 — ``peek`` непадающий, ``at`` строгий."""

    def test_peek_and_at_contract(self):
        from case1_v2 import build
        sys, mesh = build('A', 20)
        link = sys.variables['z']
        self.assertIsInstance(link, LinkingVariable)
        p = Point(S0, 0.5)
        self.assertIsNone(link.peek(p))          # до решения — нет значения
        with self.assertRaises(RuntimeError):
            link.at(p)                            # строгий доступ бросает
        sys.solve(mesh)
        after = link.peek(p)
        self.assertIsNotNone(after)
        self.assertTrue(np.isfinite(float(np.asarray(after).ravel()[0])))


if __name__ == '__main__':
    unittest.main()
