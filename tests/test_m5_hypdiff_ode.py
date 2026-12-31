"""M5: блоки ``HypDiff``+``ODE`` — цикл ``x(s0,t)↔z`` в SCC, R1, G4, порядок.

Источник истины: ``RELEASE_v2.md`` §4.4, §6.4.3–6.4.4, §8.1–8.3, §5.6.6;
дизайн — ``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §2–4, §7.8.

Проверяет сквозной путь на реальных блоках ``HypDiff``/``ODE`` (модель А из
``math/numerics/case1_reference.py``, что даёт сверку с эталонными числами v1):

  (a) ``HypDiff(X,C,sys)`` — единственное место задания ``C``; fluent-API;
  (b) авто-ребро цикла ``x(s0,t)↔z`` из ``reads``/``writes`` (P15/R1) →
      одна SCC-группа ``{HypDiff, ODE}`` → ``_solve_group``;
  (c) контракт M4 на обоих блоках (``reads/writes`` + ``residual/initial_guess/
      snapshot/contraction_estimate``) — закрытие R1;
  (d) G4: граничная ОДУ-связь читает слой того же шага через ``peek`` —
      БЕЗ ``depends_on=['hyp']``; ``Expr`` ``X.at(0.0)[0]`` — ссылка того же слоя;
  (e) ``_solve_group`` сходится; наблюдаемый порядок ``p≈2`` по ``x,y,z``;
  (f) результат не зависит от порядка ``add_dynamics`` (Утв.12.4);
  (g) ``mode='fixed_point'/'newton'`` (параметризация ``_solve_group``) дают
      тот же результат, что ``gauss_seidel``;
  (h) граница как ОДУ-связь ``.boundary(s=..., ode=ODE(...))`` (форма
      ``CoupledBoundaryBlock``, §2.5) эквивалентна ``.boundary(value=z)`` +
      отдельный ``ODE``; ``component=`` — override роли (диагональный случай).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest

import numpy as np

from cascadoc_new import System, CharacteristicMesh, Point
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.expr import var, Time, Apply, At


# ---------------------------------------------------------------------------
# Модель А (линейная связка, f=w-z) — те же данные, что в case1_reference.py
# ---------------------------------------------------------------------------
C1 = C2 = 1.0
S0, S1 = 0.0, 1.0
T0, T1 = 0.0, 1.0

A_x = lambda s, t: np.exp(-t) * (1 + s)
A_y = lambda s, t: np.exp(-t) * (1 + t) * (1 + s)
A_z = lambda t: np.exp(-t) * (1 + t)
x0 = lambda s: 1 + s
y0 = lambda s: 1 + s
N = lambda t: 2 * np.exp(-t)
F1 = lambda s, t: -np.exp(-t) * (3 + 2 * s + t + t * s)
F2 = lambda s, t: -np.exp(-t) * s * (1 + t)
A_f = lambda t, z, w: w - z

# Эталонные max|Δz| (m=20,40,80) из math/numerics/case1_reference.py
REF_DZ = {20: 9.369e-05, 40: 2.341e-05, 80: 5.852e-06}


def _base_system():
    s = System()
    for name, val in (('C1', C1), ('C2', C2), ('S0', S0), ('S1', S1),
                      ('T0', T0), ('T1', T1)):
        s.var_analytic(name, val)
    for name, val in (('B11', 0.0), ('B12', 1.0), ('B21', 1.0), ('B22', 0.0)):
        s.var_analytic(name, lambda p, _v=val: _v)
    s.var_analytic('F1', lambda p: F1(p[0], p[1]))
    s.var_analytic('F2', lambda p: F2(p[0], p[1]))
    for name in ('G11', 'G12', 'G21', 'G22'):
        s.var_analytic(name, lambda p: 0.0)
    s.var_analytic('x0', lambda p: x0(p[0]))
    s.var_analytic('y0', lambda p: y0(p[0]))
    s.var_analytic('N', lambda p: N(p[1]))
    return s


def _build(m=20, order='hyp_first', ode_form=False):
    """Собрать ``HypDiff``+``ODE`` с циклом ``x(s0,t)↔z`` (без ``depends_on``)."""
    sys = _base_system()
    X = sys.var_numeric('X', dim=2)
    sys.var_numeric('Z_numeric', dim=1)
    z = sys.var_deferred('z', source='Z_numeric')   # LinkingVariable → peek
    mesh = CharacteristicMesh(sys, m=m)

    B11, B12, B21, B22, F1h, F2h = (
        var(n) for n in ('B11', 'B12', 'B21', 'B22', 'F1', 'F2'))
    Xh, zh, Nh, x0h, y0h = var('X'), var('z'), var('N'), var('x0'), var('y0')

    ode = (ODE(z, sys)
           .right_side(Apply(A_f, [Time(), zh, Xh.at(S0)[0]]))
           .initial(y0(S0)))
    pde = (HypDiff(X, [[-C1, 0], [0, C2]], sys)
           .right_side([B11 * Xh[0] + B12 * Xh[1] + F1h,
                        B21 * Xh[0] + B22 * Xh[1] + F2h])
           .initial([x0h, y0h])
           .boundary(s=S1, value=Nh))
    if ode_form:
        pde = pde.boundary(s=S0, ode=ode)      # coupled f-form; регистрирует ODE
        blocks = [pde]
    else:
        pde = pde.boundary(s=S0, value=zh)     # y(S0,t)=z
        blocks = [pde, ode]
    ordered = blocks if order == 'hyp_first' else blocks[::-1]
    for b in ordered:
        b.add_to(sys)                          # == sys.add_dynamics
    return sys, mesh, pde, ode


def _z_layer(sys, mesh):
    """``{(s,t): z}`` на левой границе."""
    return {(round(n.point[0], 12), round(n.point[1], 12)): float(n['Z_numeric'])
            for n in mesh.nodes_center
            if n.point[0] == S0 and n['Z_numeric'] is not None}


def _errors(sys, mesh):
    ex = ey = ez = 0.0
    for node in mesh.nodes_center:
        s, t = node.point
        xn, yn = node['X']
        ex = max(ex, abs(xn - A_x(s, t)))
        ey = max(ey, abs(yn - A_y(s, t)))
        if s == S0 and node['Z_numeric'] is not None:
            ez = max(ez, abs(float(node['Z_numeric']) - A_z(t)))
    return ex, ey, ez


class TestHypDiffOdeCycle(unittest.TestCase):
    """Сквозной путь M5: цикл ``x(s0,t)↔z`` на реальных блоках."""

    def test_cycle_is_one_scc_group_without_depends_on(self):
        """P15/R1: авто-ребро даёт SCC ``{HypDiff, ODE}``; ``depends_on`` пуст."""
        sys, mesh, pde, ode = _build(20)
        self.assertEqual(pde.depends_on, [])
        self.assertEqual(ode.depends_on, [])
        edges = sys._dependency_edges()
        self.assertIn((0, 1), edges)   # HypDiff пишет X → ODE читает X
        self.assertIn((1, 0), edges)   # ODE пишет Z_numeric → HypDiff читает z
        groups = sys._scc_groups()
        self.assertEqual(len(groups), 1)
        self.assertEqual({b.name for b in groups[0]},
                         {'HypDiff[X]', 'ODE[z]'})
        self.assertTrue(sys._group_is_cyclic(groups[0]))

    def test_reads_writes_from_expr_and_state(self):
        """R1: ``reads``/``writes`` выводятся из ``Expr.names()`` и состояния."""
        sys, mesh, pde, ode = _build(20)
        self.assertEqual(pde.writes, frozenset({'X'}))
        self.assertEqual(ode.writes, frozenset({'Z_numeric', 'z'}))
        self.assertIn('z', pde.reads)          # граничное value=z
        self.assertIn('X', ode.reads)          # X.at(s0)[0]
        self.assertNotIn('X', pde.reads)       # своя запись не читается
        self.assertNotIn('Z_numeric', ode.reads)

    def test_m4_contract_methods_present(self):
        """R1: у обоих блоков есть residual/initial_guess/snapshot/contraction."""
        sys, mesh, pde, ode = _build(20)
        for b in (pde, ode):
            for meth in ('residual', 'initial_guess', 'snapshot',
                         'contraction_estimate'):
                self.assertTrue(callable(getattr(b, meth)))

    def test_g4_same_layer_reference_via_peek(self):
        """G4: ``X.at(0.0)[0]`` — ссылка того же слоя; чтение через ``peek``."""
        # правая часть ODE содержит узел At с σ=S0 (проекция на тот же слой)
        sys, mesh, pde, ode = _build(20)
        self.assertEqual(ode._s_star(), S0)
        # LinkingVariable: значение слоя отсутствует → peek → None (не падает),
        # строгий at → RuntimeError (контракт G4/§5.6.6).
        link = sys.variables['z']
        p = Point(S0, 0.5)
        self.assertIsNone(link.peek(p))
        with self.assertRaises(RuntimeError):
            link.at(p)
        # solve проходит БЕЗ ``depends_on`` и без warn-одного-прохода (R5).
        sys.solve(tol=1e-13, max_iter=200)
        self.assertTrue(all(r.converged for r in sys.last_group_results))

    def test_solve_converges_and_order_two(self):
        """Сходимость ``_solve_group`` и наблюдаемый порядок ``p≈2``."""
        errs = {}
        for m in (20, 40, 80):
            sys, mesh, pde, ode = _build(m)
            sys.solve(tol=1e-13, max_iter=200)
            self.assertTrue(sys.last_group_results)
            self.assertTrue(all(r.converged for r in sys.last_group_results))
            ex, ey, ez = _errors(sys, mesh)
            errs[m] = (ex, ey, ez)
            # сверка с эталоном v1 (case1_reference.py, модель А)
            self.assertAlmostEqual(ez, REF_DZ[m], delta=0.05 * REF_DZ[m])
        for m1, m2 in ((20, 40), (40, 80)):
            for k in range(3):
                p = np.log2(errs[m1][k] / errs[m2][k])
                self.assertTrue(1.8 <= p <= 2.2,
                                f"порядок p={p:.2f} вне [1.8,2.2]")

    def test_result_independent_of_add_dynamics_order(self):
        """Утв.12.4: результат не зависит от порядка ``add_dynamics``."""
        sys1, mesh1, _, _ = _build(20, order='hyp_first')
        sys1.solve(tol=1e-13, max_iter=200)
        sys2, mesh2, _, _ = _build(20, order='ode_first')
        sys2.solve(tol=1e-13, max_iter=200)
        z1, z2 = _z_layer(sys1, mesh1), _z_layer(sys2, mesh2)
        self.assertEqual(set(z1), set(z2))
        for k in z1:
            self.assertAlmostEqual(z1[k], z2[k], places=11)

    def test_modes_fixed_point_and_newton(self):
        """``mode='fixed_point'/'newton'`` параметризуют ``_solve_group``."""
        results = {}
        for mode in ('gauss_seidel', 'fixed_point', 'newton'):
            sys, mesh, pde, ode = _build(20)
            sys.solve(tol=1e-13, max_iter=200, mode=mode)
            self.assertTrue(all(r.converged for r in sys.last_group_results))
            results[mode] = _z_layer(sys, mesh)
        for mode in ('fixed_point', 'newton'):
            for k in results['gauss_seidel']:
                self.assertAlmostEqual(results[mode][k],
                                       results['gauss_seidel'][k], places=11)


class TestHypDiffBoundaryForms(unittest.TestCase):
    """``.boundary(value=...)`` и ``.boundary(ode=...)`` (§2.5)."""

    def test_coupled_ode_boundary_equals_value_form(self):
        """``.boundary(s=S0, ode=ODE(...))`` ≡ ``value=z`` + отдельный ``ODE``."""
        a, ma, _, _ = _build(20)
        a.solve(tol=1e-13, max_iter=200)
        b, mb, _, _ = _build(20, ode_form=True)
        b.solve(tol=1e-13, max_iter=200)
        za, zb = _z_layer(a, ma), _z_layer(b, mb)
        self.assertEqual(set(za), set(zb))
        for k in za:
            self.assertAlmostEqual(za[k], zb[k], places=12)

    def test_component_override_consistent_and_rejected(self):
        """``component=`` — override роли: согласованный принят, иной — явный M6."""
        sys = _base_system()
        X = sys.var_numeric('X', dim=2)
        h = HypDiff(X, [[-C1, 0], [0, C2]], sys)
        h.boundary(s=S0, value=var('z'), component=1)   # входящая y на S0
        with self.assertRaises(NotImplementedError):
            h.boundary(s=S0, value=var('z'), component=0)


class TestLegacyShim(unittest.TestCase):
    """§10: legacy shim ``build_hyp_blocks`` сохранён."""

    def test_build_hyp_blocks_importable(self):
        from cascadoc_new.problem import build_hyp_blocks, build_hyp_system
        import inspect
        self.assertTrue(callable(build_hyp_blocks))
        self.assertTrue(callable(build_hyp_system))
        # сигнатура сохраняется (boundaries/bc_left/bc_right)
        params = inspect.signature(build_hyp_blocks).parameters
        for name in ('S', 'T', 'C', 'B', 'F', 'G', 'x0', 'y0',
                     'phi_dx', 'phi_dy', 'boundaries'):
            self.assertIn(name, params)


if __name__ == '__main__':
    unittest.main()
