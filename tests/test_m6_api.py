"""M6: Python-first API — сахар переменных, ``where``-селекторы, ``MeshPlan``,
``@scheme``, callable-профили и сквозная сборка §6.4.8 (новый API).

Источник истины: ``RELEASE_v2.md`` §3.1, §5.3, §6.4.1–6.4.2, §6.4.5–6.4.6,
§6.4.8, §6.4.10, §10.1; дизайн —
``.kilo/plans/1794260950907-m6-python-first-api-design.md``.

Проверяет:

  (a) хэндлы ``sys.numeric/analytic/const/linking/time -> Expr`` и ``sys.add``;
      обратную совместимость ``var_*`` (возвращают ``Variable``);
  (b) ``linking``: дефолтный источник ``z -> Z_numeric`` + авто-создание;
  (c) ``System(S=..., T=...)`` и мост ``C1/C2`` из ``hyperbolic_dynamics().C``;
  (d) callable-профили ``.initial([lambda s: ...])`` (``Call1d``);
  (e) разрешение ``where``-селекторов (``'X'``, ``('z','X@S0')``, ``'*'``):
      сужение, синтаксис, no-op+``RuntimeWarning``, ``strict``;
  (f) ``MeshPlan`` + ``System.plan`` (контракт M7), ``RK4`` на внутренности X,
      ``Default`` на границах (R1: схема per-node);
  (g) итерационные схемы не в κ, но параметризуют SCC-группу (``_solve_group``);
  (h) ``@scheme`` + экспорт ``scheme``;
  (i) сквозная сборка case1 через НОВЫЙ сахар (``System(S,T)``,
      ``const/analytic/numeric/linking``, ``HypDiff``/``ODE``, ``sys.use``,
      ``CharacteristicMesh``, ``sys.plan``, ``sys.solve(mesh)``) — сходимость и
      совпадение с эталоном ``math/numerics/case1_reference.py`` (модель А).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest
import warnings

import numpy as np

from cascadoc_new import (System, CharacteristicMesh, Point, NodeClass,
                          NumericVariable, LinkingVariable, AnalyticVariable)
from cascadoc_new.expr import (Expr, Time, Call1d, Apply, as_expr, var)
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.schemes import (Scheme, SchemeSet, DefaultScheme, RK4,
                                  FixedPointScheme, NewtonScheme, MeshPlan,
                                  scheme, SCHEME_REGISTRY)


# ---------------------------------------------------------------------------
# Модель А (линейная связка, f=w-z) — те же данные, что в case1_reference.py
# ---------------------------------------------------------------------------
C1 = C2 = 1.0
S0, S1 = 0.0, 1.0
T0, T1 = 0.0, 1.0

A_x = lambda s, t: np.exp(-t) * (1 + s)
A_y = lambda s, t: np.exp(-t) * (1 + t) * (1 + s)
A_z = lambda t: np.exp(-t) * (1 + t)
A_x0 = lambda s: 1 + s
A_y0 = lambda s: 1 + s
A_N = lambda t: 2 * np.exp(-t)
A_F1 = lambda s, t: -np.exp(-t) * (3 + 2 * s + t + t * s)
A_F2 = lambda s, t: -np.exp(-t) * s * (1 + t)
A_f = lambda t, z, w: w - z

# Эталонные max|Δz| (m=20,40,80) из math/numerics/case1_reference.py
REF_DZ = {20: 9.369e-05, 40: 2.341e-05, 80: 5.852e-06}


def _build_case1(m=20, with_rk4=False):
    """Собрать case1 (модель А) через НОВЫЙ сахар (§6.4.8), ``cascadoc_new``."""
    sys = System(S=(S0, S1), T=(T0, T1))            # C НЕ здесь — только HypDiff
    B11 = sys.const('B11', 0.0)
    B12 = sys.const('B12', 1.0)
    B21 = sys.const('B21', 1.0)
    B22 = sys.const('B22', 0.0)
    F1 = sys.analytic('F1', lambda p: A_F1(p[0], p[1]))
    F2 = sys.analytic('F2', lambda p: A_F2(p[0], p[1]))
    N = sys.analytic('N', lambda p: A_N(p[1]))
    X = sys.numeric('X', dim=2)
    z = sys.linking('z')                              # -> Z_numeric (авто)

    pde = (HypDiff(X, [[-C1, 0], [0, C2]], sys)
           .right_side([B11 * X[0] + B12 * X[1] + F1,
                        B21 * X[0] + B22 * X[1] + F2])
           .initial([A_x0, A_y0])                     # «сырые» lambda -> Call1d
           .boundary(s=0, value=z)
           .boundary(s=1, value=N)
           .add_to(sys))
    (ODE(z, sys)
     .right_side(Apply(A_f, [sys.time(), z, X.at(0.0)[0]]))
     .initial(A_y0(0.0))
     .add_to(sys))

    sys.use(DefaultScheme())
    if with_rk4:
        sys.use(RK4(), where='X')                      # §6.4.8
    mesh = CharacteristicMesh(sys, m=m)
    return sys, mesh, pde


def _z_layer(sys, mesh):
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


# ===========================================================================
# (a)–(b) Хэндлы переменных и ``linking``
# ===========================================================================
class TestVariableHandles(unittest.TestCase):
    def test_handles_return_expr(self):
        sys = System()
        X = sys.numeric('X', dim=2)
        B = sys.analytic('B', lambda p: -2.0)
        c = sys.const('c', 1.0)
        z = sys.linking('z')                       # auto Z_numeric
        for h in (X, B, c, z):
            self.assertIsInstance(h, Expr)
        self.assertIsInstance(sys.time(), Time)
        # хэндлы поддерживают индексирование/арифметику (§6.4.2)
        e = B * X[0] + c
        self.assertIsInstance(e, Expr)
        sys.variables['X'].store(Point(0.0, 0.0), [7.0, 9.0])
        self.assertEqual(e.at(Point(0.0, 0.0), sys), -2.0 * 7.0 + 1.0)

    def test_linking_default_source_autocreated(self):
        sys = System()
        z = sys.linking('z')
        self.assertIn('Z_numeric', sys.variables)
        self.assertIsInstance(sys.variables['Z_numeric'], NumericVariable)
        self.assertIsInstance(sys.variables['z'], LinkingVariable)
        self.assertEqual(sys.variables['z'].source_name, 'Z_numeric')
        # ODE разрешает источник через LinkingVariable
        ode = ODE(z, sys)
        self.assertEqual((ode.link_name, ode.source_name), ('z', 'Z_numeric'))

    def test_linking_explicit_missing_source_raises(self):
        sys = System()
        with self.assertRaises(ValueError):
            sys.linking('z', source='Missing')

    def test_linking_non_numeric_source_raises(self):
        sys = System()
        sys.var_analytic('A', lambda p: 0.0)
        with self.assertRaises(ValueError):
            sys.linking('z', source='A')

    def test_add_registers_and_errors(self):
        sys = System()
        nv = NumericVariable('X', 2)
        self.assertIs(sys.add(nv), nv)
        self.assertIs(sys.variables['X'], nv)
        with self.assertRaises(ValueError):
            sys.add(NumericVariable('X', 2))         # дубликат
        with self.assertRaises(TypeError):
            sys.add(object())                        # не Variable
        # LinkingVariable биндится к системе
        sys.add(NumericVariable('src', 1))
        lv = sys.add(LinkingVariable('z', 'src', 1))
        self.assertIs(lv._system, sys)

    def test_var_star_backcompat_returns_variable_not_expr(self):
        sys = System()
        self.assertIsInstance(sys.var_numeric('X', 2), NumericVariable)
        self.assertIsInstance(sys.var_analytic('A', lambda p: 0.0),
                              AnalyticVariable)
        self.assertIsInstance(sys.var_const('C', 1.0), AnalyticVariable)
        sys.var_numeric('src', 1)
        self.assertIsInstance(sys.var_deferred('z', source='src'),
                              LinkingVariable)


# ===========================================================================
# (c) System(S, T) и мост C1/C2
# ===========================================================================
class TestSystemIntervalsAndBridge(unittest.TestCase):
    def test_S_T_registers_bounds(self):
        sys = System(S=(0.0, 2.0), T=(-1.0, 3.0))
        for name, val in (('S0', 0.0), ('S1', 2.0),
                          ('T0', -1.0), ('T1', 3.0)):
            self.assertIn(name, sys.variables)
            self.assertAlmostEqual(
                float(sys.variables[name].at(Point(0.0, 0.0))), val)
        self.assertEqual(sys.S, (0.0, 2.0))
        self.assertEqual(sys.T, (-1.0, 3.0))

    def test_mesh_derives_C1_C2_from_dynamics(self):
        """``C1/C2`` отсутствуют как переменные — выводятся из ``HypDiff.C``."""
        sys = System(S=(0.0, 1.0), T=(0.0, 1.0))
        sys.const('B11', 0.0); sys.const('B12', 1.0)
        sys.const('B21', 1.0); sys.const('B22', 0.0)
        X = sys.numeric('X', dim=2)
        HypDiff(X, [[-1.0, 0.0], [0.0, 2.0]], sys).add_to(sys)
        self.assertNotIn('C1', sys.variables)
        mesh = CharacteristicMesh(sys, m=10)
        self.assertAlmostEqual(mesh.C1, 1.0)
        self.assertAlmostEqual(mesh.C2, 2.0)


# ===========================================================================
# (d) callable-профили (Call1d)
# ===========================================================================
class TestCall1dLeaves(unittest.TestCase):
    def test_as_expr_callable_is_call1d(self):
        sys = System()
        e = as_expr(lambda s: 3.0 + s)
        self.assertIsInstance(e, Call1d)
        self.assertEqual(e.at(Point(0.5, 0.9), sys), 3.5)

    def test_hypdiff_initial_raw_lambdas(self):
        sys = System(S=(0.0, 1.0), T=(0.0, 1.0))
        X = sys.numeric('X', dim=2)
        h = (HypDiff(X, [[-1.0, 0.0], [0.0, 1.0]], sys)
             .initial([lambda s: 1.0 + s, lambda s: 2.0 - s]))
        vals = h._initial_at(Point(0.25, 0.0))
        self.assertTrue(np.allclose(vals, [1.25, 1.75]))

    def test_apply_semantics_preserved(self):
        sys = System()
        sys.var_numeric('Z', 1)
        sys.variables['Z'].store(Point(0.0, 0.5), 1.5)
        e = Apply(lambda a, b: a * b, [Time(), var('Z')])
        self.assertEqual(e.at(Point(0.0, 0.5), sys), 0.75)


# ===========================================================================
# (e) where-селекторы
# ===========================================================================
def _selector_system():
    sys = System(S=(0.0, 1.0), T=(0.0, 1.0))
    for n, v in (('B11', 0.0), ('B12', 1.0), ('B21', 1.0), ('B22', 0.0)):
        sys.const(n, v)
    for n in ('G11', 'G12', 'G21', 'G22'):
        sys.const(n, 0.0)
    sys.analytic('F1', lambda p: 0.0)
    sys.analytic('F2', lambda p: 0.0)
    sys.analytic('N', lambda p: 0.0)
    X = sys.numeric('X', dim=2)
    z = sys.linking('z')
    (HypDiff(X, [[-1.0, 0.0], [0.0, 1.0]], sys)
     .right_side([sys.variables['F1'], sys.variables['F2']])
     .initial([0.0, 0.0])
     .boundary(s=0, value=z)
     .boundary(s=1, value=sys.variables['N'])
     .add_to(sys))
    ODE(z, sys).right_side(-z).initial(0.0).add_to(sys)
    return sys


class _AlwaysScheme(Scheme):
    """Тестовая схема, применимая к любому узлу (prio 10) — для проверки сужения."""

    id = 'm6_always'
    priority = 10

    def applies(self, node, mesh):
        return True

    def step(self, ctx):
        return np.zeros(2)


class TestWhereSelectors(unittest.TestCase):
    def test_syntax_errors_raise_at_use(self):
        sys = _selector_system()
        for bad in [(), ('a', 'b@S0', 'c@S1'), 'x@BAD', 123, ['X'], ('', )]:
            with self.assertRaises(ValueError):
                sys.use(DefaultScheme(), where=bad)

    def test_rk4_narrows_interior_and_keeps_default_on_boundary(self):
        sys = _selector_system()
        sys.use(DefaultScheme())
        sys.use(RK4(), where='X')
        mesh = CharacteristicMesh(sys, m=20)
        interior = [n for n in mesh.all_nodes()
                    if mesh.classify(n.point) is NodeClass.CENTER][0]
        bd = [n for n in mesh.all_nodes()
              if mesh.classify(n.point).is_boundary][0]
        self.assertIsInstance(sys.scheme_for(interior, mesh), RK4)
        self.assertIsInstance(sys.scheme_for(bd, mesh), DefaultScheme)

    def test_selector_only_narrows_never_widens(self):
        """Селектор ``'X'`` не делает RK4 применимой там, где ``applies`` ложно."""
        sys = _selector_system()
        sys.use(DefaultScheme())
        sys.use(RK4(), where='X')
        mesh = CharacteristicMesh(sys, m=10)
        # на границе κ содержит Default, но НЕ RK4 (RK4.applies = Mid_f = False)
        bd = [n for n in mesh.all_nodes()
              if mesh.classify(n.point).is_boundary][0]
        kappa = set(sys._ensure_schemes().coverage(bd, mesh))
        self.assertTrue(any(isinstance(s, DefaultScheme) for s in kappa))
        self.assertFalse(any(isinstance(s, RK4) for s in kappa))

    def test_group_selector_region(self):
        """``('z','X@S0')`` — объединение имён, пересечённое с регионом S0."""
        sys = _selector_system()
        sys.use(DefaultScheme())
        sys.use(_AlwaysScheme(), where=('z', 'X@S0'))
        mesh = CharacteristicMesh(sys, m=10)
        s0_nodes = [n for n in mesh.all_nodes() if n.point[0] == S0]
        interior = [n for n in mesh.all_nodes()
                    if mesh.classify(n.point) is NodeClass.CENTER][0]
        # на σ=S0 «широкая» схема попадает в κ (селектор её пропустил)
        kappa_s0 = set(sys._ensure_schemes().coverage(s0_nodes[0], mesh))
        self.assertTrue(any(isinstance(s, _AlwaysScheme) for s in kappa_s0))
        # вне региона S0 селектор сузил — схема не применима
        kappa_int = set(sys._ensure_schemes().coverage(interior, mesh))
        self.assertFalse(any(isinstance(s, _AlwaysScheme) for s in kappa_int))

    def test_unresolved_selector_warns_once_and_noops(self):
        sys = _selector_system()
        sys.use(DefaultScheme())
        sys.use(RK4(), where='NOPE')
        mesh = CharacteristicMesh(sys, m=10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            report = sys.validate(mesh)
            self.assertTrue(report.ok)                     # validate не бросает
        n_warn = sum(1 for w in caught
                     if issubclass(w.category, RuntimeWarning))
        self.assertEqual(n_warn, 1)                        # ровно один раз

    def test_strict_selector_raises(self):
        sys = _selector_system()
        with self.assertRaises(ValueError):
            sys.use(DefaultScheme(), where='NOPE', strict=True)
        # зарегистрированная цель — strict проходит
        sys.use(DefaultScheme(), where='X', strict=True)


# ===========================================================================
# (f) MeshPlan и System.plan
# ===========================================================================
class TestMeshPlan(unittest.TestCase):
    def test_plan_contract_and_consistency(self):
        sys, mesh, _ = _build_case1(m=20, with_rk4=True)
        plan = sys.plan(mesh)
        self.assertIsInstance(plan, MeshPlan)
        self.assertIs(plan.mesh, mesh)
        self.assertEqual(plan.nodes, mesh.all_nodes())
        self.assertAlmostEqual(np.asarray(plan.C, dtype=float)[0, 0], -C1)
        self.assertTrue(plan.ok)
        # plan переиспользует РОВНО ОДИН проход validate: аксессоры согласованы
        # с ``plan.diagnostics`` (и по значению — с новым ``sys.validate``).
        report = plan.diagnostics
        report2 = sys.validate(mesh)
        self.assertTrue(report2.ok)
        for node in mesh.all_nodes():
            self.assertIs(plan.node_scheme(node), report.scheme[node.point])
            self.assertIs(plan.node_color(node), report.color[node.point])
            self.assertEqual(plan.coverage(node), frozenset(
                report.coverage[node.point]))
            self.assertIs(plan.node_class(node), report.node_class[node.point])
            self.assertEqual(plan.node_scheme(node).id,
                             report2.scheme[node.point].id)

    def test_plan_accepts_point_and_categories_items(self):
        sys, mesh, _ = _build_case1(m=10, with_rk4=True)
        plan = sys.plan(mesh)
        any_point = mesh.all_nodes()[0].point
        self.assertEqual(plan.node_scheme(any_point),
                         plan.node_scheme(mesh.all_nodes()[0]))
        cats = plan.categories()
        total = sum(len(v) for v in cats.values())
        self.assertEqual(total, len(plan.nodes))
        self.assertEqual(len(list(plan.items())), len(plan.nodes))

    def test_plan_without_hyperbolic_dynamics_raises(self):
        sys = System(S=(0.0, 1.0), T=(0.0, 1.0))
        sys.const('C1', 1.0)
        sys.const('C2', 1.0)
        sys.var_numeric('X', dim=2)
        mesh = CharacteristicMesh(sys, m=5)
        with self.assertRaises(ValueError):
            sys.plan(mesh)


# ===========================================================================
# (g) итерационные схемы: не в κ, но параметризуют SCC-группу
# ===========================================================================
class TestIterativeBinding(unittest.TestCase):
    def test_iterative_scheme_not_in_kappa(self):
        sys, mesh, _ = _build_case1(m=20)
        sys.use(NewtonScheme(tol=1e-12, max_iter=50), where=('z', 'X@S0'))
        interior = [n for n in mesh.all_nodes()
                    if mesh.classify(n.point) is NodeClass.CENTER][0]
        self.assertIsInstance(sys.scheme_for(interior, mesh), DefaultScheme)
        kappa = set(sys._ensure_schemes().coverage(interior, mesh))
        self.assertFalse(any(isinstance(s, NewtonScheme) for s in kappa))

    def test_iterative_config_wires_solve_group(self):
        sys, mesh, _ = _build_case1(m=20)
        sys.use(FixedPointScheme(tol=1e-12, max_iter=1),
                where=('z', 'X@S0'))
        group = [g for g in sys._scc_groups() if sys._group_is_cyclic(g)][0]
        cfg = sys._iterative_config_for(group)
        self.assertEqual(cfg, ('fixed_point', 1e-12, 1))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sys.solve(mesh)
        # конфигурация группы взята из связанной схемы (max_iter=1 → не сошлось)
        self.assertTrue(sys.last_group_results)
        self.assertEqual(sys.last_group_results[0].iters, 1)
        self.assertFalse(sys.last_converged)

    def test_newton_binding_selects_newton_mode(self):
        sys, mesh, _ = _build_case1(m=20)
        sys.use(NewtonScheme(tol=1e-13, max_iter=100), where=('z', 'X@S0'))
        group = [g for g in sys._scc_groups() if sys._group_is_cyclic(g)][0]
        self.assertEqual(sys._iterative_config_for(group),
                         ('newton', 1e-13, 100))
        sys.solve(mesh)
        self.assertTrue(all(r.converged for r in sys.last_group_results))


# ===========================================================================
# (h) @scheme
# ===========================================================================
class TestSchemeDecorator(unittest.TestCase):
    def test_decorator_sets_attrs_and_registers(self):
        @scheme('m6_test_scheme', name='M6 test', family='trapezoid',
                priority=7)
        class MyScheme(Scheme):
            def applies(self, node, mesh):
                return True

            def step(self, ctx):
                return np.zeros(2)

        self.assertEqual(MyScheme.id, 'm6_test_scheme')
        self.assertEqual(MyScheme.name, 'M6 test')
        self.assertEqual(MyScheme.family, 'trapezoid')
        self.assertEqual(MyScheme.priority, 7)
        self.assertIs(SCHEME_REGISTRY['m6_test_scheme'], MyScheme)
        self.assertIsInstance(MyScheme(), Scheme)


# ===========================================================================
# (i) Сквозная сборка §6.4.8 через НОВЫЙ сахар
# ===========================================================================
class TestCase1EndToEnd(unittest.TestCase):
    def test_full_assembly_plan_selects_rk4_interior_default_boundary(self):
        """§6.4.8: ``sys.use(DefaultScheme()); sys.use(RK4(), where='X')`` + plan."""
        sys, mesh, _ = _build_case1(m=40, with_rk4=True)
        plan = sys.plan(mesh)
        self.assertTrue(sys.validate(mesh).ok)
        self.assertTrue(plan.ok)
        interior = [n for n in mesh.all_nodes()
                    if mesh.classify(n.point) is NodeClass.CENTER][0]
        bd = [n for n in mesh.all_nodes()
              if mesh.classify(n.point).is_boundary][0]
        self.assertIsInstance(plan.node_scheme(interior), RK4)
        self.assertIsInstance(plan.node_scheme(bd), DefaultScheme)

    def test_rk4_solve_on_interior_converges(self):
        """M6b (инверсия прежней границы M5): семейство RK4 доводится до
        внутренности X (ср. план), и ``sys.solve(mesh)`` ТЕПЕРЬ УСПЕШНО решает
        (ctx.rhs_field + нитевой драйвер заполняются в ``HypDiff``), а не падает.
        """
        sys, mesh, _ = _build_case1(m=20, with_rk4=True)
        sys.solve(mesh)
        self.assertTrue(sys.last_group_results)
        self.assertTrue(all(r.converged for r in sys.last_group_results))
        _, _, ez = _errors(sys, mesh)
        # порядок RK4 на PDE ограничен min(4,2)=2 (нитевая линейная связь,
        # math/13 §13.8 п.2): ez того же порядка, что у трапеций
        self.assertAlmostEqual(ez, REF_DZ[20], delta=0.5 * REF_DZ[20])

    def test_case1_end_to_end_matches_reference(self):
        """Сборка §6.4.8 новым сахаром: сходимость, порядок p≈2, эталон."""
        errs = {}
        for m in (20, 40, 80):
            sys, mesh, _ = _build_case1(m=m)          # Default (трапеции)
            sys.solve(mesh)                            # M6: ``solve(mesh)``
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

    def test_case1_new_sugar_matches_m5_model(self):
        """Результат нового сахара совпадает с моделью M5 ``_build`` (m=20)."""
        sys_new, mesh_new, _ = _build_case1(m=20)
        sys_new.solve(mesh_new)
        z_new = _z_layer(sys_new, mesh_new)

        try:
            import test_m5_hypdiff_ode as m5
        except Exception:                              # pragma: no cover
            m5 = None
        if m5 is not None:
            sys_m5, mesh_m5, _, _ = m5._build(20)
            sys_m5.solve(tol=1e-13, max_iter=200)
            z_m5 = m5._z_layer(sys_m5, mesh_m5)
            self.assertEqual(set(z_new), set(z_m5))
            for k in z_new:
                self.assertAlmostEqual(z_new[k], z_m5[k], places=11)
        else:                                          # pragma: no cover
            for k, v in z_new.items():
                self.assertAlmostEqual(v, A_z(k[1]), delta=1e-3)

    def test_solve_signature_accepts_mesh_and_none(self):
        sys, mesh, _ = _build_case1(m=20)
        sys.solve()                                    # без mesh — как раньше
        sys2, mesh2, _ = _build_case1(m=20)
        sys2.solve(mesh2)                              # с mesh — §6.4.8
        self.assertTrue(all(r.converged for r in sys.last_group_results))
        self.assertTrue(all(r.converged for r in sys2.last_group_results))


if __name__ == '__main__':
    unittest.main()
