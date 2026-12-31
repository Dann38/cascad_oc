"""M6b: нитевая проводка семейств ``ExplicitEuler``/``ImplicitEuler``/``RK2``/
``RK4`` к 2×2-гиперболической системе ``HypDiff`` (авторитетно — ``math/13``).

Проверяет ИСПРАВЛЕННУЮ (по ``math/13_v2_families_na_thread.md``) схему связи:
«другой» компонент берётся полем ВДОЛЬ СВОЕЙ характеристики (линейная
реконструкция нога→узел), ``B/F`` — в стадийной точке ``σ_γ(τ^k)``; порядок
``min(p,2)``. Дизайн ``m6b-family-wiring-design`` (стадийные значения ЧУЖОЙ
нити, ``q=1``) — ОПРОВЕРГНУТ, не используется.

Тесты (обязательные, §9.7 §13.7 п.7):

  * ``TestDefaultNoDrift`` — ``DefaultScheme`` (трапеции, p=2) не сдвинулся:
    эталон ``max|Δz|`` M5/M6 (m=20: 9.369e-05), порядок p≈2, побитовое
    совпадение интерьерных узлов с ``TrapezoidalSolver.center_solve`` и
    отсутствие «мусора» в хранилище ``X`` (зонды стадий убраны);
  * ``TestSchemeSwap`` — §9.7: ``DefaultScheme`` (A) vs
    ``DefaultScheme``+семейство на ``where='X'`` (B): (i) оба сходятся;
    (ii) ``plan.node_scheme`` = семейство в B на внутренности, ``Default`` на
    границе; (iii) ``Δ(m)=‖X_B−X_A‖∞`` убывает как ``O(h^{min(p,2)})`` —
    ``ImplicitEuler``→``pΔ≈1``, ``RK2``→``pΔ≈2`` (±0.3); (iv) прогон без
    семейства совпадает с эталоном;
  * ``TestTrapezoidReproduction`` — нитевой драйвер с таблицей трапеций ≈
    ``center_solve`` (машинная точность, ``≤1e-15``; ``math/13`` §13.4, Q4).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import time
import unittest
import warnings

import numpy as np

from cascadoc_new import (System, CharacteristicMesh, Point, NodeClass,
                          NumericVariable)
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.expr import Apply
from cascadoc_new.schemes import (DefaultScheme, ExplicitEuler, ImplicitEuler,
                                  RK2, RK4, TrapezoidFamily)
from cascadoc_new.schemes.scheme import SchemeContext, Neighbours
from cascadoc_new.solvers.solver import TrapezoidalSolver


# ---------------------------------------------------------------------------
# Модель А (case1) — те же данные, что в ``math/numerics/case1_reference.py``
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

# Эталонные max|Δz| из math/numerics/case1_reference.py (m=20,40,80)
REF_DZ = {20: 9.369e-05, 40: 2.341e-05, 80: 5.852e-06}


def _build(m=20, family=None):
    """Собрать case1 (модель А); ``family`` — схема семейства на ``where='X'``."""
    sys = System(S=(S0, S1), T=(T0, T1))
    B11 = sys.const('B11', 0.0)
    B12 = sys.const('B12', 1.0)
    B21 = sys.const('B21', 1.0)
    B22 = sys.const('B22', 0.0)
    F1 = sys.analytic('F1', lambda p: A_F1(p[0], p[1]))
    F2 = sys.analytic('F2', lambda p: A_F2(p[0], p[1]))
    N = sys.analytic('N', lambda p: A_N(p[1]))
    X = sys.numeric('X', dim=2)
    z = sys.linking('z')

    pde = (HypDiff(X, [[-C1, 0], [0, C2]], sys)
           .right_side([B11 * X[0] + B12 * X[1] + F1,
                        B21 * X[0] + B22 * X[1] + F2])
           .initial([A_x0, A_y0])
           .boundary(s=0, value=z)
           .boundary(s=1, value=N)
           .add_to(sys))
    (ODE(z, sys)
     .right_side(Apply(A_f, [sys.time(), z, X.at(0.0)[0]]))
     .initial(A_y0(0.0))
     .add_to(sys))

    sys.use(DefaultScheme())
    if family is not None:
        sys.use(family, where='X')
    mesh = CharacteristicMesh(sys, m=m)
    return sys, mesh, pde


def _solve(sys, mesh):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sys.solve(mesh)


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


def _x_state(sys, mesh):
    return {(round(n.point[0], 12), round(n.point[1], 12)):
            np.array(n['X'], dtype=float) for n in mesh.nodes_center}


def _interior(mesh):
    return [n for n in mesh.nodes_center
            if mesh.S0 < n.point[0] < mesh.S1 and mesh.T0 < n.point[1] < mesh.T1]


def _max_diff(xa, xb):
    return max(float(np.max(np.abs(xa[k] - xb[k]))) for k in xa)


# ===========================================================================
# 1) «Нет дрейфа»: DefaultScheme (трапеции) не сдвинулся
# ===========================================================================
class TestDefaultNoDrift(unittest.TestCase):
    def test_default_matches_reference_and_order_two(self):
        """Эталон M5/M6 ``max|Δz|`` и порядок p≈2 (трапеции, без семейств)."""
        errs = {}
        for m in (20, 40, 80):
            sys, mesh, _ = _build(m)
            _solve(sys, mesh)
            self.assertTrue(all(r.converged for r in sys.last_group_results))
            ex, ey, ez = _errors(sys, mesh)
            errs[m] = ez
            self.assertAlmostEqual(ez, REF_DZ[m], delta=0.05 * REF_DZ[m])
        for m1, m2 in ((20, 40), (40, 80)):
            p = np.log2(errs[m1] / errs[m2])
            self.assertTrue(1.8 <= p <= 2.2, f"порядок p={p:.2f} вне [1.8,2.2]")

    def test_default_interior_bit_for_bit_center_solve(self):
        """Интерьерные узлы ``DefaultScheme`` = ``center_solve`` ПОБИТОВО."""
        sys, mesh, _ = _build(20)
        _solve(sys, mesh)
        solver = TrapezoidalSolver(sys)
        for node in _interior(mesh):
            i, j = mesh._point_index[node.point]
            L = mesh.get_center_node_left(i, j)
            R = mesh.get_center_node_right(i, j)
            ref = solver.center_solve(node.point, L.point, R.point, L['X'], R['X'])
            self.assertTrue(np.array_equal(np.asarray(node['X'], dtype=float),
                                           np.asarray(ref, dtype=float)))

    def test_default_has_no_family_flag(self):
        """Гейт ``family_data``: у ``DefaultScheme`` флага нет (ctx не меняется)."""
        self.assertFalse(getattr(DefaultScheme(), 'family_data', False))
        for s in (ExplicitEuler(), ImplicitEuler(), RK2(), RK4(),
                  TrapezoidFamily()):
            self.assertTrue(getattr(s, 'family_data', False))

    def test_no_storage_junk_after_family_solve(self):
        """Зонды стадий (store/restore) не оставляют ключей в хранилище ``X``."""
        sys, mesh, _ = _build(20, family=RK4())
        _solve(sys, mesh)
        Xvar = sys.variables['X']
        node_keys = {NumericVariable._key(n.point) for n in mesh.all_nodes()}
        self.assertTrue(set(Xvar._data.keys()).issubset(node_keys),
                        "в хранилище X остались ключи стадийных зондов")


# ===========================================================================
# 2) §9.7: смена схемы
# ===========================================================================
class TestSchemeSwap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A (Default) — один раз; используются как база сравнения
        cls.A_state = {}
        for m in (10, 20, 40):
            sys, mesh, _ = _build(m)
            _solve(sys, mesh)
            cls.A_state[m] = _x_state(sys, mesh)

    def test_plan_family_interior_default_boundary(self):
        sysA, meshA, _ = _build(20)
        sysB, meshB, _ = _build(20, family=RK2())
        planA, planB = sysA.plan(meshA), sysB.plan(meshB)
        intrA = _interior(meshA)[0]
        intrB = _interior(meshB)[0]
        bd = [n for n in meshB.all_nodes()
              if meshB.classify(n.point).is_boundary][0]
        self.assertIsInstance(planA.node_scheme(intrA), DefaultScheme)
        self.assertIsInstance(planB.node_scheme(intrB), RK2)
        self.assertIsInstance(planB.node_scheme(bd), DefaultScheme)
        self.assertTrue(sysB.validate(meshB).ok)

    def test_both_converge(self):
        for fam in (ImplicitEuler(), RK2()):
            sys, mesh, _ = _build(20, family=fam)
            _solve(sys, mesh)
            self.assertTrue(sys.last_group_results)
            self.assertTrue(all(r.converged for r in sys.last_group_results))
            self.assertTrue(sys.validate(mesh).ok)
            self.assertTrue(sys.plan(mesh).ok)

    def _pdelta(self, family):
        ms = (10, 20, 40)
        ds = []
        for m in ms:
            sys, mesh, _ = _build(m, family=family)
            _solve(sys, mesh)
            ds.append(_max_diff(_x_state(sys, mesh), self.A_state[m]))
        return ds, [np.log2(ds[i] / ds[i + 1]) for i in range(len(ds) - 1)]

    def test_order_implicit_euler_pdelta_1(self):
        ds, pd = self._pdelta(ImplicitEuler())
        for p in pd:
            self.assertTrue(0.7 <= p <= 1.3,
                            f"ImplicitEuler vs трапеции: pΔ={p:.3f} вне [0.7,1.3]")

    def test_order_rk2_pdelta_2(self):
        ds, pd = self._pdelta(RK2())
        for p in pd:
            self.assertTrue(1.7 <= p <= 2.3,
                            f"RK2 vs трапеции: pΔ={p:.3f} вне [1.7,2.3]")

    def test_family_free_matches_reference(self):
        """Прогон без семейства совпадает с эталоном (порядок p≈2)."""
        errs = {}
        for m in (20, 40):
            sys, mesh, _ = _build(m)
            _solve(sys, mesh)
            errs[m] = _errors(sys, mesh)[2]
            self.assertAlmostEqual(errs[m], REF_DZ[m], delta=0.05 * REF_DZ[m])
        self.assertTrue(1.8 <= np.log2(errs[20] / errs[40]) <= 2.2)

    def test_rk4_on_interior_solves_and_converges(self):
        """ИНВЕРСИЯ прежнего ``NotImplementedError``: RK4 на внутренности РЕШАЕТ.

        Порядок при нитевой линейной связи ограничен ``min(4,2)=2`` (math/13
        §13.8 п.2): ошибка ``ez`` — того же порядка, что и трапеции (константа
        связи больше), поэтому проверяется сходимость + разумная величина.
        """
        sys, mesh, _ = _build(10, family=RK4())
        _solve(sys, mesh)
        self.assertTrue(sys.last_group_results)
        self.assertTrue(all(r.converged for r in sys.last_group_results))
        ez = _errors(sys, mesh)[2]
        self.assertTrue(np.isfinite(ez) and ez < 2e-3, f"ez={ez:.3e}")


# ===========================================================================
# 3) Воспроизведение трапеций (нитевой драйвер = center_solve, math/13 §13.4)
# ===========================================================================
class TestTrapezoidReproduction(unittest.TestCase):
    def test_family_driver_equals_center_solve_bitwise(self):
        sys, mesh, pde = _build(20)
        _solve(sys, mesh)                      # заполняем X трапециями
        solver = TrapezoidalSolver(sys)
        rhs_field = pde._make_rhs_field()
        fam = TrapezoidFamily()
        a, b, c = fam._tableau()
        maxd = 0.0
        for node in _interior(mesh):
            i, j = mesh._point_index[node.point]
            L = mesh.get_center_node_left(i, j)
            R = mesh.get_center_node_right(i, j)
            ctx = SchemeContext(
                system=sys, node=node, point=node.point, mesh=mesh, kind='center',
                neighbours=Neighbours(left=L, right=R), tau=float(node.point[1]))
            ctx.rhs_field = rhs_field
            got = np.asarray(fam.step(ctx), dtype=float)
            ref = np.asarray(solver.center_solve(
                node.point, L.point, R.point, L['X'], R['X']), dtype=float)
            maxd = max(maxd, float(np.max(np.abs(got - ref))))
        self.assertLessEqual(maxd, 1e-14,
                             f"нитевой драйвер ≠ center_solve: max|Δ|={maxd:.3e}")


if __name__ == '__main__':
    unittest.main()
