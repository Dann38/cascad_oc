"""M4: SCC (Tarjan), ``_solve_group``, ``Block.residual/initial_guess/snapshot``,
``LinkingVariable.peek`` и запрет молчаливого неверного порядка (§8.2, G1/G2/G4).

Проверяет:

(a) ``_sort_blocks`` на цикле ``A↔B`` НЕ молчит: ``CyclicDependencyError`` либо
    SCC-группа (``_scc_groups``);
(b) ``peek`` — непадающий и отдаёт значение ТЕКУЩЕГО слоя; ``at`` — строгий;
(c) DAG-случай ``ODE(z) → HypDiff`` (linking-режим): результат одинаков при
    прямом и обратном порядке ``add_block`` (авто-зависимости из ``reads/writes``);
(d) ``_solve_group`` сходится на простой связке; ``tol``/``max_iter`` влияют;
(e) ``System.solve`` даёт результат, не зависящий от порядка регистрации.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest
import warnings

import numpy as np

from cascadoc_new import (
    System, Block, Point, CyclicDependencyError, ConvergenceSignalError,
    NumericVariable, LinkingVariable,
)


# ---------------------------------------------------------------------------
# Вспомогательные блоки тестов
# ---------------------------------------------------------------------------
class _NoopBlock(Block):
    """Пустой блок (для тестов сортировки/циклов)."""

    def layer_times(self):
        return [0.0]

    def solve_layer(self, t):
        pass


class _Producer(Block):
    """Пишет ``Zn(0, t) = 2 t`` (аналог ODE-источника)."""

    writes = frozenset({'Zn'})

    def layer_times(self):
        return [0.0, 1.0]

    def solve_layer(self, t):
        self.system.variables['Zn'].store(Point(0.0, t), 2.0 * t)


class _Consumer(Block):
    """Читает linking ``Z`` (источник ``Zn``) — аналог HypDiff-потребителя."""

    reads = frozenset({'Z'})

    def layer_times(self):
        return [0.0, 1.0]

    def solve_layer(self, t):
        z = self.system.variables['Z'].at(Point(0.0, t))
        self.system.variables['Out'].store(
            Point(0.0, t), _scalar(z) + 1.0)


class _RelaxBlock(Block):
    """Релаксационный блок ``out ← coeff·inp + const`` (участник итерации).

    Реализует ``residual``/``snapshot``/``initial_guess`` — контракт M4.
    """

    def __init__(self, name, system, out, inp, coeff, const, point):
        super().__init__(name, system)
        self.out = out
        self.inp = inp
        self.coeff = coeff
        self.const = const
        self.point = point
        self.reads = frozenset({inp})
        self.writes = frozenset({out})

    def layer_times(self):
        return [self.point[1]]

    def _val(self, name):
        v = self.system.variables[name].at(self.point)
        return 0.0 if v is None else _scalar(v)

    def initial_guess(self, t):
        if self.system.variables[self.out].at(self.point) is None:
            self.system.variables[self.out].store(self.point, 0.0)

    def solve_layer(self, t):
        self.system.variables[self.out].store(
            self.point, self.coeff * self._val(self.inp) + self.const)

    def residual(self, t):
        q = self._val(self.out)
        w = self._val(self.inp)
        return abs(q - (self.coeff * w + self.const))

    def snapshot(self, t):
        return {'v': self._val(self.out)}


def _scalar(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


# --- R2/R3/R4/R6: вспомогательные блоки с управляемым сигналом -------------
class _BlindReporter(Block):
    """R2: «слепой» репортёр — ``residual()≡0``, ``snapshot()={}`` (ложный сигнал)."""

    writes = frozenset({'w'})
    reads = frozenset({'q'})

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        self.system.variables['w'].store(Point(0.0, t), 1.0)

    def residual(self, t):
        return 0.0

    def snapshot(self, t):
        return {}


class _Silent(Block):
    """R2: молчащий блок — без ``residual``/``snapshot``."""

    writes = frozenset({'q'})
    reads = frozenset({'w'})

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        self.system.variables['q'].store(Point(0.0, t), 0.0)


class _ConstResidualBlock(Block):
    """R3: постоянная невязка, пустой снимок (проверка ``tol_residual``)."""

    def __init__(self, name, system, const):
        super().__init__(name, system)
        self.const = const

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        pass

    def residual(self, t):
        return self.const


class _ConstSnapshotBlock(Block):
    """R3: ``residual()→None``, меняющийся снимок (проверка ``tol_snapshot``)."""

    def __init__(self, name, system):
        super().__init__(name, system)
        self.calls = 0

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        self.calls += 1

    def snapshot(self, t):
        return {'v': float(self.calls)}


class _QBlock(Block):
    """R4: блок с задаваемой оценкой ``q`` (``contraction_estimate``)."""

    def __init__(self, name, system, q):
        super().__init__(name, system)
        self.q = q

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        pass

    def residual(self, t):
        return 0.0

    def contraction_estimate(self, t):
        return self.q


class _BoomError(Exception):
    """R6: неожиданная (не доменная) ошибка блока."""


class _BoomResidualBlock(Block):
    """R6: ``residual`` поднимает неожиданную ошибку — НЕ должна глотаться."""

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        pass

    def residual(self, t):
        raise _BoomError('boom')


class _RuntimeResidualBlock(Block):
    """R6: ``residual`` поднимает доменную ошибку — логируется, не молчит."""

    def layer_times(self):
        return [1.0]

    def solve_layer(self, t):
        pass

    def residual(self, t):
        raise RuntimeError('no value at layer')


# ---------------------------------------------------------------------------
# (a) SCC / запрет молчаливого порядка
# ---------------------------------------------------------------------------
class TestSccAndNoSilentOrder(unittest.TestCase):
    def _cyclic_system(self):
        sys = System()
        a = sys.add_block(_NoopBlock('A', sys))
        b = sys.add_block(_NoopBlock('B', sys))
        b.depends_on = ['A']
        a.depends_on = ['B']
        return sys, a, b

    def test_sort_blocks_raises_on_cycle(self):
        """``_sort_blocks`` не молчит на цикле: CyclicDependencyError."""
        sys, a, b = self._cyclic_system()
        with self.assertRaises(CyclicDependencyError):
            sys._sort_blocks()

    def test_scc_groups_place_cycle_in_one_group(self):
        """SCC-группа содержит оба блока цикла ``A↔B``."""
        sys, a, b = self._cyclic_system()
        groups = sys._scc_groups()
        self.assertEqual(len(groups), 1)
        self.assertEqual({x.name for x in groups[0]}, {'A', 'B'})
        self.assertTrue(sys._group_is_cyclic(groups[0]))

    def test_dag_sort_blocks_still_flat_and_ordered(self):
        """На DAG ``_sort_blocks`` по-прежнему даёт плоский корректный порядок."""
        sys = System()
        a = sys.add_block(_NoopBlock('A', sys))
        b = sys.add_block(_NoopBlock('B', sys))
        c = sys.add_block(_NoopBlock('C', sys))
        b.depends_on = ['A']
        c.depends_on = ['B']
        names = [x.name for x in sys._sort_blocks()]
        self.assertEqual(names, ['A', 'B', 'C'])
        self.assertEqual([[x.name for x in g] for g in sys._scc_groups()],
                         [['A'], ['B'], ['C']])

    def test_no_deps_preserves_registration_order(self):
        sys = System()
        sys.add_block(_NoopBlock('first', sys))
        sys.add_block(_NoopBlock('second', sys))
        self.assertEqual([x.name for x in sys._sort_blocks()],
                         ['first', 'second'])

    def test_cyclic_group_without_signal_strict_raises_by_default(self):
        """R2: по умолчанию сигнал требуется — без него ConvergenceSignalError."""
        sys = System()
        a = sys.add_block(_NoopBlock('A', sys))
        b = sys.add_block(_NoopBlock('B', sys))
        a.depends_on = ['B']
        b.depends_on = ['A']
        with self.assertRaises(ConvergenceSignalError):
            sys._solve_group(sys._scc_groups()[0], 0.0)

    def test_cyclic_group_without_signal_allow_lag_warns_not_converged(self):
        """R2: лаг разрешён только явным ``allow_lag=True`` → warn + не сошлось."""
        sys = System()
        a = sys.add_block(_NoopBlock('A', sys))
        b = sys.add_block(_NoopBlock('B', sys))
        a.depends_on = ['B']
        b.depends_on = ['A']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = sys._solve_group(sys._scc_groups()[0], 0.0, allow_lag=True)
        self.assertFalse(res.converged)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning)
                            for w in caught))


# ---------------------------------------------------------------------------
# (a') R2: полнота сигнала сходимости от КАЖДОГО блока циклической группы
# ---------------------------------------------------------------------------
class TestR2SignalCoverage(unittest.TestCase):
    def _partial_group(self):
        """Цикл ``blind↔silent``: ``blind`` рапортует residual≡0, ``silent`` молчит."""
        sys = System()
        sys.var_numeric('q', dim=1)
        sys.var_numeric('w', dim=1)
        sys.add_block(_BlindReporter('blind', sys))
        sys.add_block(_Silent('silent', sys))
        return sys

    def test_partial_signal_no_false_convergence_strict(self):
        """R2: ложная сходимость по одному репортёру исключена (strict → raise)."""
        sys = self._partial_group()
        group = sys._scc_groups()[0]
        self.assertTrue(sys._group_is_cyclic(group))
        with self.assertRaises(ConvergenceSignalError):
            sys._solve_group(group, 1.0)

    def test_partial_signal_allow_lag_is_not_converged(self):
        """R2: при ``allow_lag=True`` результат строго ``converged=False``."""
        sys = self._partial_group()
        group = sys._scc_groups()[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = sys._solve_group(group, 1.0, allow_lag=True)
        self.assertFalse(res.converged)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning)
                            for w in caught))

    def test_full_signal_still_converges(self):
        """R2: если сигнал есть у ВСЕХ блоков — сходимость по-прежнему работает."""
        sys, pt, group = TestSolveGroup()._cycle()
        res = sys._solve_group(group, 1.0, tol=1e-10, max_iter=200)
        self.assertTrue(res.converged)


# ---------------------------------------------------------------------------
# (a'') R3: раздельные допуски и явная судьба mode='jacobi'
# ---------------------------------------------------------------------------
class TestR3SeparateTolerancesAndMode(unittest.TestCase):
    def test_jacobi_mode_is_explicit_not_ignored(self):
        """R3: ``mode='jacobi'`` не «принят и проигнорирован», а NotImplementedError."""
        sys = System()
        b = sys.add_block(_ConstResidualBlock('b', sys, 0.0))
        with self.assertRaises(NotImplementedError):
            sys._solve_group([b], 1.0, mode='jacobi')
        with self.assertRaises(NotImplementedError):
            sys.solve(mode='jacobi')

    def test_unknown_mode_raises_value_error(self):
        sys = System()
        b = sys.add_block(_ConstResidualBlock('b', sys, 0.0))
        with self.assertRaises(ValueError):
            sys._solve_group([b], 1.0, mode='nope')

    def test_tol_residual_governs_equation_residual(self):
        """R3: ``tol_residual`` управляет невязкой уравнения независимо."""
        sys = System()
        b = sys.add_block(_ConstResidualBlock('b', sys, 1.0))
        # snapshot пуст ⇒ snap_ok всегда True; сходимость решает residual.
        loose = sys._solve_group([b], 1.0, tol_residual=2.0, tol_snapshot=1e-12)
        self.assertTrue(loose.converged)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tight = sys._solve_group(
                [b], 1.0, tol_residual=1e-9, tol_snapshot=1e-12, max_iter=3)
        self.assertFalse(tight.converged)

    def test_tol_snapshot_governs_state_delta(self):
        """R3: ``tol_snapshot`` управляет приращением состояния независимо."""
        sys = System()
        b = sys.add_block(_ConstSnapshotBlock('b', sys))
        # residual→None ⇒ res_ok True; Δsnapshot=|1| каждый проход.
        loose = sys._solve_group([b], 1.0, tol_residual=1e-12, tol_snapshot=2.0)
        self.assertTrue(loose.converged)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tight = sys._solve_group(
                [b], 1.0, tol_residual=1e-12, tol_snapshot=0.5, max_iter=3)
        self.assertFalse(tight.converged)

    def test_default_tolerances_equal_legacy(self):
        """R3: без раздельных допусков поведение прежнее (единый tol)."""
        sys, pt, group = TestSolveGroup()._cycle()
        res = sys._solve_group(group, 1.0, tol=1e-10, max_iter=200)
        self.assertTrue(res.converged)
        self.assertLess(res.residual, 1e-10)


# ---------------------------------------------------------------------------
# (a''') R4: диагностика условия сходимости q<1 в общем пути
# ---------------------------------------------------------------------------
class TestR4ContractionDiagnostic(unittest.TestCase):
    def test_q_ge_one_warns(self):
        """R4: оцениваемое ``q>=1`` предупреждает о возможной расходимости."""
        sys = System()
        sys.add_block(_QBlock('qblk', sys, 1.5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = sys._solve_group(list(sys.blocks), 1.0)
        self.assertTrue(res.converged)  # residual≡0 — сходится мгновенно
        self.assertTrue(any(issubclass(w.category, RuntimeWarning)
                            and 'q=' in str(w.message) for w in caught))

    def test_q_below_one_no_contraction_warning(self):
        """R4: при ``q<1`` предупреждения о расходимости нет."""
        sys = System()
        sys.add_block(_QBlock('qblk', sys, 0.5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = sys._solve_group(list(sys.blocks), 1.0)
        self.assertTrue(res.converged)
        self.assertFalse(any('q=' in str(w.message) for w in caught))


# ---------------------------------------------------------------------------
# (a'''') R6: ошибки residual/snapshot не проглатываются молча
# ---------------------------------------------------------------------------
class TestR6NoSilentSwallow(unittest.TestCase):
    def test_unexpected_residual_error_propagates(self):
        """R6: неожиданная ошибка в ``residual`` НЕ проглатывается."""
        sys = System()
        b = sys.add_block(_BoomResidualBlock('boom', sys))
        with self.assertRaises(_BoomError):
            sys._solve_group([b], 1.0)

    def test_expected_residual_error_is_logged(self):
        """R6: доменная ошибка логируется (не молчит) и даёт строгий отказ."""
        sys = System()
        b = sys.add_block(_RuntimeResidualBlock('rt', sys))
        with self.assertLogs('cascadoc_new.system.system', level='WARNING') as cm:
            with self.assertRaises(ConvergenceSignalError):
                sys._solve_group([b], 1.0)
        self.assertTrue(any('residual' in msg for msg in cm.output))


# ---------------------------------------------------------------------------
# (b) peek: непадающий, текущий слой; at — строгий
# ---------------------------------------------------------------------------
class TestPeekCurrentLayer(unittest.TestCase):
    def test_peek_returns_current_layer_value_and_at_strict(self):
        sys = System()
        src = sys.var_numeric('src', dim=1)
        link = sys.var_deferred('z', source='src')
        p = Point(0.5, 0.25)
        # ещё нет значения: peek → None, at → RuntimeError (строгий)
        self.assertIsNone(link.peek(p))
        with self.assertRaises(RuntimeError):
            link.at(p)
        # значение текущего слоя появилось: peek и at совпадают
        src.store(p, 3.0)
        self.assertEqual(_scalar(link.peek(p)), 3.0)
        self.assertEqual(_scalar(link.at(p)), 3.0)
        # значение ОБНОВИЛОСЬ в ходе итерации — peek отдаёт НОВОЕ (текущее)
        src.store(p, 7.0)
        self.assertEqual(_scalar(link.peek(p)), 7.0)

    def test_peek_non_falling(self):
        unbound = LinkingVariable('z', 'src')
        self.assertIsNone(unbound.peek(Point(0.0, 0.0)))
        sys = System()
        sys.var_numeric('src', dim=1)
        missing = LinkingVariable('z', 'nonexistent')
        missing.bind(sys)
        self.assertIsNone(missing.peek(Point(0.0, 0.0)))


# ---------------------------------------------------------------------------
# (c) DAG ODE(z) → HypDiff (linking): независимость от порядка add
# ---------------------------------------------------------------------------
class TestDagLinkingOrderIndependence(unittest.TestCase):
    def _build(self, reverse: bool):
        sys = System()
        sys.var_numeric('Zn', dim=1)
        sys.var_deferred('Z', source='Zn')
        sys.var_numeric('Out', dim=1)
        prod = _Producer('prod', sys)
        cons = _Consumer('cons', sys)
        for blk in ((cons, prod) if reverse else (prod, cons)):
            sys.add_block(blk)
        return sys

    def _out(self, sys):
        return np.array([_scalar(sys.variables['Out'].at(Point(0.0, t)))
                         for t in (0.0, 1.0)])

    def test_auto_dependency_orders_producer_before_consumer(self):
        """Авто-ребро «производитель Zn → потребитель linking Z» задаёт порядок."""
        sys = self._build(reverse=True)
        self.assertEqual([[x.name for x in g] for g in sys._scc_groups()],
                         [['prod'], ['cons']])
        self.assertEqual([x.name for x in sys._sort_blocks()],
                         ['prod', 'cons'])

    def test_result_independent_of_registration_order(self):
        sys1 = self._build(reverse=False)
        sys1.solve()
        sys2 = self._build(reverse=True)
        sys2.solve()
        self.assertTrue(np.array_equal(self._out(sys1), self._out(sys2)))
        self.assertTrue(np.array_equal(self._out(sys1), np.array([1.0, 3.0])))


# ---------------------------------------------------------------------------
# (d) _solve_group: сходимость, влияние tol/max_iter
# ---------------------------------------------------------------------------
class TestSolveGroup(unittest.TestCase):
    def _cycle(self):
        """Связка A↔B с неподвижной точкой q=w=2 (q=0.5·w+1, w=0.5·q+1)."""
        sys = System()
        sys.var_numeric('q', dim=1)
        sys.var_numeric('w', dim=1)
        pt = Point(0.0, 1.0)
        a = _RelaxBlock('A', sys, 'q', 'w', 0.5, 1.0, pt)
        b = _RelaxBlock('B', sys, 'w', 'q', 0.5, 1.0, pt)
        sys.add_block(a)
        sys.add_block(b)
        return sys, pt, [a, b]

    def test_group_converges_to_fixed_point(self):
        sys, pt, group = self._cycle()
        res = sys._solve_group(group, 1.0, tol=1e-10, max_iter=200)
        self.assertTrue(res.converged)
        self.assertLess(res.residual, 1e-10)
        self.assertAlmostEqual(_scalar(sys.variables['q'].at(pt)), 2.0, places=8)
        self.assertAlmostEqual(_scalar(sys.variables['w'].at(pt)), 2.0, places=8)

    def test_max_iter_bounds_iterations(self):
        sys, pt, group = self._cycle()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = sys._solve_group(group, 1.0, tol=1e-12, max_iter=1)
        self.assertFalse(res.converged)
        self.assertEqual(res.iters, 1)
        # несходимость НЕ замалчивается
        self.assertTrue(any(issubclass(w.category, RuntimeWarning)
                            for w in caught))

    def test_tol_affects_iteration_count(self):
        sys1, _, g1 = self._cycle()
        loose = sys1._solve_group(g1, 1.0, tol=1e-2, max_iter=200)
        sys2, _, g2 = self._cycle()
        tight = sys2._solve_group(g2, 1.0, tol=1e-12, max_iter=200)
        self.assertTrue(loose.converged and tight.converged)
        self.assertLessEqual(loose.iters, tight.iters)

    def test_group_detected_as_cycle(self):
        sys, _, _ = self._cycle()
        groups = sys._scc_groups()
        self.assertEqual(len(groups), 1)
        self.assertTrue(sys._group_is_cyclic(groups[0]))


# ---------------------------------------------------------------------------
# (e) System.solve: независимость от порядка регистрации (цикл)
# ---------------------------------------------------------------------------
class TestSolveOrderIndependence(unittest.TestCase):
    def _build(self, reverse: bool):
        sys = System()
        sys.var_numeric('q', dim=1)
        sys.var_numeric('w', dim=1)
        pt = Point(0.0, 1.0)
        a = _RelaxBlock('A', sys, 'q', 'w', 0.5, 1.0, pt)
        b = _RelaxBlock('B', sys, 'w', 'q', 0.5, 1.0, pt)
        for blk in ((b, a) if reverse else (a, b)):
            sys.add_block(blk)
        return sys

    def test_solve_resolves_loop_regardless_of_add_order(self):
        sys1 = self._build(reverse=False)
        sys1.solve(tol=1e-12, max_iter=200)
        sys2 = self._build(reverse=True)
        sys2.solve(tol=1e-12, max_iter=200)

        q1 = _scalar(sys1.variables['q'].at(Point(0.0, 1.0)))
        w1 = _scalar(sys1.variables['w'].at(Point(0.0, 1.0)))
        q2 = _scalar(sys2.variables['q'].at(Point(0.0, 1.0)))
        w2 = _scalar(sys2.variables['w'].at(Point(0.0, 1.0)))

        self.assertAlmostEqual(q1, 2.0, places=8)
        self.assertAlmostEqual(w1, 2.0, places=8)
        self.assertAlmostEqual(q1, q2, places=12)
        self.assertAlmostEqual(w1, w2, places=12)
        # цикл разрешён итеративно, а не «молчаливым хвостом»
        self.assertTrue(any(r.converged for r in sys1.last_group_results))


if __name__ == '__main__':
    unittest.main()
