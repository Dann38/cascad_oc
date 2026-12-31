"""M7: валидационная визуализация — ``plot_scheme_map``/``scheme_legend`` (карта
схем, §7.1), закрытие P13 (отрисовка ``LinkingVariable``, §7.2),
``plot_unknown``/``plot_residual`` (§7.3).

Источник истины: ``RELEASE_v2.md`` §7.1–7.3, §5.6.5 (``||·||∞``); дизайн —
``.kilo/plans/1794261228058-m7-validation-viz-design.md``; устойчивое описание —
``src/cascadoc_new/viz/__init__.py``, раздел «M7».

Проверяется по сборке case1 через M6-сахар (``System(S,T)``, ``const/analytic/
numeric/linking``, ``HypDiff``/``ODE``, ``DefaultScheme``, ``sys.plan``,
``sys.solve(mesh)``):

  (a) ``plot_scheme_map(plan)`` возвращает ``Axes`` и НЕ бросает; узлы окрашены;
  (b) ``scheme_legend(plan)`` возвращает ``Axes``; содержит имена схем и записи
      «схема не задана»/«конфликт схем»;
  (c) ``plot_unknown('X', component=0)`` возвращает ``Axes``;
  (d) ``plot_residual('X', x_an, component=0, return_value=True)`` возвращает
      ``(Axes, residual)`` с разумным допуском (``> 0``, ``≤ 5e-3``);
  (e) P13-регрессия: ``plot_slice([('z', 0)], s=mesh.S0)`` (``LinkingVariable``)
      рисуется без исключения и совпадает с ``plot_slice(('Z_numeric', 0), ...)``;
  (f) обёртки уровня модуля + fallback ``plan``/``mesh``.
"""
import os
import sys

# Headless-бэкенд ОБЯЗАТЕЛЕН до импорта pyplot (см. задание M7).
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from cascadoc_new import System, CharacteristicMesh, Plotter
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.schemes import DefaultScheme
from cascadoc_new.expr import Apply
from cascadoc_new.viz import (plot_scheme_map, scheme_legend, plot_unknown,
                              plot_residual)


# ---------------------------------------------------------------------------
# Модель А (линейная связка, f=w-z) — те же данные, что в test_m6_api.py
# ---------------------------------------------------------------------------
C1 = C2 = 1.0
S0, S1 = 0.0, 1.0
T0, T1 = 0.0, 0.5

A_x = lambda s, t: np.exp(-t) * (1 + s)
A_y = lambda s, t: np.exp(-t) * (1 + t) * (1 + s)
A_x0 = lambda s: 1 + s
A_y0 = lambda s: 1 + s
A_N = lambda t: 2 * np.exp(-t)
A_F1 = lambda s, t: -np.exp(-t) * (3 + 2 * s + t + t * s)
A_F2 = lambda s, t: -np.exp(-t) * s * (1 + t)
A_f = lambda t, z, w: w - z


def _build_case1(m=20):
    """Собрать case1 (модель А) через M6-сахар; ``T=(0, 0.5)`` (задание M7)."""
    sys = System(S=(S0, S1), T=(T0, T1))
    B11 = sys.const('B11', 0.0)
    B12 = sys.const('B12', 1.0)
    B21 = sys.const('B21', 1.0)
    B22 = sys.const('B22', 0.0)
    F1 = sys.analytic('F1', lambda p: A_F1(p[0], p[1]))
    F2 = sys.analytic('F2', lambda p: A_F2(p[0], p[1]))
    N = sys.analytic('N', lambda p: A_N(p[1]))
    X = sys.numeric('X', dim=2)
    z = sys.linking('z')                               # -> Z_numeric (авто)

    (HypDiff(X, [[-C1, 0], [0, C2]], sys)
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
    mesh = CharacteristicMesh(sys, m=m)
    return sys, mesh


class TestM7Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _build_case1(m=20)
        cls.plan = cls.sys.plan(cls.mesh)
        cls.viz = Plotter(cls.sys, cls.mesh)
        cls.sys.solve(cls.mesh)

    def tearDown(self):
        plt.close('all')


# ===========================================================================
# (a) plot_scheme_map
# ===========================================================================
class TestPlotSchemeMap(TestM7Base):
    def test_returns_axes_and_colors_nodes(self):
        ax = self.viz.plot_scheme_map(self.plan)
        self.assertIsInstance(ax, Axes)
        # узлы окрашены: хотя бы одна scatter-коллекция на осях
        self.assertGreater(len(ax.collections), 0)

    def test_axes_labels_and_diagnostics_text(self):
        ax = self.viz.plot_scheme_map(self.plan, labels=False)
        self.assertEqual(ax.get_xlabel(), 's')
        self.assertEqual(ax.get_ylabel(), 't')
        texts = [t.get_text() for t in ax.texts]
        self.assertTrue(any('missing=' in t and 'conflicts=' in t for t in texts))

    def test_marker_by_category_toggle_does_not_raise(self):
        ax = self.viz.plot_scheme_map(self.plan, marker_by_category=False,
                                      show_categories=False, labels=False)
        self.assertIsInstance(ax, Axes)

    def test_does_not_mutate_plan(self):
        before = list(self.plan.nodes)
        self.viz.plot_scheme_map(self.plan)
        self.assertEqual(list(self.plan.nodes), before)

    def test_fallback_mesh_argument(self):
        """При передаче ``CharacteristicMesh`` срабатывает fallback (M6 → plan)."""
        ax = self.viz.plot_scheme_map(self.mesh, labels=False)
        self.assertIsInstance(ax, Axes)


# ===========================================================================
# (b) scheme_legend
# ===========================================================================
class TestSchemeLegend(TestM7Base):
    def test_returns_axes_with_entries(self):
        ax = self.viz.scheme_legend(self.plan)
        self.assertIsInstance(ax, Axes)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        self.assertTrue(any('схема не задана' in t for t in labels))
        self.assertTrue(any('конфликт схем' in t for t in labels))
        # есть хотя бы одно имя схемы «ok»-узлов (§7.1: «цвет → имя схемы»)
        scheme_names = {self.plan.node_color(n).scheme.name
                        for n in self.plan.nodes
                        if self.plan.node_color(n) is not None
                        and self.plan.node_color(n).status == 'ok'
                        and self.plan.node_color(n).scheme is not None}
        self.assertTrue(scheme_names)
        self.assertTrue(any(name in labels for name in scheme_names))


# ===========================================================================
# (c) plot_unknown
# ===========================================================================
class TestPlotUnknown(TestM7Base):
    def test_returns_axes(self):
        ax = self.viz.plot_unknown('X', component=0)
        self.assertIsInstance(ax, Axes)

    def test_returns_axes_default_component(self):
        ax = self.viz.plot_unknown('X')
        self.assertIsInstance(ax, Axes)


# ===========================================================================
# (d) plot_residual
# ===========================================================================
class TestPlotResidual(TestM7Base):
    def test_returns_axes_and_small_residual(self):
        ax, residual = self.viz.plot_residual('X', A_x, component=0,
                                              return_value=True)
        self.assertIsInstance(ax, Axes)
        self.assertGreater(residual, 0.0)
        self.assertLess(residual, 5e-3)               # порядок O(h^2), m=20
        self.assertEqual(ax.residual, residual)
        self.assertEqual(ax.metrics['component'], 0)
        self.assertEqual(ax.metrics['n_nodes'], len(self.mesh.all_nodes()))

    def test_default_returns_axes_only(self):
        ax = self.viz.plot_residual('X', A_x, component=0)
        self.assertIsInstance(ax, Axes)
        self.assertTrue(hasattr(ax, 'residual'))

    def test_reference_callable_point_form(self):
        ax, residual = self.viz.plot_residual(
            'X', lambda p: A_x(p[0], p[1]), component=0, return_value=True)
        self.assertLess(residual, 5e-3)

    def test_reference_number_form(self):
        ax, residual = self.viz.plot_residual('X', 0.0, component=0,
                                              return_value=True)
        self.assertTrue(np.isfinite(residual))
        self.assertGreater(residual, 0.0)

    def test_no_finite_pairs_warns_and_nan(self):
        import warnings as _w
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter('always')
            _, residual = self.viz.plot_residual('X', float('nan'),
                                                 return_value=True)
        self.assertTrue(np.isnan(residual))
        self.assertTrue(any(issubclass(w.category, RuntimeWarning)
                            for w in caught))

    def test_component1(self):
        _, residual = self.viz.plot_residual('X', A_y, component=1,
                                             return_value=True)
        self.assertLess(residual, 5e-3)


# ===========================================================================
# (e) P13-регрессия: отрисовка LinkingVariable
# ===========================================================================
class TestP13LinkingRender(TestM7Base):
    def test_plot_slice_linking_does_not_raise(self):
        ax = self.viz.plot_slice([('z', 0)], s=self.mesh.S0)
        self.assertIsInstance(ax, Axes)

    def test_plot_slice_linking_matches_source(self):
        ax = self.viz.plot_slice([('z', 0)], s=self.mesh.S0)
        ax_ref = self.viz.plot_slice([('Z_numeric', 0)], s=self.mesh.S0)
        y_linking = np.asarray(ax.lines[0].get_ydata(), dtype=float)
        y_source = np.asarray(ax_ref.lines[0].get_ydata(), dtype=float)
        self.assertEqual(len(y_linking), len(y_source))
        self.assertTrue(np.allclose(y_linking, y_source, equal_nan=True))


# ===========================================================================
# (f) обёртки уровня модуля
# ===========================================================================
class TestModuleWrappers(TestM7Base):
    def test_wrappers_return_axes(self):
        self.assertIsInstance(plot_scheme_map(self.plan), Axes)
        self.assertIsInstance(plot_scheme_map(self.mesh), Axes)
        self.assertIsInstance(scheme_legend(self.plan), Axes)
        self.assertIsInstance(plot_unknown(self.mesh, 'X', component=0), Axes)

    def test_plot_residual_wrapper(self):
        out = plot_residual(self.mesh, 'X', A_x, component=0,
                            return_value=True)
        self.assertIsInstance(out[0], Axes)
        self.assertLess(out[1], 5e-3)


if __name__ == '__main__':
    unittest.main()
