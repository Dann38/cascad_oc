"""M5: ``expr/`` — symbolic-lite ленивые выражения (§6.4.2, Q6).

Проверяет:
  (a) индексирование ``X[0]``/``X[1]``, арифметику ``+ - * / **`` и унарный
      минус, скаляры СЛЕВА/справа;
  (b) ``Time()``, проекцию ``X.at(s0)`` (тот же слой), ``Apply(f,[...])``;
  (c) ``Expr.names()`` (авто-``reads``);
  (d) непадающее чтение связывающей (``safe=True``) и ``defaults``.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest
import numpy as np

from cascadoc_new import System, Point
from cascadoc_new.expr import (var, var as V, Time, Apply, eval_expr,
                               Expr, VarRef, Const, Add, Mul, Comp, At)


def _sys():
    sys = System()
    sys.var_numeric('X', dim=2)
    sys.var_numeric('Z', dim=1)
    sys.var_analytic('B11', lambda p: -2.0)
    sys.var_analytic('F1', lambda p: 3.0)
    sys.variables['X'].store(Point(0.0, 0.5), [7.0, 9.0])
    sys.variables['X'].store(Point(0.3, 0.5), [1.0, 2.0])
    sys.variables['Z'].store(Point(0.0, 0.5), 1.5)
    return sys


class TestExprBuildAndEval(unittest.TestCase):
    def setUp(self):
        self.sys = _sys()
        self.X = var('X')

    def test_indexing_and_arithmetic(self):
        X = self.X
        B11, F1 = var('B11'), var('F1')
        e = B11 * X[0] + X[1] * 2 - F1           # -2*7 + 9*2 - 3 = 1
        self.assertEqual(e.at(Point(0.0, 0.5), self.sys), 1.0)
        self.assertEqual((X[0] / 7.0).at(Point(0.0, 0.5), self.sys), 1.0)
        self.assertEqual((X[1] ** 2).at(Point(0.0, 0.5), self.sys), 81.0)
        self.assertEqual((-X[0]).at(Point(0.0, 0.5), self.sys), -7.0)

    def test_scalar_on_left_and_right(self):
        X = self.X
        self.assertEqual((2 * X[0]).at(Point(0.0, 0.5), self.sys), 14.0)
        self.assertEqual((X[0] * 2).at(Point(0.0, 0.5), self.sys), 14.0)
        self.assertEqual((5 - X[0]).at(Point(0.0, 0.5), self.sys), -2.0)
        self.assertEqual((10 / X[0]).at(Point(0.0, 0.5), self.sys),
                         10.0 / 7.0)

    def test_operator_precedence_is_python(self):
        """Приоритеты задаёт грамматика Python (низкоуровневое дерево)."""
        X = self.X
        e = 2 + 3 * X[0]          # 2 + 21 = 23, НЕ (2+3)*7
        self.assertEqual(e.at(Point(0.0, 0.5), self.sys), 23.0)
        # эквивалент низкоуровневого конструктора §6.4.2
        low = Add(Const(2.0), Mul(Const(3.0), Comp(self.X, 0)))
        self.assertEqual(low.at(Point(0.0, 0.5), self.sys), 23.0)

    def test_time(self):
        self.assertEqual(Time().at(Point(0.3, 0.77), self.sys), 0.77)

    def test_at_same_layer_projection(self):
        X = self.X
        # в точке (любой s, 0.5) X.at(0.0) читает X(0.0, 0.5) = [7, 9]
        self.assertTrue(np.allclose(X.at(0.0).at(Point(0.9, 0.5), self.sys),
                                    [7.0, 9.0]))
        self.assertEqual(X.at(0.0)[0].at(Point(0.9, 0.5), self.sys), 7.0)
        self.assertIsInstance(X.at(0.0), At)

    def test_apply(self):
        f = lambda t, z, w: w * z
        e = Apply(f, [Time(), var('Z'), self.X.at(0.0)[0]])
        # f(0.5, z=1.5, w=7) = 7 * 1.5 = 10.5
        self.assertEqual(e.at(Point(0.0, 0.5), self.sys), 10.5)
        # t подаётся в f первым аргументом
        g = lambda t, a: t + a
        self.assertEqual(Apply(g, [Time(), var('B11')]).at(
            Point(0.0, 0.25), self.sys), 0.25 - 2.0)

    def test_names(self):
        X = self.X
        e = var('B11') * X[0] + var('F1')
        self.assertEqual(set(e.names()), {'B11', 'X', 'F1'})
        self.assertEqual(set(Apply(lambda *a: 0.0,
                                   [Time(), var('Z')]).names()), {'Z'})
        self.assertEqual(set(At(var('X'), 0.0).names()), {'X'})

    def test_immutable_ast_nodes(self):
        X = self.X
        c = X[0]
        e = c + 1
        self.assertIsInstance(e, Add)
        self.assertIs(e.a, c)  # дети сохранены как узлы

    def test_safe_read_and_defaults(self):
        """G4: непадающее чтение связывающей + ``defaults`` (старт итератора)."""
        sys = System()
        sys.var_numeric('src', dim=1)
        link = sys.var_deferred('z', source='src')
        e = var('z') + 1.0
        # значения слоя нет: safe-чтение + defaults → определённый результат
        self.assertEqual(e.at(Point(0.0, 1.0), sys, safe=True,
                              defaults={'z': 4.0}), 5.0)
        # появилось значение — читается текущее
        src = sys.variables['src']
        src.store(Point(0.0, 1.0), 9.0)
        self.assertEqual(e.at(Point(0.0, 1.0), sys, safe=True), 10.0)


if __name__ == '__main__':
    unittest.main()
