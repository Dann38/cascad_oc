"""``expr.ops`` — узлы-операции дерева ``Expr`` (M5, реализация).

Неизменяемые узлы; дети — ``Expr``. Форма дерева задаётся порядком вызовов
дундеров (грамматика Python), а не собственным парсером (``core.py``).

Узлы::

    Add(a, b)                 a + b
    Neg(a)                    -a
    Sub(a, b)                 a - b
    Mul(a, b)                 a * b
    Div(a, b)                 a / b
    Pow(a, b)                 a ** b
    Comp(child, idx)          компонента вектора: ``X[0]``; ``idx`` — int/кортеж
    At(child, s_const)        проекция на тот же слой: ``X.at(s0)`` -> X(s0, p[1])
    Apply(fn, [args])         ``fn(*[a.at(p) for a in args])``

Низкоуровневые конструкторы (RELEASE_v2 §6.4.2)::

    rhs1 = Add(Add(Mul(B11, Comp(X, 0)), Mul(B12, Comp(X, 1))), F1)
    fz   = Apply(f, [Time(), z, Comp(At(X, 0.0), 0)])

(в высокоуровневом виде — ``B11*X[0]+B12*X[1]+F1`` и
``f(Time(), z, X.at(0.0)[0])``).
"""
from __future__ import annotations

from typing import Sequence

from .core import Expr, as_expr


class _Binary(Expr):
    __slots__ = ('a', 'b')

    def __init__(self, a, b) -> None:
        self.a = as_expr(a)
        self.b = as_expr(b)

    def _children(self):
        return (self.a, self.b)

    def _collect_names(self, out, stack) -> None:
        stack.append(self.a)
        stack.append(self.b)


class _Unary(Expr):
    __slots__ = ('a',)

    def __init__(self, a) -> None:
        self.a = as_expr(a)

    def _children(self):
        return (self.a,)

    def _collect_names(self, out, stack) -> None:
        stack.append(self.a)


class Add(_Binary):
    __slots__ = ()

    def __repr__(self):
        return f"({self.a!r} + {self.b!r})"


class Sub(_Binary):
    __slots__ = ()

    def __repr__(self):
        return f"({self.a!r} - {self.b!r})"


class Mul(_Binary):
    __slots__ = ()

    def __repr__(self):
        return f"({self.a!r} * {self.b!r})"


class Div(_Binary):
    __slots__ = ()

    def __repr__(self):
        return f"({self.a!r} / {self.b!r})"


class Pow(_Binary):
    __slots__ = ()

    def __repr__(self):
        return f"({self.a!r} ** {self.b!r})"


class Neg(_Unary):
    __slots__ = ()

    def __repr__(self):
        return f"(-{self.a!r})"


class Comp(_Unary):
    """k-я компонента вектора: ``X[0]``. ``idx`` — int или кортеж (nD)."""

    __slots__ = ('idx',)

    def __init__(self, child, idx) -> None:
        super().__init__(child)
        if isinstance(idx, (list,)):
            idx = tuple(idx)
        self.idx = idx

    def __repr__(self):
        return f"{self.a!r}[{self.idx!r}]"


class At(_Unary):
    """Проекция на тот же слой: ``X.at(s0)`` -> чтение ``X`` в ``(s0, p[1])``."""

    __slots__ = ('s_const',)

    def __init__(self, child, s_const) -> None:
        super().__init__(child)
        self.s_const = s_const

    def __repr__(self):
        return f"{self.a!r}.at({self.s_const!r})"


class Apply(Expr):
    """Применение внешней функции к вычисленным детям: ``fn(*args)``."""

    __slots__ = ('fn', 'args')

    def __init__(self, fn, args: Sequence) -> None:
        self.fn = fn
        self.args = tuple(as_expr(a) for a in args)

    def _children(self):
        return self.args

    def _collect_names(self, out, stack) -> None:
        stack.extend(self.args)

    def __repr__(self):
        return f"Apply({getattr(self.fn, '__name__', self.fn)!s}, {list(self.args)!r})"


__all__ = ['Add', 'Sub', 'Mul', 'Div', 'Pow', 'Neg', 'Comp', 'At', 'Apply']
