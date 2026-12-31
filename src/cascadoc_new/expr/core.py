"""``expr.core`` — база ``Expr`` и листья дерева (M5, реализация).

Ленивый НЕИЗМЕНЯЕМЫЙ узел дерева выражений (symbolic-lite, без sympy).
Полная спецификация — ``expr/__init__.py`` §1–3 и
``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §1.

Арифметика (приоритеты операторов задаёт грамматика Python ОДИН раз — здесь,
через дундеры)::

    X[0]              -> Comp(X, 0)         (``__getitem__``)
    a + b / a - b ... -> Add/Sub/Mul/Div/Pow
    -a                -> Neg(a)             (``__neg__``)
    2*X[0]            -> Mul(Const(2), Comp(...))  (``__rmul__``)

``Expr.at(point, system=None, safe=False)`` — вычисление (делегирует в
``eval.py``); ``Expr.names()`` — читаемые имена переменных (листья ``VarRef``),
для авто-вывода ``reads`` блоков (P15/R1).

Карта ``_PRECEDENCE`` — только для ``repr``/отладки, НЕ для построения дерева.
"""
from __future__ import annotations

from typing import FrozenSet


class Expr:
    """Ленивый неизменяемый узел выражения.

    Подклассы: листья ``VarRef``/``Const``/``Time`` и операции
    (``Add/Sub/Mul/Div/Pow/Neg/Comp/At/Apply`` — в ``ops.py``).
    """

    __slots__ = ()

    # --- построение дерева (приоритеты — из грамматики Python, один раз) ---
    def __add__(self, other):
        from .ops import Add
        return Add(self, as_expr(other))

    def __radd__(self, other):
        from .ops import Add
        return Add(as_expr(other), self)

    def __sub__(self, other):
        from .ops import Sub
        return Sub(self, as_expr(other))

    def __rsub__(self, other):
        from .ops import Sub
        return Sub(as_expr(other), self)

    def __mul__(self, other):
        from .ops import Mul
        return Mul(self, as_expr(other))

    def __rmul__(self, other):
        from .ops import Mul
        return Mul(as_expr(other), self)

    def __truediv__(self, other):
        from .ops import Div
        return Div(self, as_expr(other))

    def __rtruediv__(self, other):
        from .ops import Div
        return Div(as_expr(other), self)

    def __pow__(self, other):
        from .ops import Pow
        return Pow(self, as_expr(other))

    def __neg__(self):
        from .ops import Neg
        return Neg(self)

    def __getitem__(self, idx):
        from .ops import Comp
        return Comp(self, idx)

    # --- вычисление / проекция ---
    def at(self, x, system=None, safe: bool = False, defaults=None):
        """Двойственная роль ``.at`` (спецификация §6.4.2 использует оба смысла):

          * ``x`` — ``Point`` → ВЫЧИСЛИТЬ выражение в точке (``eval_expr``);
          * ``x`` — скаляр (``s_const``) → ПРОЕКЦИЯ на тот же слой: ``X.at(s0)``
            возвращает узел ``At(self, s0)`` (читает ``X`` в ``(s0, point[1])``).

        Диспетчеризация по типу аргумента разводит ``X.at(s0)`` (ссылка на
        границу того же слоя) и ``expr.at(point)`` (сведение к числу).
        """
        from ..core.point import Point
        if isinstance(x, Point):
            from .eval import eval_expr
            return eval_expr(self, system, x, safe=safe, defaults=defaults)
        from .ops import At
        return At(self, x)

    def eval(self, point, system=None, safe: bool = False, defaults=None):
        """Явное вычисление выражения в точке ``point`` (то же, что ``eval_expr``)."""
        from .eval import eval_expr
        return eval_expr(self, system, point, safe=safe, defaults=defaults)

    def names(self) -> FrozenSet[str]:
        """Множество имён читаемых переменных (листья ``VarRef``)."""
        out = set()
        stack = [self]
        while stack:
            node = stack.pop()
            node._collect_names(out, stack)
        return frozenset(out)

    # внутренний протокол обхода (переопределяется в подклассах)
    def _collect_names(self, out, stack) -> None:  # pragma: no cover - база
        return None

    def _children(self):
        return ()


# ---------------------------------------------------------------------------
# Листья дерева
# ---------------------------------------------------------------------------
class VarRef(Expr):
    """Ссылка на переменную ``System.variables[name]``."""

    __slots__ = ('name',)

    def __init__(self, name: str) -> None:
        self.name = name

    def _collect_names(self, out, stack) -> None:
        out.add(self.name)

    def __repr__(self) -> str:
        return self.name


class Const(Expr):
    """Скаляр/массив — константа."""

    __slots__ = ('value',)

    def __init__(self, value) -> None:
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)


class Time(Expr):
    """Слоевая координата ``point[1]`` (сахар ``sys.time()`` — M6)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return 'Time()'


class Call1d(Expr):
    """Вызов 1-D callable от ``k``-й координаты точки: ``fn(point[k])`` (M6).

    Нужен для «сырых» скалярных функций-профилей в ``.initial([x0, y0])``
    (§6.4.8 использует ``lambda s: ...``): ``as_expr(lambda s: ...)`` даёт
    ``Call1d(fn, 0)`` и при вычислении возвращает ``fn(point[0])``. Раньше
    такой callable попадал в ``Const``, и ``eval`` возвращал сам объект
    функции, а не её значение.

    ``Apply(fn, [...])`` сохраняет свою семантику (применение к ВЫЧИСЛЕННЫМ
    детям) и не затрагивается — ``Call1d`` срабатывает только на «голом»
    callable, переданном напрямую в :func:`as_expr`.
    """

    __slots__ = ('fn', 'k')

    def __init__(self, fn, k: int = 0) -> None:
        self.fn = fn
        self.k = int(k)

    def __repr__(self) -> str:
        return f"Call1d({getattr(self.fn, '__name__', self.fn)!s}, k={self.k})"


# ---------------------------------------------------------------------------
# Нормализация пользовательских значений в ``Expr`` (общая для блоков и ops)
# ---------------------------------------------------------------------------
def as_expr(value) -> Expr:
    """Привести ``value`` к ``Expr``.

    Принимает ``Expr`` (как есть), ``Variable`` (по ``.name``), ``str`` (имя
    переменной), число/``ndarray`` (``Const``), callable (``Call1d`` — M6:
    ``fn(point[k])``, для «сырых» профилей ``lambda s: ...``). Всё остальное —
    ``Const``.
    """
    if isinstance(value, Expr):
        return value
    if isinstance(value, str):
        return VarRef(value)
    # ``Variable`` из core.variable (импорт локальный — без цикла зависимостей)
    name = getattr(value, 'name', None)
    if name is not None and hasattr(value, 'at') and hasattr(value, 'dim'):
        return VarRef(name)
    # M6: «сырой» callable-профиль → ``fn(point[0])`` при вычислении.
    if callable(value):
        return Call1d(value, 0)
    return Const(value)


__all__ = ['Expr', 'VarRef', 'Const', 'Time', 'Call1d', 'as_expr']
