"""``expr.eval`` — вычисление выражения в точке (M5, реализация).

Единственная точка сведения дерева к числу — ПРИНЦИП РАННЕГО СВЕДЕНИЯ К float::

    eval_expr(expr, system, point, safe=False, defaults=None) -> float | ndarray

Правила (рекурсивный обход):

  * ``VarRef(name)``  -> ``system.variables[name].at(point)``;
  * ``Const``         -> значение как есть;  ``Time`` -> ``point[1]``;
  * ``Comp``          -> ``np.asarray(child)[idx]``;
  * ``Add/Mul/...``   -> покомпонентно (numpy-семантика);
  * ``At(child, s0)`` -> ``child`` в точке ``(s0, point[1])`` — ТОТ ЖЕ СЛОЙ;
  * ``Apply(fn,args)``-> ``fn(*[eval(a) for a in args])``.

Непадающее чтение слоя (G4, §5.6.6): при ``safe=True`` связывающая переменная
(``LinkingVariable``) читается через ``peek`` (текущая оценка/``None``), а не
строгим ``at``. ``defaults`` — ``{name: value}``: подстановка, если значение
переменной на слое ещё не посчитано (``None``): даёт итератору определённый
старт (предыдущий слой).

``expr`` НЕ импортирует ``system``/``blocks``/``schemes`` на уровне модуля
(RELEASE_v2 §3.2): система передаётся параметром.
"""
from __future__ import annotations

import numpy as np


def eval_expr(expr, system, point, safe: bool = False, defaults=None):
    """Свернуть дерево ``expr`` в число/``ndarray`` в точке ``point``."""
    return _eval(expr, system, point, safe, defaults)


def _var_value(var, point, safe, name, defaults):
    # Непадающее чтение связывающей (текущая оценка на слое) — G4.
    if safe and hasattr(var, 'peek'):
        from ..core.variable import LinkingVariable
        if isinstance(var, LinkingVariable):
            val = var.peek(point)
        else:
            val = var.at(point)
    else:
        val = var.at(point)
    if val is None and defaults is not None and name in defaults:
        return defaults[name]
    return val


def _eval(expr, system, point, safe, defaults):
    from .core import VarRef, Const, Time, Call1d
    from .ops import (Add, Sub, Mul, Div, Pow, Neg, Comp, At, Apply)

    if isinstance(expr, VarRef):
        if system is None:
            raise RuntimeError(
                f"eval_expr: для VarRef({expr.name!r}) нужна система "
                f"(передайте system=...).")
        var = system.variables.get(expr.name)
        if var is None:
            raise KeyError(f"eval_expr: переменная {expr.name!r} не найдена")
        return _var_value(var, point, safe, expr.name, defaults)

    if isinstance(expr, Const):
        return expr.value

    if isinstance(expr, Time):
        return point[1]

    if isinstance(expr, Call1d):
        # M6: «сырой» 1-D профиль — ``fn(point[k])`` (обычно ``k=0``, σ).
        return expr.fn(point[expr.k])

    if isinstance(expr, Add):
        return _eval(expr.a, system, point, safe, defaults) + \
            _eval(expr.b, system, point, safe, defaults)

    if isinstance(expr, Sub):
        return _eval(expr.a, system, point, safe, defaults) - \
            _eval(expr.b, system, point, safe, defaults)

    if isinstance(expr, Mul):
        return _eval(expr.a, system, point, safe, defaults) * \
            _eval(expr.b, system, point, safe, defaults)

    if isinstance(expr, Div):
        return _eval(expr.a, system, point, safe, defaults) / \
            _eval(expr.b, system, point, safe, defaults)

    if isinstance(expr, Pow):
        return _eval(expr.a, system, point, safe, defaults) ** \
            _eval(expr.b, system, point, safe, defaults)

    if isinstance(expr, Neg):
        return -_eval(expr.a, system, point, safe, defaults)

    if isinstance(expr, Comp):
        val = _eval(expr.a, system, point, safe, defaults)
        if val is None:
            return None
        arr = np.asarray(val)
        # Скаляр (0-dim) как компонента: ``X[0]`` при ``X``-скаляре → сам скаляр.
        if arr.ndim == 0:
            return arr[()]
        return arr[expr.idx]

    if isinstance(expr, At):
        # ТОТ ЖЕ слой: фиксируем σ=s_const, оставляем τ=point[1] свободным.
        from ..core.point import Point
        inner = Point(expr.s_const, point[1])
        return _eval(expr.a, system, inner, safe, defaults)

    if isinstance(expr, Apply):
        args = [_eval(a, system, point, safe, defaults) for a in expr.args]
        return expr.fn(*args)

    raise TypeError(f"eval_expr: неизвестный узел {type(expr).__name__}")


__all__ = ['eval_expr']
