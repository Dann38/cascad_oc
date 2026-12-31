"""``schemes.iterative`` — итерационные схемы связок ``FixedPointScheme`` /
``NewtonScheme`` (M5, РЕАЛИЗОВАНО).

Источник истины: ``RELEASE_v2.md`` §5.4, §5.6.6 (Теорема 3/Утв.4, COND),
§8.2 (SCC + ``_solve_group``), §8.3 (вынос итераций из ``CoupledBoundaryBlock``);
``math/12`` (R2/R3/R4, Утв.12.1/12.4). Дизайн —
``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §4.

============================================================================
1. ДВЕ РОЛИ, ЧЁТКО РАЗДЕЛЁННЫЕ
============================================================================

(A) СХЕМЫ (per-node контракт §5.1): ``family='iterative'``.
    * ``applies(node, mesh)`` — узел вычислим, схема применима;
    * ``step(ctx)``/``residual(ctx)``/``initial_guess(ctx)`` — Φ_S/невязка/старт;
    * ``mode``/``tol``/``max_iter`` — параметры.

(B) КОНФИГУРАЦИЯ МЕХАНИЗМА ``System._solve_group`` (M4→M5): ``mode``
    (``gauss_seidel``/``fixed_point``/``newton``) задаёт апдейт блока за проход
    GS-свипа. Сами схемы — ИМЕНОВАНИЕ/ПАРАМЕТРИЗАЦИЯ этого механизма, а не
    второй итератор: ``System`` запрашивает у привязанной схемы ``mode/tol/
    max_iter`` (разрешение селекторов ``where`` — M6).

============================================================================
2. СООТНОШЕНИЕ С ``System._solve_group``
============================================================================

  * ``FixedPointScheme`` → ``mode='fixed_point'``: ``z ← z − R(z)``; сходимость
    при ``q=(Δt/2)(L_z+|β|L_w)<1`` (Теорема 3, COND).
  * ``NewtonScheme`` → ``mode='newton'``: решение ``R(z)=0``; якобиан численно
    (``Block.solve_newton_layer``) либо аналитически через ``Apply``.
  * Точное локальное решение аффинной связки (Утв.4, EQ) — ЧАСТНЫЙ случай.
  * GS остаётся дефолтом (``DefaultScheme``); числа v1 не меняются.

============================================================================
3. ``mode='jacobi'`` — КОНТРАКТ (двухбуферный своп)
============================================================================

Jacobi = одновременное обновление: ``snap_start = {b: b.snapshot(t)}``; каждый
блок считает апдейт, ЧИТАЯ замороженное начало итерации (через ``peek``);
commit всех апдейтов одновременно; повтор до ``ρ(M_J)<1``. Точка расширения
``Block``: ``read_from(snapshot)``/``commit()`` либо флаг «frozen layer» в
``SchemeContext``. Реализация отложена; контракт определён (``System`` бросает
``NotImplementedError`` с явной пометкой — не молчит, R3).
"""
from __future__ import annotations

import numpy as np

from .scheme import Scheme, SchemeContext


class _IterativeScheme(Scheme):
    """Общая база итерационных схем связок (M5)."""

    family = 'iterative'
    order = 2
    stable = True
    mode = 'fixed_point'

    def __init__(self, tol: float = 1e-12, max_iter: int = 100) -> None:
        super().__init__()
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    def applies(self, node, mesh) -> bool:
        """По умолчанию НЕ выбирается автоматически (привязка — ``sys.use``, M6)."""
        return False

    def step(self, ctx: SchemeContext) -> np.ndarray:
        """Φ_S для итерационной схемы — не самостоятельный шаг узла (§4.1).

        Реальную работу связки выполняет ``System._solve_group`` посредством
        ``Block.solve_layer``/``solve_newton_layer``; ``step`` оставлен для
        per-node контракта §5.1 и возвращает текущее значение узла.
        """
        node = ctx.node
        if node is not None and 'X' in node and node['X'] is not None:
            return np.asarray(node['X'], dtype=float)
        return np.zeros(0)

    def residual(self, ctx: SchemeContext) -> float:
        """Невязка связки ``R(z)=z−G(z)`` (диагностический сигнал)."""
        if ctx.owner is not None and hasattr(ctx.owner, 'residual'):
            r = ctx.owner.residual(ctx.point[1] if ctx.point else None)
            return 0.0 if r is None else float(r)
        return 0.0

    def initial_guess(self, ctx: SchemeContext) -> np.ndarray:
        return super().initial_guess(ctx)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(mode={self.mode!r}, tol={self.tol:.1e}, "
                f"max_iter={self.max_iter})")


class FixedPointScheme(_IterativeScheme):
    """Простая итерация связки ``z ← z − R(z)``; условие ``q<1`` (Теорема 3)."""

    id = 'fixed_point'
    name = 'Простая итерация связки'
    mode = 'fixed_point'

    def __init__(self, tol: float = 1e-12, max_iter: int = 100) -> None:
        super().__init__(tol=tol, max_iter=max_iter)


class NewtonScheme(_IterativeScheme):
    """Ньютон по связке ``R(z)=0`` (якобиан численно/через ``Apply``)."""

    id = 'newton'
    name = 'Ньютон (связка)'
    mode = 'newton'

    def __init__(self, tol: float = 1e-12, max_iter: int = 100) -> None:
        super().__init__(tol=tol, max_iter=max_iter)


__all__ = ['FixedPointScheme', 'NewtonScheme']
