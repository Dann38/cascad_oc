"""``DefaultScheme`` — трапеции / Crank–Nicolson, схема по умолчанию (M2).

``id='trapezoid'``, ``family='trapezoid'``, ``order=2``, ``stable=True``,
``priority=0`` (низший, catch-all).

БЕЗ СМЕНЫ ЧИСЕЛ (§9/§12.2). ``DefaultScheme`` не выводит формул: ``step`` —
маршрутизатор к существующим ``TrapezoidalSolver.center_solve/left_solve/
right_solve`` и ``boundary_ode_step``/``boundary_plain_step`` (те же объекты/
функции, тот же порядок аргументов) → побитово те же числа. ``bind`` строит
``TrapezoidalSolver``.

Порядок роутинга по узлу (M2-min):

  * граница (``ctx.kind == 'boundary'`` / задан ``ctx.value`` / подведена
    характеристика ``ctx.neighbours.char``) → ``boundary_plain_step`` (есть
    ``ctx.value``) либо ``boundary_ode_step``;
  * иначе — ЗЕРКАЛО ``TrapezoidalSolver.solve_center``: ``s == S0 → left_solve``,
    ``s == S1 → right_solve``, иначе ``center_solve``.

Анти-цикл: ``blocks.boundary`` импортируется ЛОКАЛЬНО внутри ``step`` (иначе
``blocks → schemes → blocks``).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .scheme import Scheme, SchemeContext


class DefaultScheme(Scheme):
    """Трапеции (Crank–Nicolson) — точный адаптер legacy-кода v1."""

    id = 'trapezoid'
    name = 'Трапеции (Crank–Nicolson)'
    family = 'trapezoid'
    priority = 0
    order = 2
    stable = True

    def __init__(self) -> None:
        super().__init__()
        self._solver = None

    # ------------------------------------------------------------- lifecycle
    def bind(self, system, solver: Optional[object] = None) -> None:
        """Привязать систему: построить ``TrapezoidalSolver`` (как ``HypBlock``)."""
        from ..solvers.solver import TrapezoidalSolver
        self.system = system
        self._solver = solver if solver is not None else TrapezoidalSolver(system)
        self.solver = self._solver
        return None

    def _ensure_solver(self, system):
        if self._solver is None:
            self.bind(system)
        return self._solver

    # ------------------------------------------------------------------ Π_S
    def applies(self, node, mesh) -> bool:
        """Π_S: ``Mid_f ∨ Init ∨ Fin ∨ BL ∨ BR`` — самый широкий предикат.

        Покрывает любой вычислимый узел (§5.6.4.5): узел либо граница
        (``BL``/``BR``), либо входной/выходной слой (``Init``/``Fin``), либо
        середина характеристики (``Mid_f``). Низший ``priority`` (§4.5) —
        default «достаётся» всё непокрытое.
        """
        if node is None or mesh is None:
            return True  # catch-all (нечего классифицировать)
        from . import predicates
        return (predicates.mid(node, mesh) or predicates.init(node, mesh)
                or predicates.fin(node, mesh) or predicates.bl(node, mesh)
                or predicates.br(node, mesh))

    # ------------------------------------------------------------------ Φ_S
    def step(self, ctx: SchemeContext) -> np.ndarray:
        """Φ_S: точный маршрутизатор к реализациям v1 (формулы НЕ выводятся заново)."""
        solver = self._ensure_solver(ctx.system)
        point = ctx.point
        nb = ctx.neighbours

        mesh = ctx.mesh
        S0 = mesh.S0 if mesh is not None else solver.S0
        S1 = mesh.S1 if mesh is not None else solver.S1
        s = point[0]

        # --- граничная ветвь: plain (value) либо ode -----------------------
        # Признак граничного контекста: явная пометка блока (kind/side),
        # предписанное значение (plain) или подведённая характеристика (ode).
        # (Отличие от буквальной ``s in (S0, S1)`` из заметок: эта форма
        # сохраняет достижимость зеркальных ветвей ``left_solve``/``right_solve``
        # ниже, т.к. буквальная форма их затеняла бы.)
        is_boundary = (ctx.kind == 'boundary' or ctx.side is not None
                       or ctx.value is not None or nb.char is not None)
        if is_boundary:
            if ctx.value is not None:
                from ..blocks.boundary import boundary_plain_step
                return boundary_plain_step(
                    ctx.system, point,
                    nb.char.point, nb.char['X'],
                    ctx.value, ctx.side)
            from ..blocks.boundary import boundary_ode_step
            return boundary_ode_step(
                ctx.system, point,
                nb.prev.point, nb.prev['X'],
                nb.char.point, nb.char['X'],
                ctx.side)

        # --- зеркало TrapezoidalSolver.solve_center ------------------------
        L, R = nb.left, nb.right
        if s == S0:
            return solver.left_solve(point, L.point, R.point, L['X'], R['X'])
        if s == S1:
            return solver.right_solve(point, L.point, R.point, L['X'], R['X'])
        return solver.center_solve(point, L.point, R.point, L['X'], R['X'])
