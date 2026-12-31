"""Семейства одношаговых схем по нити (RELEASE_v2 §5.4, §5.6.4).

ОДНА нить (характеристика): ``u' = g(τ, u)``, шаг ``h = τ(n) - τ(n^-_f)``;
одношаговое обновление ``u_{n+1} = Ψ_h(u_n)`` (§5.6.4.1). Конкретные формулы
(§5.6.4.2):

  * ``ExplicitEuler``: ``u_{n+1} = u_n + h·g_n``                              (p=1);
  * ``ImplicitEuler``: ``u_{n+1} = u_n + h·g_{n+1}``                          (p=1, A-, L-устойчив);
  * ``RK2`` (средней точки): ``u_{n+1} = u_n + h·g(τ_n+h/2, u_n+(h/2)·g_n)``  (p=2);
  * ``RK4`` (классическая 4-стадийная)                                        (p=4).

Применимость — ``Mid_f`` («середина характеристики», §5.6.4.3); НЕ по умолчанию
(default остаётся ``DefaultScheme``/трапеции). Смена схемы не меняет постановку
(Утв.1 §5.6.4.4): все схемы — согласованные дискретизации одной задачи ``P``.

Правая часть ``g`` и предшественник ``u_n`` берутся из ``SchemeContext``:
``ctx.rhs`` (``g(τ,u) -> ndarray``) и ``ctx.y_prev``; если не заданы —
достаются из соседей-узлов стенсила и системы (зацепка M5). ``ctx.dt`` — шаг
``h``; при отсутствии — разность слоёв ``ctx.point[1] - prev_point[1]``.

--------------------------------------------------------------------------
M6b: НИТЕВОЙ (КОМБИНИРОВАННЫЙ) ДРАЙВЕР УЗЛА 2×2
--------------------------------------------------------------------------
Источник истины — авторитетная проверка математика
``math/13_v2_families_na_thread.md`` (НЕ дизайн ``m6b-family-wiring-design``:
его §2.1 «стадийные значения ЧУЖОЙ нити» ОПРОВЕРГНУТ — ``q=1`` ⇒ порядок 1).

Для системы ``u_τ + C u_σ = B u + F``, ``C = diag(−c1, +c2)``, инварианты
``w = (x, y)``; две нити (§13.1):

    нить x (λ=−c1, нога right=(i+1,j), шаг h_x=d1T):  dx/dτ = B11·x + B12·y + F1;
    нить y (λ=+c2, нога left =(i,j−1), шаг h_y=d2T):  dy/dτ = B21·x + B22·y + F2.

ПРАВИЛА СВЯЗИ (``math/13`` §13.2/§13.8; обязательны):

  1. связь «другого» поля берётся ВДОЛЬ СВОЕЙ характеристики: для x-уравнения
     поле ``y`` сэмплируется вдоль ``γ_x`` ЛИНЕЙНОЙ реконструкцией по концам
     ``(n^-_x, n)`` — НЕ стадийное значение чужой нити ``Y^l`` и НЕ заморозка;
     симметрично ``x`` вдоль ``γ_y`` для y-уравнения;
  2. коэффициенты ``B(σ,τ), F(σ,τ)`` вычисляются в СТАДИЙНОЙ точке
     ``σ_x(τ^k) = σ_n + (1−c_k)·dS`` (нить x), ``σ_y(τ^k) = σ_n − (1−c_k)·dS``
     (нить y), а НЕ в ``σ_n`` (заморозка — дефект ``O(h)`` ⇒ порядок 1);
  3. ПОРЯДОК ``= min(p, q)``, ``q=2`` для линейной реконструкции ⇒ при
     линейной связи порядок семейства ≤ 2 (``coupled_order`` / ``order_cap``);
     для ``p>2`` нужен dense output — не реализован;
  4. ``c1≠c2`` (``h_x≠h_y``) порядок НЕ рвёт — ограничивать по ``c1=c2`` нельзя.

Трапеции (2-стадийная Лобатто ``c=(0,1)``, ``a=[[0,0],[1/2,1/2]]``,
``b=(1/2,1/2)``) — ``TrapezoidFamily``: нитевой драйвер с этой таблицей
воспроизводит ``TrapezoidalSolver.center_solve`` с точностью до машинной
(тест Q4). ``ImplicitEuler`` — связанный обратный Эйлер ``A=I−diag(h_x,h_y)·J``,
``r=u1−u0−diag(h_x,h_y)·g`` (тоже нитевая связь: стадия ``c=1`` = узел).

Однонитевой путь ``thread='x'|'y'`` и standalone-интегрирование ОДУ
(``test_schemes.TestFamiliesOrder``) сохраняют прежнюю скалярную семантику
(``ctx.rhs(τ,u)``): драйвер включается ТОЛЬКО когда заполнен ``ctx.rhs_field``
и есть ОБЕ ноги (``neighbours.left/right``). Это не меняет числа
``DefaultScheme`` (у него нет ``family_data``).

Известное ограничение (R7): скалярный путь кастует состояние к ``dtype=float``.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .scheme import Scheme, SchemeContext
from .predicates import mid as _mid


# ---------------------------------------------------------------------------
# Таблицы Бутчера (a, b, c) семейств (RELEASE_v2 §5.6.4.2; math/13 §13.4)
# ---------------------------------------------------------------------------
# ``tau``-узлы: ``τ^k = τ_n − (1−c_k)·h`` (c=0 → нога, c=1 → текущий узел).
_TAB_EXPLICIT_EULER = (np.array([[0.0]]), np.array([1.0]), np.array([0.0]))
_TAB_IMPLICIT_EULER = (np.array([[1.0]]), np.array([1.0]), np.array([1.0]))
_TAB_RK2 = (np.array([[0.0, 0.0], [0.5, 0.0]]),
            np.array([0.0, 1.0]), np.array([0.0, 0.5]))
_TAB_RK4 = (np.array([[0.0, 0.0, 0.0, 0.0],
                      [0.5, 0.0, 0.0, 0.0],
                      [0.0, 0.5, 0.0, 0.0],
                      [0.0, 0.0, 1.0, 0.0]]),
            np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0]),
            np.array([0.0, 0.5, 0.5, 1.0]))
# Трапеции = 2-стадийная Лобатто (краевая коллокация c=(0,1), p=2).
_TAB_TRAPEZOID = (np.array([[0.0, 0.0], [0.5, 0.5]]),
                  np.array([0.5, 0.5]), np.array([0.0, 1.0]))


# ---------------------------------------------------------------------------
# Общие помощники Φ_S (разрешение h / u_n / g из контекста) — скалярный путь
# ---------------------------------------------------------------------------
# Привязка нити семейства (R2, §5.6.3.2): предшественник ``n^-_f`` берётся по
# СВОЕЙ нити, а не «первый непустой». Соответствие полей ``Neighbours``:
#   нить ``x`` (λ=−c1, j=const) → ``right`` (предшественник ``(i+1,j)``);
#   нить ``y`` (λ=+c2, i=const) → ``left``  (предшественник ``(i,j−1)``);
#   псевдонимы: ``r``↔``x``, ``l``↔``y``.
_X_THREAD = ('x', 'r')
_Y_THREAD = ('y', 'l')


def _prev_node(ctx: SchemeContext, family: Optional[str] = None):
    """Предшественник ``u_n`` по нити ``family`` (пер-семейный стенсил, R2).

    ``family=None`` — семейство-агностический выбор (обратная совместимость:
    ``left`` → ``right`` → ``prev`` → ``ctx.prev_node``). При заданной нити
    приоритет отдаётся предшественнику именно этой нити; остальные — резерв.
    """
    nb = ctx.neighbours
    if family in _X_THREAD:
        order = (nb.right, nb.left, nb.prev, ctx.prev_node)
    elif family in _Y_THREAD:
        order = (nb.left, nb.right, nb.prev, ctx.prev_node)
    else:
        order = (nb.left, nb.right, nb.prev, ctx.prev_node)
    for cand in order:
        if cand is not None:
            return cand
    return None


def _resolve_h(ctx: SchemeContext, family: Optional[str] = None) -> float:
    if ctx.dt is not None:
        return float(ctx.dt)
    prev = _prev_node(ctx, family)
    if prev is not None and ctx.point is not None:
        return float(ctx.point[1] - prev.point[1])
    raise ValueError("не удалось определить шаг h (ctx.dt пуст и нет соседа)")


def _resolve_u0(ctx: SchemeContext, family: Optional[str] = None) -> np.ndarray:
    if ctx.y_prev is not None:
        return np.asarray(ctx.y_prev, dtype=float)
    prev = _prev_node(ctx, family)
    if prev is not None:
        try:
            val = prev['X']
        except Exception:
            val = None
        if val is not None:
            return np.asarray(val, dtype=float)
    raise ValueError("не удалось определить u_n (ctx.y_prev пуст и нет соседа)")


def _resolve_rhs(ctx: SchemeContext):
    if ctx.rhs is not None:
        return ctx.rhs
    raise NotImplementedError(
        "правая часть g(τ,u) не задана в SchemeContext.rhs "
        "(тейл-путь семейства: нужен либо ctx.rhs, либо ctx.rhs_field+ноги)")


def _tau(ctx: SchemeContext, h: float):
    """Вернуть ``(τ_{n+1}, τ_n)``."""
    if ctx.tau is not None:
        tau = float(ctx.tau)
    elif ctx.point is not None:
        tau = float(ctx.point[1])
    else:
        tau = 0.0
    return tau, tau - h


# ---------------------------------------------------------------------------
# M6b: нитевой (комбинированный) драйвер 2×2 — «связь вдоль своей нити»
# ---------------------------------------------------------------------------
def _coupled_residual(ctx: SchemeContext, a: np.ndarray, b: np.ndarray,
                      c: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Невязка ``r(U)`` нитевого драйвера в точке ``U=(x_n, y_n)`` (math/13).

    Стадии обеих нитей одной таблицы ``(a,b,c)`` (partitioned RK):
    ``X^k``/``Y^k`` — значения своей нити; связь ``Ŷ^k``/``X̂^k`` — ЛИНЕЙНАЯ
    реконструкция ДРУГОГО поля вдоль СВОЕЙ характеристики по концам
    ``(нога, текущий узел)``: ``Ŷ^k = y(нога_x) + c_k·(y_n − y(нога_x))``.
    Коэффициенты ``B/F`` — в стадийной точке ``σ_x(τ^k)=σ_n+(1−c_k)dS`` (нить x).
    Для «жёстко-точных» таблиц (трапеции, обратный Эйлер) последняя стадия
    (``a_{kk}≠0``) ОТОЖДЕСТВЛЯЕТСЯ с текущим узлом (``X^k=x_n``).
    """
    nb = ctx.neighbours
    right, left = nb.right, nb.left
    R = np.asarray(right['X'], dtype=float)
    L = np.asarray(left['X'], dtype=float)
    sn = float(ctx.point[0])
    tn = float(ctx.tau if ctx.tau is not None else ctx.point[1])
    txf, tyf = float(right.point[1]), float(left.point[1])
    hx, hy = tn - txf, tn - tyf
    sxf, syf = float(right.point[0]), float(left.point[0])
    G = ctx.rhs_field
    s = int(c.shape[0])
    xn, yn = float(U[0]), float(U[1])
    gx = np.zeros(s)
    gy = np.zeros(s)
    for k in range(s):
        # связь вдоль СВОЕЙ характеристики: линейная реконструкция (нога → узел)
        y_hat = R[1] + c[k] * (yn - R[1])
        x_hat = L[0] + c[k] * (xn - L[0])
        if a[k, k] != 0.0:
            # неявная (жёстко-точная) стадия = текущий узел
            Xk, Yk = xn, yn
        else:
            acc = 0.0
            for l in range(k):
                acc += a[k, l] * gx[l]
            Xk = R[0] + hx * acc
            acc = 0.0
            for l in range(k):
                acc += a[k, l] * gy[l]
            Yk = L[1] + hy * acc
        # стадийные σ/τ: σ_γ(τ^k) = σ_n + (1−c_k)(σ_нога − σ_n); τ^k = τ_n−(1−c_k)h
        sxk = sn + (1.0 - c[k]) * (sxf - sn)
        syk = sn + (1.0 - c[k]) * (syf - sn)
        txk = tn - (1.0 - c[k]) * hx
        tyk = tn - (1.0 - c[k]) * hy
        gx[k] = G(sxk, txk, np.array([Xk, y_hat]))[0]
        gy[k] = G(syk, tyk, np.array([x_hat, Yk]))[1]
    rx = xn - (R[0] + hx * float(np.dot(b, gx)))
    ry = yn - (L[1] + hy * float(np.dot(b, gy)))
    return np.array([rx, ry], dtype=float)


def coupled_step(ctx: SchemeContext, a, b, c, tol: float = 1e-13,
                 max_iter: int = 50, eps: float = 1e-7) -> np.ndarray:
    """Нитевой драйвер узла: решить невязку ``r(U)=0``.

    Для линейной (по состоянию) правой части ``B(σ,τ)u+F(σ,τ)`` — а это ровно
    структура ``HypDiff`` — ``r(U)`` АФФИННА по ``U``; точное решение берётся
    единичной (точной для аффинной функции) 3-точечной экстракцией за 3
    вычисления невязки, что даёт машинную точность совпадения с
    ``TrapezoidalSolver.center_solve`` (тест Q4). Для НЕлинейной правой части
    добавлено Ньютоновское уточнение с численным ``J`` 2×2
    (``A=I−diag(h_x,h_y)·J``, ``r=u1−u0−diag(h_x,h_y)·g`` — ``math/13`` §13.5).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    R = np.asarray(ctx.neighbours.right['X'], dtype=float)
    L = np.asarray(ctx.neighbours.left['X'], dtype=float)

    def res(u):
        return _coupled_residual(ctx, a, b, c, u)

    # --- аффинная точка старта: r(U) = r0 + C·U (точно для линейной системы) --
    r0 = res(np.zeros(2))
    C = np.column_stack((res(np.array([1.0, 0.0])) - r0,
                         res(np.array([0.0, 1.0])) - r0))
    try:
        U = np.linalg.solve(C, -r0)
    except np.linalg.LinAlgError:
        U = np.array([R[0], L[1]], dtype=float)      # предиктор: ноги

    # --- Ньютоновское уточнение (no-op для аффинной системы) -----------------
    r = res(U)
    for _ in range(int(max_iter)):
        if np.linalg.norm(r) <= tol:
            break
        J = np.zeros((2, 2))
        for j in range(2):
            du = np.zeros(2)
            du[j] = eps
            J[:, j] = (res(U + du) - res(U - du)) / (2.0 * eps)
        try:
            delta = np.linalg.solve(J, r)
        except np.linalg.LinAlgError:
            break
        U = U - delta
        r = res(U)
    return np.asarray(U, dtype=float)


# ---------------------------------------------------------------------------
# База: одношаговое семейство с предикатом Mid_f
# ---------------------------------------------------------------------------
class _OneStepScheme(Scheme):
    """Общая часть одношаговых схем: Π_S = ``Mid_f``, разрешение контекста.

    ``thread`` — нить семейства (``'x'``/``'r'`` или ``'y'``/``'l'``) либо
    ``None`` (семейство-агностически). Привязывает и предикат ``Mid_f``, и
    взятие предшественника ``n^-_f`` к одной нити (R1/R2). По умолчанию
    ``None`` — поведение совпадает с прежним (обе нити/первый непустой сосед).
    """

    family = 'runge_kutta'
    priority = 10   # > default (0): при регистрации вместе с default побеждает
    n_extra = None  # для repr-стабильности (не используется)

    # M6b: маркер «семейство умеет нитевой драйвер» — гейт в ``HypDiff._solve_node``
    # (у ``DefaultScheme``/``BoundaryStep`` флага НЕТ ⇒ их ctx не меняется).
    family_data = True
    # M6b: ПОТОЛОК порядка при нитевой линейной реконструкции связи
    # (math/13 Теорема 13.2: порядок = min(p, q), q=2). ``order`` остаётся
    # номинальным порядком метода по нити (используется standalone-интегрированием
    # ОДУ); ``coupled_order`` = min(order, 2) — реализуемый порядок на PDE.
    coupled_order_cap = 2

    def __init__(self, thread: Optional[str] = None) -> None:
        super().__init__()
        self.thread = thread

    @property
    def coupled_order(self) -> int:
        """Реализуемый порядок на гиперболической системе: ``min(order, 2)``."""
        return min(int(self.order), int(self.coupled_order_cap))

    def applies(self, node, mesh) -> bool:
        return _mid(node, mesh, family=self.thread)

    # -- таблица Бутчера (a, b, c) -------------------------------------------
    def _tableau(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    # -- разрешение данных скалярного шага ------------------------------------
    def _data(self, ctx: SchemeContext):
        h = _resolve_h(ctx, self.thread)
        u0 = _resolve_u0(ctx, self.thread)
        g = _resolve_rhs(ctx)
        tau, tau_prev = _tau(ctx, h)
        return h, u0, g, tau, tau_prev

    # -- Φ_S: нитевой драйвер (если есть все данные), иначе скалярный --------
    def step(self, ctx: SchemeContext) -> np.ndarray:
        nb = ctx.neighbours
        if (self.thread is None
                and getattr(ctx, 'rhs_field', None) is not None
                and nb.left is not None and nb.right is not None):
            a, b, c = self._tableau()
            return coupled_step(ctx, a, b, c)
        return self._scalar_step(ctx)

    def _scalar_step(self, ctx: SchemeContext) -> np.ndarray:
        raise NotImplementedError


class ExplicitEuler(_OneStepScheme):
    """Явный Эйлер: ``u_{n+1} = u_n + h·g(τ_n, u_n)`` (p=1, условно устойчив)."""

    id = 'explicit_euler'
    name = 'Явный Эйлер'
    family = 'euler'
    order = 1
    stable = False

    def _tableau(self):
        return _TAB_EXPLICIT_EULER

    def _scalar_step(self, ctx: SchemeContext) -> np.ndarray:
        h, u0, g, _tau_n1, tau_prev = self._data(ctx)
        return u0 + h * np.asarray(g(tau_prev, u0), dtype=float)


class ImplicitEuler(_OneStepScheme):
    """Неявный Эйлер: ``u_{n+1} = u_n + h·g(τ_{n+1}, u_{n+1})`` (p=1, A-,L-уст.).

    Невязка ``F(u)=u-u_n-h·g(τ,u)=0`` решается Ньютоном с численным
    якобианом (при вырождении — простая итерация/предиктор).
    """

    id = 'implicit_euler'
    name = 'Неявный Эйлер'
    family = 'euler'
    order = 1
    stable = True

    def __init__(self, tol: float = 1e-13, max_iter: int = 50,
                 eps: float = 1e-7, thread: Optional[str] = None) -> None:
        super().__init__(thread=thread)
        self.tol = tol
        self.max_iter = max_iter
        self.eps = eps

    def _tableau(self):
        return _TAB_IMPLICIT_EULER

    def _scalar_step(self, ctx: SchemeContext) -> np.ndarray:
        h, u0, g, tau, _tau_prev = self._data(ctx)
        h = float(h)
        k1 = np.asarray(g(tau, u0), dtype=float)
        u1 = np.asarray(u0 + h * k1, dtype=float)   # предиктор (явный Эйлер)
        n = u1.shape[0] if u1.ndim else 1

        for _ in range(self.max_iter):
            r = u1 - u0 - h * np.asarray(g(tau, u1), dtype=float)
            if np.linalg.norm(r) <= self.tol:
                break
            # численный якобиан dg/du
            J = np.zeros((n, n), dtype=float)
            base = np.asarray(g(tau, u1), dtype=float)
            for j in range(n):
                up = np.array(u1, dtype=float, copy=True)
                up[j] += self.eps
                J[:, j] = (np.asarray(g(tau, up), dtype=float) - base) / self.eps
            A = np.eye(n) - h * J
            try:
                du = np.linalg.solve(A, r)
            except np.linalg.LinAlgError:
                break  # сингулярно → оставляем предиктор
            u1 = u1 - du
        return np.asarray(u1, dtype=float)


class RK2(_OneStepScheme):
    """RK2 (метод средней точки): явная, p=2 (§5.6.4.2).

    ``k1=g(τ_n,u_n)``; ``u_{n+1}=u_n+h·g(τ_n+h/2, u_n+(h/2)k1)``.
    """

    id = 'rk2'
    name = 'RK2 (средней точки)'
    family = 'runge_kutta'
    order = 2
    stable = False

    def _tableau(self):
        return _TAB_RK2

    def _scalar_step(self, ctx: SchemeContext) -> np.ndarray:
        h, u0, g, _tau_n1, tau_prev = self._data(ctx)
        k1 = np.asarray(g(tau_prev, u0), dtype=float)
        mid = u0 + (h / 2.0) * k1
        k2 = np.asarray(g(tau_prev + h / 2.0, mid), dtype=float)
        return u0 + h * k2


class RK4(_OneStepScheme):
    """RK4 (классическая 4-стадийная): явная, p=4 (§5.6.4.2).

    На гиперболической системе с нитевой линейной связью реализуемый порядок
    ограничен ``coupled_order = min(4, 2) = 2`` (нужен dense output для p>2,
    ``math/13`` §13.8 п.2).
    """

    id = 'rk4'
    name = 'RK4'
    family = 'runge_kutta'
    order = 4
    stable = False

    def _tableau(self):
        return _TAB_RK4

    def _scalar_step(self, ctx: SchemeContext) -> np.ndarray:
        h, u0, g, _tau_n1, tau_prev = self._data(ctx)
        k1 = np.asarray(g(tau_prev, u0), dtype=float)
        k2 = np.asarray(g(tau_prev + h / 2.0, u0 + (h / 2.0) * k1), dtype=float)
        k3 = np.asarray(g(tau_prev + h / 2.0, u0 + (h / 2.0) * k2), dtype=float)
        k4 = np.asarray(g(tau_prev + h, u0 + h * k3), dtype=float)
        return u0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class TrapezoidFamily(_OneStepScheme):
    """Трапеции как нитевое семейство (2-стадийная Лобатто, c=(0,1), p=2).

    Предназначено для ПРОВЕРКИ (тест Q4 ``math/13`` §13.4): нитевой драйвер с
    этой таблицей и линейной связью вдоль своей характеристики воспроизводит
    ``TrapezoidalSolver.center_solve`` с точностью до машинной. Не является
    схемой по умолчанию (эта роль — ``DefaultScheme``, route-адаптер).
    """

    id = 'family_trapezoid'
    name = 'Трапеции (нитевой драйвер)'
    family = 'trapezoid'
    order = 2
    stable = True

    def _tableau(self):
        return _TAB_TRAPEZOID

    def _scalar_step(self, ctx: SchemeContext) -> np.ndarray:
        raise NotImplementedError(
            "TrapezoidFamily определена только для нитевого драйвера "
            "(нужны ctx.rhs_field и обе ноги neighbours.left/right)")


__all__ = ['ExplicitEuler', 'ImplicitEuler', 'RK2', 'RK4', 'TrapezoidFamily']
