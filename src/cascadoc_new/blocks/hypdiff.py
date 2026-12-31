"""``HypDiff`` — гиперболическая динамика (M5, РЕАЛИЗОВАНО).

Источник истины: ``RELEASE_v2.md`` §3.3/§4.4, §5.6.2/§5.6.6, §6.4.3–6.4.4,
§8.1–8.3; дизайн — ``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §2.

``HypDiff`` — ЕДИНСТВЕННАЯ гиперболическая динамика ``u_τ + C u_σ = B u + F``
(``u = state`` — ``NumericVariable``, ``C`` — матрица скоростей). **``C`` задаётся
ЗДЕСЬ и больше нигде**. Границы/НУ/ОДУ-связь живут ВНУТРИ гип. системы
(``.initial``/``.boundary``), а не отдельными блоками.

Флюент-API::

    (HypDiff(X, [[-c1,0],[0,c2]], sys)
        .right_side([B11*X[0]+B12*X[1]+F1, B21*X[0]+B22*X[1]+F2])
        .initial([x0, y0])
        .boundary(s=0, value=z)               # входящая компонента (роль из C)
        .boundary(s=1, value=N)
        .add_to(sys))                         # == sys.add_dynamics

Шаг узлов идёт ТОЛЬКО через ``DefaultScheme`` (``Block.get_scheme`` →
``System.scheme_for``): трапеции/Crank–Nicolson, побайтово к
``TrapezoidalSolver.center_solve``/``boundary_plain_step``/``boundary_ode_step``
(числа v1 не меняются, §9/§12.2).

КОНТРАКТ M4 (закрытие R1): ``reads``/``writes`` (из ``Expr.names()``),
``residual``/``initial_guess``/``snapshot``/``contraction_estimate``. Благодаря
этому ребро ``HypDiff→ODE`` (``writes={X}`` vs ``ODE.reads={X}``) выводится
автоматически, а петля ``x(s0,t)↔z`` попадает в SCC ``{HypDiff, ODE}``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..system.block import DynamicBlock
from ..core.point import Point
from ..core.variable import NumericVariable
from ..expr import as_expr, eval_expr, Expr
from ..schemes.scheme import Neighbours, SchemeContext


def _diag_lambda(C) -> np.ndarray:
    arr = np.asarray(C, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.diag(arr)


class HypDiff(DynamicBlock):
    """Гиперболическая динамика ``u_τ + C u_σ = B u + F`` (M5)."""

    def __init__(self, state, C, system, name: Optional[str] = None,
                 mesh=None) -> None:
        state_name = as_expr(state).name if isinstance(as_expr(state), Expr) \
            else getattr(state, 'name', str(state))
        super().__init__(name or f"HypDiff[{state_name}]", system)
        self.state_name = state_name
        self.C = C
        self.mesh = mesh
        self._rhs: Optional[List] = None
        self._initial: Optional[List] = None
        # side -> {'value': Expr|None, 'component': int|None, 'ode': ODE|None}
        self._boundaries: Dict[str, dict] = {}
        self._residual: Dict[float, float] = {}
        # Кэш индекса слоёв: ``t -> [(i, j)]`` по ``mesh.order_center``.
        # Без него ``solve_layer``/``_nodes_at`` сканировали всю сетку на каждом
        # слое и итерации (``O(n_center·n_layers·iters)`` → ``O(m³)``); кэш
        # приводит к ``O(n_center)`` за весь прогон. Числа не меняются.
        self._idx_mesh = None
        self._layer_index: Optional[Dict[float, List]] = None
        self._layer_times_cache: Optional[List[float]] = None

    # ------------------------------------------------------------- fluent-API
    def right_side(self, exprs):
        """Список ``Expr`` правой части ``u_τ + C u_σ = B u + F`` (по компоненте)."""
        exprs = list(exprs)
        if len(exprs) != self._dim():
            raise ValueError(
                f"HypDiff.right_side: нужно {self._dim()} выражений (по "
                f"компоненте state {self.state_name!r}), дано {len(exprs)}")
        self._rhs = [as_expr(e) for e in exprs]
        return self

    def initial(self, values):
        """Начальные данные ``u(·, T0)`` по компоненте (Expr/callable/константа)."""
        values = list(values)
        if len(values) != self._dim():
            raise ValueError(
                f"HypDiff.initial: нужно {self._dim()} значений, дано "
                f"{len(values)}")
        self._initial = [as_expr(v) for v in values]
        return self

    def boundary(self, s, value=None, component=None, ode=None, side=None):
        """Граничное условие на ``s`` (``0``→S0, ``1``→S1).

        ``value`` — ``Expr``/константа/связывающая (``LinkingVariable``);
        ``component`` — override роли входящей компоненты (иначе — из знаков
        ``C``, Q1b §5.6.6); ``ode=ODE(...)`` — граница как ОДУ-связь: вложенный
        ``ODE`` (форма ``CoupledBoundaryBlock``, §2.5 дизайна) регистрируется и
        интегрирует свою связку ``dz/dτ=f`` в SCC-группе, а ГУ на этой стороне
        берёт значение его состояния (``y(S0,τ)=z``); поэтому при ``ode`` и
        ``value is None`` значение подставляется из ссылки ОДУ.
        """
        sd = side or self._side_of(s)
        if ode is not None and value is None:
            link = getattr(ode, 'link_name', None) or getattr(
                getattr(ode, 'state', None), 'name', None)
            if link is not None:
                value = link
        if component is not None and int(component) != self._incoming_component_of(
                sd):
            raise NotImplementedError(
                f"HypDiff.boundary(component={component}) на стороне {sd!r}: "
                f"override роли входящей компоненты вне диагонального случая "
                f"(λ-входящая = {self._incoming_component_of(sd)}) — M6 "
                f"(недиагональная C, инварианты w=R⁻¹u), §5.6.6 Q1b.")
        self._boundaries[sd] = {'value': (as_expr(value) if value is not None
                                          else None),
                                'component': component, 'ode': ode, 's': s}
        return self

    def add_to(self, system):
        """Зарегистрировать в системе: ``== system.add_dynamics(self)``."""
        system.add_dynamics(self)
        for b in self._boundaries.values():
            if b.get('ode') is not None:
                b['ode'].add_to(system)
        return self

    # -------------------------------------------------------------- служебное
    def _dim(self) -> int:
        try:
            return int(self.system.dim(self.state_name))
        except Exception:
            arr = np.asarray(self.C, dtype=float)
            return arr.shape[0] if arr.ndim == 2 else 1

    def _mesh(self):
        return self.mesh if self.mesh is not None else getattr(
            self.system, '_mesh', None)

    def attach_mesh(self, mesh):
        self.mesh = mesh
        return self

    def _side_of(self, s) -> str:
        try:
            S0 = float(self.system.variables['S0'].at(Point(0.0, 0.0)))
            S1 = float(self.system.variables['S1'].at(Point(0.0, 0.0)))
        except Exception:
            S0, S1 = 0.0, 1.0
        if float(s) == S0:
            return 'left'
        if float(s) == S1:
            return 'right'
        return 'left' if float(s) <= 0.5 * (S0 + S1) else 'right'

    def _incoming_component_of(self, side: str) -> int:
        """Роль входящей компоненты ТОЛЬКО из знаков ``λ(C)`` (Q1b, Утв.2).

        На ``s=S0`` входит компонента с ``λ>0``, на ``s=S1`` — с ``λ<0``.
        """
        lam = _diag_lambda(self.C)
        return int(np.argmax(lam) if side == 'left' else np.argmin(lam))

    def _incoming_component(self, side: str) -> int:
        """Входящая компонента с учётом явного ``component=`` (override Q1b)."""
        b = self._boundaries.get(side)
        if b is not None and b.get('component') is not None:
            return int(b['component'])
        return self._incoming_component_of(side)

    def _ensure_index(self) -> Dict[float, List]:
        """Построить (однократно) индекс ``t -> [(i, j)]`` по центральным узлам.

        Кэшируется по объекту сетки: при смене ``mesh`` индекс перестраивается.
        """
        mesh = self._mesh()
        if mesh is None:
            return {}
        if self._layer_index is not None and self._idx_mesh is mesh:
            return self._layer_index
        index: Dict[float, List] = {}
        for (i, j) in mesh.order_center:
            t = mesh.center[(i, j)].point[1]
            index.setdefault(t, []).append((i, j))
        self._idx_mesh = mesh
        self._layer_index = index
        self._layer_times_cache = sorted(index.keys())
        return index

    def _layer_times(self) -> List[float]:
        self._ensure_index()
        return self._layer_times_cache or []

    def _nodes_at(self, t: float):
        return self._ensure_index().get(t, [])

    # ------------------------------------------------ M6: hook для селекторов
    def nodes(self, mesh):
        """``HypDiff`` владеет всей сеткой (M6); его ``applies`` сузит до
        внутренности при выборе схемы. Используется ``where='X'``."""
        mesh = mesh if mesh is not None else self._mesh()
        if mesh is None:
            return []
        return mesh.all_nodes()


    def _prev_t(self, t: float):
        times = self._layer_times()
        idx = times.index(t) if t in times else -1
        return times[idx - 1] if idx > 0 else None

    def _initial_at(self, point: Point) -> np.ndarray:
        if self._initial is None:
            return np.zeros(self._dim())
        vals = [eval_expr(e, self.system, point) for e in self._initial]
        return np.asarray(vals, dtype=float)

    def _prev_defaults(self, names, s: float, t_prev) -> dict:
        if t_prev is None:
            return {}
        out = {}
        for nm in names:
            var = self.system.variables.get(nm)
            if var is None:
                continue
            peek = getattr(var, 'peek', None)
            try:
                v = peek(Point(s, t_prev)) if peek is not None \
                    else var.at(Point(s, t_prev))
            except Exception:
                v = None
            if v is not None:
                out[nm] = v
        return out

    # ------------------------------------------------------- Block: времена
    def layer_times(self) -> List[float]:
        return self._layer_times()

    # ------------------------------------------------------------ Block: шаг
    def solve_layer(self, t: float) -> None:
        mesh = self._mesh()
        if mesh is None:
            return
        dim = self._dim()
        old = {}
        for (i, j) in self._nodes_at(t):
            node = mesh.center[(i, j)]
            old[(i, j)] = self._as_vec(node['X'], dim)
            self._solve_node(mesh, i, j, node, t)
        new = {}
        for (i, j) in self._nodes_at(t):
            node = mesh.center[(i, j)]
            new[(i, j)] = self._as_vec(node['X'], dim)
        self._residual[t] = max(
            (float(np.max(np.abs(new[k] - old[k]))) for k in new), default=0.0)

    def _solve_node(self, mesh, i, j, node, t) -> None:
        point = node.point
        s = point[0]
        if t == mesh.T0:
            node['X'] = self._initial_at(point)
            return
        if s == mesh.S0:
            self._solve_boundary(mesh, i, j, node, 'left')
            return
        if s == mesh.S1:
            self._solve_boundary(mesh, i, j, node, 'right')
            return
        ctx = SchemeContext(
            system=self.system, node=node, point=point,
            neighbours=Neighbours(left=mesh.get_center_node_left(i, j),
                                  right=mesh.get_center_node_right(i, j)),
            mesh=mesh, kind='center', owner=self)
        sch = self.get_scheme(node, mesh)
        # M6b: данные для нитевого драйвера семейств — ТОЛЬКО при флаге
        # ``family_data`` (у ``DefaultScheme``/``BoundaryStep`` его нет ⇒ ctx
        # бит-в-бит как сегодня; числа v1 не плывут, math/13 §13.6/§13.8 п.6).
        if getattr(sch, 'family_data', False):
            ctx.tau = float(t)
            ctx.rhs_field = self._make_rhs_field()
            ctx.rhs = (lambda tau, u, _s=float(s):
                       self._rhs_at(float(_s), float(tau), u))
        node['X'] = sch.step(ctx)

    def _solve_boundary(self, mesh, i, j, node, side) -> None:
        point = node.point
        b = self._boundaries.get(side)
        if side == 'left':
            char = mesh.get_center_node_right(i, j)
        else:
            char = mesh.get_center_node_left(i, j)

        # M5 (§2.5): граница как ОДУ-связь регистрируется как отдельный
        # ``ODE``-блок (``add_to``), который интегрирует ``dz/dτ=f`` в SCC-группе;
        # ГУ на этой стороне берёт значение его состояния (``y(S0,τ)=z``), т.е.
        # тот же «плоский» шаг ``boundary_plain_step``, что и для ``value``.
        # (Legacy G-форма ``boundary_ode_step`` остаётся в ``ODEBlock`` и
        # ``DefaultScheme`` и в M5 через ``HypDiff`` не дублируется.)
        value = None
        if b is not None and b.get('value') is not None:
            value = self._eval_value(b['value'], point)
        if value is None:
            # Нет заданного ГУ: компонента берётся по приходящей характеристике
            # (value=0 — «свободный» шаг, как ``boundary_plain_step(value=0)``).
            value = 0.0
        ctx = SchemeContext(
            system=self.system, node=node, point=point,
            neighbours=Neighbours(char=char),
            mesh=mesh, kind='boundary', side=side, value=float(value),
            owner=self)
        node['X'] = self.get_scheme(node, mesh).step(ctx)


    # ------------------------------------------------------------------ M6b
    def _rhs_at(self, sigma: float, tau: float, u) -> np.ndarray:
        """Правая часть ``g(σ,τ,u)``: ``_rhs``-Expr при ВРЕМЕННО связанном ``X:=u``.

        Единственная точка сведения: ``eval_expr`` читает ``X`` из хранилища
        ``NumericVariable``, поэтому состояние временно записывается в пробную
        точку ``(σ,τ)`` и ГАРАНТИРОВАННО восстанавливается (``try/finally``):
        зонды стадий (``τ`` вне слоёв) не оставляют ключей и не портят
        ``initial_guess``/``snapshot``/невязку (``math/13`` §13.8 п.6).
        """
        Xvar = self.system.variables[self.state_name]
        probe = Point(float(sigma), float(tau))
        key = NumericVariable._key(probe)
        missing = object()
        old = Xvar._data.get(key, missing)
        Xvar.store(probe, np.asarray(u, dtype=float))
        try:
            return np.array([eval_expr(e, self.system, probe)
                             for e in self._rhs], dtype=float)
        finally:
            if old is missing:
                Xvar._data.pop(key, None)
            else:
                Xvar._data[key] = old

    def _make_rhs_field(self):
        """Замыкание ``G(σ,τ,u) -> ndarray`` для нитевого драйвера семейств.

        ``Xvar``/``exprs`` захватываются один раз (горячий путь: десятки
        вызовов на узел при итеративном согласовании слоя).
        """
        Xvar = self.system.variables[self.state_name]
        exprs = self._rhs
        system = self.system
        missing = object()

        def G(sigma, tau, u):
            probe = Point(float(sigma), float(tau))
            key = NumericVariable._key(probe)
            old = Xvar._data.get(key, missing)
            Xvar._data[key] = np.asarray(u, dtype=float)
            try:
                return np.array([eval_expr(e, system, probe) for e in exprs],
                                dtype=float)
            finally:
                if old is missing:
                    Xvar._data.pop(key, None)
                else:
                    Xvar._data[key] = old
        return G

    def _eval_value(self, ex: Expr, point: Point):
        """Вычислить граничное значение; связывающие читаются непадающе (G4)."""
        t_prev = self._prev_t(point[1])
        defaults = self._prev_defaults(ex.names(), point[0], t_prev)
        val = eval_expr(ex, self.system, point, safe=True, defaults=defaults)
        if val is None:
            return None
        arr = np.asarray(val, dtype=float)
        return float(arr.reshape(-1)[0])

    @staticmethod
    def _as_vec(v, dim: int) -> np.ndarray:
        if v is None:
            return np.zeros(dim)
        return np.asarray(v, dtype=float).reshape(-1)[:dim]

    # -------------------------------------------------- Block: контракт M4/R1
    @property
    def provides(self) -> str:
        return self.state_name

    @property
    def writes(self):
        return frozenset({self.state_name})

    @property
    def reads(self):
        names = set()
        for e in (self._rhs or []):
            names |= set(e.names())
        for e in (self._initial or []):
            names |= set(e.names())
        for b in self._boundaries.values():
            if b.get('value') is not None:
                names |= set(b['value'].names())
            if b.get('ode') is not None:
                names |= set(getattr(b['ode'], 'reads', ()) or ())
        names.discard(self.state_name)
        return frozenset(names)

    def residual(self, t: float) -> Optional[float]:
        return self._residual.get(t)

    def initial_guess(self, t: float) -> None:
        mesh = self._mesh()
        if mesh is None:
            return
        dim = self._dim()
        t_prev = self._prev_t(t)
        for (i, j) in self._nodes_at(t):
            node = mesh.center[(i, j)]
            if t == mesh.T0:
                node['X'] = self._initial_at(node.point)
                continue
            start = None
            if t_prev is not None:
                try:
                    start = self.system.variables[self.state_name].at(
                        Point(node.point[0], t_prev))
                except Exception:
                    start = None
            node['X'] = self._as_vec(start, dim)

    def snapshot(self, t: float) -> Dict[str, object]:
        mesh = self._mesh()
        if mesh is None:
            return {}
        dim = self._dim()
        vals = [self._as_vec(mesh.center[(i, j)]['X'], dim)
                for (i, j) in self._nodes_at(t)]
        if not vals:
            return {}
        return {self.state_name: np.asarray(vals, dtype=float)}

    def contraction_estimate(self, t: float) -> Optional[float]:
        """Вклад ``|β| = |q_k|`` (чувствительность ``x_k`` к ``z_k`` через ``B12``).

        ``β = (d1T/2)·B12 / (1 − (d1T/2)·B11)`` (§5.6.6.2). Диагностический хук
        R4; ``None``, если коэффициенты недоступны.
        """
        mesh = self._mesh()
        if mesh is None:
            return None
        b = self._boundaries.get('left')
        if b is None or b.get('value') is None:
            return None
        try:
            point = Point(mesh.S0, t)
            B11 = float(self.system.variables['B11'].at(point))
            B12 = float(self.system.variables['B12'].at(point))
            a = 1.0 - mesh.d1T / 2.0 * B11
            if abs(a) < 1e-14:
                return None
            return abs(mesh.d1T / 2.0 * B12 / a)
        except Exception:
            return None
