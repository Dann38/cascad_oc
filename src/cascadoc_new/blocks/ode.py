"""``ODE`` — динамика ОДУ-связи (M5, РЕАЛИЗОВАНО).

Источник истины: ``RELEASE_v2.md`` §3.3/§4.4, §5.6.6, §6.4.3–6.4.4, §8.1–8.3;
дизайн — ``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §2.

``ODE`` — динамика скалярного ОДУ-связи ``dz/dτ = f(τ, z, x(s0,τ))``; ``state`` —
целевая переменная (обычно ``LinkingVariable`` ``z``, пишущая в ``Z_numeric``).

Флюент-API::

    ODE(z, sys).right_side(f(sys.time(), z, X.at(0.0)[0]))
               .initial(y0(0.0)).add_to(sys)

``X.at(0.0)[0]`` — ССЫЛКА на ``x(s0,τ)`` ТОГО ЖЕ слоя (делает связку неявной,
петля ``x(s0,t)↔z``). Чтение слоя при итерации — непадающее (``peek``) → G4,
без ``depends_on=['hyp']``.

Контракт M4 (R1): ``reads``/``writes``/``residual``/``initial_guess``/``snapshot``/
``contraction_estimate``. ``writes={source_name, z}`` ⇒ ребро ``ODE→HypDiff``;
``reads={X,...}`` ⇒ ребро ``HypDiff→ODE``; вместе — SCC ``{HypDiff, ODE}``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..system.block import DynamicBlock
from ..core.point import Point
from ..core.variable import LinkingVariable
from ..expr import as_expr, eval_expr, Expr
from ..expr.ops import At


class ODE(DynamicBlock):
    """Динамика ОДУ-связи ``dz/dτ = f(τ, z, ...)`` (M5)."""

    def __init__(self, state, system, name: Optional[str] = None,
                 mesh=None, at: Optional[float] = None) -> None:
        link_name, source_name = self._resolve_state(state, system)
        super().__init__(name or f"ODE[{link_name}]", system)
        self.link_name = link_name
        self.source_name = source_name
        self.mesh = mesh
        self._at = at
        self._rhs: Optional[Expr] = None
        self._initial = None
        self._residual: Dict[float, float] = {}
        # Кэш времён слоёв связи (σ=s*): ``_layer_times`` иначе сканировал всю
        # сетку при каждом вызове (``_f``/``_prev_t``/``solve_layer``) → ``O(m³)``.
        self._times_mesh = None
        self._times_cache: Optional[List[float]] = None

    @staticmethod
    def _resolve_state(state, system):
        if isinstance(state, LinkingVariable):
            return state.name, state.source_name
        src_obj = state
        if isinstance(state, str):
            src_obj = system.variables.get(state)
        elif isinstance(state, Expr):
            src_obj = system.variables.get(getattr(state, 'name', None))
        if isinstance(src_obj, LinkingVariable):
            return src_obj.name, src_obj.source_name
        name = getattr(src_obj, 'name', None) or (
            state if isinstance(state, str) else str(state))
        return name, name

    # ------------------------------------------------------------- fluent-API
    def right_side(self, expr):
        """``Expr`` правой части ``dz/dτ = f(τ, z, ...)``."""
        self._rhs = as_expr(expr)
        return self

    def initial(self, value):
        """НУ ``z(T0)``: ``Expr``/число/callable(t) (общий случай, P14)."""
        self._initial = value
        return self

    def at_point(self, s: float):
        """Явно задать пространственную координату связи ``σ = s``."""
        self._at = s
        return self

    def add_to(self, system):
        """``== system.add_dynamics(self)``."""
        system.add_dynamics(self)
        return self

    # -------------------------------------------------------------- служебное
    def _mesh(self):
        return self.mesh if self.mesh is not None else getattr(
            self.system, '_mesh', None)

    def attach_mesh(self, mesh):
        self.mesh = mesh
        return self

    def _s_star(self) -> float:
        if self._at is not None:
            return float(self._at)
        found = []
        if self._rhs is not None:
            stack = [self._rhs]
            while stack:
                n = stack.pop()
                if isinstance(n, At):
                    found.append(n.s_const)
                    stack.append(n.a)
                else:
                    stack.extend(n._children())
        return float(found[0]) if found else 0.0

    def _layer_times(self) -> List[float]:
        mesh = self._mesh()
        if mesh is None:
            return []
        if self._times_cache is not None and self._times_mesh is mesh:
            return self._times_cache
        s = self._s_star()
        self._times_cache = sorted({n.point[1] for n in mesh.nodes_center
                                    if n.point[0] == s})
        self._times_mesh = mesh
        return self._times_cache

    def _pt(self, t: float) -> Point:
        return Point(self._s_star(), t)

    # ------------------------------------------------ M6: hook для селекторов
    def nodes(self, mesh):
        """Узлы слоя ``σ=s*`` — «представляемые» связкой ``z`` (M6).

        Используется ``where=('z','X@S0')``: пересечение с регионом ``S0`` даёт
        узлы левой границы.
        """
        mesh = mesh if mesh is not None else self._mesh()
        if mesh is None:
            return []
        s = self._s_star()
        return [n for n in mesh.all_nodes() if n.point[0] == s]

    def _src(self, t: float):
        var = self.system.variables.get(self.source_name)
        if var is None:
            return None
        v = var.at(self._pt(t))
        if v is None:
            return None
        return float(np.asarray(v, dtype=float).ravel()[0])

    def _store(self, t: float, z: float) -> None:
        self.system.variables[self.source_name].store(self._pt(t), z)

    def _prev_t(self, t: float):
        times = self._layer_times()
        idx = times.index(t) if t in times else -1
        return times[idx - 1] if idx > 0 else None

    def _defaults_at(self, t: float) -> dict:
        if self._rhs is None:
            return {}
        s = self._s_star()
        t_prev = self._prev_t(t)
        out = {}
        for nm in self._rhs.names():
            var = self.system.variables.get(nm)
            if var is None:
                continue
            peek = getattr(var, 'peek', None)
            cur = None
            try:
                cur = peek(Point(s, t)) if peek is not None else var.at(Point(s, t))
            except Exception:
                cur = None
            if cur is None and t_prev is not None:
                try:
                    v = peek(Point(s, t_prev)) if peek is not None \
                        else var.at(Point(s, t_prev))
                except Exception:
                    v = None
                if v is not None:
                    out[nm] = np.asarray(v, dtype=float).reshape(-1)[0] \
                        if np.asarray(v).size == 1 else v
        return out

    def _f(self, t: float) -> float:
        if self._rhs is None:
            return 0.0
        v = eval_expr(self._rhs, self.system, self._pt(t),
                      safe=True, defaults=self._defaults_at(t))
        return float(np.asarray(v, dtype=float).reshape(-1)[0])

    def _initial_at(self, t: float) -> float:
        v = self._initial
        if v is None:
            return 0.0
        if callable(v):
            return float(v(t))
        if isinstance(v, Expr):
            return float(eval_expr(v, self.system, self._pt(t)))
        return float(v)

    # ------------------------------------------------------- Block: времена
    def layer_times(self) -> List[float]:
        return self._layer_times()

    # ------------------------------------------------------------ Block: шаг
    def solve_layer(self, t: float) -> None:
        times = self._layer_times()
        if t not in times:
            return
        idx = times.index(t)
        if idx == 0:
            self._store(t, self._initial_at(t))
            self._residual[t] = 0.0
            return
        t_prev = times[idx - 1]
        dt = t - t_prev
        z_prev = self._src(t_prev)
        f_prev = self._f(t_prev)
        z_cur = self._src(t)
        if z_cur is None:
            z_cur = z_prev
            self._store(t, z_cur)
        f_new = self._f(t)
        z_new = z_prev + 0.5 * dt * (f_new + f_prev)
        self._store(t, z_new)
        f_post = self._f(t)
        self._residual[t] = abs(z_new - z_prev - 0.5 * dt * (f_post + f_prev))

    def solve_newton_layer(self, t: float) -> None:
        """Ньютон-апдейт слоя: решение ``R(z)=0`` при замороженном ``x = X(s0,t)``.

        Диагностический путь ``mode='newton'`` (см. ``System._solve_group``);
        внешняя итерация SCC по-прежнему нужна для согласования с ``HypDiff``.
        """
        times = self._layer_times()
        if t not in times:
            return
        idx = times.index(t)
        if idx == 0:
            self._store(t, self._initial_at(t))
            self._residual[t] = 0.0
            return
        t_prev = times[idx - 1]
        dt = t - t_prev
        z_prev = self._src(t_prev)
        f_prev = self._f(t_prev)

        def R(z):
            self._store(t, z)
            return z - z_prev - 0.5 * dt * (self._f(t) + f_prev)

        z = self._src(t)
        if z is None:
            z = z_prev
        for _ in range(self._local_newton_iters):
            r = R(z)
            if abs(r) < self._tol:
                break
            h = 1e-7 * max(1.0, abs(z))
            dr = (R(z + h) - R(z - h)) / (2.0 * h)
            if dr == 0.0:
                break
            z = z - r / dr
        self._store(t, z)
        self._residual[t] = abs(R(z))

    _local_newton_iters = 40
    _tol = 1e-13

    # -------------------------------------------------- Block: контракт M4/R1
    @property
    def provides(self) -> str:
        return self.source_name

    @property
    def writes(self):
        return frozenset({self.source_name, self.link_name})

    @property
    def reads(self):
        names = set()
        if self._rhs is not None:
            names |= set(self._rhs.names())
        v = self._initial
        if isinstance(v, Expr):
            names |= set(v.names())
        names.discard(self.source_name)
        return frozenset(names)

    def residual(self, t: float) -> Optional[float]:
        return self._residual.get(t)

    def initial_guess(self, t: float) -> None:
        times = self._layer_times()
        if t not in times:
            return
        idx = times.index(t)
        if idx == 0:
            self._store(t, self._initial_at(t))
            return
        if self._src(t) is None:
            z_prev = self._src(times[idx - 1])
            self._store(t, 0.0 if z_prev is None else z_prev)

    def snapshot(self, t: float) -> Dict[str, object]:
        z = self._src(t)
        if z is None:
            return {}
        return {self.link_name: z}

    def contraction_estimate(self, t: float) -> Optional[float]:
        """``q = (dt/2)(|f_z| + |β||f_w|)`` (Теорема 3, R4).

        ``β`` — чувствительность ``x`` к ``z`` (из ``HypDiff``). ``None``, если
        производные недоступны.
        """
        times = self._layer_times()
        if t not in times:
            return None
        idx = times.index(t)
        if idx == 0 or self._rhs is None:
            return None
        dt = t - times[idx - 1]
        s = self._s_star()
        try:
            z0 = self._src(t)
            if z0 is None:
                return None
            h = 1e-7 * max(1.0, abs(z0))
            f0 = self._f(t)
            self._store(t, z0 + h)
            fp = self._f(t)
            self._store(t, z0 - h)
            fm = self._f(t)
            self._store(t, z0)
            fz = (fp - fm) / (2.0 * h)
            beta = 0.0
            hyp = self.system.hyperbolic_dynamics()
            if hyp is not None and hasattr(hyp, 'contraction_estimate'):
                b = hyp.contraction_estimate(t)
                if b is not None:
                    beta = float(b)
            # f_w: чувствительность к x (компонента 0 X на слое t).
            xvar = self.system.variables.get('X')
            fx = 0.0
            if xvar is not None:
                xv = xvar.at(Point(s, t))
                if xv is not None:
                    xv = np.asarray(xv, dtype=float).copy()
                    xp = xv.copy()
                    xm = xv.copy()
                    xp[0] = xv[0] + h
                    xm[0] = xv[0] - h
                    xvar.store(Point(s, t), xp)
                    fxp = self._f(t)
                    xvar.store(Point(s, t), xm)
                    fxm = self._f(t)
                    xvar.store(Point(s, t), xv)
                    fx = (fxp - fxm) / (2.0 * h)
            return 0.5 * dt * (abs(fz) + abs(beta) * abs(fx))
        except Exception:
            return None
