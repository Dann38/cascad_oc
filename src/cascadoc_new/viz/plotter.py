"""Отрисовка результатов для cascadoc_new.

Весь код, связанный с визуализацией, вынесен сюда из ``mesh``/``system``:
ни сетка, ни решатель больше не знают о matplotlib. Визуализация работает
поверх готовых ``System`` и ``CharacteristicMesh``.

Основные возможности (2D-задачи, область (s, t)):

* ``plot_mesh``     — геометрия характеристической сетки;
* ``plot_field``    — псевдоцветное поле любой функции на (s, t);
* ``plot_slice``    — разрез при фиксированном ``s`` или ``t``; можно вывести
                      сразу несколько функций на одном графике;
* ``plot_surface``  — 3D-поверхность z = f(s, t).

Функция для отрисовки задаётся одним из способов:

* ``'X'``                 — имя переменной System (численной или аналитической);
* ``('X', 1)``            — компонента векторной переменной;
* ``lambda point: ...``   — ``f(Point) -> float``;
* ``lambda s, t: ...``    — ``f(s, t) -> float``;
* число                   — константа.

Численные переменные рисуются по узлам сетки (это фактические данные решения),
аналитические и callable — по непрерывной линии (``samples`` точек), поэтому
численное решение и аналитический эталон удобно сравнивать на одном графике.
"""
from __future__ import annotations

import inspect
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..core.point import Point
from ..system.system import System
from ..system.node import NodeClass
from ..mesh.mesh import CharacteristicMesh
from ..core.variable import NumericVariable, LinkingVariable
from ..core.utils import PRECISION
from ..schemes.scheme import (COLOR_MISSING, COLOR_CONFLICT)

#: Выражение, которое можно отрисовать.
Expr = Union[str, Tuple[str, int], Callable, float, int]

_GROUPS = ('center', 'start_l', 'start_r', 'final_l', 'final_r')
_COORD_IDX = {'s': 0, 't': 1}

#: Палитра классов узлов (M7, §7.1): индексы — значения ``CLASS_COLOR`` (1..7),
#: цвета — первые 7 из ``tab10``. Цвет КОДИРУЕТ класс узла; подпись на карте —
#: имя схемы (``scheme.name``). Особые состояния покрытия (серый/красный) —
#: вне палитры (``COLOR_MISSING``/``COLOR_CONFLICT``).
_CLASS_PALETTE: Dict[int, str] = {
    1: '#1f77b4',   # center
    2: '#ff7f0e',   # start_l
    3: '#2ca02c',   # start_r
    4: '#d62728',   # final_l
    5: '#9467bd',   # final_r
    6: '#8c564b',   # boundary_left
    7: '#e377c2',   # boundary_right
}

#: Маркер узла по классу (M7, §7.1): «граница/центр различимы также маркером».
_CLASS_MARKER: Dict[NodeClass, str] = {
    NodeClass.CENTER: 'o',
    NodeClass.START_L: '^',
    NodeClass.START_R: 'v',
    NodeClass.FINAL_L: '<',
    NodeClass.FINAL_R: '>',
    NodeClass.BOUNDARY_LEFT: 's',
    NodeClass.BOUNDARY_RIGHT: 'D',
}

#: Русские подписи состояний покрытия (диагностика §7.1).
_LABEL_MISSING = 'схема не задана'
_LABEL_CONFLICT = 'конфликт схем'


def _is_var_like(obj) -> bool:
    """``Variable``-подобность (для ``_reference_getter``): ``at`` + ``dim`` + ``name``.

    Нужна, чтобы отличить ``Variable`` (рисуется через ``eval_expr``) от «голого»
    callable-эталона (рисуется вызовом ``fn(...)``).
    """
    return (hasattr(obj, 'at') and hasattr(obj, 'dim')
            and hasattr(obj, 'name') and not isinstance(obj, type))


class _PlanAdapter:
    """Лёгкий адаптер плана поверх ``Diagnostics`` (fallback M7, §7).

    Используется, когда ``plan`` не план-подобен и ``sys.plan(mesh)`` недоступен;
    повторяет контракт ``MeshPlan`` (``node_color``/``node_scheme``/``node_class``/
    ``coverage``/``nodes``/``mesh``/``ok``/``diagnostics``). Аксессоры принимают
    ``Node`` ИЛИ ``Point``; ничего не пишут.
    """

    def __init__(self, mesh, diagnostics) -> None:
        self.mesh = mesh
        self.diagnostics = diagnostics
        self.nodes = list(mesh.all_nodes()) if mesh is not None else []

    @staticmethod
    def _point(node):
        return getattr(node, 'point', node)

    def node_color(self, node):
        return self.diagnostics.color.get(self._point(node))

    def node_scheme(self, node):
        return self.diagnostics.scheme.get(self._point(node))

    def node_class(self, node):
        return self.diagnostics.node_class.get(self._point(node))

    def coverage(self, node):
        return frozenset(self.diagnostics.coverage.get(self._point(node), set()))

    @property
    def ok(self) -> bool:
        return self.diagnostics.ok


class Plotter:
    """Набор функций отрисовки для пары ``System`` + ``CharacteristicMesh``.

    Все методы принимают необязательный ``ax`` (``matplotlib.axes.Axes``) и
    возвращают его же, чтобы графики можно было компоновать в подграфики::

        viz = Plotter(sys, mesh)
        fig, axes = plt.subplots(1, 2)
        viz.plot_slice([('X', 0), x_an], t=mesh.T1, ax=axes[0])
        viz.plot_field('PSI', component=0, ax=axes[1])
    """

    def __init__(self, system: System, mesh: CharacteristicMesh) -> None:
        self.sys = system
        self.mesh = mesh
        self._nodes_cache: Optional[List] = None

    # ============================================================ внутреннее
    @staticmethod
    def _num_params(fn: Callable) -> int:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return 1
        return sum(
            1 for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )

    def _all_nodes(self) -> List:
        """Все уникальные узлы сетки (по координате), кэшируется."""
        if self._nodes_cache is None:
            seen: Dict[Tuple[float, float], object] = {}
            for group in _GROUPS:
                for node in getattr(self.mesh, 'nodes_' + group):
                    key = (round(node.point[0], PRECISION), round(node.point[1], PRECISION))
                    seen.setdefault(key, node)
            self._nodes_cache = list(seen.values())
        return self._nodes_cache

    # ============================================= M7: схема/невязка (readonly)
    @staticmethod
    def _is_plan_like(obj) -> bool:
        """План-подобность (duck-typing, §7): ``node_color`` + ``nodes`` + ``mesh``."""
        return (obj is not None
                and hasattr(obj, 'node_color') and hasattr(obj, 'nodes')
                and hasattr(obj, 'mesh') and hasattr(obj, 'node_scheme'))

    def _as_plan(self, plan):
        """Привести ``plan`` (``MeshPlan`` ИЛИ ``CharacteristicMesh``/``None``) к плану.

        Приоритет (дизайн §7): план-подобный объект как есть; иначе ``sys.plan(mesh)``
        (M6); иначе лёгкий адаптер поверх ``sys.validate(mesh)``. Геометрия всегда
        берётся из ``node.point``/``plan.mesh`` — НЕ из ``self.mesh``.
        """
        if plan is None:
            plan = self.mesh
        if self._is_plan_like(plan):
            return plan
        mesh = plan
        try:
            return self.sys.plan(mesh)
        except Exception:
            diag = self.sys.validate(mesh)
            return _PlanAdapter(mesh, diag)

    @staticmethod
    def _node_point(node) -> Point:
        """Точка узла: ``node.point`` для ``Node`` или сам ``Point``."""
        return getattr(node, 'point', node)

    @staticmethod
    def _color_of(node_color) -> str:
        """Цвет отрисовки по ``NodeColor`` (M7, §7.1): серый/красный/палитра класса."""
        if node_color is None:
            return COLOR_MISSING
        color = getattr(node_color, 'color', COLOR_MISSING)
        if color == COLOR_MISSING:
            return COLOR_MISSING
        if color == COLOR_CONFLICT:
            return COLOR_CONFLICT
        if isinstance(color, (int, np.integer)):
            return _CLASS_PALETTE.get(int(color), COLOR_MISSING)
        return COLOR_MISSING

    @staticmethod
    def _marker_of(node_color, marker_by_category: bool) -> str:
        """Маркер узла: по классу (``_CLASS_MARKER``) либо единый ``'o'``."""
        if not marker_by_category:
            return 'o'
        cls = getattr(node_color, 'node_class', None)
        return _CLASS_MARKER.get(cls, 'x')

    def _reference_getter(self, x_an, component: int = 0):
        """``get(node) -> float`` — эталон ``x_an`` в узле сетки (§6.2).

        Поддержаны: callable (``fn(s,t)`` при ``>=2`` параметрах, иначе
        ``fn(point)``), число, ``str``/``Variable``/``Expr`` (через ``eval_expr``
        с ``safe=True`` — связывающая читается ``peek``). Массив ⇒ ``[component]``.
        """
        if callable(x_an) and not _is_var_like(x_an):
            if self._num_params(x_an) >= 2:
                raw = lambda node, _f=x_an: _f(node.point[0], node.point[1])
            else:
                raw = lambda node, _f=x_an: _f(node.point)
        elif isinstance(x_an, (int, float, np.number)) and not isinstance(x_an, bool):
            raw = lambda node, _v=float(x_an): _v
        else:
            from ..expr import as_expr, eval_expr
            expr = as_expr(x_an)
            raw = lambda node, _e=expr: eval_expr(
                _e, self.sys, node.point, safe=True)

        def get(node, _raw=raw, _comp=component):
            val = _raw(node)
            if val is None:
                return np.nan
            arr = np.asarray(val, dtype=float)
            if arr.ndim == 0:
                return float(arr)
            if arr.size == 1:
                return float(arr.reshape(-1)[0])
            return float(arr[_comp])

        return get

    def _make_getter(self, expr: Expr, component: int = 0):
        """Вернуть ``(get(node) -> float, label, is_numeric)`` для выражения."""
        name = None
        comp = component
        if isinstance(expr, str):
            name = expr
        elif isinstance(expr, tuple) and len(expr) == 2 and isinstance(expr[0], str):
            name, comp = expr

        if name is not None:
            var = self.sys.variables[name]
            # P13 (§7.2): связывающая переменная тоже «численная» для отрисовки —
            # значение уже посчитано в узлах сетки (по источнику). Readonly-путь:
            # ``peek`` (непадающий), а НЕ строгий ``at``/``node[name]``.
            is_linking = isinstance(var, LinkingVariable)
            is_numeric = isinstance(var, (NumericVariable, LinkingVariable))
            dim = var.dim

            def get(node, _name=name, _comp=comp, _var=var, _linking=is_linking):
                val = _var.peek(node.point) if _linking else node[_name]
                if val is None:
                    return np.nan
                arr = np.asarray(val, dtype=float)
                if arr.ndim == 0:
                    return float(arr)
                if arr.size == 1:
                    return float(arr.reshape(-1)[0])
                return float(arr[_comp])

            label = name if dim == 1 else f"{name}[{comp}]"
            return get, label, is_numeric

        if callable(expr):
            if self._num_params(expr) >= 2:
                get = lambda node, _f=expr: float(_f(node.point[0], node.point[1]))
            else:
                get = lambda node, _f=expr: float(_f(node.point))
            return get, getattr(expr, '__name__', 'fn'), False

        const = float(expr)
        return (lambda node, _v=const: _v), str(const), False

    @staticmethod
    def _as_list(exprs) -> List[Expr]:
        if isinstance(exprs, list):
            return exprs
        return [exprs]

    def _slice_level(self, coord: str, value: float) -> Tuple[float, float]:
        """Ближайший к ``value`` уровень координаты ``coord`` среди узлов сетки."""
        levels: Dict[float, float] = {}
        for node in self._all_nodes():
            levels.setdefault(round(node.point[_COORD_IDX[coord]], PRECISION), node.point[_COORD_IDX[coord]])
        keys = np.array(list(levels.keys()))
        key = float(keys[int(np.argmin(np.abs(keys - value)))])
        return key, levels[key]

    def _free_range(self, free: str) -> Tuple[float, float]:
        if free == 's':
            return float(self.mesh.S0), float(self.mesh.S1)
        return float(self.mesh.T0), float(self.mesh.T1)

    # ================================================================ сетка
    def plot_mesh(self, ax=None, node_color: str = 'b', edge_color: str = 'g',
                  boundary_color: str = 'r', figsize=None):
        """Нарисовать характеристическую сетку и границу области."""
        mesh = self.mesh
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        segments: List = []
        center_s: List[float] = []
        center_t: List[float] = []
        boundary_s: List[float] = []
        boundary_t: List[float] = []

        for i, j in mesh.order_center:
            node = mesh.center[(i, j)]
            if mesh.is_from_center(i, j - 1):
                other = mesh.center[(i, j - 1)]
                segments.append([(node.point[0], node.point[1]), (other.point[0], other.point[1])])
            if mesh.is_from_center(i + 1, j):
                other = mesh.center[(i + 1, j)]
                segments.append([(node.point[0], node.point[1]), (other.point[0], other.point[1])])
            center_s.append(node.point[0])
            center_t.append(node.point[1])

        for group in ('final_l', 'final_r', 'start_l', 'start_r'):
            for i, j in getattr(mesh, 'order_' + group):
                node = getattr(mesh, group)[(i, j)]
                center = mesh.get_center_node(i, j)
                segments.append([(node.point[0], node.point[1]), (center.point[0], center.point[1])])
                boundary_s.append(node.point[0])
                boundary_t.append(node.point[1])

        ax.add_collection(LineCollection(segments, colors=edge_color))
        ax.scatter(center_s, center_t, color=node_color)
        ax.scatter(boundary_s, boundary_t, color=boundary_color, marker='.')

        ax.plot([mesh.S0, mesh.S1], [mesh.T0, mesh.T0], boundary_color)
        ax.plot([mesh.S0, mesh.S1], [mesh.T1, mesh.T1], boundary_color)
        ax.plot([mesh.S0, mesh.S0], [mesh.T0, mesh.T1], boundary_color)
        ax.plot([mesh.S1, mesh.S1], [mesh.T0, mesh.T1], boundary_color)

        ax.set_xlabel('s')
        ax.set_ylabel('t')
        ax.set_aspect('equal')
        return ax

    # ================================================================ поле 2D
    def plot_field(self, expr: Expr, ax=None, component: int = 0,
                   cmap: str = 'viridis', levels: Optional[int] = None,
                   shading: str = 'gouraud', colorbar: bool = True,
                   region: str = 'all', title: Optional[str] = None,
                   grid: bool = False, figsize=None, **kwargs):
        """Псевдоцветное поле ``expr`` на области (s, t).

        ``levels=None`` — непрерывная заливка (``tripcolor``), иначе
        изолинии (``tricontourf`` с заданным числом уровней).
        """
        getter, label, _ = self._make_getter(expr, component)

        if region == 'center':
            nodes = list(self.mesh.nodes_center)
        else:
            nodes = self._all_nodes()

        s = np.array([n.point[0] for n in nodes], dtype=float)
        t = np.array([n.point[1] for n in nodes], dtype=float)
        v = np.array([getter(n) for n in nodes], dtype=float)

        good = np.isfinite(v)
        s, t, v = s[good], t[good], v[good]

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        tri = mtri.Triangulation(s, t)
        if levels is None:
            mappable = ax.tripcolor(tri, v, shading=shading, cmap=cmap, **kwargs)
        else:
            mappable = ax.tricontourf(tri, v, levels=levels, cmap=cmap, **kwargs)

        if colorbar:
            plt.colorbar(mappable, ax=ax)

        ax.set_xlabel('s')
        ax.set_ylabel('t')
        ax.set_aspect('equal')
        ax.grid(grid)
        ax.set_title(title if title is not None else label)
        return ax

    # ============================================================== разрез 1D
    def plot_slice(self, exprs, s: Optional[float] = None, t: Optional[float] = None,
                   ax=None, component: int = 0, labels: Optional[Sequence[str]] = None,
                   styles: Optional[Sequence[str]] = None, samples: int = 200,
                   x_range: Optional[Tuple[float, float]] = None,
                   grid: bool = True, legend: bool = True,
                   title: Optional[str] = None, xlabel: Optional[str] = None,
                   ylabel: Optional[str] = None, figsize=None, **kwargs):
        """Разрез при фиксированном ``s`` или ``t``.

        Ровно один из ``s`` / ``t`` должен быть задан. Координата фиксируется
        на ближайшем уровне сетки, вторая — свободная ось.

        Для численных переменных точки берутся из узлов сетки (маркеры),
        аналитические и callable считаются по непрерывной линии (``samples``
        точек). На одном графике можно вывести несколько функций::

            viz.plot_slice([('X', 0), ('X', 1), x_an], t=mesh.T1)
            viz.plot_slice([('PSI', 0), ('PSI', 1)], s=mesh.S0)
        """
        if (s is None) == (t is None):
            raise ValueError("Задайте ровно один параметр: s или t")

        fixed, value = ('s', s) if s is not None else ('t', t)
        free = 't' if fixed == 's' else 's'
        key, level = self._slice_level(fixed, value)

        exprs = self._as_list(exprs)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        slice_nodes = [n for n in self._all_nodes()
                       if round(n.point[_COORD_IDX[fixed]], PRECISION) == key]
        slice_nodes.sort(key=lambda n: n.point[_COORD_IDX[free]])

        lo, hi = x_range if x_range is not None else self._free_range(free)
        dense = np.linspace(lo, hi, samples)

        for k, expr in enumerate(exprs):
            getter, label, is_numeric = self._make_getter(expr, component)
            if labels is not None:
                label = labels[k]
            style = styles[k] if styles is not None else None

            if is_numeric:
                xs = np.array([n.point[_COORD_IDX[free]] for n in slice_nodes])
                ys = np.array([getter(n) for n in slice_nodes])
                ax.plot(xs, ys, style or 'o-', label=label, **kwargs)
            else:
                pts = [Point(val, x) if fixed == 's' else Point(x, val)
                       for x, val in zip(dense, [level] * samples)]
                ys = np.array([getter(self.sys.node(p)) for p in pts])
                ax.plot(dense, ys, style or '-', label=label, **kwargs)

        ax.set_xlabel(xlabel if xlabel is not None else free)
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        ax.grid(grid)
        if legend:
            ax.legend()
        ax.set_title(title if title is not None else f"{fixed} = {level:g}")
        return ax

    # ============================================================ поверхность
    def plot_surface(self, expr: Expr, ax=None, component: int = 0,
                     cmap: str = 'viridis', region: str = 'all',
                     figsize=None, **kwargs):
        """3D-поверхность ``z = expr(s, t)``."""
        getter, label, _ = self._make_getter(expr, component)

        if region == 'center':
            nodes = list(self.mesh.nodes_center)
        else:
            nodes = self._all_nodes()

        s = np.array([n.point[0] for n in nodes], dtype=float)
        t = np.array([n.point[1] for n in nodes], dtype=float)
        v = np.array([getter(n) for n in nodes], dtype=float)
        good = np.isfinite(v)
        s, t, v = s[good], t[good], v[good]

        if ax is None:
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection='3d')

        tri = mtri.Triangulation(s, t)
        ax.plot_trisurf(tri, v, cmap=cmap, **kwargs)

        ax.set_xlabel('s')
        ax.set_ylabel('t')
        ax.set_zlabel(label)
        ax.set_title(label)
        return ax

    # ================================================ M7: карта схем (§7.1)
    def plot_scheme_map(self, plan, ax=None, show_categories: bool = True,
                        marker_by_category: bool = True, labels: bool = True):
        """Цветовая карта схем по узлам (M7, §7.1).

        Узлы: ``list(plan.nodes)`` либо ``self._all_nodes()`` (fallback). Цвет —
        из данных ``plan.node_color(node)``: серый «схема не задана», красный
        «конфликт схем», иначе ``_CLASS_PALETTE`` по классу. Маркер — по
        ``node_class`` при ``marker_by_category``. Подписи — имя схемы; рядом —
        текстовый отчёт диагностики. Читает только ``System``/``Mesh``/``MeshPlan``,
        НИЧЕГО не пишет и не мутирует входы.
        """
        plan = self._as_plan(plan)
        nodes = list(plan.nodes) if getattr(plan, 'nodes', None) else self._all_nodes()
        if ax is None:
            _, ax = plt.subplots()

        groups: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
        annotations: List[Tuple[float, float, str]] = []
        n_missing = n_conflict = 0

        for node in nodes:
            point = self._node_point(node)
            s, t = float(point[0]), float(point[1])
            nc = plan.node_color(node)
            color = self._color_of(nc)
            marker = self._marker_of(nc, marker_by_category)

            if nc is None or nc.status == 'missing':
                text = _LABEL_MISSING
                n_missing += 1
            elif nc.status == 'conflict':
                text = _LABEL_CONFLICT
                n_conflict += 1
            else:
                scheme = nc.scheme
                text = getattr(scheme, 'name', '') or getattr(scheme, 'id', '')

            groups.setdefault((color, marker), []).append((s, t))
            if labels:
                annotations.append((s, t, text))

        for (color, marker), pts in groups.items():
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.scatter(xs, ys, c=color, marker=marker, s=45,
                       edgecolors='k', linewidths=0.5, zorder=3)

        if labels:
            for s, t, text in annotations:
                if text:
                    ax.annotate(text, (s, t), fontsize=6, ha='center',
                                va='bottom', xytext=(0, 3),
                                textcoords='offset points', zorder=4)

        n_ok, n_missing, n_conflict = self._scheme_counts(
            plan, nodes, n_missing, n_conflict)
        report = f"ok={n_ok}, missing={n_missing}, conflicts={n_conflict}"
        ax.text(0.02, 0.98, report, transform=ax.transAxes, ha='left', va='top',
                fontsize=8, zorder=5,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        handles = [
            Line2D([], [], color=COLOR_MISSING, marker='o', linestyle='None',
                   markersize=7, label=_LABEL_MISSING),
            Line2D([], [], color=COLOR_CONFLICT, marker='o', linestyle='None',
                   markersize=7, label=_LABEL_CONFLICT),
        ]
        if show_categories:
            for cls, marker in _CLASS_MARKER.items():
                handles.append(Line2D(
                    [], [], color='k', marker=marker, linestyle='None',
                    markersize=7, label=cls.value))
        ax.legend(handles=handles, loc='upper right', fontsize=8)

        ax.set_xlabel('s')
        ax.set_ylabel('t')
        ax.set_aspect('equal')
        return ax

    def scheme_legend(self, plan, **kw):
        """Легенда карты схем (M7, §7.1): «цвет → имя схемы» + «не задана»/«конфликт» + маркеры классов.

        Отдельные оси (``plt.subplots``, ось выключена). Читает только
        ``plan.{nodes,node_scheme,node_color,node_class}``; ничего не пишет.
        """
        plan = self._as_plan(plan)
        nodes = list(plan.nodes) if getattr(plan, 'nodes', None) else self._all_nodes()

        seen: Dict[str, str] = {}
        for node in nodes:
            nc = plan.node_color(node)
            if nc is None or nc.status != 'ok':
                continue
            scheme = nc.scheme
            name = getattr(scheme, 'name', None) or getattr(scheme, 'id', None)
            if name is None:
                continue
            seen.setdefault(name, self._color_of(nc))

        _, ax = plt.subplots()
        ax.axis('off')

        handles = [Patch(facecolor=color, edgecolor='k', label=name)
                   for name, color in seen.items()]
        handles.append(Patch(facecolor=COLOR_MISSING, edgecolor='k',
                             label=_LABEL_MISSING))
        handles.append(Patch(facecolor=COLOR_CONFLICT, edgecolor='k',
                             label=_LABEL_CONFLICT))
        for cls, marker in _CLASS_MARKER.items():
            handles.append(Line2D([], [], color='k', marker=marker,
                                  linestyle='None', markersize=7,
                                  label=cls.value))

        ax.legend(handles=handles, loc='center', fontsize=9)
        return ax

    @staticmethod
    def _scheme_counts(plan, nodes, drawn_missing: int, drawn_conflict: int):
        """``(n_ok, n_missing, n_conflicts)``: из ``plan.diagnostics``, если есть."""
        diag = getattr(plan, 'diagnostics', None)
        if diag is not None and hasattr(diag, 'missing') and hasattr(diag, 'conflicts'):
            n_missing = len(diag.missing)
            n_conflict = len(diag.conflicts)
            return len(nodes) - n_missing - n_conflict, n_missing, n_conflict
        return len(nodes) - drawn_missing - drawn_conflict, drawn_missing, drawn_conflict

    # ============================================= M7: неизвестная/невязка (§7.3)
    def plot_unknown(self, name, component: int = 0, **kw):
        """Поле неизвестной ``name[component]`` = тонкая обёртка ``plot_field`` (§7.3)."""
        return self.plot_field(name, component=component, **kw)

    def plot_residual(self, name, x_an, component: int = 0, **kw):
        """Невязка ``max_n |num(n) − an(n)|`` (``||·||∞``, §5.6.5/§7.3) + график.

        Распознаваемые ``kw``: ``ax``, ``return_value=False``, ``cmap``,
        ``levels``, ``region='all'``, ``colorbar``, ``title``, ``grid``,
        ``figsize`` (+ прочее уходит в ``tripcolor``). Значение всегда доступно как
        ``ax.residual`` (и ``ax.metrics['residual']``); при ``return_value=True``
        возвращается ``(ax, residual)``.
        """
        ax = kw.pop('ax', None)
        return_value = kw.pop('return_value', False)
        cmap = kw.pop('cmap', 'viridis')
        levels = kw.pop('levels', None)
        shading = kw.pop('shading', 'gouraud')
        region = kw.pop('region', 'all')
        colorbar = kw.pop('colorbar', True)
        title = kw.pop('title', None)
        grid = kw.pop('grid', False)
        figsize = kw.pop('figsize', None)

        num_expr = (name, component) if isinstance(name, str) else name
        num_getter, label, _ = self._make_getter(num_expr, component)
        an_getter = self._reference_getter(x_an, component)

        nodes = self._all_nodes()
        err = np.array([abs(num_getter(n) - an_getter(n)) for n in nodes],
                       dtype=float)
        finite = np.isfinite(err)
        residual = float(np.max(err[finite])) if finite.any() else float('nan')
        if not finite.any():
            warnings.warn(
                "plot_residual: нет узлов с конечными num и x_an; residual=NaN",
                RuntimeWarning)

        s = np.array([n.point[0] for n in nodes], dtype=float)
        t = np.array([n.point[1] for n in nodes], dtype=float)

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        # residual — всегда по ВСЕМ узлам (||·||∞); region влияет лишь на заливку.
        good = finite
        if region == 'center':
            good = good & np.array(
                [self.mesh.classify(n.point) is NodeClass.CENTER for n in nodes])
        # Заливка — только при достаточной конечной геометрии (не падать, §6.1).
        if int(good.sum()) >= 3:
            try:
                tri = mtri.Triangulation(s[good], t[good])
                if levels is None:
                    mappable = ax.tripcolor(tri, err[good], shading=shading,
                                            cmap=cmap, **kw)
                else:
                    mappable = ax.tricontourf(tri, err[good], levels=levels,
                                              cmap=cmap, **kw)
                if colorbar:
                    plt.colorbar(mappable, ax=ax)
            except Exception:
                # вырожденная/коллинеарная геометрия — пропускаем заливку
                pass

        ax.set_xlabel('s')
        ax.set_ylabel('t')
        ax.set_aspect('equal')
        ax.grid(grid)
        ax.set_title(title if title is not None
                     else f"{label} \u2212 x_an : max|\u0394| = {residual:.3e}")

        ax.residual = residual
        ax.metrics = {'residual': residual, 'component': component,
                      'n_nodes': len(nodes)}
        return (ax, residual) if return_value else ax


# ===================================================== функции-обёртки (API)
def plot_mesh(mesh: CharacteristicMesh, **kwargs):
    return Plotter(mesh.system, mesh).plot_mesh(**kwargs)


def plot_field(mesh: CharacteristicMesh, expr: Expr, **kwargs):
    return Plotter(mesh.system, mesh).plot_field(expr, **kwargs)


def plot_slice(mesh: CharacteristicMesh, exprs, **kwargs):
    return Plotter(mesh.system, mesh).plot_slice(exprs, **kwargs)


def plot_surface(mesh: CharacteristicMesh, expr: Expr, **kwargs):
    return Plotter(mesh.system, mesh).plot_surface(expr, **kwargs)


def _plan_mesh(plan):
    """``(system, mesh)`` из ``plan`` (``MeshPlan``) ИЛИ ``mesh`` (fallback M7, §7)."""
    mesh = getattr(plan, 'mesh', plan)
    return mesh.system, mesh


def plot_scheme_map(plan, **kwargs):
    """Обёртка ``Plotter.plot_scheme_map`` (``plan`` — ``MeshPlan`` ИЛИ ``mesh``)."""
    system, mesh = _plan_mesh(plan)
    return Plotter(system, mesh).plot_scheme_map(plan, **kwargs)


def scheme_legend(plan, **kwargs):
    """Обёртка ``Plotter.scheme_legend`` (``plan`` — ``MeshPlan`` ИЛИ ``mesh``)."""
    system, mesh = _plan_mesh(plan)
    return Plotter(system, mesh).scheme_legend(plan, **kwargs)


def plot_unknown(mesh: CharacteristicMesh, name, component: int = 0, **kwargs):
    """Обёртка ``Plotter.plot_unknown``."""
    return Plotter(mesh.system, mesh).plot_unknown(name, component=component,
                                                   **kwargs)


def plot_residual(mesh: CharacteristicMesh, name, x_an, component: int = 0,
                  **kwargs):
    """Обёртка ``Plotter.plot_residual``."""
    return Plotter(mesh.system, mesh).plot_residual(name, x_an,
                                                     component=component,
                                                     **kwargs)
