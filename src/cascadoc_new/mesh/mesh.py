"""Характеристическая сетка для гиперболических систем.

Сетка строится из узлов (i, j) -> Node(Point(s, t)), лежащих вдоль характеристик
ds/dt = +C1 и ds/dt = -C2. Каждый узел — точка (Point), привязанная к System:
значения переменных хранит System (NumericVariable), а сетка отвечает только за
геометрию и топологию.

Классы узлов (входная граница — t = T0, выходная — t = T1):
    center   — узлы области (S0 <= s <= S1, T0 <= t <= T1);
    start_l  — узлы на входной границе t = T0 (нить y, i=const);
    start_r  — узлы на входной границе t = T0 (нить x, j=const);
    final_l  — узлы на выходной границе t = T1 (нить x);
    final_r  — узлы на выходной границе t = T1 (нить y).

Метки ``l``/``r`` — метки СЕМЕЙСТВ (нитей), а не «лево/право»: класс слоя
разрешается пер-узлово по нити/индексам ``(i,j)`` (``classify``/``classify_node``/
``classify_index``); сторона ``σ`` используется лишь как tie-break цветовой
карты, когда нить вырождена (на входном/выходном слое обе нити дают ``∅``).
"""
from __future__ import annotations
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..system.system import System
from ..system.node import Node, NodeClass
from ..core.point import Point
from ..core.utils import normalize_float


_CENTER = 'center'
_START_L = 'start_l'
_START_R = 'start_r'
_FINAL_L = 'final_l'
_FINAL_R = 'final_r'

_GROUPS = (_CENTER, _START_L, _START_R, _FINAL_L, _FINAL_R)


class CharacteristicMesh:
    def __init__(self, system: System, m: int = None, h: float = None) -> None:
        self.system = system
        # M5: последняя построенная сетка становится «известной» системе —
        # блоки ``HypDiff``/``ODE`` берут из неё геометрию/топологию (fluent-API
        # без явной передачи mesh). Аддитивно; путь v1 не меняется.
        system._mesh = self

        # Геометрические параметры берём из системы (единый источник правды).
        self.C1 = self._const('C1')
        self.C2 = self._const('C2')
        self.S0 = self._const('S0')
        self.S1 = self._const('S1')
        self.T0 = self._const('T0')
        self.T1 = self._const('T1')

        self._setup_discretization(m, h)
        self._setup_bounds()
        self._build()

    # ------------------------------------------------------------------ setup
    def _const(self, name: str) -> float:
        """Геометрическая константа из переменной системы (единый источник).

        M6: ``C1``/``C2`` могут отсутствовать как переменные — тогда они
        ВЫВОДЯТСЯ из ``hyperbolic_dynamics().C`` (диагональ). ``System`` при этом
        НЕ хранит ``C``; мост «динамика → геометрия» — здесь (§3.1, §6.4.6).
        """
        var = self.system.variables.get(name)
        if var is not None:
            return float(var.at(Point(0.0, 0.0)))
        if name in ('C1', 'C2'):
            return self._speed_from_dynamics(name)
        raise KeyError(
            f"CharacteristicMesh: переменная {name!r} не найдена в системе.")

    def _speed_from_dynamics(self, name: str) -> float:
        """``C1``/``C2`` из регистрированной гиперболической динамики (M6).

        Берётся ``hyperbolic_dynamics().C`` (единственное место ``C``) и его
        диагональ: ``C1 = |diag[0]|``, ``C2 = |diag[1]|``. Отсутствие динамики —
        явная ошибка (не молчать: неоткуда вывести скорости).
        """
        dyn = self.system.hyperbolic_dynamics()
        if dyn is None:
            raise ValueError(
                f"CharacteristicMesh: {name} не задана переменной и нет "
                "зарегистрированной гиперболической динамики (HypDiff) — "
                "неоткуда вывести скорости C1/C2 (§3.1).")
        arr = np.asarray(dyn.C, dtype=float)
        lam = arr if arr.ndim == 1 else np.diag(arr)
        idx = 0 if name == 'C1' else 1
        return float(abs(lam[idx]))

    def _setup_discretization(self, m: Optional[int], h: Optional[float]) -> None:
        self.Sc = (self.S1 + self.S0) / 2
        self.Tc = (self.T1 + self.T0) / 2

        if m:
            M = m * 2
            DeltaS = (self.S1 - self.S0) / M
            Delta1T = DeltaS / self.C1
            Delta2T = DeltaS / self.C2
            DeltaT = Delta1T + Delta2T
        elif h:
            DeltaT = h
            DeltaS = DeltaT * self.C1 * self.C2 / (self.C1 + self.C2)
            Delta1T = DeltaS / self.C1
            Delta2T = DeltaS / self.C2
        else:
            raise ValueError("Укажите либо m (число точек), либо h (шаг по t)")

        self.dS, self.d1T, self.d2T = DeltaS, Delta1T, Delta2T
        self.dT = DeltaT

    def _setup_bounds(self) -> None:
        """Границы области в индексном пространстве (i, j)."""
        self.__T_min_ij = (2 * self.T0 - (self.T1 - self.T0)) / (2 * self.dS)
        self.__T_max_ij = (2 * self.T1 - (self.T1 - self.T0)) / (2 * self.dS)
        self.__S_min_ij = (self.S0 - self.Sc) / self.dS
        self.__S_max_ij = (self.S1 - self.Sc) / self.dS

        self.__L = np.array([[self.dS, self.dS],
                             [-self.d1T, self.d2T]])
        self.__v = np.array([self.Sc, self.Tc])

        self.min_j = int((self.__S_max_ij * self.C1 + self.__T_max_ij) /
                         (1 / self.C1 + 1 / self.C2))
        self.min_i = int(self.__S_max_ij + self.min_j)

    # ------------------------------------------------------------------ build
    def is_from_center(self, i: int, j: int) -> bool:
        t_ind = 1 / self.C2 * j - 1 / self.C1 * i
        s_ind = i + j
        return (self.__T_min_ij <= t_ind) and (self.__T_max_ij >= t_ind) and \
               (self.__S_min_ij <= s_ind) and (self.__S_max_ij >= s_ind)

    def _build(self) -> None:
        raw: Dict[str, List[Tuple[int, int, Point]]] = {g: [] for g in _GROUPS}

        for i in range(-self.min_i, self.min_i + 1):
            for j in range(-self.min_j, self.min_j + 1):
                if not self.is_from_center(i, j):
                    continue

                s, t = (float(x) for x in normalize_float(self.__L @ np.array([i, j]) + self.__v))
                raw[_CENTER].append((i, j, Point(s, t)))

                if s == self.S0:
                    if not self.is_from_center(i + 1, j - 1):
                        raw[_START_L].append((i, j, Point(self.S0, self.T0)))
                    if not self.is_from_center(i + 1, j):
                        raw[_START_R].append((i, j, Point(s + (t - self.T0) * self.C1, self.T0)))
                    if not self.is_from_center(i, j + 1):
                        raw[_FINAL_R].append((i, j, Point(s + (self.T1 - t) * self.C2, self.T1)))
                    if not self.is_from_center(i - 1, j + 1):
                        raw[_FINAL_L].append((i, j, Point(self.S0, self.T1)))
                elif s == self.S1:
                    if not self.is_from_center(i, j - 1):
                        raw[_START_L].append((i, j, Point(s - (t - self.T0) * self.C2, self.T0)))
                    if not self.is_from_center(i + 1, j - 1):
                        raw[_START_R].append((i, j, Point(self.S1, self.T0)))
                    if not self.is_from_center(i - 1, j + 1):
                        raw[_FINAL_R].append((i, j, Point(self.S1, self.T1)))
                    if not self.is_from_center(i - 1, j):
                        raw[_FINAL_L].append((i, j, Point(s - (self.T1 - t) * self.C1, self.T1)))
                else:
                    if not self.is_from_center(i, j - 1):
                        raw[_START_L].append((i, j, Point(s - (t - self.T0) * self.C2, self.T0)))
                    if not self.is_from_center(i + 1, j):
                        raw[_START_R].append((i, j, Point(s + (t - self.T0) * self.C1, self.T0)))
                    if not self.is_from_center(i, j + 1):
                        raw[_FINAL_R].append((i, j, Point(s + (self.T1 - t) * self.C2, self.T1)))
                    if not self.is_from_center(i - 1, j):
                        raw[_FINAL_L].append((i, j, Point(s - (self.T1 - t) * self.C1, self.T1)))

        for group in _GROUPS:
            items = sorted(raw[group], key=lambda e: e[2][1])  # сортировка по t
            order: List[Tuple[int, int]] = []
            mapping: Dict[Tuple[int, int], Node] = {}
            nodes: List[Node] = []
            for i, j, point in items:
                node = self.system.node(point)
                order.append((i, j))
                mapping[(i, j)] = node
                nodes.append(node)

            setattr(self, group, mapping)
            setattr(self, 'order_' + group, order)
            setattr(self, 'nodes_' + group, nodes)

        # Точки каждой семейной группы — для l/r-меток ``classify`` (§4.5).
        self._family_points: Dict[str, Set[Point]] = {
            group: {node.point for node in getattr(self, 'nodes_' + group)}
            for group in _GROUPS
        }

        # Обратная карта «точка → индекс (i, j)» для ПЕР-УЗЛОВОЙ классификации
        # (R3): на характеристической сетке индекс точки однозначен (§11.0).
        # ``center`` идёт первым (см. ``_GROUPS``), поэтому «реальный» индекс
        # узла приоритетнее проекций слоёв.
        self._point_index: Dict[Point, Tuple[int, int]] = {}
        for group in _GROUPS:
            for (i, j) in getattr(self, 'order_' + group):
                self._point_index.setdefault(
                    getattr(self, group)[(i, j)].point, (i, j))

    # ------------------------------------------------------ классификация (M3)
    # Нити семейств (RELEASE_v2 §5.6.3.2, §11.0): нить ``x`` (λ=−c1, j=const)
    # и нить ``y`` (λ=+c2, i=const). Псевдонимы ``r``↔``x``, ``l``↔``y``
    # (совпадают с полями ``Neighbours``: ``right``=−c1/x, ``left``=+c2/y).
    _THREAD_X = ('x', 'r')
    _THREAD_Y = ('y', 'l')

    def _thread_pred_index(self, i: int, j: int, family: str) -> Tuple[int, int]:
        """Индекс предшественника ``n^-_f`` по нити ``family`` (меньший τ)."""
        if family in self._THREAD_X:
            return (int(i) + 1, int(j))
        if family in self._THREAD_Y:
            return (int(i), int(j) - 1)
        raise ValueError(f"неизвестная нить семейства: {family!r}")

    def _thread_succ_index(self, i: int, j: int, family: str) -> Tuple[int, int]:
        """Индекс преемника ``n^+_f`` по нити ``family`` (больший τ)."""
        if family in self._THREAD_X:
            return (int(i) - 1, int(j))
        if family in self._THREAD_Y:
            return (int(i), int(j) + 1)
        raise ValueError(f"неизвестная нить семейства: {family!r}")

    def has_thread_predecessor(self, i: int, j: int, family: str) -> bool:
        """``n^-_f ≠ ∅``: предшественник по нити ``family`` лежит в области."""
        ii, jj = self._thread_pred_index(i, j, family)
        return self.is_from_center(ii, jj)

    def has_thread_successor(self, i: int, j: int, family: str) -> bool:
        """``n^+_f ≠ ∅``: преемник по нити ``family`` лежит в области."""
        ii, jj = self._thread_succ_index(i, j, family)
        return self.is_from_center(ii, jj)

    def has_thread_neighbours(self, i: int, j: int, family: str) -> bool:
        """``Mid_f`` в индексной форме: оба соседа по нити ``family`` (§5.6.3.2)."""
        return (self.has_thread_predecessor(i, j, family)
                and self.has_thread_successor(i, j, family))

    def mid_thread(self, point: Point, family: Optional[str] = None) -> bool:
        """Пер-семейный ``Mid_f(point)`` (§5.6.3.2): ``(n^-_f≠∅)∧(n^+_f≠∅)``.

        Опирается на **индексы/смежность** (``is_from_center``), а не только на
        координаты (R1). ``family=None`` → конъюнкция обеих нитей (эквивалент
        «внутренности», Следствие 11.2). Для точек вне сетки — документированный
        координатный fallback ``S0<σ<S1 ∧ T0<τ<T1``.
        """
        idx = self._point_index.get(point)
        if idx is None:
            s, t = point[0], point[1]
            return (self.S0 < s < self.S1) and (self.T0 < t < self.T1)
        i, j = idx
        if family in self._THREAD_X or family in self._THREAD_Y:
            return self.has_thread_neighbours(i, j, family)
        return (self.has_thread_neighbours(i, j, 'x')
                and self.has_thread_neighbours(i, j, 'y'))

    def collect_thread_missing(self, i: int, j: int, start: bool) -> Tuple[bool, bool]:
        """``(y_missing, x_missing)`` — отсутствие соседа по нити на слое."""
        if start:
            return (not self.has_thread_predecessor(i, j, 'y'),
                    not self.has_thread_predecessor(i, j, 'x'))
        return (not self.has_thread_successor(i, j, 'y'),
                not self.has_thread_successor(i, j, 'x'))

    def _resolve_layer_class(self, start: bool, y_missing: bool, x_missing: bool,
                             point: Point) -> NodeClass:
        """Разрешить класс слоя ПЕР-УЗЛОВО по нити (§5.6.3.2, R3).

        ``y_missing``/``x_missing`` — отсутствие соседа (``n^-_f`` при
        ``τ=T0``, ``n^+_f`` при ``τ=T1``). Если нить различима — берётся её
        класс. При вырожденности (на входном/выходном слое **обе** нити дают
        ``∅``, Утв.11.3) — соглашение по стороне σ как ``tie-break`` цветовой
        карты (на покрытие κ не влияет, §11.2/§11.7).
        """
        if start:
            cls_l, cls_r = NodeClass.START_L, NodeClass.START_R
            cls_y, cls_x = NodeClass.START_L, NodeClass.START_R
        else:
            cls_l, cls_r = NodeClass.FINAL_L, NodeClass.FINAL_R
            # имена групп финального слоя: ``final_l`` ← нить x, ``final_r`` ← y
            cls_y, cls_x = NodeClass.FINAL_R, NodeClass.FINAL_L
        if y_missing and not x_missing:
            return cls_y
        if x_missing and not y_missing:
            return cls_x
        return cls_l if point[0] <= self.Sc else cls_r

    def _layer_class(self, point: Point, idx: Optional[Tuple[int, int]],
                     start: bool) -> NodeClass:
        """Класс слоя: пер-узлово по нити, если известен индекс (R3)."""
        if idx is None:
            # point-only fallback (вне контекста сетки): соглашение по стороне.
            if start:
                return (NodeClass.START_L if point[0] <= self.Sc
                        else NodeClass.START_R)
            return (NodeClass.FINAL_L if point[0] <= self.Sc
                    else NodeClass.FINAL_R)
        i, j = idx
        y_missing, x_missing = self.collect_thread_missing(i, j, start)
        return self._resolve_layer_class(start, y_missing, x_missing, point)

    def _classify(self, point: Point, idx: Optional[Tuple[int, int]]) -> NodeClass:
        s, t = point[0], point[1]
        if s == self.S0:
            return NodeClass.BOUNDARY_LEFT
        if s == self.S1:
            return NodeClass.BOUNDARY_RIGHT
        if t == self.T0:
            return self._layer_class(point, idx, start=True)
        if t == self.T1:
            return self._layer_class(point, idx, start=False)
        return NodeClass.CENTER

    def classify(self, point: Point) -> NodeClass:
        """Класс узла в точке ``point`` (RELEASE_v2 §4.5).

        Приоритет: **граница** ``σ=S0``/``σ=S1`` → потом входной слой
        ``τ=T0`` (start) → потом выходной слой ``τ=T1`` (final) → иначе
        ``CENTER``.

        Класс ``START_*``/``FINAL_*`` разрешается **пер-узлово по нити**
        (через индекс ``(i,j)`` и смежность, R3); ``l``/``r`` — метки семейств,
        не «лево/право». Если точка не сопоставлена индексу (вне контекста
        сетки), используется документированный fallback по стороне ``σ``
        (tie-break цвета; на покрытие κ не влияет).
        """
        return self._classify(point, self._point_index.get(point))

    def classify_index(self, i: int, j: int,
                       point: Optional[Point] = None) -> NodeClass:
        """Класс узла по индексам ``(i, j)`` (пер-узловое разрешение, R3).

        ``point`` опционален: при отсутствии вычисляется из индексов.
        """
        if point is None:
            s, t = (float(x) for x in normalize_float(
                self.__L @ np.array([i, j]) + self.__v))
            point = Point(s, t)
        return self._classify(point, (int(i), int(j)))

    def classify_node(self, node) -> NodeClass:
        """Класс узла ``Node`` (пер-узловое разрешение по его точке, R3)."""
        return self._classify(node.point, self._point_index.get(node.point))

    def all_nodes(self) -> List[Node]:
        """Уникальные узлы сетки (объединение всех групп, без дублей по точке)."""
        seen: Dict[Point, Node] = {}
        for group in _GROUPS:
            for node in getattr(self, 'nodes_' + group):
                seen.setdefault(node.point, node)
        return list(seen.values())

    # ------------------------------------------------------------- accessors
    def get_center_node(self, i: int, j: int) -> Node:
        return self.center[(int(i), int(j))]

    def get_left_node(self, i: int, j: int) -> Node:
        return self.final_l[(int(i), int(j))]

    def get_right_node(self, i: int, j: int) -> Node:
        return self.final_r[(int(i), int(j))]

    def get_center_node_left(self, i: int, j: int) -> Node:
        if self.is_from_center(i, j - 1):
            return self.center[(int(i), int(j - 1))]
        return self.start_l[(int(i), int(j))]

    def get_center_node_right(self, i: int, j: int) -> Node:
        if self.is_from_center(i + 1, j):
            return self.center[(int(i + 1), int(j))]
        return self.start_r[(int(i), int(j))]

    def get_s0_node_left(self, i: int, j: int) -> Node:
        if self.is_from_center(i + 1, j - 1):
            return self.center[(int(i + 1), int(j - 1))]
        return self.start_l[(int(i), int(j))]

    def get_s1_node_right(self, i: int, j: int) -> Node:
        if self.is_from_center(i + 1, j - 1):
            return self.center[(int(i + 1), int(j - 1))]
        return self.start_r[(int(i), int(j))]

    # ------------------------------------------------- конъюгатные (обратные)
    def get_center_conj_node(self, i: int, j: int) -> Node:
        return self.center[(int(i), int(j))]

    def get_final_l_conj_node(self, i: int, j: int) -> Node:
        return self.final_l[(int(i), int(j))]

    def get_final_r_conj_node(self, i: int, j: int) -> Node:
        return self.final_r[(int(i), int(j))]

    def get_left_conj_node(self, i: int, j: int) -> Node:
        return self.start_l[(int(i), int(j))]

    def get_right_conj_node(self, i: int, j: int) -> Node:
        return self.start_r[(int(i), int(j))]

    def get_center_node_conj_left(self, i: int, j: int) -> Node:
        if self.is_from_center(i - 1, j):
            return self.center[(int(i - 1), int(j))]
        return self.final_l[(int(i), int(j))]

    def get_center_node_conj_right(self, i: int, j: int) -> Node:
        if self.is_from_center(i, j + 1):
            return self.center[(int(i), int(j + 1))]
        return self.final_r[(int(i), int(j))]

    def get_s0_node_conj_left(self, i: int, j: int) -> Node:
        if self.is_from_center(i - 1, j + 1):
            return self.center[(int(i - 1), int(j + 1))]
        return self.final_l[(int(i), int(j))]

    def get_s1_node_conj_right(self, i: int, j: int) -> Node:
        if self.is_from_center(i - 1, j + 1):
            return self.center[(int(i - 1), int(j + 1))]
        return self.final_r[(int(i), int(j))]

    # -------------------------------------------------------------- geometry
    def get_stxy_c_3node(self, p1: Point, st1, p2: Point, st2, p3: Point, c: float):
        """Точка выхода характеристики (наклон c) из p3 на прямую p1-p2.

        Возвращает (Point, state) — координату и линейно проинтерполированное
        состояние (np.ndarray произвольной размерности или float).
        """
        if p1[1] == p2[1]:
            if p3[1] == p2[1]:
                return p1, np.asarray(st1, dtype=float)
            raise ValueError("Невозможно интерполировать: p1[1] == p2[1] != p3[1]")
        if p1[1] > p2[1]:
            raise ValueError("Ожидается p1[1] <= p2[1]")

        c12 = (p1[0] - p2[0]) / (p1[1] - p2[1])
        t = 1 / (c12 - c) * (c12 * p1[1] - c * p3[1] + p3[0] - p1[0])
        alpha = (t - p1[1]) / (p2[1] - p1[1])
        s = p1[0] + alpha * (p2[0] - p1[0])

        a1 = np.asarray(st1, dtype=float)
        a2 = np.asarray(st2, dtype=float)
        return Point(s, t), a1 + alpha * (a2 - a1)

    # ------------------------------------------------------------- borders
    def get_border(self, type_border: str = 'start', sort_t: bool = False,
                   sort_s: bool = False) -> List[Node]:
        if type_border in ('left', 'right'):
            target = self.S0 if type_border == 'left' else self.S1
            nodes = [node for group in _GROUPS for node in getattr(self, 'nodes_' + group)
                     if node.point[0] == target]
        elif type_border == 'final':
            nodes = list(self.nodes_final_l) + list(self.nodes_final_r)
        elif type_border == 'start':
            nodes = list(self.nodes_start_l) + list(self.nodes_start_r)
        else:
            raise ValueError(f"Неизвестная граница: {type_border}")

        if sort_s:
            nodes = [nodes[k] for k in np.argsort([n.point[0] for n in nodes])]
        if sort_t:
            nodes = [nodes[k] for k in np.argsort([n.point[1] for n in nodes])]
        return nodes
