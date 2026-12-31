"""Контракт схем вычислений — реализовано в M2.

Здесь живут:

   * ``Scheme`` (ABC) — контракт ``S = (id, Π_S, Φ_S, p_S, stab_S, prio_S)``;
     ``applies``/``step`` — ``@abstractmethod``; ``residual``/``initial_guess``/
     ``bind`` — обычные методы (заглушечная семантика до M3/M4);
   * ``SchemeContext`` (+ контейнер ``Neighbours``) — всё для шага одного узла;
   * ``SchemeSet`` — реестр (``register``/``scheme_for``/``default``) + покрытие
     κ(n) и диагностика ``coverage``/``validate``/``color`` (M3);
   * ``Diagnostics``/``NodeColor`` — данные диагностики покрытия (M3).

Полная спецификация — в ``schemes/__init__.py`` (разделы 2–5).

АНТИ-ЦИКЛ (RELEASE_v2 §3.2): этот модуль импортирует только stdlib/``typing``/
``numpy`` и ``system.node.NodeClass``; ``System``/``Node``/``Point``/
``CharacteristicMesh`` — под ``TYPE_CHECKING``. Нулевые runtime-циклы
(``system.node`` не импортирует ``schemes``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from ..system.node import NodeClass

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from ..system.system import System
    from ..system.node import Node
    from ..core.point import Point
    from ..mesh.mesh import CharacteristicMesh


# ============================================================================
# Neighbours — стенсил узла вдоль характеристик (RELEASE_v2 §5.1)
# ============================================================================
class Neighbours:
    """Стенсил узла: соседи вдоль характеристик (каждый — ``Node`` или ``None``).

    Поля (см. ``schemes/__init__.py`` §3; семантика сверена с решателем
    ``solvers/solver.py`` — ``center_solve``/``left_solve``/``right_solve``):

      * ``left``  — входящая по ``+C2`` (нить ``y``, ``i=const``; предшественник
        ``(i, j-1)``) на предыдущем слое → ``*_solve: st_l``;
      * ``right`` — входящая по ``-C1`` (нить ``x``, ``j=const``; предшественник
        ``(i+1, j)``) на предыдущем слое → ``*_solve: st_r``;
      * ``prev``  — тот же граничный узел предыдущего слоя → ``boundary_ode_step``;
      * ``char``  — приходящая характеристика границы → ``boundary_*_step``.

    То есть ``st_l`` — предшественник по ``y`` (λ=+c2), ``st_r`` — по ``x``
    (λ=−c1) (ср. ``TrapezoidalSolver``: строка ``x`` берёт ``st_r``, строка
    ``y`` — ``st_l``). ``l``/``r`` — метки семейств, не «лево/право».

    Контейнер-носитель без зависимостей; заполняется блоком-владельцем.
    """

    __slots__ = ('left', 'right', 'prev', 'char')

    def __init__(self, left: Optional['Node'] = None,
                 right: Optional['Node'] = None,
                 prev: Optional['Node'] = None,
                 char: Optional['Node'] = None) -> None:
        self.left = left
        self.right = right
        self.prev = prev
        self.char = char

    def __repr__(self) -> str:
        def tag(n):
            return 'None' if n is None else f'Node({tuple(n.point)})'
        return (f"Neighbours(left={tag(self.left)}, right={tag(self.right)}, "
                f"prev={tag(self.prev)}, char={tag(self.char)})")


# ============================================================================
# SchemeContext — носитель данных шага (RELEASE_v2 §5.1)
# ============================================================================
@dataclass
class SchemeContext:
    """Всё, что нужно, чтобы посчитать ОДИН узел (``ctx.node``).

    Строится БЛОКОМ-владельцем (только блок знает индексы ``(i, j)`` и умеет
    вызвать mesh-аксессоры), а НЕ ``System``/``SchemeSet``.
    """

    system: Optional['System'] = None
    node: Optional['Node'] = None
    point: Optional['Point'] = None
    neighbours: Neighbours = field(default_factory=Neighbours)
    dt: Optional[float] = None
    side: Optional[str] = None
    kind: Optional[str] = None
    value: Optional[float] = None
    mesh: Optional['CharacteristicMesh'] = None
    owner: Optional[object] = None
    prev_node: Optional['Node'] = None
    # --- M3: данные для одношаговых семейств (Эйлер/RK) по нити -----------
    # ``rhs`` — правая часть ОДУ вдоль нити ``u'=g(τ,u)`` (§5.6.4.1);
    # ``y_prev`` — состояние предшественника (``u_n``); ``tau`` — слой τ(n)
    # (по умолчанию берётся ``point[1]``). Заполняет блок-владелец.
    rhs: Optional[Callable[[float, np.ndarray], np.ndarray]] = None
    y_prev: Optional[np.ndarray] = None
    tau: Optional[float] = None
    # M6b: правая часть в СТАДИЙНОЙ точке ``(σ,τ)`` — ``G(σ, τ, u) -> ndarray``.
    # Нужна нитевому драйверу (``families.coupled_step``): связь берётся вдоль
    # СВОЕЙ характеристики, ``B/F`` — в стадийной ``σ`` (math/13 §13.2.5).
    # Заполняется ``HypDiff`` ТОЛЬКО для схем с флагом ``family_data`` (у
    # ``DefaultScheme``/``BoundaryStep`` флага нет ⇒ поле остаётся ``None``).
    rhs_field: Optional[Callable[[float, float, np.ndarray], np.ndarray]] = None

    def __post_init__(self) -> None:
        # ``point`` по умолчанию — точка узла (legacy-функции берут ``Point``).
        if self.point is None and self.node is not None:
            self.point = self.node.point


# ============================================================================
# Scheme (ABC) — контракт S = (id, Π_S, Φ_S, p_S, stab_S, prio_S)
# ============================================================================
class Scheme(ABC):
    """Абстрактная схема дискретизации ОДНОГО узла из соседей по характеристикам.

    Схема привязана К УЗЛУ (per-node), НЕ к блоку: ``applies(node, mesh)`` и
    ``System.scheme_for(node, mesh)`` принимают узел; одна схема покрывает
    произвольное подмножество узлов.

    Атрибуты уровня класса (наследник переопределяет):

      * ``id``       — уникальный строковый идентификатор (например ``'trapezoid'``);
      * ``name``     — человекочитаемое имя;
      * ``family``   — семейство: ``'trapezoid'``/``'euler'``/``'runge_kutta'``/...;
      * ``priority`` — приоритет разрешения конфликтов покрытия (default — низший);
      * ``order``    — порядок аппроксимации ``p_S`` (default 2);
      * ``stable``   — признак A-устойчивости ``stab_S`` (default True).

    В M2 абстрактны только ``applies`` (Π_S) и ``step`` (Φ_S); ``residual``/
    ``initial_guess``/``bind`` — обычные методы с заглушечной семантикой.
    """

    id: str = ''
    name: str = ''
    family: str = ''
    priority: int = 0
    order: int = 2
    stable: bool = True

    def __init__(self) -> None:
        # Lifecycle (см. ``bind``): привязанная система/адаптер.
        self.system: Optional['System'] = None
        self.solver: Optional[object] = None

    # ----------------------------------------------------------------- Π_S / Φ_S
    @abstractmethod
    def applies(self, node: 'Node', mesh: 'CharacteristicMesh') -> bool:
        """Π_S(node) — PER-NODE предикат применимости схемы (сигнатура фиксирована)."""

    @abstractmethod
    def step(self, ctx: SchemeContext) -> np.ndarray:
        """Φ_S — посчитать значение текущего узла ``ctx.node`` по стенсилу соседей.

        Возвращает ``np.ndarray`` той же формы и порядка компонент, что писал
        legacy-код.
        """

    # --------------------------------------------------------------- зацепки M4
    def residual(self, ctx: SchemeContext) -> float:
        """Мера несходимости слоя. ``0.0`` = «однопроходная/сразу сошлась».

        Реальная семантика (итеративное согласование) — M4. В M2 — заглушка.
        """
        return 0.0

    def stencil_nodes(self, node: 'Node',
                      mesh: 'CharacteristicMesh'):
        """Узлы стенсила ``S^-(n)`` — для проверки условия C3 (§5.6.3.3, R6).

        C3: «согласованность цепочки — ``sch(n)`` применима к своему стенсилу».
        ``validate`` проверяет, что каждый узел стенсила выбранной схемы хотя бы
        кем-то покрыт (``κ≠∅``). По умолчанию ``None`` — стенсил схеме неизвестен,
        проверка C3 пропускается (условие вырождено-истинно).

        Конкретные схемы (семейства ``ExplicitEuler``/``RK`` с нитью, будущий
        ``BoundaryStep``) заполняют стенсил в **M4**, когда блок-владелец даёт
        индексы/смежность; здесь оставлена только зацепка.
        """
        return None

    def initial_guess(self, ctx: SchemeContext) -> np.ndarray:
        """Стартовое приближение: значение того же узла с предыдущего слоя,
        иначе нули (размерность ``X`` системы, если известна).

        Заглушка до M4.
        """
        node = ctx.prev_node if ctx.prev_node is not None else ctx.node
        if node is not None and 'X' in node:
            val = node['X']
            if val is not None:
                return np.asarray(val, dtype=float)
        dim = 0
        if ctx.system is not None:
            try:
                dim = int(ctx.system.dim('X'))
            except Exception:
                dim = 0
        return np.zeros(dim)

    # ------------------------------------------------------------- lifecycle
    def bind(self, system: 'System', solver: Optional[object] = None) -> None:
        """Привязать систему/адаптер. ``DefaultScheme`` строит здесь решатель."""
        self.system = system
        if solver is not None:
            self.solver = solver
        return None

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(id={self.id!r}, family={self.family!r}, "
                f"priority={self.priority}, order={self.order}, stable={self.stable})")


# ============================================================================
# Цветовая диагностика и отчёт покрытия (RELEASE_v2 §5.6.3.3, §5.6.3.4)
# ============================================================================
# Каноническая палитра классов узлов (индексы — «данные» для M7/viz; сама
# отрисовка — M7). ``grey``/``red`` — особые состояния покрытия.
CLASS_COLOR: Dict['NodeClass', int] = {
    NodeClass.CENTER: 1,
    NodeClass.START_L: 2,
    NodeClass.START_R: 3,
    NodeClass.FINAL_L: 4,
    NodeClass.FINAL_R: 5,
    NodeClass.BOUNDARY_LEFT: 6,
    NodeClass.BOUNDARY_RIGHT: 7,
}
COLOR_MISSING = 'grey'    # κ = ∅ — «схема не задана»
COLOR_CONFLICT = 'red'    # |κ| > 1 при равных максимальных приоритетах


@dataclass(frozen=True)
class NodeColor:
    """Цвет узла как ДАННЫЕ (для ``viz.plot_scheme_map``, M7).

    * ``status`` — ``'ok'`` | ``'missing'`` (κ=∅) | ``'conflict'`` (неоднозначно);
    * ``color``  — ``CLASS_COLOR[NodeClass]`` (1..7) либо ``COLOR_MISSING``/
      ``COLOR_CONFLICT``;
    * ``node_class`` — ``NodeClass`` узла (или ``None``);
    * ``scheme`` — выбранная схема (``sch(n)``) или ``None``;
    * ``schemes`` — покрытие κ(n) (frozenset).
    """

    status: str
    color: object
    node_class: Optional['NodeClass'] = None
    scheme: Optional[Scheme] = None
    schemes: frozenset = frozenset()


@dataclass
class Diagnostics:
    """Отчёт ``SchemeSet.validate(mesh)`` (RELEASE_v2 §5.6.3.3, §6.4.6).

    Поля-списки содержат узлы; ключи ``Dict`` — точки (``Point``).
    ``ok`` ⟺ нет узлов без схемы (κ=0), нет конфликтов (неоднозначный argmax)
    и нет нарушений C3 (узел стенсила выбранной схемы не покрыт).

    ``chain`` — нарушения C3 (R6): пары ``(узел n, узел стенсила)``, где
    ``sch(n)`` ссылается на непокрытый узел стенсила.
    """

    mesh: Optional['CharacteristicMesh'] = None
    coverage: Dict['Point', Set[Scheme]] = field(default_factory=dict)
    node_class: Dict['Point', 'NodeClass'] = field(default_factory=dict)
    color: Dict['Point', NodeColor] = field(default_factory=dict)
    scheme: Dict['Point', Optional[Scheme]] = field(default_factory=dict)
    missing: List['Node'] = field(default_factory=list)     # κ = ∅
    conflicts: List['Node'] = field(default_factory=list)   # неоднозначный sch(n)
    chain: List[Tuple['Node', 'Node']] = field(default_factory=list)  # C3 (R6)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.conflicts and not self.chain

    def __bool__(self) -> bool:  # ``assert sys.validate(mesh)``
        return self.ok

    def __repr__(self) -> str:
        n_ok = len(self.coverage) - len(self.missing) - len(self.conflicts)
        return (f"Diagnostics(nodes={len(self.coverage)}, ok={n_ok}, "
                f"missing={len(self.missing)}, conflicts={len(self.conflicts)}, "
                f"chain={len(self.chain)}, ok_flag={self.ok})")


# ============================================================================
# SchemeSet — реестр + покрытие κ(n) и диагностика (M3)
# ============================================================================
class SchemeSet:
    """Набор схем; схема выбирается по предикатам Π_S(node) и приоритету.

    Реестр (``register``/``scheme_for``/``default``) — M2; покрытие κ(n)
    (``coverage``) и диагностика (``validate``/``color``) — M3.
    """

    def __init__(self, schemes: Optional[List[Scheme]] = None) -> None:
        self._schemes: List[Scheme] = list(schemes) if schemes else []
        # M6: селектор ``sel(node, mesh) -> bool`` рядом со схемой (параллельный
        # список). ``None`` = catch-all (Π_S^eff ≡ Π_S). Селектор лишь СУЖАЕТ
        # множество узлов; сам ``Scheme.applies`` НЕ мутируется (R1/§5.3).
        self._selectors: List[Optional[object]] = [None] * len(self._schemes)

    # ------------------------------------------------------------------ реестр
    @property
    def schemes(self) -> List[Scheme]:
        return list(self._schemes)

    def register(self, scheme: Scheme, sel: Optional[object] = None) -> None:
        """Добавить схему в набор (повторный ``id`` заменяет прежнюю).

        ``sel`` — необязательный селектор узла ``sel(node, mesh) -> bool``
        (M6, ``Π_S^eff = sel(node) ∧ S.applies(node, mesh)``). ``None`` —
        catch-all (обратная совместимость M2/M3).
        """
        for idx, existing in enumerate(self._schemes):
            if existing.id == scheme.id:
                self._schemes[idx] = scheme
                self._selectors[idx] = sel
                return None
        self._schemes.append(scheme)
        self._selectors.append(sel)
        return None

    def _selects(self, idx: int, node, mesh) -> bool:
        """``Π_S^eff``: селектор узла (если есть) ∧ применимость схемы (§5.3)."""
        sel = self._selectors[idx]
        if sel is not None and not sel(node, mesh):
            return False
        return self._schemes[idx].applies(node, mesh)

    def _applicable(self, node: 'Node',
                    mesh: 'CharacteristicMesh') -> List[Scheme]:
        """Схемы с ``Π_S^eff(node)`` (селектор ∧ ``applies``)."""
        return [s for idx, s in enumerate(self._schemes)
                if self._selects(idx, node, mesh)]

    def scheme_for(self, node: 'Node', mesh: 'CharacteristicMesh') -> Optional[Scheme]:
        """S с МАКСИМАЛЬНЫМ ``priority`` среди ``{S : Π_S^eff(node)}``.

        При ``κ(n) = ∅`` возвращает ``None``.
        """
        applicable = self._applicable(node, mesh)
        if not applicable:
            return None
        return max(applicable, key=lambda s: s.priority)

    @classmethod
    def default(cls) -> 'SchemeSet':
        """Набор с единственной схемой по умолчанию (``DefaultScheme``)."""
        from .default import DefaultScheme
        return cls([DefaultScheme()])

    # ------------------------------------------------------- покрытие κ и диаг.
    def coverage(self, node: 'Node', mesh: 'CharacteristicMesh') -> Set[Scheme]:
        """κ(n) = ``{S : Π_S^eff(n)}`` (§5.6.3.3; селектор — M6)."""
        return {s for idx, s in enumerate(self._schemes)
                if self._selects(idx, node, mesh)}

    def _tied_top(self, kappa: Set[Scheme]) -> List[Scheme]:
        """Схемы с максимальным ``priority`` (кандидаты на ``sch(n)``)."""
        top = max(s.priority for s in kappa)
        return [s for s in kappa if s.priority == top]

    def color(self, node: 'Node', mesh: 'CharacteristicMesh') -> NodeColor:
        """Цвет узла как данные (§5.6.3.4): серый «не задана», красный
        «конфликт» либо цвет класса (1..7). Отрисовка — M7.
        """
        kappa = self.coverage(node, mesh)
        cls = None if mesh is None else mesh.classify(node.point)
        if not kappa:
            return NodeColor('missing', COLOR_MISSING, cls, None,
                             frozenset())
        tied = self._tied_top(kappa)
        if len(tied) > 1:
            return NodeColor('conflict', COLOR_CONFLICT, cls, None,
                             frozenset(kappa))
        scheme = tied[0]
        color = CLASS_COLOR.get(cls, 'grey') if cls is not None else 'grey'
        return NodeColor('ok', color, cls, scheme, frozenset(kappa))

    def _check_chain(self, node: 'Node', scheme: Scheme,
                     mesh: 'CharacteristicMesh') -> Optional['Node']:
        """C3 (§5.6.3.3, R6): ``sch(n)`` применима к своему стенсилу.

        Схема может объявить стенсил ``S^-(n)`` через ``stencil_nodes``; если
        хоть один узел стенсила не покрыт (``κ=∅``), возвращается он. ``None``
        в ``stencil_nodes`` (по умолчанию) — проверка пропускается.
        """
        stencil_fn = getattr(scheme, 'stencil_nodes', None)
        if not callable(stencil_fn):
            return None
        try:
            stencil = stencil_fn(node, mesh)
        except Exception:
            return None
        for sn in (stencil or ()):
            if sn is not None and not self.coverage(sn, mesh):
                return sn
        return None

    def validate(self, mesh: 'CharacteristicMesh') -> Diagnostics:
        """Диагностика покрытия по всем узлам сетки (§5.6.3.3, §6.4.6).

        Для каждого узла вычисляется κ(n); узлы с ``|κ|=0`` попадают в
        ``missing`` (серые «схема не задана»), с неоднозначным ``argmax prio`` —
        в ``conflicts`` (красные). ``sch(n)=argmax prio`` — при единственном
        максимуме. Дополнительно проверяется C3: если схема объявляет стенсил
        (``Scheme.stencil_nodes``), его непокрытые узлы попадают в ``chain``
        (R6; полное заполнение стенсила — M4). Никогда не бросает при пробелах.
        """
        diag = Diagnostics(mesh=mesh)
        nodes = mesh.all_nodes() if mesh is not None else []
        for node in nodes:
            p = node.point
            kappa = self.coverage(node, mesh)
            cls = mesh.classify(p) if mesh is not None else None
            diag.coverage[p] = kappa
            diag.node_class[p] = cls
            if not kappa:
                diag.missing.append(node)
                diag.scheme[p] = None
                diag.color[p] = NodeColor('missing', COLOR_MISSING, cls,
                                          None, frozenset())
                continue
            tied = self._tied_top(kappa)
            if len(tied) > 1:
                diag.conflicts.append(node)
                diag.scheme[p] = None
                diag.color[p] = NodeColor('conflict', COLOR_CONFLICT, cls, None,
                                          frozenset(kappa))
                continue
            scheme = tied[0]
            diag.scheme[p] = scheme
            diag.color[p] = NodeColor(
                'ok', CLASS_COLOR.get(cls, 'grey'), cls, scheme,
                frozenset(kappa))
            missing_stencil = self._check_chain(node, scheme, mesh)
            if missing_stencil is not None:
                diag.chain.append((node, missing_stencil))
        return diag


# ============================================================================
# @scheme — декоратор класса Scheme (M6, §6.4.5)
# ============================================================================
# Модульный реестр классов схем по ``id`` (для ``@scheme``). ``sys.use``
# принимает ЭКЗЕМПЛЯР схемы (без изменений); реестр — только для объявления.
SCHEME_REGISTRY: Dict[str, type] = {}


def scheme(id: str, name: Optional[str] = None, family: Optional[str] = None,
           priority: Optional[int] = None):
    """Декоратор класса ``Scheme``: ставить ``cls.id`` (+override) и регистрировать.

    Использование (§6.4.5)::

        from cascadoc_new.schemes import Scheme, scheme

        @scheme('my_id')
        class MyScheme(Scheme):
            ...

    Возвращает сам класс; класс попадает в модульный :data:`SCHEME_REGISTRY`.
    ``sys.use`` по-прежнему принимает экземпляр, а не класс.
    """

    def _decorate(cls):
        cls.id = id
        if name is not None:
            cls.name = name
        if family is not None:
            cls.family = family
        if priority is not None:
            cls.priority = int(priority)
        SCHEME_REGISTRY[id] = cls
        return cls

    return _decorate


__all__ = ['Scheme', 'SchemeContext', 'SchemeSet', 'Neighbours',
           'Diagnostics', 'NodeColor', 'CLASS_COLOR', 'COLOR_MISSING',
           'COLOR_CONFLICT', 'scheme', 'SCHEME_REGISTRY']
