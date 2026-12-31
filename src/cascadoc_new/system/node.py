from __future__ import annotations
from enum import Enum
from typing import TYPE_CHECKING, Optional, Union
import numpy as np
from ..core.point import Point
from ..core.variable import AnalyticVariable
from ..core.utils import normalize_float

if TYPE_CHECKING:
    from .system import System
    from ..mesh.mesh import CharacteristicMesh


class NodeClass(Enum):
    """Класс узла характеристической сетки (RELEASE_v2 §4.5).

    Значения (строки) совпадают с группами ``CharacteristicMesh`` (``start_l``
    и т.д.), чтобы диагностика/визуализация могли сопоставлять их напрямую.

    Приоритет ``mesh.classify`` — сначала граница, затем входной слой, затем
    выходной, иначе центр (§4.5). ``l``/``r`` — **метки семейств**
    характеристик, а не пространственные «лево/право».

    ``NodeClass`` — удобная реализация предикатов применимости (§5.6.3.2,
    ``schemes/predicates.py``): ``Init``/``Fin``/``BL``/``BR`` читаются по
    координатам, ``Mid_f`` — «середина характеристики» (внутренний узел).
    """

    CENTER = 'center'                # середина характеристик, S0 < σ < S1, T0 < τ < T1
    START_L = 'start_l'              # входной слой τ=T0 (семейство L)
    START_R = 'start_r'              # входной слой τ=T0 (семейство R)
    FINAL_L = 'final_l'              # выходной слой τ=T1 (семейство L)
    FINAL_R = 'final_r'              # выходной слой τ=T1 (семейство R)
    BOUNDARY_LEFT = 'boundary_left'  # σ=S0
    BOUNDARY_RIGHT = 'boundary_right'  # σ=S1

    # --------------------------------------------------- удобные группы классов
    @property
    def is_boundary(self) -> bool:
        return self in (NodeClass.BOUNDARY_LEFT, NodeClass.BOUNDARY_RIGHT)

    @property
    def is_start(self) -> bool:
        return self in (NodeClass.START_L, NodeClass.START_R)

    @property
    def is_final(self) -> bool:
        return self in (NodeClass.FINAL_L, NodeClass.FINAL_R)

    @property
    def is_center(self) -> bool:
        """``CENTER`` ⟺ узел-середина характеристики (``Mid_f``)."""
        return self is NodeClass.CENTER


class Node:
    """Точка на сетке с доступом к векторным переменным.

    Узел хранит только координаты (Point) и ссылку на System.
    Конструктор принимает единственный обязательный аргумент — ``Point``:
    никакого ``Node(s, t)``; координаты доступны как ``node.point[i]``.

    node['X']     → np.ndarray(dim,) — вектор состояния
    node['B11']   → float            — скаляр (dim=1)
    node['X'][k]  → float            — k-я компонента вектора
    node['X'] = np.array([x, y])
    """

    __slots__ = ('point', '_system')

    def __init__(self, point: Point, system: Optional['System'] = None):
        self.point = point
        self._system = system

    def __getitem__(self, name: str) -> Optional[Union[float, np.ndarray]]:
        if self._system is None:
            raise RuntimeError(f"{self!r}: no system attached")
        var = self._system.variables[name]
        val = var.at(self.point)
        if val is None:
            return None
        if var.dim == 1 and isinstance(val, np.ndarray) and val.ndim == 1:
            return val[0]
        return val

    def __setitem__(self, name: str, value: Union[float, np.ndarray, list]):
        if self._system is None:
            raise RuntimeError(f"{self!r}: no system attached")
        var = self._system.variables[name]
        if isinstance(var, AnalyticVariable):
            raise TypeError(f"Cannot store analytic variable '{name}'")
        var.store(self.point, value)

    def __contains__(self, name: str) -> bool:
        if self._system is None:
            return False
        return name in self._system.variables

    def is_computed(self, name: str) -> bool:
        var = self._system.variables[name]
        if isinstance(var, AnalyticVariable):
            return True
        key = tuple(normalize_float(list(self.point.coords)))
        return key in var._data

    def node_class(self, mesh: 'CharacteristicMesh') -> 'NodeClass':
        """Класс узла по классификации сетки (``mesh.classify(self.point)``).

        Удобный ``Node``-level доступ к классификации (§4.2/§4.5); сама логика
        живёт в ``mesh.classify``.
        """
        return mesh.classify(self.point)

    def __repr__(self):
        return f"Node({self.point!r})"
