from abc import ABC, abstractmethod
from typing import Callable, Dict, Tuple, Optional, Union
import numpy as np
from .point import Point
from .utils import normalize_float


class Variable(ABC):
    name: str
    dim: int

    def __init__(self, name: str, dim: int = 1):
        self.name = name
        self.dim = dim

    @abstractmethod
    def at(self, point: Point) -> Optional[Union[float, np.ndarray]]:
        ...


class AnalyticVariable(Variable):
    """f(point) = expression(point). Вычисляется на лету.

    Можно передать либо функцию ``fn(point)``, либо константу (число/массив) —
    тогда она будет возвращаться в любой точке.

    dim=1 → fn возвращает float
    dim=2 → fn возвращает np.ndarray shape (2,)  (напр. вектор F)
    """

    def __init__(self, name: str, fn: Union[Callable, float, int, np.ndarray],
                 dim: Union[int, Tuple[int, ...]] = 1):
        super().__init__(name, dim if isinstance(dim, int) else dim[0])
        if callable(fn):
            self.fn = fn
        else:
            value = fn
            self.fn = lambda point, _value=value: _value

    def at(self, point: Point) -> Union[float, np.ndarray]:
        return self.fn(point)


class NumericVariable(Variable):
    """Численная: хранит значения в узлах сетки.

    dim — размерность вектора на узле. Ключ — координаты точки.
    """

    def __init__(self, name: str, dim: int = 1):
        super().__init__(name, dim)
        self._data: Dict[Tuple[float, ...], np.ndarray] = {}

    @staticmethod
    def _key(point: Point) -> Tuple[float, ...]:
        return tuple(normalize_float(list(point.coords)))

    def at(self, point: Point) -> Optional[np.ndarray]:
        return self._data.get(self._key(point))

    def store(self, point: Point, value: Union[np.ndarray, list, float]) -> None:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(self.dim)
        self._data[self._key(point)] = arr

    @property
    def storage(self) -> Dict[Tuple[float, ...], np.ndarray]:
        return self._data


class LinkingVariable(Variable):
    """Связывающая (linking) переменная: значение берётся из источника во время решения.

    Объявляется по имени и размерности, но без формулы. При запросе ``at(point)``
    читает значение из ``source`` — ``NumericVariable``, которая заполняется
    блоком-производителем в ходе ``System.solve()``.

    Потребитель (например ``HypBlock`` или ``DeferredBoundaryBlock``) получает
    значение по требованию, на том слое ``t``, где оно уже посчитано.

    Контракты доступа:
      * ``at(point)``  — строгий: бросает ``RuntimeError``, если система не
        привязана, источник не найден или значение ещё не посчитано;
      * ``peek(point)`` — непадающий: возвращает текущую оценку, если она
        доступна на данном слое, иначе ``None``. Предназначен для итеративного
        согласования связки (§8.2 плана v2, долг M5).

    Переименована из ``DeferredVariable`` (M1, §4.3/§10.1); старое имя сохранено
    как алиас ``DeferredVariable = LinkingVariable`` на переходный период.
    """

    def __init__(self, name: str, source_name: str, dim: int = 1):
        super().__init__(name, dim)
        self.source_name = source_name
        self._system = None

    def bind(self, system) -> None:
        self._system = system

    def at(self, point: Point) -> Optional[Union[float, np.ndarray]]:
        if self._system is None:
            raise RuntimeError(
                f"LinkingVariable '{self.name}' not bound to a System")
        source = self._system.variables.get(self.source_name)
        if source is None:
            raise RuntimeError(
                f"LinkingVariable '{self.name}': source "
                f"'{self.source_name}' not found")
        val = source.at(point)
        if val is None:
            raise RuntimeError(
                f"LinkingVariable '{self.name}': source "
                f"'{self.source_name}' has no value at {point}. "
                f"Producer block may not have run yet "
                f"(check block dependencies).")
        return val

    def peek(self, point: Point) -> Optional[Union[float, np.ndarray]]:
        """Непадающий доступ к текущей оценке значения (M5, §8.2).

        Возвращает текущее значение источника, если оно доступно на данном слое,
        иначе ``None``. В отличие от ``at``, не бросает исключений: непривязанная
        система, отсутствующий источник или ещё не посчитанное значение дают
        ``None``.
        """
        if self._system is None:
            return None
        source = self._system.variables.get(self.source_name)
        if source is None:
            return None
        return source.at(point)


# Обратная совместимость (§10.1): старое имя на переходный период.
DeferredVariable = LinkingVariable


def is_analytic(var: Variable) -> bool:
    """Вычисляемая (аналитическая) переменная."""
    return isinstance(var, AnalyticVariable)


def is_numeric(var: Variable) -> bool:
    """Численная переменная."""
    return isinstance(var, NumericVariable)


def is_linking(var: Variable) -> bool:
    """Связывающая (linking) переменная."""
    return isinstance(var, LinkingVariable)


# Алиас для обратной совместимости (§4.3).
is_deferred = is_linking
