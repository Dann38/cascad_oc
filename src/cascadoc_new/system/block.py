"""Базовый тип блока — единица композиции системы.

Система собирается из блоков (``System.blocks``). Каждый блок отвечает за
свою часть узлов и умеет решить их на заданном слое времени ``t``.
Блоки не хранят значения: узлы — это точки ``(s, t)``, а значения живут в
общих ``NumericVariable`` системы. Поэтому «интерфейс» между блоками — это
совпадающие точки: два блока, обращающиеся к ``Point(s, t)``, видят одну и
ту же ячейку хранилища. Отдельный объект ``Interface`` не нужен.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set

from .system import System


class Block(ABC):
    """Часть системы, решаемая послойно по времени ``t``."""

    # --- M4: контракт участия в итеративном согласовании слоя (§4.4, §8.2) ---
    # ``reads``/``writes`` — множества имён переменных; из них ``System``
    # выводит рёбра авто-зависимостей «производитель переменной → потребитель»
    # (P15). ``depends_on`` остаётся ручным override. Значения по умолчанию
    # пусты, поэтому legacy-блоки не порождают лишних рёбер (числа v1 не плывут).
    # Объявлены на уровне класса (наследник переопределяет); ``frozenset`` —
    # неизменяемый безопасный дефолт.
    reads: Set[str] = frozenset()
    writes: Set[str] = frozenset()

    def __init__(self, name: str, system: System) -> None:
        self.name = name
        self.system = system
        self._depends_on: List[str] = []
        # M2: владение схемой (per-node, НЕ per-block). Блок лишь хранит/отдаёт
        # схему, но НЕ выбирает её «сам» — см. ``get_scheme`` и §4.4 RELEASE_v2.
        self.scheme = None

    @property
    def depends_on(self) -> List[str]:
        """Имена блоков, которые должны быть решены раньше этого блока."""
        return list(self._depends_on)

    @depends_on.setter
    def depends_on(self, deps: List[str]) -> None:
        self._depends_on = list(deps)

    @property
    def provides(self) -> str:
        """Имя переменной, которую производит этот блок (или '')."""
        return ''

    @abstractmethod
    def layer_times(self) -> List[float]:
        """Времена слоёв, которые обрабатывает блок (порядок не важен)."""

    @abstractmethod
    def solve_layer(self, t: float) -> None:
        """Решить все свои узлы на слое ``t``."""

    def has_layer(self, t: float) -> bool:
        return any(layer == t for layer in self.layer_times())

    # ------------------------------------------------ M4: контракт итерации
    def residual(self, t: float) -> Optional[float]:
        """Мера несходимости блока на слое ``t`` (§4.4, §8.2).

        Возвращает ``|residual|`` (неотрицательное число) либо ``None``, если
        блок НЕ участвует в итеративном согласовании слоя и не умеет сообщать
        невязку. Дефолт ``None`` = «однопроходный блок» (числа v1 не меняются).

        ``System._solve_group`` использует максимум ``residual`` по блокам
        циклической группы как критерий остановки ``max|residual| < tol``.
        """
        return None

    def initial_guess(self, t: float) -> None:
        """Стартовое приближение слоя ``t`` (обычно — значение предыдущего слоя).

        Дефолт — no-op (блок сам хранит состояние; DAG-блоки начинают «с нуля»).
        Вызывается ``System._solve_group`` один раз перед итерациями.
        """
        return None

    def snapshot(self, t: float) -> Dict[str, object]:
        """Снимок состояния блока на слое ``t`` для контроля сходимости.

        Возвращает словарь ``{имя: значение}`` (значения — скаляры/``ndarray``)
        либо пустой словарь, если блок не участвует в итерации. ``System``
        сравнивает два последовательных снимка и считает ``delta`` как максимум
        покомпонентного изменения — критерий остановки, если ``residual`` не
        задана. Дефолт ``{}`` = «нет состояния для контроля».
        """
        return {}

    def contraction_estimate(self, t: float) -> Optional[float]:
        """Оценка локального фактора сжатия ``q`` (``ρ(M_GS)``) на слое ``t`` (R4).

        Возвращает неотрицательное число (оценку ``q`` итерации
        Gauss-Seidel на слое) либо ``None``, если оценка невычислима/не задана.
        Дефолт ``None`` = «нет оценки».

        ``System._solve_group`` агрегирует оценки по блокам циклической группы и
        при ``q >= 1`` выдаёт :class:`RuntimeWarning` (условие сходимости
        ``q<1``, ``RELEASE_v2`` §5.6.6.3, не проверяется молча). Это
        диагностический хук: он НЕ меняет математику метода и не влияет на
        DAG-быстрый путь.
        """
        return None

    def get_scheme(self, node, mesh):
        """Схема для узла ``node`` по реестру системы (per-node).

        Блок НЕ выбирает схему сам — он спрашивает реестр ``System.scheme_for``.
        В M2 только хранит/отдаёт: путь исполнения не меняется.
        """
        if self.scheme is not None:
            return self.scheme
        return self.system.scheme_for(node, mesh)

    def nodes(self, mesh):
        """Узлы, «представляемые» блоком (M6, для ``where``-селекторов).

        Дефолт — вся сетка (``mesh.all_nodes()``). Блоки-владельцы узкой части
        сетки переопределяют: ``HypDiff`` владеет всей сеткой (его собственный
        ``applies`` сузит до внутренности), ``ODE`` — узлами ``σ=s*``. Хук
        используется только разрешением селектора ``System.use(..., where=...)``
        и НЕ влияет на путь исполнения (R1: блок = «какие узлы и когда»).
        """
        if mesh is None:
            return []
        return mesh.all_nodes()

    def finalize(self, t_last: float) -> None:
        """Пост-шаг после решения всех слоёв (по умолчанию не нужен).

        Нужен, когда сборка узлов последнего слоя должна произойти после того,
        как соседние блоки закончат свои узлы на этом же слое ``t_last``.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


class DynamicBlock(Block):
    """Блок, задающий динамику (зацепка M5).

    Зарезервирован под ``HypDiff`` (гиперболический) и ``ODE`` (динамика
    ОДУ-связи) — RELEASE_v2 §4.4, §5.5, M5. В M2 поведение полностью
    наследуется от :class:`Block` (только ОБЪЯВЛЯЕТСЯ как зацепка); старые
    ``HypBlock``/``ODEBlock``/``PlainBoundaryBlock``/``CoupledBoundaryBlock``
    в M2 не трогаем.
    """

