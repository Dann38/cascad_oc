from __future__ import annotations
import heapq
import logging
import warnings
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ..core.variable import (Variable, AnalyticVariable, NumericVariable,
                             LinkingVariable)
from .node import Node
from ..core.point import Point


# R6: диагностика не должна «глотать» исключения невязки молча. Логгер модуля
# фиксирует ожидаемые (доменные) ошибки, а неожиданные — пробрасываются.
_log = logging.getLogger(__name__)

# R6: ожидаемые ошибки вычисления невязки/снимка в ходе итерации слоя —
# ``LinkingVariable.at`` (RuntimeError), отсутствующие имена (KeyError),
# ``None``-арифметика (TypeError), несоответствие форм (ValueError),
# выход за диапазон/переполнение (IndexError/FloatingPointError). Всё прочее
# (напр. ``ZeroDivisionError``, ошибки логики блока) НЕ перехватывается и
# пробрасывается наружу, чтобы не выдавать баг за «нет сигнала».
_EXPECTED_SIGNAL_ERRORS = (RuntimeError, KeyError, IndexError, ValueError,
                           TypeError, FloatingPointError)


class CyclicDependencyError(RuntimeError):
    """Граф зависимостей блоков содержит цикл (M4, G1, §8.2, ``ERROR.md`` §4).

    Бросается ``System._sort_blocks`` вместо молчаливого возврата
    ``result + remaining``: линейного топопорядка для цикла НЕ существует.
    Для циклических систем используйте ``System._scc_groups`` +
    ``System._solve_group`` (послойная итерация SCC).
    """

    def __init__(self, blocks) -> None:
        self.blocks = list(blocks)
        names = [getattr(b, 'name', repr(b)) for b in self.blocks]
        super().__init__(
            "Циклическая зависимость блоков: " + ", ".join(names) +
            ". Топологический порядок не существует; используйте SCC "
            "(_scc_groups/_solve_group) для послойной итерации.")


class ConvergenceSignalError(RuntimeError):
    """R2/R5: циклическая группа не предоставляет полного сигнала сходимости.

    Хотя бы один блок циклической группы не реализует ни ``residual(t)``, ни
    ``snapshot(t)``, поэтому итеративное согласование слоя не может гарантировать,
    что ЭТОТ блок удовлетворён к моменту ``converged=True`` (риск «ложной
    сходимости»: метрика доверяет единственному репортёру).

    По умолчанию ``System._solve_group`` **строг** и бросает это исключение.
    Осознанный лаг ``O(dt)`` (один проход) разрешается только явным флагом
    ``allow_lag=True`` (или ``solve(..., allow_lag=True)``); тогда выдаётся
    :class:`RuntimeWarning`, а результат помечается ``converged=False``.
    """

    def __init__(self, blocks, t: float) -> None:
        self.blocks = list(blocks)
        self.t = t
        names = [getattr(b, 'name', repr(b)) for b in self.blocks]
        super().__init__(
            "Циклическая группа не предоставляет сигнал сходимости "
            f"(residual/snapshot) от блоков: {', '.join(names)} на слое t={t}. "
            "Реализуйте Block.residual/snapshot/initial_guess либо разрешите "
            "лаг явным флагом allow_lag=True.")


class GroupResult(tuple):
    """Результат ``System._solve_group``: ``(iters, residual, converged)``.

    Именованные поля доступны как ``.iters``, ``.residual``, ``.converged``.
    """

    __slots__ = ()

    def __new__(cls, iters: int, residual: float, converged: bool):
        self = super().__new__(cls, (int(iters), float(residual), bool(converged)))
        return self

    @property
    def iters(self) -> int:
        return self[0]

    @property
    def residual(self) -> float:
        return self[1]

    @property
    def converged(self) -> bool:
        return self[2]

    def __repr__(self) -> str:
        return (f"GroupResult(iters={self.iters}, residual={self.residual:.3e}, "
                f"converged={self.converged})")


class _WhereSelector:
    """Предикат узла по ``where``-селектору (M6, §3.3).

    Ленивый: имена разрешаются в блоки→узлы при первом вызове (блоки могут быть
    добавлены ПОСЛЕ ``use``). Результат кэшируется по ``(id(mesh), len(blocks))``,
    поэтому ``validate`` по всей сетке делает ОДНУ пересборку, а не O(N²).

    Отсутствие цели (ни блок, ни переменная не представляют имя) → ОДИН
    ``RuntimeWarning`` и связка-пустышка (``validate`` НЕ должен бросать, §5.2).
    """

    __slots__ = ('_system', '_names', '_region', '_key', '_points', '_warned')

    def __init__(self, system, names, region) -> None:
        self._system = system
        self._names = tuple(names)
        self._region = region
        self._key = None
        self._points = frozenset()
        self._warned = False

    def _region_match(self, point, mesh) -> bool:
        r = self._region
        if r is None:
            return True
        if r in ('S0', 'left'):
            return point[0] == mesh.S0
        if r in ('S1', 'right'):
            return point[0] == mesh.S1
        return False

    def _rebuild(self, mesh) -> bool:
        """Пересобрать множество точек селектора; вернуть «цель отсутствует»."""
        sys = self._system
        points = set()
        missing = True
        for name in self._names:
            blocks = sys._blocks_representing(name)
            if blocks:
                missing = False
                for b in blocks:
                    for n in sys._block_nodes(b, mesh):
                        p = getattr(n, 'point', n)
                        if self._region_match(p, mesh):
                            points.add(p)
            elif name in sys.variables:
                missing = False
        self._points = frozenset(points)
        return missing

    def __call__(self, node, mesh) -> bool:
        if mesh is None:
            return True
        point = getattr(node, 'point', node)
        key = (id(mesh), len(self._system.blocks))
        if key != self._key:
            missing = self._rebuild(mesh)
            self._key = key
            if missing and not self._warned:
                self._warned = True
                warnings.warn(
                    f"System.use: where-селектор {self._names!r} не разрешён "
                    "(ни один блок/переменная не представляет эти имена) — "
                    "схема не покрывает узлов (no-op).", RuntimeWarning)
        return point in self._points


class System:
    def __init__(self, S=None, T=None):
        # M6: область/время системы (§3.1). ``System`` хранит ТОЛЬКО S/T и
        # реестр переменных/динамик — НЕ ``C`` (``C`` живёт в ``HypDiff``).
        # При задании ``S``/``T`` регистрируются аналитические константы
        # ``S0/S1/T0/T1`` (их читает ``CharacteristicMesh``).
        self.S = S
        self.T = T
        self.variables: Dict[str, Variable] = {}
        self.functions: Dict[str, Callable] = {}
        self.blocks: List = []
        # M5: последняя построенная характеристическая сетка (блоки ``HypDiff``/
        # ``ODE`` берут из неё геометрию/топологию, если им не передали явно).
        # ``CharacteristicMesh.__init__`` проставляет ``system._mesh = self``.
        self._mesh = None
        # M2: реестр схем (ленивый ``SchemeSet``). Направление зависимостей
        # ``system ↛ schemes`` сохраняется: ``schemes`` импортируется ЛОКАЛЬНО
        # (внутри методов ниже), а не на уровне модуля.
        self._schemes = None
        self._scheme_bindings: List[Tuple[object, object]] = []
        # M6: итерационные связки (FixedPointScheme/NewtonScheme) — конфигурация
        # SCC-группы (mode/tol/max_iter) по ``where``-селектору (§5.6.6, §6.4.5).
        self._iterative_bindings: List[Tuple[object, object]] = []
        if S is not None:
            self._register_interval('S', S)
        if T is not None:
            self._register_interval('T', T)
        # M4: параметры сходимости послойной итерации SCC (§8.2, §9.4).
        self.tol: float = 1e-12
        # R3: раздельные допуски по невязке уравнения и по приращению состояния.
        # ``None`` означает «следовать общему ``tol``» (обратная совместимость);
        # смешение единиц уравнения/состояния под одним ``tol`` устранено.
        self.tol_residual: Optional[float] = None
        self.tol_snapshot: Optional[float] = None
        self.max_iter: int = 100
        self.mode: str = 'gauss_seidel'
        # R2/R5: строгость по умолчанию. ``allow_lag=False`` ⇒ циклическая
        # группа, блок которой не сообщает residual/snapshot, поднимает
        # ``ConvergenceSignalError``. Лаг разрешается только явно.
        self.allow_lag: bool = False
        # Диагностика последнего ``solve``: список ``GroupResult`` групп/слоёв.
        self.last_group_results: List[GroupResult] = []
        # Агрегированный признак сходимости последнего ``solve`` (наблюдаемый).
        self.last_converged: bool = True

    def var_callable(self, name: str, fn: Callable) -> Callable:
        """Произвольная функция, не привязанная к точке сетки.

        Например, терминальное условие сопряжённой задачи phi_dx(point, x, y),
        зависящее от состояния x, y, а не только от координаты point.
        """
        self.functions[name] = fn
        return fn

    def get_callable(self, name: str) -> Callable:
        return self.functions[name]

    def var_analytic(self, name: str, fn: Callable,
                     dim: Union[int, Tuple[int, ...]] = 1) -> AnalyticVariable:
        """Аналитическая переменная fn(point) → скаляр/вектор.

        Вместо функции можно передать константу: ``sys.var_analytic('C1', 1)``.
        Возвращает ``AnalyticVariable`` (НЕ ``Expr``) — обратная совместимость
        (§10.1); сахар ``sys.analytic/const`` возвращает хэндл-``Expr``.
        """
        return self.add(AnalyticVariable(name, fn, dim=dim))

    def var_const(self, name: str, value,
                  dim: Union[int, Tuple[int, ...]] = 1) -> AnalyticVariable:
        """Сахар для константы: ``sys.var_const('C1', 1)``."""
        return self.add(AnalyticVariable(name, value, dim=dim))

    def var_numeric(self, name: str, dim: int = 1) -> NumericVariable:
        return self.add(NumericVariable(name, dim))

    def var_deferred(self, name: str, source: str,
                     dim: int = 1) -> LinkingVariable:
        """Связывающая (linking) переменная: значение берётся из ``source``
        (NumericVariable).

        ``source`` заполняется блоком-производителем в ходе решения.
        Имя ``var_deferred`` сохранено для обратной совместимости (§10.1).
        """
        return self.add(LinkingVariable(name, source, dim=dim))

    # --------------------------------------------------- M6: единый ``add``
    def add(self, variable: Variable) -> Variable:
        """Единая низкоуровневая регистрация переменной (§6.4.1).

        Принимает ``NumericVariable``/``AnalyticVariable``/``LinkingVariable``
        (или иной ``Variable``), пишет в ``self.variables[name]``; для
        ``LinkingVariable`` вызывает ``bind(self)``. Дубликат имени → ``ValueError``
        (как ``var_*``), не-``Variable`` → ``TypeError``. Возвращает саму
        переменную (как ``add_block``/``add_dynamics``).
        """
        if not isinstance(variable, Variable):
            raise TypeError(
                f"System.add: ожидается Variable, дано {type(variable).__name__}")
        name = variable.name
        if name in self.variables:
            raise ValueError(f"Variable '{name}' already registered")
        if isinstance(variable, LinkingVariable):
            variable.bind(self)
        self.variables[name] = variable
        return variable

    # --------------------------------------------------- M6: хэндлы-``Expr``
    @staticmethod
    def _default_link_source(name: str) -> str:
        """Дефолтное имя источника связки: ``'z' → 'Z_numeric'`` (§6.4.8)."""
        return f"{name[:1].upper()}{name[1:]}_numeric"

    def _register_interval(self, prefix: str, interval) -> None:
        """Зарегистрировать ``S0/S1`` (``prefix='S'``) или ``T0/T1`` (``'T'``)."""
        try:
            a, b = interval
        except Exception as exc:  # noqa: BLE001 - явная диагностика входа
            raise ValueError(
                f"System({prefix}=...): ожидается пара (a, b), дано {interval!r}"
            ) from exc
        for suffix, val in (('0', a), ('1', b)):
            name = f"{prefix}{suffix}"
            if name not in self.variables:
                self.var_const(name, float(val))

    def numeric(self, name: str, dim: int = 1):
        """``NumericVariable`` + хэндл-``Expr`` (``VarRef(name)``)."""
        from ..expr import as_expr
        return as_expr(self.add(NumericVariable(name, dim)))

    def analytic(self, name: str, fn, dim: int = 1):
        """``AnalyticVariable(fn)`` + хэндл-``Expr``; ``fn`` — ``f(point)``/константа."""
        from ..expr import as_expr
        return as_expr(self.add(AnalyticVariable(name, fn, dim=dim)))

    def const(self, name: str, value, dim: int = 1):
        """КОНСТАНТНАЯ ``AnalyticVariable`` + хэндл-``Expr`` (НЕ блок, §6.4.1)."""
        from ..expr import as_expr
        return as_expr(self.add(AnalyticVariable(name, value, dim=dim)))

    def linking(self, name: str, dim: int = 1, source=None):
        """``LinkingVariable`` (+``peek``) + хэндл-``Expr`` (§6.4.1/§6.4.4).

        ``source`` по умолчанию ``_default_link_source(name)`` (``'z' →
        'Z_numeric'``). Если ``source is None`` и источник не зарегистрирован —
        он АВТО-СОЗДАЁТСЯ (``NumericVariable``): ``ODE._store`` и viz пишут/читают
        источник. Если ``source`` задан явно и отсутствует → ``ValueError``
        (защита от опечатки). Занятый не-``NumericVariable`` источник →
        ``ValueError``.
        """
        from ..expr import as_expr
        source_name = source if source is not None \
            else self._default_link_source(name)
        src = self.variables.get(source_name)
        if src is None:
            if source is None:
                self.add(NumericVariable(source_name, dim))
            else:
                raise ValueError(
                    f"System.linking: источник {source_name!r} не зарегистрирован "
                    "(явно заданный source не создаётся автоматически)")
        elif not isinstance(src, NumericVariable):
            raise ValueError(
                f"System.linking: источник {source_name!r} должен быть "
                f"NumericVariable, а не {type(src).__name__}")
        return as_expr(self.add(LinkingVariable(name, source_name, dim=dim)))

    def time(self):
        """Слоевая координата ``point[1]`` как ``Expr`` (``== expr.Time()``)."""
        from ..expr import Time
        return Time()

    def get_var(self, name: str) -> Variable:
        return self.variables[name]

    def node(self, point: Point) -> Node:
        return Node(point, system=self)

    # ------------------------------------------------------------------ схемы
    def _ensure_schemes(self):
        """Ленивая инициализация реестра схем (``None → SchemeSet.default()``)."""
        if self._schemes is None:
            from ..schemes import SchemeSet
            self._schemes = SchemeSet.default()
        return self._schemes

    _REGIONS = frozenset({'S0', 'S1', 'left', 'right'})

    def _parse_selector(self, where):
        """Разобрать ``where`` в ``(names, region)`` либо ``None`` (catch-all).

        Синтаксис проверяется СРАЗУ (``ValueError``); разрешение имя→блоки→узлы —
        ленивое (блоки могут добавляться ПОСЛЕ ``use``). Формы (§6.4.5):
        ``None``/``'*'`` (все), ``'NAME'``, ``('e1','e2',...)``, где ``e`` —
        ``'NAME'`` или ``'NAME@REGION'`` (``REGION ∈ {S0,S1,left,right}``).
        """
        if where is None or where == '*':
            return None
        if isinstance(where, str):
            elems = (where,)
        elif isinstance(where, tuple):
            if len(where) == 0:
                raise ValueError("System.use: пустой кортеж-селектор недопустим")
            elems = where
        else:
            raise ValueError(
                f"System.use: недопустимый where={where!r} "
                "(ожидается None/'*'/строка/кортеж строк)")
        names: List[str] = []
        region = None
        for e in elems:
            if not isinstance(e, str):
                raise ValueError(
                    f"System.use: элемент селектора должен быть строкой, "
                    f"дано {e!r}")
            if '@' in e:
                nm, _, reg = e.partition('@')
                if reg not in self._REGIONS:
                    raise ValueError(
                        f"System.use: неизвестный регион {reg!r} в {e!r} "
                        "(допустимо S0/S1/left/right)")
                if region is not None and region != reg:
                    raise ValueError(
                        "System.use: разные регионы в одном селекторе недопустимы")
                region = reg
            else:
                nm = e
            nm = nm.strip()
            if not nm:
                raise ValueError(f"System.use: пустое имя в селекторе {e!r}")
            names.append(nm)
        return tuple(names), region

    def _blocks_representing(self, name: str) -> List:
        """Блоки, «представляющие» ``name`` (writes/state_name/link_name)."""
        out = []
        for b in self.blocks:
            if (name in self._writes_of(b)
                    or getattr(b, 'state_name', None) == name
                    or getattr(b, 'link_name', None) == name):
                out.append(b)
        return out

    def _block_nodes(self, block, mesh) -> List:
        """Узлы блока через хук ``Block.nodes(mesh)`` (дефолт — вся сетка)."""
        fn = getattr(block, 'nodes', None)
        if callable(fn):
            return fn(mesh)
        return mesh.all_nodes() if mesh is not None else []

    def _selector_from_spec(self, spec, strict: bool = False):
        """Построить предикат ``sel(node, mesh)`` из ``(names, region)``.

        ``strict=True`` — разрешить имена СЕЙЧАС и бросить ``ValueError`` при
        отсутствии цели (§3.6). Обычный режим — ленивый: при первом разрешении
        отсутствие цели даёт ОДИН ``RuntimeWarning`` и связку-пустышку.
        """
        if spec is None:
            return None
        names, region = spec
        if strict:
            for nm in names:
                if not self._blocks_representing(nm) and nm not in self.variables:
                    raise ValueError(
                        f"System.use(strict=True): селектор {nm!r} не разрешён "
                        "(нет ни блока, ни переменной с таким именем)")
        return _WhereSelector(self, names, region)

    @staticmethod
    def _is_iterative(scheme) -> bool:
        """Итерационная ли схема (``FixedPointScheme``/``NewtonScheme``) — §5.6.6."""
        return getattr(scheme, 'family', '') == 'iterative'

    def use(self, scheme, where=None, strict: bool = False):
        """Зарегистрировать схему (M2; селекторы ``where`` — M6, §6.4.5).

        ``where`` — селектор узлов: ``None``/``'*'`` (все), ``'X'`` (узлы блоков,
        представляющих X), ``('z','X@S0')`` (группа ∪ регион). Селектор лишь
        СУЖАЕТ множество узлов (``Π_S^eff = sel ∧ applies``); ``priority`` не
        меняется. Итерационные схемы (``family='iterative'``) в κ НЕ входят —
        ``where`` привязывает конфигурацию SCC-группы. Неразрешённый синтаксис →
        ``ValueError`` немедленно; отсутствие цели → ``RuntimeWarning`` + no-op;
        ``strict=True`` → ``ValueError``. Возвращает саму схему.
        """
        schemes = self._ensure_schemes()
        spec = self._parse_selector(where)
        sel = self._selector_from_spec(spec, strict=strict)
        schemes.register(scheme, sel=sel)
        self._scheme_bindings.append((scheme, where))
        if self._is_iterative(scheme):
            self._iterative_bindings.append((scheme, spec))
        return scheme

    def _iterative_config_for(self, group):
        """``(mode, tol, max_iter)`` итерационной связки для SCC-группы (§5.6.6).

        Ищет связанную ``where``-селектором итерационную схему, чьи имена
        пересекаются с именами блоков группы (``writes``/``state_name``/
        ``link_name``). Иначе ``None`` (дефолты ``System``).
        """
        if not self._iterative_bindings:
            return None
        group_names = set()
        for b in group:
            group_names |= self._writes_of(b)
            for attr in ('state_name', 'link_name'):
                v = getattr(b, attr, None)
                if v:
                    group_names.add(v)
        for sch, spec in self._iterative_bindings:
            if spec is None:
                return (getattr(sch, 'mode', None), getattr(sch, 'tol', None),
                        getattr(sch, 'max_iter', None))
            names, _region = spec
            if group_names & set(names):
                return (getattr(sch, 'mode', None), getattr(sch, 'tol', None),
                        getattr(sch, 'max_iter', None))
        return None

    def plan(self, mesh):
        """Построить ``MeshPlan`` по сетке (M6, §6.4.6).

        ``C`` берётся из ``hyperbolic_dynamics().C`` (§3.1); ``C`` неизвестна
        (нет гиперболической динамики) → ``ValueError``. Диагностика — ОДИН
        проход ``SchemeSet.validate(mesh)``. ``plan`` НЕ бросает на узлах без
        схемы/конфликтах (это диагностика; ``plan.ok``).
        """
        from ..schemes import MeshPlan
        dyn = self.hyperbolic_dynamics()
        if dyn is None:
            raise ValueError(
                "System.plan: нет зарегистрированной гиперболической динамики "
                "(C неизвестна); добавьте HypDiff(...).add_to(sys).")
        C = getattr(dyn, 'C', None)
        report = self._ensure_schemes().validate(mesh)
        return MeshPlan(mesh=mesh, C=C, diagnostics=report,
                        nodes=mesh.all_nodes())

    def scheme_for(self, node, mesh):
        """Выбрать схему по предикатам Π_S(node) (максимальный ``priority``).

        M2: ``DefaultScheme`` = catch-all. Полные предикаты/классы узлов — M3.
        """
        schemes = self._ensure_schemes()
        return schemes.scheme_for(node, mesh)

    def validate(self, mesh):
        """Диагностика покрытия сетки (κ(n), M3): ``sys.validate(mesh)``.

        Делегирует в ``SchemeSet.validate`` (RELEASE_v2 §5.3, §6.4.6); публичная
        точка входа. Возвращает отчёт с ``.ok``/``.missing``/``.conflicts``.
        """
        schemes = self._ensure_schemes()
        return schemes.validate(mesh)

    def color(self, node, mesh):
        """Цвет узла как данные (для viz, M7): делегирует ``SchemeSet.color``."""
        schemes = self._ensure_schemes()
        return schemes.color(node, mesh)

    # ------------------------------------------------------------- композиция
    def add_block(self, block):
        """Зарегистрировать блок в композиции системы."""
        block.system = self
        self.blocks.append(block)
        return block

    # ------------------------------------------- M5: динамика и её гиперболика
    def add_dynamics(self, block):
        """Зарегистрировать ``DynamicBlock`` (``HypDiff``/``ODE``) — M5.

        Эквивалент ``block.add_to(sys)``. ``System`` НЕ импортирует ``blocks``
        (направление §3.2): работает по duck-typing (``.reads``/``.writes``/
        ``.residual``/``.C``). Ребро авто-зависимости «производитель→потребитель»
        выводится ``_dependency_edges`` из ``reads``/``writes`` на лету (P15/R1),
        поэтому отдельного триггера не требуется.
        """
        return self.add_block(block)

    def hyperbolic_dynamics(self):
        """Зарегистрированная гиперболическая динамика (блок с атрибутом ``C``).

        ``CharacteristicMesh``/``plan``/``validate`` берут ``C`` ОТСЮДА, а не из
        ``System`` (§3.1, §6.4.4). При нескольких гиперболических динамиках —
        явная ошибка (параметр выбора — M6).
        """
        dyn = [b for b in self.blocks if hasattr(b, 'C')]
        if not dyn:
            return None
        if len(dyn) > 1:
            names = [getattr(b, 'name', repr(b)) for b in dyn]
            raise ValueError(
                "hyperbolic_dynamics: зарегистрировано несколько гиперболических "
                f"динамик {names}; выбор ``C`` неоднозначен (§6.4.4).")
        return dyn[0]

    # ------------------------------------------- M4: граф зависимостей / SCC
    @staticmethod
    def _writes_of(block) -> Set[str]:
        """Имена переменных, которые производит блок (``writes`` + ``provides``)."""
        names = set(getattr(block, 'writes', ()) or ())
        prov = getattr(block, 'provides', '') or ''
        if prov:
            names.add(prov)
        return names

    @staticmethod
    def _reads_of(block) -> Set[str]:
        """Имена переменных, которые читает блок (``reads``)."""
        return set(getattr(block, 'reads', ()) or ())

    def _dependency_edges(self) -> List[Tuple[int, int]]:
        """Рёбра зависимостей ``(i, j)``: блок ``i`` выполняется РАНЬШЕ ``j``.

        Источники рёбер (P15, §8.1/§8.2):

          1. явный ручной override ``block.depends_on`` (по именам блоков);
          2. авто-вывод «производитель переменной → потребитель» из
             ``reads``/``writes`` (``provides`` считается записью). Для
             ``LinkingVariable`` имя разрешается и по имени переменной, и по
             имени её источника (``source_name``).

        Рёбра-петли ``(i, i)`` исключаются (самочтение не создаёт порядка).
        """
        n = len(self.blocks)
        name_to_idx = {b.name: i for i, b in enumerate(self.blocks)}
        edges: Set[Tuple[int, int]] = set()

        # 1. ручные зависимости
        for j, b in enumerate(self.blocks):
            for dep_name in b.depends_on:
                i = name_to_idx.get(dep_name)
                if i is not None and i != j:
                    edges.add((i, j))

        # 2. авто-вывод по потоку переменных
        producers: Dict[str, Set[int]] = {}
        for i, b in enumerate(self.blocks):
            for name in self._writes_of(b):
                producers.setdefault(name, set()).add(i)

        for j, b in enumerate(self.blocks):
            for name in self._reads_of(b):
                names = {name}
                var = self.variables.get(name)
                if isinstance(var, LinkingVariable):
                    names.add(var.source_name)
                for nm in names:
                    for i in producers.get(nm, ()):
                        if i != j:
                            edges.add((i, j))

        return sorted(edges)

    def _scc_groups(self) -> List[List]:
        """SCC-группы блоков в топологическом порядке конденсации (Tarjan).

        Каждая группа — список блоков (сильно связная компонента графа
        зависимостей). Группа размера 1 без петли — обычный DAG-блок (решается
        одним проходом); группа ``|g|>1`` или петля — циклическая (решается
        послойно ``_solve_group``). Никогда не «молчит»: все блоки попадают
        ровно в одну группу, а не в неявный хвост.
        """
        blocks = self.blocks
        n = len(blocks)
        if n == 0:
            return []

        succ: List[List[int]] = [[] for _ in range(n)]
        for i, j in self._dependency_edges():
            succ[i].append(j)

        # --- Tarjan (итеративный стек обхода, чтобы не упираться в рекурсию) --
        index = [-1] * n
        low = [0] * n
        on_stack = [False] * n
        stack: List[int] = []
        comps: List[List[int]] = []
        counter = [0]

        for root in range(n):
            if index[root] != -1:
                continue
            work = [(root, 0)]
            while work:
                v, pi = work[-1]
                if pi == 0:
                    index[v] = low[v] = counter[0]
                    counter[0] += 1
                    stack.append(v)
                    on_stack[v] = True
                recursed = False
                while pi < len(succ[v]):
                    w = succ[v][pi]
                    pi += 1
                    if index[w] == -1:
                        work[-1] = (v, pi)
                        work.append((w, 0))
                        recursed = True
                        break
                    elif on_stack[w]:
                        low[v] = min(low[v], index[w])
                if recursed:
                    continue
                work.pop()
                if low[v] == index[v]:
                    comp: List[int] = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    comps.append(comp)
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])

        # --- конденсация + стабильная топосортировка (Kahn) -----------------
        comp_of = {}
        for ci, comp in enumerate(comps):
            for v in comp:
                comp_of[v] = ci
        ncomp = len(comps)
        csucc: List[Set[int]] = [set() for _ in range(ncomp)]
        indeg = [0] * ncomp
        for i in range(n):
            for j in succ[i]:
                ci, cj = comp_of[i], comp_of[j]
                if ci != cj and cj not in csucc[ci]:
                    csucc[ci].add(cj)
                    indeg[cj] += 1

        key = [min(comp) for comp in comps]
        available = [(key[ci], ci) for ci in range(ncomp) if indeg[ci] == 0]
        heapq.heapify(available)
        order: List[int] = []
        while available:
            _, ci = heapq.heappop(available)
            order.append(ci)
            for cj in sorted(csucc[ci]):
                indeg[cj] -= 1
                if indeg[cj] == 0:
                    heapq.heappush(available, (key[cj], cj))

        if len(order) != ncomp:
            # Теоретически недостижимо для корректной конденсации; страховка G1.
            done = set(order)
            remaining = [v for ci in range(ncomp) if ci not in done
                         for v in comps[ci]]
            raise CyclicDependencyError([blocks[v] for v in remaining])

        return [[blocks[v] for v in sorted(comps[ci])] for ci in order]

    def _group_is_cyclic(self, group: List) -> bool:
        """Группа циклическая: ``|g|>1`` либо одиночный блок с петлёй.

        Петля — явное ``depends_on`` на самого себя (авто-рёбра-петли ``(i,i)``
        не создаются: стеночное самочтение одной переменной — не цикл порядка
        блоков, а внутрислоевая связь, решаемая ``solve_layer``).
        """
        if len(group) > 1:
            return True
        if not group:
            return False
        b = group[0]
        return b.name in b.depends_on

    def _sort_blocks(self) -> List:
        """Плоский топологический порядок блоков по конденсации SCC (M4).

        Возвращает список блоков (обратная совместимость). Строится из
        ``_scc_groups``: внутри циклической SCC сохраняется детерминированный
        порядок. Если в графе ЕСТЬ цикл — плоского топопорядка не существует,
        поэтому ``_sort_blocks`` **не молчит**: бросает
        :class:`CyclicDependencyError` (G1, ``ERROR.md`` §4). Для циклических
        систем используйте ``_scc_groups`` (+ ``_solve_group`` в ``solve``).
        """
        groups = self._scc_groups()
        cyclic = [b for g in groups if self._group_is_cyclic(g) for b in g]
        if cyclic:
            raise CyclicDependencyError(cyclic)
        return [b for g in groups for b in g]

    # ------------------------------------------------------------ сходимость
    # R3: ``mode`` (Gauss-Seidel / Jacobi) — НЕ «принимаю и игнорирую».
    # M5: добавлены ``fixed_point`` (простая итерация связки, ``z←z−R(z)``,
    # условие ``q<1`` — Теорема 3) и ``newton`` (Ньютон по связке, если блок
    # предоставляет ``solve_newton_layer``). Оба используют тот же GS-проход
    # ``_solve_group``; различие — в апдейте блока за проход.
    _SUPPORTED_MODES = ('gauss_seidel', 'gs', 'fixed_point')
    _NEWTON_MODES = ('newton',)
    _HOOK_MODES = ('jacobi',)

    @classmethod
    def _validate_mode(cls, mode: str) -> None:
        """R3/M5: проверить ``mode``; Jacobi — явный контракт, не «принят молча».

        ``mode='jacobi'`` формализован как ДВУХБУФЕРНЫЙ своп: все блоки группы
        считают апдейт по состоянию, ЗАМОРОЖЕННОМУ на начало итерации
        (чтение через ``peek``/``snapshot``), затем апдейты фиксируются
        одновременно (ср. ``schemes/iterative.py`` §3). Реализация отложена;
        контракт определён, поэтому бросается ``NotImplementedError`` с явной
        пометкой (не «принят и проигнорирован»), а не молчаливое GS-поведение.
        """
        if mode in cls._SUPPORTED_MODES or mode in cls._NEWTON_MODES:
            return
        if mode in cls._HOOK_MODES:
            raise NotImplementedError(
                "System: mode='jacobi' не реализован (M5): семантика — "
                "двухбуферный своп (fts=snapshot_start, все блоки считают "
                "апдейт по замороженному состоянию, затем commit), "
                "см. schemes/iterative.py §3. Пока используйте "
                "mode='gauss_seidel'/'fixed_point'/'newton'.")
        raise ValueError(
            f"System: неизвестный mode={mode!r}; поддерживается "
            f"'gauss_seidel'/'fixed_point'/'newton'.")

    @staticmethod
    def _safe_residual(block, t: float) -> Optional[float]:
        """R6: ``|residual|`` блока или ``None``; ожидаемые ошибки логируются.

        Сужается ``except`` до ``_EXPECTED_SIGNAL_ERRORS``: доменные ошибки
        (нет значения слоя, отсутствующее имя и т.п.) фиксируются в логе и
        трактуются как «нет сигнала»; неожиданные (баг в ``residual``)
        пробрасываются — молчаливой деградации сигнала нет.
        """
        try:
            r = block.residual(t)
            if r is None:
                return None
            return abs(float(r))
        except _EXPECTED_SIGNAL_ERRORS as exc:
            _log.warning(
                "System._solve_group: блок %r.residual(t=%s) поднял %s: %s; "
                "сигнал невязки от блока недоступен",
                getattr(block, 'name', repr(block)), t,
                type(exc).__name__, exc)
            return None

    @staticmethod
    def _safe_snapshot(block, t: float) -> Dict[str, object]:
        """R6: ``snapshot(t)`` блока или ``{}``; ожидаемые ошибки логируются."""
        try:
            snap = block.snapshot(t)
            return snap or {}
        except _EXPECTED_SIGNAL_ERRORS as exc:
            _log.warning(
                "System._solve_group: блок %r.snapshot(t=%s) поднял %s: %s; "
                "снимок состояния недоступен",
                getattr(block, 'name', repr(block)), t,
                type(exc).__name__, exc)
            return {}

    @staticmethod
    def _block_has_signal(block, t: float) -> bool:
        """R2: у блока есть содержательный сигнал (residual ИЛИ snapshot)."""
        if System._safe_residual(block, t) is not None:
            return True
        return bool(System._safe_snapshot(block, t))

    def _blocks_missing_signal(self, blocks: List, t: float) -> List:
        """R2: блоки циклической группы без сигнала сходимости (residual/snapshot)."""
        return [b for b in blocks if not self._block_has_signal(b, t)]

    def _group_residual(self, blocks: List, t: float) -> Optional[float]:
        """``max|residual|`` по блокам группы (``None``, если никто не сообщает)."""
        vals: List[float] = []
        for b in blocks:
            r = self._safe_residual(b, t)
            if r is not None:
                vals.append(r)
        return max(vals) if vals else None

    @staticmethod
    def _snapshot_delta(a, b) -> float:
        """Максимум покомпонентного изменения между двумя снимками слоя."""
        a = a or {}
        b = b or {}
        delta = 0.0
        for k in set(a) | set(b):
            va, vb = a.get(k), b.get(k)
            if va is None or vb is None:
                delta = max(delta, 1.0)  # появление/исчезновение ключа — сигнал
                continue
            aa = np.asarray(va, dtype=float)
            bb = np.asarray(vb, dtype=float)
            if aa.shape != bb.shape:
                delta = max(delta, float(np.linalg.norm(aa.ravel()) +
                                         np.linalg.norm(bb.ravel())))
            elif aa.size:
                delta = max(delta, float(np.max(np.abs(aa - bb))))
        return delta

    @staticmethod
    def _safe_contraction(block, t: float) -> Optional[float]:
        """R4: оценка ``q`` блока (``Block.contraction_estimate``) или ``None``."""
        est = getattr(block, 'contraction_estimate', None)
        if est is None:
            return None
        try:
            q = est(t)
        except _EXPECTED_SIGNAL_ERRORS as exc:
            _log.warning(
                "System._solve_group: блок %r.contraction_estimate(t=%s) поднял "
                "%s: %s; оценка q недоступна",
                getattr(block, 'name', repr(block)), t,
                type(exc).__name__, exc)
            return None
        if q is None:
            return None
        return float(q)

    def _group_contraction_estimate(self, blocks: List,
                                    t: float) -> Optional[float]:
        """R4: ``max`` оценок ``q``/``ρ(M_GS)`` по блокам (``None`` — невычислимо)."""
        vals = [q for q in (self._safe_contraction(b, t) for b in blocks)
                if q is not None]
        return max(vals) if vals else None

    def _solve_group(self, group: List, t: float, tol: Optional[float] = None,
                     max_iter: Optional[int] = None,
                     mode: Optional[str] = None,
                     tol_residual: Optional[float] = None,
                     tol_snapshot: Optional[float] = None,
                     allow_lag: Optional[bool] = None) -> GroupResult:
        """Решить циклическую группу блоков на слое ``t`` итеративно (§8.2).

        Цикл по блокам группы (Gauss-Seidel) до согласования; старт —
        ``initial_guess`` (обычно предыдущий слой). Схема узлов циклической
        группы — неявная/совместная. Точное локальное решение (аффинная связка)
        — частный случай реализации блока (напр. ``CoupledBoundaryBlock``), а не
        отдельная ветвь здесь.

        Критерий остановки (R3, раздельные допуски): останавливаемся, когда
        ``max|residual| < tol_residual`` **И** ``Δsnapshot < tol_snapshot``.
        По умолчанию ``tol_residual = tol_snapshot = tol`` (обратная
        совместимость: ``max(r, d) < tol``). Единицы невязки уравнения и
        приращения состояния больше не смешиваются под одним допуском.

        R2: сигнал сходимости требуется от **каждого** блока циклической группы.
        Если хотя бы один блок не сообщает ``residual``/``snapshot`` — по
        умолчанию (``allow_lag=False``) бросается :class:`ConvergenceSignalError`
        (никакой «ложной сходимости по одному репортёру»). Осознанный лаг
        ``O(dt)`` (один проход) разрешается только явным ``allow_lag=True``;
        тогда выдаётся :class:`RuntimeWarning` и ``converged=False``.

        R4: перед итерацией оценивается ``q``/``ρ(M_GS)`` через
        ``Block.contraction_estimate`` (если вычислимо); при ``q >= 1`` выдаётся
        предупреждение о возможной расходимости.
        """
        tol = self.tol if tol is None else tol
        max_iter = self.max_iter if max_iter is None else max_iter
        mode = self.mode if mode is None else mode
        self._validate_mode(mode)
        # R3: разрешение допусков (None → общий ``tol``).
        if tol_residual is None:
            tol_residual = (self.tol_residual
                            if self.tol_residual is not None else tol)
        if tol_snapshot is None:
            tol_snapshot = (self.tol_snapshot
                            if self.tol_snapshot is not None else tol)
        if allow_lag is None:
            allow_lag = self.allow_lag

        blocks = [b for b in group if b.has_layer(t)]
        if not blocks:
            return GroupResult(0, 0.0, True)

        for b in blocks:
            b.initial_guess(t)

        # R2: полнота сигнала сходимости — требуется от КАЖДОГО блока группы.
        missing = self._blocks_missing_signal(blocks, t)
        if missing:
            names = [getattr(b, 'name', repr(b)) for b in missing]
            if not allow_lag:
                raise ConvergenceSignalError(missing, t)
            warnings.warn(
                f"System._solve_group: циклическая группа "
                f"{[getattr(b, 'name', repr(b)) for b in blocks]} на слое t={t} "
                f"не сообщает residual/snapshot от блоков {names} — "
                "итеративное согласование неполно, allow_lag=True: выполняется "
                "один проход (возможен лаг O(dt)); объявите "
                "Block.residual/initial_guess/snapshot для участия.",
                RuntimeWarning)
            for b in blocks:
                b.solve_layer(t)
            return GroupResult(1, 0.0, False)

        # R4: предварительная оценка сжатия q / ρ(M_GS).
        q_est = self._group_contraction_estimate(blocks, t)
        if q_est is not None and q_est >= 1.0:
            warnings.warn(
                f"System._solve_group: оценка q={q_est:.3e} >= 1 для группы "
                f"{[getattr(b, 'name', repr(b)) for b in blocks]} на слое "
                f"t={t} — простая итерация может расходиться "
                "(условие сходимости q<1 не выполнено).",
                RuntimeWarning)

        prev = {id(b): self._safe_snapshot(b, t) for b in blocks}
        converged = False
        iters = 0
        metric = float('inf')
        use_newton = mode in self._NEWTON_MODES
        for it in range(1, int(max_iter) + 1):
            iters = it
            # Gauss-Seidel-проход по блокам (порядок детерминирован конденсацией
            # SCC). ``mode='newton'`` использует блок-локальный Ньютон-апдейт
            # (``Block.solve_newton_layer``), иначе — простую итерацию
            # (``Block.solve_layer``). Jacobi явно не реализован (см. выше).
            for b in blocks:
                if use_newton and hasattr(b, 'solve_newton_layer'):
                    b.solve_newton_layer(t)
                else:
                    b.solve_layer(t)
            cur = {id(b): self._safe_snapshot(b, t) for b in blocks}
            r = self._group_residual(blocks, t)
            d = max((self._snapshot_delta(prev[id(b)], cur[id(b)])
                     for b in blocks), default=0.0)
            metric = max((r if r is not None else 0.0), d)
            prev = cur
            # R3: раздельные критерии — невязка уравнения И приращение состояния.
            res_ok = (r is None) or (r < tol_residual)
            snap_ok = d < tol_snapshot
            if res_ok and snap_ok:
                converged = True
                break

        if not converged:
            warnings.warn(
                f"System._solve_group: циклическая группа "
                f"{[getattr(b, 'name', repr(b)) for b in blocks]} на слое t={t} "
                f"не сошлась за max_iter={max_iter} (метрика={metric:.3e} > "
                f"tol_res={tol_residual:.1e}/tol_snap={tol_snapshot:.1e}).",
                RuntimeWarning)
        return GroupResult(iters, metric, converged)

    def solve(self, mesh=None, tol: float = 1e-12, max_iter: int = 100,
              mode: str = 'gauss_seidel',
              tol_residual: Optional[float] = None,
              tol_snapshot: Optional[float] = None,
              allow_lag: Optional[bool] = None) -> None:
        """Решить композицию блоков послойно (M4, §8.2).

        M6: необязательный ``mesh`` принимается для совместимости с §6.4.8
        (``sys.solve(mesh)``); поведение от него не зависит (геометрия уже
        известна блокам через ``system._mesh``). Все прочие аргументы — без
        изменений (позиционные вызовы по-прежнему возможны по имени).

        Алгоритм::

            times  ← все слои t всех блоков (по возрастанию)
            groups ← SCC(_scc_groups())
            for t in times:
                for group in groups:           # топологически по конденсации
                    if |group| == 1 and not cyclic(group):
                        block.solve_layer(t)                 # DAG-быстрый путь
                    else:
                        _solve_group(group, t, tol, max_iter) # итерации SCC
            finalize(...)

        Числа DAG-пути НЕ меняются (порядок одиночных блоков тот же, что раньше:
        топопорядок конденсации SCC вырождается в прежний топопорядок).
        Результат не зависит от порядка ``add_block``/``add_dynamics`` (§9.4).

        R2/R5: циклические группы по умолчанию **строгие** — блок без
        ``residual``/``snapshot`` поднимает :class:`ConvergenceSignalError`.
        Лаг ``O(dt)`` разрешается только ``allow_lag=True`` (тогда
        :class:`RuntimeWarning` + ``last_converged=False``). R3: ``tol_residual``/
        ``tol_snapshot`` задают раздельные допуски (``None`` ⇒ общий ``tol``).
        R3: ``mode='jacobi'`` не поддерживается в M4 — :class:`NotImplementedError`
        (зацепка M5), а не «принят и проигнорирован».
        """
        self._validate_mode(mode)
        self.tol, self.max_iter, self.mode = tol, max_iter, mode
        if tol_residual is not None:
            self.tol_residual = tol_residual
        if tol_snapshot is not None:
            self.tol_snapshot = tol_snapshot
        if allow_lag is not None:
            self.allow_lag = allow_lag
        self.last_group_results = []
        self.last_converged = True
        if not self.blocks:
            return
        times = sorted({t for block in self.blocks for t in block.layer_times()})
        if not times:
            return
        groups = self._scc_groups()
        for t in times:
            for group in groups:
                active = [b for b in group if b.has_layer(t)]
                if not active:
                    continue
                if len(group) == 1 and not self._group_is_cyclic(group):
                    active[0].solve_layer(t)
                else:
                    # M6: связанная итерационная схема (``FixedPointScheme``/
                    # ``NewtonScheme``) параметризует SCC-группу (§5.6.6).
                    cfg = self._iterative_config_for(group)
                    if cfg is not None and cfg[0] is not None:
                        res = self._solve_group(group, t, tol=cfg[1],
                                                max_iter=cfg[2], mode=cfg[0])
                    else:
                        res = self._solve_group(group, t, tol, max_iter, mode)
                    self.last_group_results.append(res)
                    if not res.converged:
                        self.last_converged = False
        for block in self.blocks:
            block.finalize(times[-1])


    def list_variables(self) -> List[str]:
        return list(self.variables.keys())

    def list_analytic(self) -> List[str]:
        return [n for n, v in self.variables.items()
                if isinstance(v, AnalyticVariable)]

    def list_numeric(self) -> List[str]:
        return [n for n, v in self.variables.items()
                if isinstance(v, NumericVariable)]

    def dim(self, name: str) -> int:
        return self.variables[name].dim

    def __repr__(self):
        a = len(self.list_analytic())
        n = len(self.list_numeric())
        b = len(self.blocks)
        return f"System(vars={a+n}:{a}anal+{n}num, blocks={b})"