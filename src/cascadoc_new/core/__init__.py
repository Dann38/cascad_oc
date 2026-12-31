"""Базовые типы: точка и переменные.

АРХИТЕКТУРНАЯ ЗАМЕТКА: кейс ``cases/case1`` (роль: архитектор).
Постановка изменилась (ОДУ читает ``x(s0,t)``), поэтому ``z`` теперь читается
ИЗ связки на том же слое — см. план
``.kilo/plans/1794223868393-case1-architecture.md``.

Три вида переменных (см. ``variable.py``): ``AnalyticVariable`` (формула
``f(point)`` на лету), ``NumericVariable`` (хранит ``ndarray`` в узлах),
``LinkingVariable`` (связывающая: ссылка на ``NumericVariable``-источник;
старое имя ``DeferredVariable`` сохранено алиасом, §10.1).

Роль ``z`` в кейсе:
  * ``Z_numeric = sys.var_numeric('Z_numeric', dim=1)`` — хранилище;
  * ``Z = sys.var_deferred('Z', source='Z_numeric')`` — ссылка (если потребитель
    читает ``z`` на том же слое). ``at(point)`` делает ОДИН переход к источнику
    (``variable.py:95-100``) и требует, чтобы источник уже имел значение, иначе
    ``RuntimeError`` (``variable.py:101-107``).
  * В минимальном пути связки (``CoupledBoundaryBlock``) ``LinkingVariable`` не
    обязательна: блок пишет ``Z_numeric`` напрямую. ``LinkingVariable.peek``
    нужен лишь для ОБЩЕГО пути (итератор + ``DeferredBoundaryBlock``).

--- ПРОБЕЛЫ (core) ---------------------------------------------------------

П1 (ЗАКРЫТ в M1). ``LinkingVariable`` (ex-``DeferredVariable``) получила
    непадающий ``peek(point) -> Optional`` (текущая оценка/``None``); ``at()``
    остаётся строгим. См. ``REVISION_ARCH.md`` §4.1(5), RELEASE_v2 §4.3.

П2. ``LinkingVariable`` не имеет ``store`` — писать результат надо в источник
    (``Z_numeric``), а не в ``Z``. Соответствует замыслу; помнить при итерации.

П3. ``NumericVariable.at`` уже возвращает ``None`` при отсутствии значения (не
    падает), т.е. чтение ``X(s0,t)`` в ``ode_fn`` возможно МЕХАНИЧЕСКИ, проблема
    только в том, что значение слоя ещё не посчитано (порядок/итерация), а не в
    доступе к ``NumericVariable``.
"""
from .point import Point
from .variable import (Variable, AnalyticVariable, NumericVariable,
                       LinkingVariable, DeferredVariable,
                       is_analytic, is_numeric, is_linking, is_deferred)
from .utils import normalize_float, PRECISION

__all__ = [
    'Point',
    'Variable', 'AnalyticVariable', 'NumericVariable',
    'LinkingVariable', 'DeferredVariable',
    'is_analytic', 'is_numeric', 'is_linking', 'is_deferred',
    'normalize_float', 'PRECISION',
]
