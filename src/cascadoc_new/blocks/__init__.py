"""Композиция блоков: ДУЧП + граничные условия + источники.

АРХИТЕКТУРНАЯ ЗАМЕТКА: кейс ``cases/case1`` (роль: архитектор).
ПОСТАНОВКА ИЗМЕНИЛАСЬ: ОДУ теперь ``dz/dt = f(t, z, x(s0,t))`` (было
``x(s1,t)``). Ранее вывод «прямой цикл отсутствует, ``f`` замкнута явной
``N(t)``» УСТАРЕЛ. См. план ``.kilo/plans/1794223868393-case1-architecture.md``.

СУТЬ НОВОЙ СВЯЗКИ. ``x(s0,t)`` — сток левой характеристики; он НЕ задан, а
считается изнутри (``boundary_plain_step(side='left')``) и подаётся в ``f``.
Левое ГУ ``y(s0,t)=z(t)``. На слое ``t_k`` имеем замкнутую связку:
    ``x(s0,t) ↔ z(t) ↔ y(s0,t)=z ↔ ДУЧП``  →  НЕ DAG, нужна ИТЕРАЦИЯ слоя.

Формулы связки (из ``boundary.py:101-111`` и трапеций ОДУ):
    ``x_k = α·z_k + ρ_k``, ``α = (d1T/2)B12/(1-(d1T/2)B11)``;
    ``z_k = z_{k-1} + (dT/2)[f(t_k,z_k,x_k)+f(t_{k-1},z_{k-1},x_{k-1})]``;
    ``q = (dT/2)(L_z+α·L_w) = O(dT) < 1`` → фикс-точка сходится (порядок 2).

Роли блоков при минимальной сборке (реализовано: M1 + M2):
  * ``HypBlock``                    — внутренность ДУЧП 2x2 и начальный слой;
  * ``PlainBoundaryBlock('right')`` — заданное ГУ ``x(s1,t)=N(t)``;
  * ``CoupledBoundaryBlock('left')`` — владеет и ГУ ``y(s0,t)=z``
    (``boundary_plain_step``), и шагом ОДУ ``dz/dt=f(t,z,x(s0,t))``, и
    ИТЕРАЦИЯМИ по слою до сходимости. Пишет ``Z_numeric(s0,t)=z`` и
    ``X(s0,t)=[x,z]``. ``depends_on=['hyp']``.

Альтернатива (общий путь): ``ODESourceBlock('left')`` +
``DeferredBoundaryBlock('left')`` в одной SCC-группе, итерируемой в
``System.solve`` (см. ``system/__init__.py``).

--- ПРОБЕЛЫ (blocks) -------------------------------------------------------

П1 (ЗАКРЫТ, M1). Контекстная форма ``ode_fn(z, t, ctx)`` реализована
    (``ode_context.py``, ``call_ode_fn``); старая форма ``(z, t)`` сохранена
    (арность определяется по сигнатуре). ``ctx.x('left'/'right')`` читает
    ``X`` на границе текущего слоя. ``ODESourceBlock`` переведён на обе формы.

П2 (ЗАКРЫТ, M2). Блок связки ``CoupledBoundaryBlock`` (``coupled_block.py``)
    владеет левым ГУ и шагом ОДУ и САМ итерирует слой до сходимости
    (``method='auto'/'fixed_point'/'newton'/'explicit'``). Диагностика —
    ``history``/``max_iters``/``max_residual``. ``depends_on=['hyp']``.

П3. ``ODESourceBlock`` инициализируется КОНСТАНТОЙ ``init_val``
    (``ode_source.py:22,59``). В новом кейсе ``init_val=y0(s0)`` достаточно;
    общий случай ``z(t0)=решение`` не поддержан.

П4. ``DeferredBoundaryBlock`` жёстко фиксирует роль компоненты:
    left→``y``, right→``x`` (``deferred_block.py:53-62``;
    ``boundary.py:101-123``). Для кейса СОВПАДАЕТ (``y(s0,t)=z``, side='left') —
    НЕ блокер; параметр ``component``/``role`` нужен при обобщении.

П5. ``Block.provides`` (``system/block.py:34-37``) объявлен, но сортировкой
    НЕ используется; цикл на уровне переменных невидим. Нужен для общих SCC.

МИНИМАЛЬНЫЕ ИЗМЕНЕНИЯ (сводно): контекстный ``ode_fn`` (M1, реализовано) +
``CoupledBoundaryBlock`` (M2, реализовано) + явный ``depends_on=['hyp']``
(задаётся в сборке кейса ноутбуком). Остаются как ограничения на будущее:
``component``/``role`` (П4), общий SCC-механизм (M3–M5).

============================================================================
M5: БЛОКИ ``HypDiff`` + ``ODE`` (fluent; STUB) — ДИЗАЙН
============================================================================

Источник истины: ``RELEASE_v2.md`` §3.3/§4.4, §5.6.2/§5.6.6, §6.4.3–6.4.4,
§8.1–8.3; ``math/10`` (ГУ/ОДУ внутри гип. системы), ``math/12`` (R1/G4/SCC);
полный дизайн — ``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §2–3.

ЦЕЛЬ. Свести блоки динамики к ДВУМ (``HypDiff`` + ``ODE``); границы/НУ/ОДУ-связь
— атрибуты ``HypDiff`` (``.initial/.boundary``), а не отдельные блоки. Новые
модули (STUB — НЕ реализованы):
  * ``blocks/hypdiff.py`` — ``HypDiff(state, C, sys)``; **единственное место
    задания ``C``**; fluent ``.right_side([...]).initial([...]).boundary(...)
    .add_to(sys)``; ``.boundary(s=..., value=..., component=override)``;
    ``.boundary(s=..., ode=ODE(...))``; per-side (M7) через ``side``/``s``.
  * ``blocks/ode.py`` — ``ODE(state, sys).right_side(expr).initial(val).add_to``;
    ``X.at(0.0)[0]`` — ссылка на тот же слой (неявная связка).
  * ``blocks/ode_context.py`` — ``ODEContext`` (уже есть), M5: чтение слоя через
    ``peek`` (G4).

M4-КОНТРАКТ НА БЛОКАХ (закрытие R1, ``math/12`` §12.6): ``HypDiff``/``ODE``
объявляют ``reads``/``writes`` (из потока переменных и ``Expr.names()``) и
``residual/initial_guess/snapshot/contraction_estimate``. Тогда ``_solve_group``
разрешает связку БЕЗ ``depends_on=['hyp']`` и без warn+один-проход (R5/G4).

АВТО-ЗАВИСИМОСТИ (P15/R1) И ЦИКЛ. ``System._dependency_edges`` уже строит рёбра
«производитель→потребитель» из ``reads``/``writes`` (``provides`` ∈ writes;
``LinkingVariable`` разрешается и по ``source_name``). Достаточно объявить
``reads``/``writes`` на ``HypDiff``/``ODE``: ``HypDiff`` пишет ``X`` и читает
``z``; ``ODE`` пишет ``Z_numeric`` и читает ``X`` → цикл ``x(s0,t)↔z`` → SCC
``{HypDiff, ODE}`` → ``System._solve_group``. ``depends_on`` — ручной override.

G4. Граничные ОДУ-связи читают ``x/y`` ТОГО ЖЕ СЛОЯ через ``LinkingVariable.peek``
(непадающе), ``at`` остаётся строгим; ребро даёт ``reads``/``writes``, поэтому
ручной ``depends_on=['hyp']`` не нужен.

СВЕДЕНИЕ БЫВШИХ БЛОКОВ (§6.4.9, §8.3):
  ``PlainBoundaryBlock`` → ``.boundary(s=..., value=...)``;
  ``ODESourceBlock`` → ``ODE(z,sys).right_side(...).initial(...)``;
  ``DeferredBoundaryBlock`` → ``.boundary(s=..., value=<LinkingVariable>)``;
  граничный ``ODEBlock`` → ``.boundary(s=..., ode=ODE(...))``;
  ``CoupledBoundaryBlock`` → ``.boundary(s=S0, ode=ODE(...))`` + итерации в
  ``FixedPointScheme``/``NewtonScheme`` (``schemes/iterative.py``);
  ``HypBlock`` → ``HypDiff``.  Роль компоненты — из знаков ``C``; ``component=``
  override (Q1b).

СОХРАНЕНИЕ ЧИСЕЛ V1. Путь v1 (``CoupledBoundaryBlock`` + ``TrapezoidalSolver``)
НЕ трогаем; ``HypDiff``-шаг идёт ТОЛЬКО через ``DefaultScheme`` (побайтовый
маршрутизатор к тем же ``center_solve``/``boundary_*``), связка сводится к той
же (★)/(EQ). Критерий — ``.kilo/plans/…-m5-…-design.md`` §6.

============================================================================
M6b: ПОДКЛЮЧЕНИЕ СЕМЕЙСТВ К ``HypDiff`` (ДИЗАЙН) — см. ``schemes/__init__.py`` §9
============================================================================

Дизайн: ``.kilo/plans/1794261850149-m6b-family-wiring-design.md``; источник
истины ``RELEASE_v2.md`` §5.4, §5.6.2.2, §5.6.4.1–.4, §6.4.5, §6.4.8, §9.7.

Суть (только контракт блока): ``HypDiff._solve_node`` при выборе семейства
(``getattr(sch,'family_data',False)``) ДОПОЛНИТЕЛЬНО заполняет
``ctx.rhs``/``tau``/``y_prev`` (иначе ``ctx`` бит-в-бит как сегодня):
  * ``ctx.rhs = g(τ,u)`` — замыкание над ``self._rhs``-``Expr`` (правая часть
    ``.right_side``), вычисляемое в пробной точке ``(s=point[0], τ)`` при
    ВРЕМЕННО связанном ``X:=u``; сохранение/восстановление ключа хранилища
    ``NumericVariable`` в ``try/finally`` (зонды стадий не загрязняют storage);
  * ``ctx.tau = point[1]``; ``ctx.dt = None`` (драйвер семейства берёт ``h_x``
    из ``neighbours.right``, ``h_y`` — из ``neighbours.left``); ``ctx.y_prev`` —
    состояние ноги по своей нити (``_prev_node``).
``neighbours.left/right`` заполняются теми же аксессорами, что и для трапеций
(no-drift). Границы и НУ-слой (``t==T0``, ``_solve_boundary``) НЕ меняются:
семейства ``Π_S=Mid_f`` ⇒ только внутренность; границы — ``Default``/
``BoundaryStep``. Без регистрации семейства ``solve`` побитово как v1.
Один ``step`` семейства возвращает ПОЛНЫЙ узел ``[x_n,y_n]`` (комбинированный
драйвер: обе нити x/y, связь через стадийные значения; см. ``schemes/__init__.py``
§9.2–9.3).
"""
from .boundary import boundary_ode_step, boundary_plain_step
from .hyp_block import HypBlock
from .ode_block import ODEBlock
from .plain_block import PlainBoundaryBlock
from .ode_source import ODESourceBlock
from .deferred_block import DeferredBoundaryBlock
from .coupled_block import CoupledBoundaryBlock
from .ode_context import ODEContext, call_ode_fn
from .hypdiff import HypDiff
from .ode import ODE

__all__ = [
    'boundary_ode_step', 'boundary_plain_step',
    'HypBlock', 'ODEBlock', 'PlainBoundaryBlock',
    'ODESourceBlock', 'DeferredBoundaryBlock',
    'CoupledBoundaryBlock', 'ODEContext', 'call_ode_fn',
    # M5: две динамики (fluent-API)
    'HypDiff', 'ODE',
]
