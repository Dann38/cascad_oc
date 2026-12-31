"""Модель значений: система, узлы, блоки.

АРХИТЕКТУРНАЯ ЗАМЕТКА: кейс ``cases/case1`` (роль: архитектор).
ПОСТАНОВКА ИЗМЕНИЛАСЬ (ОДУ читает ``x(s0,t)``); выводы про «ацикличный кейс»
УСТАРЕЛИ. Актуальная постановка образует цикл на слое, см. план
``.kilo/plans/1794223868393-case1-architecture.md``.

ПОРЯДОК РАЗРЕШЕНИЯ ПО СЛОЯМ ``t``.
``System.solve`` (``system.py:107-123``) собирает времена слоёв, сортирует по
``t`` и на каждом слое вызывает блоки РОВНО ОДИН РАЗ в порядке
``_sort_blocks`` (топосортировка Кана по ``depends_on``, ``system.py:76-105``).
Для НОВОГО кейса этого недостаточно: связка ``x(s0,t) ↔ z ↔ y(s0,t)=z`` —
ЦИКЛ, и её надо решать ИТЕРАТИВНО на слое.

--- ПРОБЕЛЫ (system) -------------------------------------------------------

П1 (БЛОКИРУЮЩИЙ). ЦИКЛЫ не детектируются. ``_sort_blocks`` (``system.py:104-105``)
    при наличии цикла возвращает остаток в порядке ``add_block`` — молча
    неверный порядок, без ошибки (подтверждено ``_audit_diag_cycle.py``).
    Раньше в case1 цикла не было; теперь цикл ЕСТЬ.
    МИНИМАЛЬНОЕ ИЗМЕНЕНИЕ: либо ``raise`` на непустом остатке, либо выделять
    сильносвязные компоненты (Tarjan/SCC) и помечать их как «связанные группы».

П2 (БЛОКИРУЮЩИЙ). Один проход по блокам на слой, без итераций/совместного
    решения (``system.py:118-121``). Нужен послойный проход по связанной группе
    до сходимости: ``_solve_coupled(group, t, tol, max_iter)``
    (fixed-point/Jacobi/Gauss-Seidel, опц. Ньютон). Для минимального пути
    (само-итерирующийся ``CoupledBoundaryBlock``, см. ``blocks/``) ``solve``
    можно не менять; для ОБЩЕГО пути — изменить.

П3. ``Block.provides`` (``block.py:34-37``) объявлен, но не используется
    сортировкой: зависимости — ручные строки имён блоков. Нужно для
    корректной SCC/цикла на уровне переменных (``reads``/``writes``).

П4. ``Block.solve_layer`` (``block.py:43-45``) однопроходен по контракту.
    Для итератора нужен способ сообщить «не сошлось»/«ещё итерацию»:
    ``residual(t)``/``snapshot(t)`` и ``initial_guess(t)`` (предыдущий слой).

П5. НЕТ автоматического ребра «граничные/связующие блоки -> ``HypBlock``».
    На слое ``t=T0`` входной слой ``start_l/start_r`` заполняет только
    ``HypBlock.solve_layer(T0) -> solve_initial`` (``hyp_block.py:38-41``).
    Поэтому нужны ЯВНЫЕ ``depends_on=['hyp']`` у границ/связки; иначе часть
    порядков ``add_block`` падает (``TypeError: 'NoneType' object is not
    subscriptable`` в ``boundary_plain_step``; см. ``ERROR.md`` п.4).
    МИНИМАЛЬНОЕ ИЗМЕНЕНИЕ: автовывод зависимостей по переменным
    (``reads``/``writes``, см. П3) ЛИБО явная зависимость «чтение начального
    слоя» в builder'е. Это и есть гарантия порядка для новой связки.

ИТОГ: минимальный путь — новый ``CoupledBoundaryBlock`` + явные зависимости;
общий и надёжный — SCC + послойная итерация в ``System.solve`` + ``Block.residual``.

--- M2: СХЕМЫ (интеграционные зацепки; полное описание — ``schemes/__init__.py``)

M2 вводит пакет ``schemes/`` (``Scheme`` ABC + ``DefaultScheme``) БЕЗ смены пути
исполнения: ``System.solve`` (``system.py:110-126``) и блоки продолжают звать
``TrapezoidalSolver`` напрямую. Числа v1 не меняются (RELEASE_v2 §9/§12.2).

Добавляются минимальный реестр и точки входа:
  * ``System.use(scheme, where=None)`` — регистрация схемы; ``where`` (селекторы
    ``'X'`` / ``('z','X@S0')`` / ``'*'``) только СОХРАНЯЕТСЯ; разрешение — M6;
  * ``System.scheme_for(node, mesh)`` — выбор схемы по предикатам ``Π_S(узел)``
    (M2: ``DefaultScheme`` = catch-all; полные предикаты — M3);
  * ``System._schemes`` — ленивый ``SchemeSet.default()``.
  ``schemes`` импортируется ЛЕНИВО (внутри метода): направление зависимостей
  ``system ↛ schemes`` (§3.2), иначе цикл.
  * ``Block.scheme: Optional[Scheme] = None`` + ``Block.get_scheme(node, mesh)``;
    ``DynamicBlock(Block)`` — зацепка под ``HypDiff``/``ODE`` (M5). Старые
    ``HypBlock``/``ODEBlock``/``PlainBoundaryBlock``/``CoupledBoundaryBlock``
    в M2 НЕ трогаем.

ГЛАВНЫЙ ИНВАРИАНТ (§4.4): ``Block`` = КАКИЕ узлы и КОГДА; ``Scheme`` = КАК
считать ОДИН узел (per-node!); ``System`` = ПОРЯДОК. Смешение «per-node» и
«per-block» — риск R1 (RELEASE_v2 §12.2). ``System.solve`` в M2 НЕ меняется;
SCC + послойная итерация — это M4 (П1, П2 выше остаются в силе).

--- M4: SCC + ПОСЛОЙНАЯ ИТЕРАЦИЯ (РЕАЛИЗОВАНО) ----------------------------

П1–П5 закрыты. ``System`` получил:

  * ``CyclicDependencyError`` — бросается ``_sort_blocks`` на цикле (G1,
    ``ERROR.md`` §4): молчаливый ``result + remaining`` УДАЛЁН;
  * ``_scc_groups()`` — SCC (Tarjan) по графу зависимостей, конденсация,
    стабильная топосортировка; группа ``|g|>1`` (или петля) — циклическая;
  * ``_solve_group(group, t, tol, max_iter, mode)`` — Gauss-Seidel по блокам
    до ``max|residual| < tol``; старт — ``Block.initial_guess``; критерий —
    ``Block.residual`` и/или ``Block.snapshot`` (несходимость/отсутствие сигнала
    → ``RuntimeWarning``, НЕ замалчивается);
  * ``solve(tol, max_iter, mode)`` — алгоритм §8.2: DAG-блоки одним проходом,
    циклические группы — итеративно; порядок от ``add_block`` не зависит (§9.4);
  * ``Block.reads/writes`` + авто-рёбра «производитель → потребитель» (P15,
    ``provides`` считается записью); ``depends_on`` — ручной override;
  * ``LinkingVariable.peek`` (M5, §4.3) даёт итератору текущую оценку слоя;
    ``at`` остаётся строгим.

--- M5: БЛОКИ ``HypDiff``/``ODE`` + АВТО-ЗАВИСИМОСТИ (ДИЗАЙН) ---------------

Источник истины: ``RELEASE_v2.md`` §3.1/§4.4, §5.6.6, §6.4.3–6.4.4, §8.1–8.3;
``math/12`` §12.4/§12.6 (R1/G4); дизайн —
``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §3/§5.

``System`` в M5 получает:

  * ``add_dynamics(block)`` — регистрация ``DynamicBlock`` (``HypDiff``/``ODE``);
    эквивалент ``block.add_to(sys)``. ``System`` НЕ импортирует ``blocks``
    (направление §3.2) — работает по duck-typing (``.reads``/``.writes``/
    ``.residual``/``.C``/...). Триггерит авто-вывод рёбер (P15).
  * ``hyperbolic_dynamics()`` — возвращает зарегистрированную гиперболическую
    динамику (блок с атрибутом ``C``); ``CharacteristicMesh(sys, …)`` и
    ``plan/validate`` берут ``C`` ОТСЮДА, а не из ``System`` (§3.1). При
    нескольких гип. динамиках — явная ошибка (или параметр выбора).

АВТО-ЗАВИСИМОСТИ (P15/R1). ``_dependency_edges`` УЖЕ строит рёбра
«производитель→потребитель» из ``reads``/``writes`` (``provides`` ∈ writes;
``LinkingVariable`` разрешается и по ``source_name``). Правок не требуется —
достаточно, чтобы ``HypDiff``/``ODE`` объявили ``reads``/``writes`` (закрытие R1).
``depends_on`` остаётся ручным override.

ЦИКЛ ``x(s0,t)↔z`` И G4. ``HypDiff`` пишет ``X`` и читает ``z`` (граница
``value=z``); ``ODE`` читает ``X`` (``X.at(0.0)[0]``) и пишет ``Z_numeric`` →
рёбра ``HypDiff→ODE`` и ``ODE→HypDiff`` → SCC ``{HypDiff,ODE}`` → ``_solve_group``
(§8.2). Граничные ОДУ-связи читают ``x/y`` ТОГО ЖЕ СЛОЯ через
``LinkingVariable.peek`` (G4) — БЕЗ ручного ``depends_on=['hyp']``. Порядок
``add_dynamics`` не влияет (Утв.12.4).

``mode='jacobi'`` (R3): M4 бросает ``NotImplementedError``; M5 формализует
двухбуферный своп (см. ``schemes/iterative.py`` §3). ``Neighbour``-механизм и
критерий ``max(residual, Δsnapshot)`` — без изменений.

СОХРАНЕНИЕ ЧИСЕЛ V1. ``_solve_group`` и DAG-быстрый путь не меняются; ``HypDiff``-
шаг идёт только через ``DefaultScheme`` (побайтово к ``TrapezoidalSolver``/
``boundary_*``); M2-путь ``CoupledBoundaryBlock`` не трогаем. Критерий —
``.kilo/plans/1794235897980-m5-hypdiff-ode-expr-design.md`` §6.

--- M6: PYTHON-FIRST API (ДИЗАЙН; реализации нет) --------------------------

Источник истины: ``RELEASE_v2.md`` §3.1, §5.3, §6.4.1–6.4.2, §6.4.5–6.4.6,
§6.4.8, §6.4.10, §10.1. Полный дизайн —
``.kilo/plans/1794260950907-m6-python-first-api-design.md``. Инварианты:
R1 (схема per-node, НЕ per-block); направление ``system ↛ schemes`` (ленивый
импорт); ``C`` — только из ``HypDiff`` (§3.1).

=== 1. Хэндлы переменных (сахар над ``var_*``; каждый — ``Expr``) ==========

Новые методы ``System`` (ВСЕ возвращают ``Expr`` = ``VarRef(name)``):

    numeric(name, dim=1)          -> Expr   # NumericVariable + хэндл
    analytic(name, fn, dim=1)     -> Expr   # AnalyticVariable + хэндл
    const(name, value, dim=1)     -> Expr   # КОНСТАНТНАЯ AnalyticVariable (НЕ блок)
    linking(name, dim=1, source=None) -> Expr  # LinkingVariable (+peek) + хэндл
    add(variable: Variable)       -> Variable  # единая низкоуровневая регистрация
    time()                        -> Expr   # == expr.Time()

Семантика: метод регистрирует переменную (как ``var_*``) и возвращает
``as_expr(self.variables[name])`` (= ``VarRef(name)``), поэтому поддержаны
``X[0]``/``X.at(s0)``/арифметика (§6.4.2). Низкоуровневый путь (§6.4.1):
``sys.add(NumericVariable('X', dim=2))`` и т.д.

``linking`` — решающая деталь. ``source`` по умолчанию:
``_default_link_source(name) = f"{name[:1].upper()}{name[1:]}_numeric"``
(``sys.linking('z')`` → ``'Z_numeric'``, как в §6.4.8). Если ``source is None``
(дефолт) и ``source_name`` не зарегистрирован — ``System`` АВТО-СОЗДАЁТ
``NumericVariable(source_name, dim)`` (``ODE._store`` и viz пишут/читают этот
источник; в M5-тесте регистрировали вручную). Если ``source`` задан ЯВНО и не
зарегистрирован — ``ValueError`` (НЕ создавать молча: защита от опечатки).
``LinkingVariable`` биндится к системе (``bind(self)``). ``ODE(z, sys)``
разрешает источник через ``_resolve_state`` (``Expr`` → ``variables['z']`` →
``LinkingVariable`` → ``source_name``) — уже реализовано (``blocks/ode.py:54``).

Обратная совместимость (§10.1): ``var_analytic``/``var_const``/``var_numeric``/
``var_deferred`` СОХРАНЯЮТСЯ как низкоуровневые (возвращают ``Variable``, НЕ
``Expr``) — их тип менять НЕЛЬЗЯ (на него опираются ``HypDiff``/тесты). Новый
сахар — надстройка; ``var_*`` рекомендовано реализовать через ``add``. Дубликат
имени → ``ValueError`` (как сейчас). ``DeferredVariable`` — алиас (есть).

=== 2. ``MeshPlan`` + ``System.plan`` =====================================

``MeshPlan`` живёт в ``schemes/plan.py`` (рядом с ``Diagnostics``/``NodeColor``:
он ссылается на ``Scheme``/``NodeClass``/``NodeColor``). ``System.plan``
импортирует его ЛЕНИВО → ``system ↛ schemes`` сохранён.

Контракт ``MeshPlan`` (dataclass; данные для M7 ``plot_scheme_map``):

    mesh:        CharacteristicMesh
    C:           object        # матрица скоростей: hyperbolic_dynamics().C (§3.1)
    diagnostics: Diagnostics    # = SchemeSet.validate(mesh): κ(n), цвет, классы
    nodes:       List[Node]     # mesh.all_nodes()
    # Аксессоры (ПУБЛИЧНЫЙ контракт M7; node — Node ИЛИ Point):
    node_scheme(node) -> Optional[Scheme]   # sch(n)=argmax prio over κ(n); None при κ=∅/конфликте
    node_color(node)  -> NodeColor          # status ok/missing/conflict + color
    node_class(node)  -> Optional[NodeClass]
    coverage(node)    -> frozenset          # κ(n)
    categories()      -> Dict[NodeClass, List[Node]]
    ok -> bool                              # == diagnostics.ok

``System.plan(mesh) -> MeshPlan``: (1) ``dyn = self.hyperbolic_dynamics()``;
``None`` → ``ValueError`` (C неизвестна — не молчать); несколько → ``ValueError``
уже в ``hyperbolic_dynamics``; (2) ``C = dyn.C``; (3) ``report =
self._ensure_schemes().validate(mesh)`` (ОДИН проход — ``Diagnostics`` уже несёт
κ/цвет/класс/sch(n)); (4) собрать ``MeshPlan``. ``plan`` НЕ бросает на узлах без
схемы/конфликтах (диагностика; ``plan.ok`` отражает). ``sys.validate`` ОСТАЁТСЯ
делегированием в ``SchemeSet.validate`` (§5.3/§6.4.6) — не менять.

=== 3. Разрешение селекторов ``where`` в ``System.use`` ===================

``use(scheme, where=None)``: регистрирует схему (по ``id``); СИНТАКСИС селектора
проверяет СРАЗУ (``ValueError``); разрешение имя→блоки→узлы — ЛЕНИВО (блоки
могут добавляться ПОСЛЕ ``use``); связка ``(scheme, selector)`` хранится;
возвращает ``scheme``.

Формы: ``None``/``'*'`` — все узлы; ``'NAME'`` — узлы блоков, представляющих
``NAME``; ``('e1','e2',...)`` — группа, где ``e`` = ``'NAME'`` или
``'NAME@REGION'`` (``REGION∈{S0,S1,left,right}``, ``left≡S0``, ``right≡S1``).

Разрешение в ПРЕДИКАТ УЗЛА ``sel(node)``:
  * ``'*'`` → True;
  * ``'NAME'`` → ``node ∈ ⋃{ b.nodes(mesh) : b представляет NAME }``, где блок
    «представляет» NAME, если ``NAME ∈ b.writes`` (``provides`` ∈ writes) либо
    ``b.state_name/b.link_name == NAME``; ``Block.nodes(mesh)`` — новый хук
    (дефолт ``mesh.all_nodes()``; ``HypDiff`` → ``mesh.all_nodes()`` [его
    собственный ``applies`` сузит до внутренности]; ``ODE`` → узлы ``σ=s*``);
  * кортеж → объединение по всем NAME, затем пересечение с РЕГИОНОМ, если он
    задан (``@S0`` → ``point[0]==mesh.S0`` и т.п.); разные регионы в кортеже →
    ``ValueError``.

Приоритет (§5.3/§5.6.3.3): селектор НЕ меняет ``priority`` схемы, а только
СУЖАЕТ множество узлов, где схема ДОПУСТИМА:
``Π_S^eff(node) = sel_S(node) ∧ S.applies(node, mesh)``. ``scheme_for(node)`` =
``argmax priority`` по ``{S : Π_S^eff(node)}``; дефолт (prio 0, ``sel=True``,
catch-all) добирает остаток. Семейства (``priority=10``) с ``where='X'``
побеждают дефолт на внутренности X и отсутствуют там, где их ``applies`` ложно
(границы/НУ/выходной слой → дефолт) — ровно как в §6.4.8. Реализация: хранить
``sel`` рядом со схемой в ``SchemeSet`` (``register(scheme, sel=None)``) и
вычислять ``Π_S^eff``; ``Scheme.applies`` НЕ мутировать (R1/§5.3).

``FixedPointScheme``/``NewtonScheme`` (связка, SCC): ``applies=False`` → в κ НЕ
входят; ``where=('z','X@S0')`` — привязка КОНФИГУРАЦИИ ГРУППЫ. ``System.solve``
перед итерацией циклической группы ищет связанную итерационную схему, чей
селектор покрывает блоки группы (пересечение имён), и берёт её
``mode/tol/max_iter``; иначе дефолты (``gauss_seidel``/``self.tol``/
``self.max_iter``). Так §6.4.5 ``sys.use(FixedPointScheme(...),
where=('z','X@S0'))`` параметризует ``_solve_group``.

Нерезрешённые селекторы: ошибка СИНТАКСИСА → ``ValueError`` сразу; отсутствие
цели (имя не блок/не переменная) → при первом разрешении ОДИН ``RuntimeWarning``
и связка-пустышка (не покрывает ни одного узла), т.к. ``validate`` НЕ должен
бросать (§5.2); строгий режим ``use(..., strict=True)`` → ``ValueError``.

``@scheme`` (schemes/scheme.py): ``def scheme(id, name=None, family=None,
priority=None)`` — декоратор класса ``Scheme``: ставит ``cls.id`` (+override) и
регистрирует класс в модульном ``SCHEME_REGISTRY``; ``sys.use`` принимает
ЭКЗЕМПЛЯР (без изменений).

=== 4. Проверка §6.4.8 (строка → API) и пробелы M6 ========================

«Ровно M6»: 967–972 (``const``/``analytic``/``numeric``/``linking`` → ``Expr``),
982 (``sys.use(RK4(), where='X')``), 984 (``sys.plan(mesh)``).
Уже есть: 959–960 (imports блоков/схем), 974–980 (HypDiff/ODE fluent),
984 (``sys.validate``). Относится к M7: 985 (``plot_scheme_map``/
``scheme_legend``), 987 (``plot_unknown``), 988 (``plot_residual``).
К M8: 988 (в примере не определён ``x_an``).

ПРОБЕЛЫ M6, блокирующие §6.4.8 ДОСЛОВНО:
  1. ``System.__init__(S=..., T=...)`` — сейчас конструктор БЕЗ аргументов;
     нужны поля S/T и регистрация ``S0/S1/T0/T1`` (аналитические константы).
  2. Мост ``C1/C2``: ``CharacteristicMesh`` читает ``C1/C2`` из переменных, а
     ``C`` живёт ТОЛЬКО в ``HypDiff`` (§3.1) — нужно выводить ``C1/C2`` из
     ``hyperbolic_dynamics().C`` (при построении mesh/плана), НЕ копируя C.
  3. Сахар ``numeric/analytic/const/linking`` (п.1) — отсутствует.
  4. ``linking('z')``: дефолтный источник ``Z_numeric`` + АВТО-создание
     NumericVariable-источника (иначе ``ODE._store`` падает).
  5. Разрешение ``where`` (п.3) — сейчас только СОХРАНЯЕТСЯ.
  6. ``sys.plan(mesh)`` + ``MeshPlan`` (п.2) — отсутствует.
  7. ``.initial([x0, y0])`` с «сырыми» скалярными callable (``lambda s: ...``):
     ``as_expr(callable)`` даёт ``Const(fn)``, а не ``fn(point[0])`` — нужно
     поддержать callable-лист (``fn(point[k])``) ЛИБО требовать ``sys.analytic``-
     хэндлы. §6.4.8 использует сырые ``lambda`` (см. ``expr/__init__.py``).
  8. ``sys.solve(mesh)`` — текущая сигнатура НЕ принимает ``mesh``; добавить
     опциональный ``mesh`` (совместимо со старыми вызовами).
  9. Публичное имя пакета: §6.4.8 импортирует ``cascadoc``; репозиторий —
     ``cascadoc_new`` — нужен экспорт-алиас/переименование.
 10. ``@scheme`` + ``schemes.scheme`` (export) — отсутствует (§6.4.5).

R1 соблюдён (селектор не делает схему per-block); ``system ↛ schemes`` — только
ленивые импорты; ``C`` — единственное место ``HypDiff``.
"""
from .node import Node, NodeClass
from .system import System, CyclicDependencyError, ConvergenceSignalError, GroupResult
from .block import Block, DynamicBlock

__all__ = ['Node', 'NodeClass', 'System', 'Block', 'DynamicBlock',
           'CyclicDependencyError', 'ConvergenceSignalError', 'GroupResult']
