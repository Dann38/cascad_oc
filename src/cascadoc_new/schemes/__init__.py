"""Пакет схем вычислений — ядро релиза v2 (RELEASE_v2 §5, §3.3).

Роль. ``Scheme`` — «нить, задающая взаимодействие слоёв»: правило дискретизации
ОДНОГО узла из его соседей по характеристикам. Границы ответственности (§4.4):

    * ``Block``  — знает КАКИЕ узлы и КОГДА (слои);
    * ``Scheme`` — знает КАК считать ОДИН узел (правило дискретизации);
    * ``System`` — знает ПОРЯДОК и согласование (SCC + итерации, M4).

Схема привязана К УЗЛУ (per-node), НЕ к блоку (§5.2, §12.2): ``applies(node,mesh)``
и ``scheme_for(node,mesh)`` принимают узел; одна схема покрывает произвольное
подмножество узлов.

ЭТАП M2 (этот пакет). Границы этапа:

  * ввести контракт ``Scheme`` (ABC) и ``SchemeContext`` (``scheme.py``);
  * реализовать ``DefaultScheme`` (``default.py``) как ТОЧНЫЙ адаптер
    существующих ``TrapezoidalSolver.center_solve/left_solve/right_solve`` и
    ``boundary_ode_step``/``boundary_plain_step`` — «побайтовый перенос формул»,
    числа v1 НЕ меняются (§9, §12.2);
  * минимальный реестр ``SchemeSet`` (register/scheme_for/default) и точки
    интеграции (``System.use``/``scheme_for``, ``Block.scheme``) — БЕЗ смены
    пути исполнения.

НЕ входит в M2 (интерфейсные зацепки — в конце файла):
``NodeClass``/``mesh.classify`` и per-node предикаты ``Mid_f/Init/Fin/BL/BR``
(M3); ``ExplicitEuler/ImplicitEuler/RK2/RK4`` (M3, ``families.py``); покрытие κ
и ``validate`` (M3); ``residual/initial_guess/snapshot`` и ``FixedPointScheme``/
``NewtonScheme`` (M4, ``iterative.py``); полный ``BoundaryStep`` (M4/M6,
``boundary.py``); viz-карта (M7).

============================================================================
1. СТРУКТУРА ПАКЕТА И ПОРЯДОК ЗАВИСИМОСТЕЙ (§3.2, §3.3)
============================================================================

    schemes/
      __init__.py   — эта заметка + публичные экспорты.
      scheme.py     — Scheme (ABC) + SchemeContext + SchemeSet   [M2 контракт;
                      M3: coverage/validate/color + Diagnostics/NodeColor].
      default.py    — DefaultScheme (трапеции/Crank–Nicolson)     [M2].
      predicates.py — предикаты Π_S: BL/BR/Init/Fin/Mid_f         [M3].
      families.py   — ExplicitEuler, ImplicitEuler, RK2, RK4      [M3].
      iterative.py  — STUB → FixedPointScheme, NewtonScheme       [M4].
      boundary.py   — STUB → BoundaryStep (Φ_B; ode/value)        [M4/M6].

СТАТУС M3 (реализовано): ``NodeClass`` (``system/node.py``) + ``mesh.classify``
(``σ=p[0]``, ``τ=p[1]``; приоритет граница > start > final > center; класс слоя
разрешается ПЕР-УЗЛОВО по нити/индексам ``(i,j)``, сторона σ — только tie-break
цвета, R3); предикаты ``schemes/predicates.py`` (``Scheme.applies``), причём
``Mid_f`` — ПЕР-СЕМЕЙНЫЙ ``(n^-_f≠∅)∧(n^+_f≠∅)`` через ``mesh.mid_thread``
(R1; эквивалентность ``Mid_f⟺classify==CENTER`` — доказанное следствие);
семейства ``ExplicitEuler``/``ImplicitEuler``/``RK2``/``RK4`` (формулы §5.6.4.2,
Π=Mid_f, НЕ default), с привязкой нити ``thread='x'|'y'`` (предшественник
``n^-_f`` по СВОЕЙ нити, R2); покрытие κ(n) ``SchemeSet.coverage`` и диагностика
``SchemeSet.validate``/``color`` (+ ``Diagnostics``/``NodeColor``), включая C3
(стенсил-согласованность через ``Scheme.stencil_nodes``, R6; полное заполнение
стенсила — M4) и ``sys.validate(mesh)``. Числа v1 не меняются (default = трапеции).

Зависимости строго «вниз», без циклов (§3.2): ``schemes → system + core``
(+ ``solvers`` для default). Обратное направление ЗАПРЕЩЕНО.

  * ``scheme.py`` импортирует только stdlib/``typing``/``numpy``; ``System``/
    ``Node`` — под ``TYPE_CHECKING``. Нулевые runtime-циклы.
  * ``default.py`` импортирует ``schemes.scheme`` и ``solvers.solver``
    (``TrapezoidalSolver``).
  * АНТИ-ЦИКЛ: НИКАКОЙ модуль ``schemes/`` не импортирует ``blocks/`` на уровне
    модуля. Переиспользование ``boundary_*`` делается ЛОКАЛЬНЫМ импортом внутри
    функции-шага (иначе цикл ``blocks → schemes → blocks``).
  * ``system`` НЕ импортирует ``schemes`` на уровне модуля: ``System.use``/
    ``System.scheme_for`` импортируют ``SchemeSet`` ЛЕНИВО (внутри метода) —
    направление ``system ↛ schemes`` сохраняется.

----------------------------------------------------------------------------
ЗАМЕЧАНИЕ О ТЕКУЩЕЙ РАСКЛАДКЕ. В репозитории ядро ещё лежит как ``core/``
(``Point``/``Variable``), а целевое дерево §3.3 (``vector/``+``variables/``+
``expr/``) появится позже (M5/M6). M2 опирается на ТЕКУЩИЕ модули ``core`` и
``system``; никаких переименований ядра в M2 не делает.

============================================================================
2. КОНТРАКТ Scheme (ABC) — ``scheme.py``   (§5.1, §5.6.3)
============================================================================

Спецификация: ``S = (id, Π_S, Φ_S, p_S, stab_S, prio_S)``.

Атрибуты уровня класса (наследник переопределяет; значения — дефолты,
пригодные для ``DefaultScheme``)::

    id:       str   # 'trapezoid' | 'rk4' | ...   (уникален в реестре)
    name:     str   # человекочитаемое имя ('Трапеции', 'RK4', ...)
    family:   str   # 'trapezoid' | 'euler' | 'runge_kutta' | 'boundary' | 'iterative'
    priority: int   # prio_S; конфликт покрытия κ; default — САМЫЙ НИЗКИЙ (0)
    order:    int   # p_S (порядок аппроксимации); default 2
    stable:   bool  # stab_S (A-устойчивость);     default True

Методы::

    @abstractmethod
    def applies(self, node, mesh) -> bool
        Π_S(node) — PER-NODE предикат (НЕ per-block). Сигнатура ФИКСИРОВАНА.
        M2: абстрактный (обязателен). DefaultScheme в M2 = catch-all (True для
        любого вычислимого узла). Полные Mid_f/Init/Fin/BL/BR — M3.

    @abstractmethod
    def step(self, ctx) -> np.ndarray
        Φ_S: посчитать значение ТЕКУЩЕГО узла ``ctx.node`` по стенсилу соседей.
        Возвращает ``np.ndarray`` (та же форма и порядок компонент, что писал
        legacy-код). M2: абстрактный; DefaultScheme делегирует (см. §4).

    def residual(self, ctx) -> float          # M2: НЕ абстрактный, default 0.0
        Мера несходимости слоя. ``0.0`` = «однопроходная/сразу сошлась».
        Реальная семантика + ``converged`` — M4 (зацепка, НЕ вводить в M2).

    def initial_guess(self, ctx) -> np.ndarray # M2: НЕ абстрактный
        Стартовое приближение: значение того же узла с предыдущего слоя
        (``ctx.prev_node``/``ctx.node``), иначе ``np.zeros(dim)``. Заглушка до M4.

    def bind(self, system, solver=None) -> None  # lifecycle, НЕ абстрактный
        Привязать систему/адаптер. DefaultScheme строит здесь ``TrapezoidalSolver``.

    def __repr__(self) -> str

Явно: в M2 АБСТРАКТНЫ только ``applies`` и ``step``; ``residual``/
``initial_guess``/``bind`` — обычные методы с заглушечной семантикой до M3/M4.

============================================================================
3. SchemeContext — ``scheme.py``   (§5.1)
============================================================================

Носитель данных шага. Строится БЛОКОМ-владельцем (только блок знает индексы
``(i, j)`` и умеет вызвать mesh-аксессоры), а НЕ ``System``/``SchemeSet``.

    system:     System          # чтение коэффициентов B/F/G/C
    node:       Node            # вычисляемый узел
    point:      Point           # = node.point (legacy-функции берут Point)
    neighbours: Neighbours      # стенсил; поля — Node (или None):
          .left   — входящая по +C2 (нить y, (i,j-1)) на пред. слое → *_solve: st_l
          .right  — входящая по -C1 (нить x, (i+1,j)) на пред. слое → *_solve: st_r
          .prev   — тот же граничный узел пред. слоя     → boundary_ode_step: prev_*
          .char   — приходящая характеристика границы    → boundary_*_step: char_*
    dt:       Optional[float]   # Δt слоя (t − t_prev). M2: опционально
                                # (трапеции берут hl/hr из точек); M4: нужно.
    side:     Optional[str]     # 'left'|'right' для границ (s==S0/S1). M2-роутинг.
    kind:     Optional[str]     # M2-min: 'center'|'boundary'|'initial'|'final'.
                                # В M3 заменяется на NodeClass (§4.5).
    value:    Optional[float]   # предписанное значение plain-границы; Expr
                                # разрешается ВЫЗЫВАЮЩИМ до сборки ctx.
    mesh:     Optional[CharacteristicMesh]  # M3-предикаты/покрытие.
    owner:    Optional[Block]   # блок-владелец (запись/диагностика).
    prev_node:Optional[Node]    # узел предыдущего слоя (initial_guess).

Каждый элемент ``neighbours`` — ``Node``; legacy-аргументы получаются ровно как
``n.point`` и ``n['X']`` (тем самым аргументы совпадают с текущими вызовами
``solver``/``boundary``). ``Neighbours`` — простой контейнер (NamedTuple или
небольшой класс-носитель); импорт из stdlib, без зависимостей.

============================================================================
4. DefaultScheme — ``default.py``   (§5.4, §5.6.4.5)
============================================================================

    id='trapezoid'; name='Трапеции (Crank–Nicolson)'; family='trapezoid';
    order=2; stable=True; priority=0 (lowest, catch-all).

ГЛАВНОЕ ПРАВИЛО «побайтового переноса» (§9/§12.2): DefaultScheme НЕ выводит
ни одной формулы заново. ``step`` — чистый МАРШРУТИЗАТОР к существующему коду;
те же объекты/функции, тот же порядок аргументов → побитово те же числа.

  * ``bind(system)``: ``self._solver = TrapezoidalSolver(system)`` (как HypBlock).
  * ``applies(node, mesh)``: ``Π = Mid_f ∨ Init ∨ Fin ∨ BL ∨ BR`` (самый широкий
    предикат — default покрывает всё непокрытое, §5.6.4.5); ``None``-вход →
    ``True`` (catch-all).
  * ``step(ctx)`` — роутинг по классу узла (M2-min, ЗЕРКАЛИТ
    ``TrapezoidalSolver.solve_center``),::

        s, S0, S1 = ctx.point[0], ctx.mesh.S0, ctx.mesh.S1
        if ctx.kind == 'boundary' or s in (S0, S1):          # граница
            if ctx.value is not None:                        # plain
                return boundary_plain_step(
                    ctx.system, ctx.point,
                    ctx.neighbours.char.point, ctx.neighbours.char['X'],
                    ctx.value, ctx.side)
            return boundary_ode_step(                        # ode
                ctx.system, ctx.point,
                ctx.neighbours.prev.point, ctx.neighbours.prev['X'],
                ctx.neighbours.char.point, ctx.neighbours.char['X'],
                ctx.side)
        L, R = ctx.neighbours.left, ctx.neighbours.right
        if s == S0: return self._solver.left_solve (ctx.point, L.point, R.point, L['X'], R['X'])
        if s == S1: return self._solver.right_solve(ctx.point, L.point, R.point, L['X'], R['X'])
        return self._solver.center_solve(ctx.point, L.point, R.point, L['X'], R['X'])

ГАРАНТИИ НЕ-ДРИФТА:

  1. Вызовы идут на ТЕ ЖЕ методы ``TrapezoidalSolver`` и функции ``blocks.boundary``.
  2. ``ctx.neighbours`` заполняет владелец ТЕМИ ЖЕ mesh-аксессорами, что и сейчас
     (HypBlock — ``get_center_node_left/right``; границы — ``char``/``prev``),
     поэтому выбор соседей совпадает с ``TrapezoidalSolver._center_neighbours``.
  3. M2 НЕ переключает путь исполнения: блоки (HypBlock/ODEBlock/Plain/Coupled)
     продолжают звать ``solver``/``boundary_*`` напрямую. DefaultScheme —
     «теневая» реализация, проверяемая тестом равенства (см. §7). Реальное
     переключение блоков на схемы — M3.
  4. ``boundary_*`` подключаются ЛОКАЛЬНЫМ импортом внутри ``step`` (анти-цикл).

Замечание. «Граница — отдельная СХЕМА ``BoundaryStep`` (Φ_B)» (§5.6.6, Q1b) —
это M4/M6; в M2 граничная ветка ``step`` временная, чтобы адаптер был полным и
проверяемым. ``DefaultScheme`` — синоним «трапеций» (§4.5), default-схема при
незаданной (низший ``priority``).

============================================================================
5. РЕЕСТР SchemeSet — ``scheme.py``   (§5.3)
============================================================================

M2-минимум::

    class SchemeSet:
        register(scheme) -> None                  # добавить в набор
        scheme_for(node, mesh) -> Optional[Scheme]
            # S с МАКСИМАЛЬНЫМ priority среди {S : S.applies(node,mesh)}, иначе None
        @classmethod
        default() -> SchemeSet                    # набор с одним DefaultScheme()
        @property
        schemes -> List[Scheme]

M3 (РЕАЛИЗОВАНО): ``coverage(node, mesh) -> κ(n)``; ``validate(mesh) ->
Diagnostics`` (κ=0 → «схема не задана» / серый; неоднозначный ``argmax prio`` →
«конфликт» / красный); ``color(node, mesh) -> NodeColor`` — данные для viz (M7).
Диагностика — требование «на данных узлах схема не задана» (§5.2, §7.1).

============================================================================
6. ТОЧКИ ИНТЕГРАЦИИ (M2) И ЧТО ОСТАВЛЯЕМ НА M3–M5
============================================================================

``System`` (``system/system.py``):
  * ``sys.use(scheme, where=None)`` — зарегистрировать схему; ``where``
    (селектор ``'X'`` | ``('z','X@S0')`` | ``'*'``) только СОХРАНЯЕТСЯ;
    разрешение селекторов — M6.
  * ``sys.scheme_for(node, mesh)`` — делегирует ``SchemeSet.scheme_for``
    (ЛЕНИВЫЙ импорт ``schemes``).
  * ``sys._schemes`` ленивый (``None → SchemeSet.default()`` при первом
    ``use``/запросе).
  * ``sys.solve`` в M2 НЕ меняется (SCC/итерации — M4).

``Block``/``DynamicBlock`` (``system/block.py``):
  * ``Block`` получает ``self.scheme: Optional[Scheme] = None`` (владение схемой)
    и ``Block.get_scheme(node, mesh)`` → ``sys.scheme_for``. В M2 только
    хранит/отдаёт — поведение не меняется.
  * ``DynamicBlock(Block)`` — тонкий ABC-подкласс, зарезервированный под
    ``HypDiff``/``ODE`` (M5); в M2 только ОБЪЯВЛЯЕТСЯ как зацепка. Старые
    ``HypBlock``/``ODEBlock``/``PlainBoundaryBlock``/``CoupledBoundaryBlock``
    в M2 НЕ трогаем.

Инвариант дизайна (§4.4): Block = КАКИЕ узлы и КОГДА; Scheme = КАК считать ОДИН
узел; System = ПОРЯДОК. Блок НЕ выбирает схему «сам» — он спрашивает реестр по
узлу.

Оставляем на потом (зацепки, детально НЕ проектируем):
  ~~M3~~ ГОТОВО: ``NodeClass`` + ``mesh.classify``; предикаты
      ``Mid_f/Init/Fin/BL/BR``; ``families.py`` (Эйлер/RK2/RK4);
      ``SchemeSet.coverage/validate``. Осталось на M7: потребление
      ``plan``/``color``/``Diagnostics`` в ``viz.plot_scheme_map`` (отрисовка).
  M4  ``Scheme.residual/converged``; ``Block.residual/initial_guess/snapshot``;
      ``iterative.py`` (``FixedPointScheme``/``NewtonScheme``); SCC + ``_solve_group``;
      ``LinkingVariable.peek``.
  M5  ``HypDiff``/``ODE`` fluent; ``Expr``; авто-``reads/writes``;
      ``DynamicBlock`` = ``HypDiff``/``ODE``.
  M6/M7 ``boundary.py`` (``BoundaryStep``) per-side; ``where``-селекторы;
      ``plot_scheme_map``/``scheme_legend``.

============================================================================
7. РИСКИ, ГРАНИЦЫ И КРИТЕРИЙ СОХРАНЕНИЯ ЧИСЕЛ
============================================================================

R1 (высокий) Смешение «схема per-node» и «схема per-block» (§12.2).
    Инвариант: ``applies``/``scheme_for`` принимают УЗЕЛ; блок лишь владеет
    подмножеством узлов/слоёв; блок НЕ выбирает схему сам. Явно проверять
    ревью: ни одна сигнатура схемного метода не принимает ``Block`` как «что
    считать» (блок — только как ``ctx.owner`` для записи/диагностики).

R2 (высокий) Рефакторинг схем «уплывёт» числа v1 (§12.2).
    Митигации: (1) M2 не меняет путь исполнения; (2) ``DefaultScheme`` — точное
    делегирование ТЕМ ЖЕ методам/функциям с ТЕМ ЖЕ порядком аргументов;
    (3) ``ctx.neighbours`` заполняется теми же mesh-аксессорами; (4) тест-
    характеризация.
    КРИТЕРИЙ: на ``case1`` (``m=20,40,80,160``) массивы ``X`` в хранилище до и
    после M2 совпадают ПОБИТОВО (``np.array_equal``) при прогоне «как раньше»;
    «схемный» прогон даёт те же значения. Плюс неизменны: порядок ``p∈[1.8,2.2]``,
    невязка связки ``max|R|≤1e-12`` (§9). Если побитово недостижимо — строго
    ``|Δ|=0`` (``atol=0``); иначе — разбор причины, НЕ «списывать на рефакторинг».

R3 (средний) Циклы импортов ``schemes ↔ blocks/system``.
    Митигация: ``scheme.py`` без runtime-зависимостей; ``default.py → solvers``;
    ``boundary_*`` — только локальным импортом в ``step``; ``system`` импортирует
    ``schemes`` лениво (см. §1).

R4 (низкий) Форма/порядок компонент возврата ``step``.
    Сохранять ровно legacy: ``np.ndarray``; для plain-границы ``[x, value]``
    (``side='left'``) / ``[value, y]`` (``side='right'``); для ``*_solve`` —
    результат ``np.linalg.solve`` (порядок ``[x, y]``).

R5 (средний) Разрастание M2.
    Явный список НЕ-в-M2 (§6): не тащить ``NodeClass``/семейства/итерации/
    ``validate``. Модули ``families.py``/``iterative.py``/``boundary.py`` —
    только STUB-docstring.

============================================================================
8. ЧТО ИМЕННО СДЕЛАТЬ КОДЕРУ В M2 (чек-лист)
============================================================================

  1. ``scheme.py``: ``Scheme`` (ABC) + ``SchemeContext`` (+ ``Neighbours``) +
     ``SchemeSet`` (``register``/``scheme_for``/``default``). ``applies``/``step`` —
     ``@abstractmethod``; ``residual``/``initial_guess``/``bind`` — обычные.
  2. ``default.py``: ``DefaultScheme`` (``family='trapezoid'``, ``order=2``,
     ``stable=True``, ``priority=0``); ``bind`` строит ``TrapezoidalSolver``;
     ``step`` — маршрутизация делегированием (см. §4).
  3. ``system.py``: ``sys.use(scheme, where=None)``; ``sys.scheme_for(node, mesh)``
     (ЛЕНИВЫЙ импорт ``schemes``); ``sys._schemes`` ленивый. ``sys.solve`` НЕ трогать.
  4. ``block.py``: ``Block.scheme: Optional[Scheme] = None`` + ``Block.get_scheme``;
     ``DynamicBlock(Block)`` — зацепка.
  5. ``families.py``/``iterative.py``/``boundary.py`` — STUB-docstring (контракт).
  6. Тест: равенство схемного шага прямому вызову ``solver``/``boundary_*`` на
     ``case1`` (побитово).

============================================================================
9. M6b / FAMILY WIRING — подключение семейств к ``HypDiff`` (ДИЗАЙН)
============================================================================

Полный дизайн: ``.kilo/plans/1794261850149-m6b-family-wiring-design.md``.
Источник истины: ``RELEASE_v2.md`` §5.4, §5.6.2.2, §5.6.4.1–.4, §6.4.5, §6.4.8,
§9 (п.7 «тест смены схемы»); ``math/11``, ``math/10`` §10.2;
**``math/13_v2_families_na_thread.md``** — АВТОРИТЕТНАЯ проверка порядка
(численно: ``math/numerics/m6b_family_order.py``). §9.2/§9.3/§9.4/§9.7 ниже
ИСПРАВЛЕНЫ по ``math/13``: связь «через стадийные значения ЧУЖОЙ нити» (§2.1
дизайна) опровергнута — даёт ``q=1`` ⇒ порядок 1.

СЕГОДНЯШНИЙ ПРОБЕЛ. ``families._resolve_rhs`` бросает ``NotImplementedError``:
``HypDiff._solve_node`` собирает ``SchemeContext`` без ``rhs``/``y_prev``/``dt``/
``tau``. Поэтому ``sys.use(RK4(), where='X')`` (и §9.7) не выполнимы. M6b
заполняет эти поля и вводит «комбинированный драйвер узла».

9.1. УЗЛОВОЕ 2×2 И ДВЕ НИТИ. Для ``C=diag(−c1,+c2)`` инварианты ``w=(x,y)``
(§5.6.2.2). Вдоль нитей — два СКАЛЯРНЫХ ОДУ (§5.6.2.2, ф.2.1)::

    нить x (λ=−c1, j=const, нога n⁻_x=(i+1,j), h_x=τ_n−τ_{n⁻_x}=d1T):
        dx/dτ = B11·x + B12·y + F1;
    нить y (λ=+c2, i=const, нога n⁻_y=(i,j−1), h_y=τ_n−τ_{n⁻_y}=d2T):
        dy/dτ = B21·x + B22·y + F2.

Оба ОДУ содержат «другой» компонент (внутриузловая связь, §5.6.2.3; `B12·y`
— внутриузловой сомножитель). При ``c1=c2`` ``h_x=h_y=dS``.

9.2. ЗНАЧЕНИЕ «ДРУГОГО» КОМПОНЕНТА (Q1; ИСПРАВЛЕНО по ``math/13`` §13.2).
Эталон ``center_solve`` (`solvers/solver.py:284`) решает 2×2, где строка x —
трапеции для x-ОДУ по нити x (использует ``y`` в узле n и в ноге ``n⁻_x``),
строка y — трапеции для y-ОДУ (``x`` в n и в ``n⁻_y``); связь — через
НЕИЗВЕСТНЫЕ текущего узла ``(x_n,y_n)``, совместно. Отсюда правило семейств:
  * «другой» компонент берётся в ТЕКУЩЕМ УЗЛЕ (тот же слой τ_n), а не лагом —
    НЕОБХОДИМО, но НЕ достаточно;
  * его профиль вдоль нити — **линейная интерполяция по концам**
    ``(n⁻_f известен, n неизвестен)``, причём поле «другого» компонента берётся
    **вдоль СВОЕЙ характеристики** (для уравнения нити x — поле ``y`` вдоль
    ``γ_x``; у узлов своей нити лежит полный ``(x,y)``), а НЕ решение чужой нити
    ``Y^l``;
  * **ПОРЯДОК ``= min(p,q)``** (Теорема 13.2): ``q=2`` даёт линейная связь ⇒
    ``min(p,2)``; лаг, постоянный ``y_n`` и стадийные значения ЧУЖОЙ нити ``Y^l``
    дают ``q=1`` ⇒ порядок 1 при любом ``p`` и любых ``c1,c2``; ``p>2`` — только
    dense output, поэтому ``order ≤ 2``. ``B/F`` — в **стадийной** точке
    ``σ_γ(τ^k)`` (заморозка ``σ_n`` ⇒ ``O(h)`` ⇒ порядок 1). Ограничивать по
    ``c1=c2`` НЕ нужно (``c1≠c2`` порядок не рвёт).

9.3. ЧТО ВОЗВРАЩАЕТ ``step`` (Q2). ``HypDiff._solve_node`` вызывает ``step``
ОДИН раз на узел и пишет полный ``X=(x,y)``; схема per-node покрывает все
внутренние узлы. Значит ``step`` ВОЗВРАЩАЕТ ПОЛНЫЙ УЗЕЛ. Рекомендация —
КОМБИНИРОВАННЫЙ ДРАЙВЕР: один ``step`` выполняет ОБА нитевых подшага одной
схемы и собирает ``[x_n,y_n]``. Связь — **нитевая вдоль СВОЕЙ характеристики**
(``math/13`` §13.8 п.1): на стадии нить x берёт поле ``y`` вдоль ``γ_x``
линейной интерполяцией по концам своей нити ``(n⁻_x,n)`` (предиктор ``ỹ_n`` —
явный Эйлер, ``O(h²)``), а коэффициенты ``B/F`` — в стадийной ``σ``; НЕ через
стадийные значения чужой нити ``Y^l`` (REFUTED: ``q=1`` ⇒ порядок 1). При
``h_x=h_y`` это формально векторный RK на ``U'=BU+F`` (Утв.13.3), но модельная
ОДУ ≠ характеристическое сведение PDE; ``c1≠c2`` порядок НЕ рвёт — ограничивать
по ``c1=c2`` не нужно. ``thread=None`` (режим §6.4.8) — комбинированный;
``thread='x'/'y'`` — однонитевой подшаг (диагностика/тесты, сохраняет
``_prev_node``/``_resolve_h`` и ``Π_S=Mid_f``). Скалярные формулы §5.6.4.2 и
``R(z)`` не меняются; неявное семейство — Ньютон на 2×2 с ``D=diag(h_x,h_y)``.

9.4. НАПОЛНЕНИЕ ``ctx`` (Q3); ``blocks/hypdiff.py``. Условно, по флагу
``family_data=True`` (есть у ``_OneStepScheme``, нет у ``DefaultScheme``):
``ctx.rhs = g(σ,τ,u)`` — замыкание, вычисляющее ``_rhs``-``Expr`` в пробной
точке ``(σ,τ)`` при ВРЕМЕННО СВЯЗАННОМ ``X:=u`` (store/restore ключа
``NumericVariable._key`` с ``try/finally`` — зонды стадий не оставляют мусора).
**Важно (``math/13`` §13.2.5):** σ — СТАДИЙНАЯ, ``σ_γ(τ^k)=σ_n+(1−c_k)dS``
(нить x); замыкание параметризовать по ``σ``, а НЕ фиксировать ``s=point[0]``
(иначе ``O(h)``-дефект коэффициентов ⇒ порядок 1). ``ctx.tau=τ_n``;
``ctx.dt=None`` (драйвер берёт ``h_x,h_y`` из ног ``neighbours.right/left``);
``ctx.y_prev`` — состояние ноги по своей нити (``_prev_node(ctx,thread)``).
``neighbours.left/right`` уже заполняет ``_solve_node`` (те же mesh-аксессоры,
что у трапеций).

9.5. NO-DRIFT (Q4). ``DefaultScheme``-путь не меняется (гейт ложен ⇒ ``ctx``
как сегодня; ``step`` не трогаем). Семейства ``Π_S=Mid_f`` + ``where='X'`` ⇒
применяются ТОЛЬКО на внутренности X; границы/НУ — ``Default``/``BoundaryStep``;
``priority=10>0`` — выигрывают на ``Mid_f``, конфликтов нет; зонды с
save/restore. Без регистрации семейства ``solve`` бит-в-бит как v1; при
регистрации меняется только ``Scheme`` (постановка неизменна, Утв.1).

9.6. §9.7 — ТЕСТ СМЕНЫ СХЕМЫ. Один случай, две сборки, отличие — только
``Scheme``: A) ``DefaultScheme`` (трапеции, p=2); B)
``DefaultScheme()``+``ImplicitEuler()``/``RK2()`` на ``where='X'``. Проверить:
(a) постановка инвариантна (``C``/``_rhs``/блоки равны); (b) оба сходятся
(``converged``/``validate.ok``/``plan.ok``); (c) ``plan.node_scheme(interior)``
= семейство (B) и ``Default`` (A), на границе — ``Default``; (d) различие
``Δ(m)=‖X_B−X_A‖∞`` убывает как ``O(h^{min(p_сем,2)})``: ``ImplicitEuler``→``pΔ≈1``,
``RK2``→``pΔ≈2`` (допуск ``±0.3``); (e) прогон без семейства совпадает с
эталоном. Существующий ``test_m6_api::test_rk4_solve_requires_family_rhs``
(ждёт ``NotImplementedError``) — ИНВЕРТИРУЕТСЯ (теперь ``solve`` успешен).

  Тест — ДЕТЕКТОР ошибки связи (``math/13`` §13.7 п.7): ``RK2``→``pΔ≈2``
  достижимо ТОЛЬКО при ПРАВИЛЬНОЙ нитевой линейной связи + стадийном ``σ``;
  при стадийной связи §2.1 (REFUTED) ``pΔ≈1`` — тест это поймает. Спецификацию
  НЕ меняем: она и есть критерий «порядок не потерян молча».

9.7. ОТВЕТЫ МАТЕМАТИКА (``math/13``; заменяют прежние открытые вопросы).
(1) ``c1≠c2`` порядок НЕ рвёт: ``min(p,2)`` при нитевой линейной связи, как и
при ``c1=c2``; ограничивать по ``h_x=h_y`` НЕ нужно. (2) трапеции — 2-стадийная
**Лобатто** ``c=(0,1)`` (НЕ Гаусс); нитевой драйвер с таблицей трапеций =
``center_solve`` ПОВИТОВО, стадийная связь расходится ``O(h)``. (3) ``h_x=h_y``
⇒ формально вектор-RK (Утв.13.3), но модельная ``U'=BU+F`` ≠ сведение PDE;
порядок = ``min(p,q)``, ``q`` — от реконструкции связи вдоль СВОЕЙ
характеристики. (4) семейства остаются ``Mid_f``; границы/НУ —
``BoundaryStep``/``Default``. (5) нелинейный ``B/F``: численный ``J`` 2×2
достаточен; ``A=I−diag(h_x,h_y)·J``, ``r=u1−u0−diag(h_x,h_y)·g``.
Главное: связь — НИТЕВАЯ (``math/13`` §13.8 п.1), коэффициенты — в стадийной
``σ`` (§13.2.5); линейная реконструкция ⇒ ``order ≤ 2`` (``p>2`` — dense output,
остаточный открытый вопрос, не блокирует ``RK2``/``ImplicitEuler``).
"""
from __future__ import annotations

# Публичные экспорты M2. Анти-цикл (§1): схема импортирует только ``solvers``
# (через ``default``); ``blocks`` — локально внутри ``step``; ``system``
# импортирует ``schemes`` лениво.
from .scheme import (Scheme, SchemeContext, SchemeSet, Neighbours,
                     Diagnostics, NodeColor, CLASS_COLOR,
                     COLOR_MISSING, COLOR_CONFLICT, scheme, SCHEME_REGISTRY)
from .plan import MeshPlan
from .default import DefaultScheme
from .iterative import FixedPointScheme, NewtonScheme
from . import predicates
from .families import ExplicitEuler, ImplicitEuler, RK2, RK4, TrapezoidFamily
from .predicates import (bl, br, boundary, init, fin, center, mid,
                         node_class)

__all__ = [
    'Scheme', 'SchemeContext', 'SchemeSet', 'Neighbours',   # M2
    'DefaultScheme',                                        # M2
    # M6: план схем + декоратор @scheme
    'MeshPlan', 'scheme', 'SCHEME_REGISTRY',
    # M3: покрытие κ / диагностика
    'Diagnostics', 'NodeColor', 'CLASS_COLOR',
    'COLOR_MISSING', 'COLOR_CONFLICT',
    # M3: предикаты применимости
    'predicates', 'bl', 'br', 'boundary', 'init', 'fin', 'center', 'mid',
    'node_class',
    # M3: семейства
    'ExplicitEuler', 'ImplicitEuler', 'RK2', 'RK4',
    # M6b: нитевой драйвер трапеций (эталон Q4, math/13 §13.4)
    'TrapezoidFamily',
    # M5: итерационные схемы связок
    'FixedPointScheme', 'NewtonScheme',
    # M4/M6: from .boundary import BoundaryStep
]
