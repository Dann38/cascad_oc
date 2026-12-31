# Система и композиция (`system`)

Модули: `system/node.py`, `system/system.py`, `system/block.py`.
Здесь живёт **реестр переменных** (`System`), **узел-обёртка** (`Node`) и
**единицы композиции** (`Block`, `DynamicBlock`).

---

## `Node` — точка с доступом к переменным

**Файл:** `system/node.py`.

### Назначение

Тонкая обёртка над `Point`, дающая доступ к переменным системы по имени.
Узел **не хранит данные** — только `Point` и ссылку на `System`;
чтение/запись идут в реестр переменных.

### Публичный интерфейс

```python
node = sys.node(Point(s, t))    # предпочтительный способ

node['X']            # чтение: np.ndarray(dim,) для вектора, float для dim=1
node['B11']          # аналитика считается на лету
node['X'] = [x, y]   # запись (только в численную/связывающую переменную)
'X' in node          # есть ли переменная в системе
node.is_computed('X')# True, если значение есть в хранилище (или аналитика)
node.point           # сам Point
node.node_class(mesh)# == mesh.classify(node.point) → NodeClass
```

- Конструктор: `Node(point: Point, system: Optional[System] = None)`.
  **Двойной логики нет**: аргумент — всегда `Point` (старый вариант
  `Node(s, t)` удалён, см. `замечания.md`).
- `__getitem__`: берёт переменную по имени; для `dim=1` и одномерного
  массива возвращает скаляр `val[0]`; для отсутствующего значения — `None`.
- `__setitem__`: запрещает запись в `AnalyticVariable` (`TypeError`),
  иначе `store`.
- Свойств `s`/`t` у `Node` **нет** — доступ к координатам через
  `node.point[i]`.

### Класс узла `NodeClass`

`NodeClass` (`system/node.py`) — перечисление классов узлов
(`CENTER`, `START_L`, `START_R`, `FINAL_L`, `FINAL_R`, `BOUNDARY_LEFT`,
`BOUNDARY_RIGHT`) с удобными свойствами `is_boundary`/`is_start`/`is_final`/
`is_center`. Класс узла даёт `mesh.classify(point)` (см.
[`mesh-and-solvers`](mesh-and-solvers.md)).

### Связи

Читает/пишет переменные `System`; используется блоками, схемами и визуализацией.
Свойство «на точке одно значение» — общее для системы (в хранилище
`NumericVariable` ключ — нормированные координаты), а не свойство геометрии.

---

## `System` — реестр переменных, композиция и порядок

**Файл:** `system/system.py`.

### Назначение

Единое хранилище переменных + список динамик + реестр схем + порядок решения.
`System` хранит **только** область/время (`S`, `T`) и реестр — **не** `C`
(матрица скоростей живёт в `HypDiff`, §3.1 плана).

### Публичный интерфейс — переменные (шаг 1)

Высокоуровневый сахар возвращает **хэндл-`Expr`**:

```python
sys = System(S=(0, 1), T=(0, 0.5))          # регистрирует S0/S1/T0/T1

X   = sys.numeric('X', dim=2)               # NumericVariable + Expr
B11 = sys.analytic('B11', lambda p: -2.0)   # AnalyticVariable + Expr
F1  = sys.const('F1', 0.0)                  # константа (НЕ блок) + Expr
z   = sys.linking('z')                      # LinkingVariable + Expr; source='Z_numeric'
                                            # (source авто-создаётся как NumericVariable)
```

Низкоуровневая регистрация (обратная совместимость, возвращает `Variable`):

```python
sys.add(variable)                           # единая регистрация (Variable)
sys.var_analytic('B11', lambda point: -2 * point[0], dim=1)
sys.var_const('C1', 1)                      # сахар для константы
sys.var_numeric('X', dim=2)
sys.var_deferred('Z', source='Z_num', dim=1)  # связывающая (linking)
sys.var_callable('phi_dx', fn)              # функция от состояния fn(point, x, y)

sys.variables        # Dict[str, Variable] — основной реестр
sys.functions        # Dict[str, Callable]  — callable-функции (phi_*)
sys.blocks           # List[Block]
sys.get_var('X'); sys.dim('X'); sys.list_variables()
sys.list_analytic(); sys.list_numeric()
```

- `add`/`var_*` **падают** `ValueError`, если имя уже занято (`add` — ещё и
  `TypeError` на не-`Variable`).
- `linking`/`var_deferred` сразу вызывает `variable.bind(sys)`; `linking`
  авто-создаёт источник `Z_numeric`, если он не задан явно.
- `sys.time()` → `Expr` (`Time`, слоевая координата `point[1]`).

### Публичный интерфейс — динамика, схемы и решение

```python
sys.add_dynamics(block)     # регистрирует HypDiff/ODE (== block.add_to(sys))
sys.add_block(block)        # низкоуровневая регистрация блока

sys.use(scheme, where=...)  # назначить схему (шаг 3); DefaultScheme по умолчанию
sys.scheme_for(node, mesh)  # схема для узла по реестру
sys.plan(mesh)              # → MeshPlan (шаг 4)
sys.validate(mesh)          # → Diagnostics (κ(n): пробелы/конфликты)
sys.color(node, mesh)       # цвет узла как данные (для viz)
sys.hyperbolic_dynamics()   # единственная гиперболическая динамика (источник C)

sys.solve(mesh)             # послойно по t (шаг 5)
sys.node(point)             # создать Node
```

- `add_dynamics(block)` эквивалентен `block.add_to(sys)`. Зависимости блоков
  выводятся **из потока переменных** (`reads`/`writes`), поэтому порядок
  добавления не важен; `Block.depends_on` — ручной override.
- `hyperbolic_dynamics()` возвращает блок с атрибутом `C` (обычно `HypDiff`);
  при нескольких гиперболических динамиках — явная ошибка.
- `generate`/`use` возвращает сам объект схемы; селекторы `where`:
  `None`/`'*'` (все), `'X'` (узлы блоков, представляющих `X`),
  `('z','X@S0')` (группа ∪ регион `S0`/`S1`/`left`/`right`).

### `plan` и `validate` (шаг 4)

- `sys.plan(mesh)` строит `MeshPlan` (данные для диагностики/визуализации):
  `C` берётся из `hyperbolic_dynamics().C`; выполняется один проход
  `SchemeSet.validate(mesh)`.
- `sys.validate(mesh)` возвращает `Diagnostics`: для каждого узла считается
  покрытие `κ(n) = {S : Π_S(node)}`; `|κ|=0` — «схема не задана», `|κ|>1` при
  равных приоритетах — конфликт; иначе `sch(n) = argmax priority`. `ok`
  истинно, если нет пробелов/конфликтов/нарушений стенсил-согласованности.

### `solve()` {#solve}

```python
def solve(self, mesh=None, tol=1e-12, max_iter=100, mode='gauss_seidel', ...):
    times  = sorted({t for block in self.blocks for t in block.layer_times()})
    groups = self._scc_groups()                     # Tarjan по графу зависимостей
    for t in times:
        for group in groups:                        # топопорядок конденсации
            if len(group) == 1 and not self._group_is_cyclic(group):
                group[0].solve_layer(t)             # DAG-быстрый путь
            else:
                self._solve_group(group, t, tol, max_iter, mode)   # итерации SCC
    for block in self.blocks:
        block.finalize(times[-1])
```

- Слои `t` собираются из всех блоков и обрабатываются по возрастанию.
- На каждом слое группы идут в **топологическом порядке конденсации SCC**;
  одиночный ацикличный блок решается одним проходом, циклическая группа —
  итеративно до сходимости.
- Старт итераций — `Block.initial_guess` (обычно предыдущий слой); критерий
  остановки — `residual` (`max|R| < tol_residual`) **и** `snapshot`
  (`Δ < tol_snapshot`).
- Блоки циклической группы **обязаны** сообщать `residual`/`snapshot`; иначе
  (по умолчанию) поднимается `ConvergenceSignalError`. Осознанный лаг `O(dt)`
  разрешается явным `allow_lag=True` (тогда `RuntimeWarning` и
  `converged=False`).
- Диагностика: `sys.last_group_results` (список `GroupResult` с полями
  `iters`/`residual`/`converged`), `sys.last_converged`.

### `_scc_groups()` / `_sort_blocks()` — SCC (Tarjan)

- Рёбра графа зависимостей: (1) ручные `Block.depends_on`; (2) авто-вывод
  «производитель переменной → потребитель» из `reads`/`writes` (для
  `LinkingVariable` имя разрешается и по её `source_name`).
- `_scc_groups()` возвращает сильно связные компоненты в топологическом
  порядке конденсации (Tarjan + стабильная топосортировка Кана).
- `_sort_blocks()` (обратная совместимость) возвращает плоский топопорядок и
  **не молчит**: если в графе есть цикл, поднимает `CyclicDependencyError`
  (молчаливый хвост `result + remaining` удалён). Для циклических систем
  используется `_scc_groups` + `_solve_group` (в `solve`).

### Связи

`System` — центральный узел: `Node` делегирует ему доступ; блоки пишут/читают
через общее хранилище `NumericVariable`; `CharacteristicMesh`, `sys.plan`/
`sys.validate` и решатели берут из него геометрию и гиперболическую динамику.

---

## `Block` — единица композиции

**Файл:** `system/block.py`.

### Назначение

Абстрактный базовый класс: блок отвечает за **свою** часть узлов и умеет
решать их на слое `t`. Блоки **не хранят значения** — «интерфейс» между ними
это совпадающие точки `Point` в общих `NumericVariable`.

### Публичный интерфейс

```python
class Block(ABC):
    reads:  Set[str] = frozenset()     # читаемые имена переменных (авто-зависимости)
    writes: Set[str] = frozenset()     # производимые имена переменных

    def __init__(self, name: str, system: System): ...

    @property
    def depends_on(self) -> List[str]: ...     # ручной override (имена блоков)
    @depends_on.setter
    def depends_on(self, deps): ...

    @property
    def provides(self) -> str: ...             # имя производимой переменной ('')
    @property
    def reads / writes: ...                    # имена переменных (P15)

    @abstractmethod
    def layer_times(self) -> List[float]: ...  # времена слоёв блока
    @abstractmethod
    def solve_layer(self, t: float) -> None: ...# решить свои узлы на слое t

    def has_layer(self, t) -> bool: ...        # есть ли у блока слой t
    def finalize(self, t_last: float) -> None: ...  # пост-шаг (по умолчанию пуст)

    # M4: контракт участия в итеративном согласовании слоя
    def residual(self, t) -> Optional[float]: ...   # мера несходимости или None
    def initial_guess(self, t) -> None: ...         # старт (обычно прошлый слой)
    def snapshot(self, t) -> Dict[str, object]: ... # снимок состояния
    def contraction_estimate(self, t) -> Optional[float]: ...  # оценка q

    def get_scheme(self, node, mesh): ...      # схема узла (System.scheme_for)
    def nodes(self, mesh): ...                 # «представляемые» узлы (селекторы)
```

- `reads`/`writes` выводят **авто-зависимости** (`System._dependency_edges`);
  `depends_on` остаётся ручным override.
- `residual`/`initial_guess`/`snapshot`/`contraction_estimate` — контракт
  участия в итерациях SCC (дефолты «однопроходный блок»/no-op).
- `get_scheme` спрашивает реестр (`System.scheme_for`) по узлу — блок **не
  выбирает** схему сам (инвариант §4.4).
- `finalize` — однократный пост-проход после всех слоёв.

### `DynamicBlock`

`DynamicBlock(Block)` — подкласс для блоков, задающих динамику. Блоков
динамики ровно **два**: `HypDiff` (гиперболический) и `ODE` (динамика
ОДУ-связи) — см. [`blocks`](blocks.md).

### Связи

Каждый конкретный блок наследует `Block`, получает `System` и
`CharacteristicMesh` и пишет результаты в `NumericVariable` через узлы.
`System._scc_groups`/`solve` вызывают их методы.

---

## Исключения

- `CyclicDependencyError` — граф зависимостей содержит цикл, для которого
  нельзя построить топопорядок (не молчать).
- `ConvergenceSignalError` — циклическая группа не предоставляет сигнала
  сходимости (`residual`/`snapshot`) и лаг не разрешён явно.

---

## Ссылки

- Назад: [`core`](core.md).
- Далее: [`mesh-and-solvers`](mesh-and-solvers.md).
- Схемы и итерации: [обзор §4–5](../architecture.md).
