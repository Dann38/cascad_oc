# Архитектура `cascadoc_new` — обзор (v2)

Страница отвечает на три вопроса: **из чего состоит** библиотека,
**как через неё течёт решение** и **где проходят границы текущих
возможностей**. Детали — на отдельных страницах (ссылки в конце).

> Документ описывает версию **v2**: явные три вида переменных, единый
> `Node(Point)`, подсистему **схем вычислений** (`schemes/`), блоки
> `HypDiff`+`ODE` и послойную итерацию связанных групп (SCC). План релиза и
> математическая спецификация — в [`RELEASE_v2.md`](../RELEASE_v2.md).

---

## 1. Слои архитектуры

Код разбит на подпакеты; зависимости идут строго «вниз» (без циклов), а
«склейка» между крупными узлами идёт **общим хранилищем численных переменных**
(совпадающие точки `Point` — одна ячейка `NumericVariable`).

```mermaid
flowchart TD
    core["core: Point, Variable<br/>(Analytic / Numeric / Linking)"]
    expr["expr: Expr, Add/Mul/Comp/At/Apply"]
    system["system: System (реестр), Node, Block, DynamicBlock"]
    schemes["schemes: Scheme (ABC), DefaultScheme,<br/>families, iterative, MeshPlan"]
    mesh["mesh: CharacteristicMesh (classify)"]
    blocks["blocks: HypDiff, ODE<br/>(+ legacy HypBlock/ODEBlock/...)"]
    problem["problem: build_hyp_blocks (legacy shim)"]
    viz["viz: Plotter (+ plot_scheme_map)"]
    solvers["solvers: Solver, TrapezoidalSolver (эталон/legacy)"]

    core --> system
    expr --> system
    system --> schemes
    system --> mesh
    schemes --> blocks
    mesh --> blocks
    system --> blocks
    blocks --> problem
    system --> problem
    mesh --> problem
    system --> viz
    schemes --> viz
    mesh --> viz
    system --> solvers
    mesh --> solvers
```

Публичный API «плоский»: пользователь видит `Point`, `System`,
`CharacteristicMesh`, `HypDiff`, `ODE`, `DefaultScheme`, `Plotter`
(полный список — в `cascadoc_new/__init__.py`).

---

## 2. Ключевые сущности

1. **`Point`** — произвольный кортеж координат, единый аргумент функций.
   Доступ к координатам — **только по индексу** (`point[0]`, `point[1]`).
   Имён `s`/`t` у точки **нет** (см. [`core`](architecture/core.md)).
2. **`Variable`** — именованная величина, определённая на точках. Ровно
   **три вида**: **вычисляемая/аналитическая** (считается по формуле),
   **численная** (хранит значения в узлах), **связывающая** (`LinkingVariable`,
   читается из другой переменной во время решения).
3. **`Scheme`** — «нить, задающая взаимодействие слоёв»: правило
   дискретизации одного узла (per-node). Схема отвечает на вопрос «**как**
   посчитать узел из соседей».
4. **`Block`/`DynamicBlock`** — единица композиции, решающая «свою» часть
   узлов послойно по времени `t` (`HypDiff`, `ODE`). Блок отвечает на вопрос
   «**какие** узлы и **когда**». Границы/НУ/ОДУ-связь живут **внутри**
   `HypDiff`.
5. **`System`** — реестр переменных и порядок решения (SCC + итерации).

Связующее звено — **`NumericVariable`**: узел `Point` один и тот же для всех
блоков, поэтому значение, записанное одним блоком, сразу видно другому.
Отдельный объект `Interface` не нужен.

---

## 3. Сквозной поток данных

```mermaid
flowchart LR
    A["Аналитические коэффициенты<br/>B, F, N (AnalyticVariable)"]
    X["Численное состояние<br/>X, PSI, p (NumericVariable)"]
    L["Связывающая переменная<br/>z (LinkingVariable)"]
    S["Динамика ОДУ-связи<br/>ODE(z)"]
    H["Гиперболическая динамика<br/>HypDiff(X, C)"]

    A -->|Expr в right_side/boundary| H
    A -->|Expr в right_side| S
    S -->|пишет источник Z_numeric| X
    X -->|peek/at| L
    L -->|boundary value| H
    H -->|пишет X| X
```

- **Аналитические** переменные (`B`, `F`, `N`, начальные `x0/y0`) только
  **читаются** блоками через `Expr` (в правых частях и граничных значениях).
- **Численные** `X` (состояние), `PSI` (сопряжённое состояние), `p`
  (одномерная сопряжённая численная переменная) — **читаются и пишутся** в
  узлах `Node`.
- **Связывающая** `LinkingVariable` (например `z`, источник `Z_numeric`) —
  ленивая ссылка; её пишет блок-производитель (`ODE`) и читает
  потребитель (`HypDiff` через граничное значение).
- **Петля** `z ↔ x(S0, τ)` (связка `ODE` ↔ `HypDiff`) разрешается
  **послойно итерациями** SCC, а не «молчаливым» порядком (см. §4).

### Кто что пишет и читает (гиперболическая задача v2)

| Переменная | Вид | Пишет | Читает |
|------------|-----|-------|--------|
| `S0, S1, T0, T1` | analytic | `System(S,T)` регистрирует | `CharacteristicMesh` |
| `B11, B12, B21, B22` | analytic (`const`/`analytic`) | пользователь | `HypDiff` (правые части) |
| `F1, F2` | analytic | пользователь | `HypDiff` (правые части) |
| `N` | analytic | пользователь | `HypDiff` (граничное значение) |
| `x0, y0` | analytic | пользователь | `HypDiff.initial` |
| `X` (dim=2) | numeric | `HypDiff` | схемы/`ODE`/viz |
| `z` → `Z_numeric` | linking → numeric | `ODE` | `HypDiff` (граница), viz |

---

## 4. Порядок решения

`System.solve(mesh)` идёт **послойно по возрастанию `t`**:

1. собираются все слои `t` из блоков;
2. блоки разбиваются на **сильно связные компоненты** (SCC, Tarjan) по графу
   зависимостей `reads`/`writes` (авто-вывод) и `depends_on` (ручной override);
3. на каждом слое группы идут в топологическом порядке конденсации:
   * одиночный ацикличный блок — один проход `solve_layer(t)`;
   * циклическая группа — итерации `_solve_group` до сходимости
     (`residual`/`snapshot`/`initial_guess`, `peek`);
4. после всех слоёв вызывается `Block.finalize`.

Молчаливый неверный порядок исключён: цикл, который нельзя итерировать,
поднимает `CyclicDependencyError`. Результат не зависит от порядка
`add_block`/`add_dynamics`. Детали — на странице
[`system`](architecture/system.md#solve).

---

## 5. Петля: грань `z ↔ x(S0, t)`

Заданная в правой части ОДУ ссылка `X.at(S0)[0]` делает связку
`z(t) ↔ x(S0, t)` **неявной** (петля на каждом слое). Она разрешается
итеративно:

- `LinkingVariable.peek` даёт итератору текущую оценку (не падая);
- `Block.residual`/`snapshot` сообщают меру несходимости слоя;
- `System._solve_group` гоняет Gauss-Seidel-проходы до
  `max|residual| < tol` и `Δsnapshot < tol`, условие сжатия `q < 1`
  диагностируется (`contraction_estimate`).

Это заменяет монолитный `CoupledBoundaryBlock` v1: петля — участник общего
механизма, а не «внутренность блока».

---

## 6. Границы текущих возможностей {#known-limitations}

> Пункты — **фактическое** поведение кода v2.

### 6.1. Схемы и покрытие

- Применимость схемы — **per-node** предикат (`Scheme.applies(node, mesh)`).
  Классы узлов даёт `mesh.classify` (`NodeClass`). `|κ(n)|=0` → «схема не
  задана» (серый), `|κ(n)|>1` при равных приоритетах → конфликт (красный);
  диагностика — `sys.validate(mesh)` / `viz.plot_scheme_map`.
- `DefaultScheme` (трапеции) покрывает всё непокрытое (низший приоритет).
- Явная роль входящей компоненты границы **выводится из знаков `λ(C)`**;
  явный `component=` — override. Для **недиагональной `C`** override роли
  (инварианты `w = R⁻¹u`) пока поднимает `NotImplementedError`.

### 6.2. Итерации и порядок

- `mode='gauss_seidel'`/`'fixed_point'`/`'newton'` поддержаны; `'jacobi'`
  формализован (двухбуферный своп), но **не реализован** — поднимает
  `NotImplementedError`, а не «принят молча».
- Циклическая группа, блок которой не сообщает `residual`/`snapshot`,
  по умолчанию поднимает `ConvergenceSignalError`; осознанный лаг `O(dt)`
  разрешается только `allow_lag=True` (тогда `RuntimeWarning`).

### 6.3. Прочие ограничения

- `CharacteristicMesh`/`sys.plan`/`sys.validate` берут `C` из
  **единственной** гиперболической динамики; при нескольких — явная ошибка
  (`hyperbolic_dynamics`).
- `expr` — маленькое ядро: индексирование, арифметика, `Apply`, `Time`,
  `X.at(s0)`; **нет** символьного дифференцирования, условных выражений,
  тензорной алгебры, автоупрощения.
- `problem/setup.py` (`build_hyp_blocks`/`build_hyp_system`) и блоки v1 —
  shim/эталон; основной путь — fluent-API (`HypDiff`/`ODE`).

---

## 7. Ссылки на детальные разделы

- [`core`](architecture/core.md) — `Point`, `Variable` и его три вида, утилиты.
- [`system`](architecture/system.md) — `Node`, `System`, `Block`, `solve()` (SCC).
- [`mesh-and-solvers`](architecture/mesh-and-solvers.md) — сетка, схемы, решатели.
- [`blocks`](architecture/blocks.md) — `HypDiff`, `ODE` (+ legacy-блоки).
- [`problem-and-viz`](architecture/problem-and-viz.md) — сборка и `Plotter`.
- Путеводитель [`guide.md`](guide.md) — как собрать систему через v2-API.
- Пример [`../example/cascadoc_new_blocks.ipynb`](../example/cascadoc_new_blocks.ipynb) —
  рабочий запускаемый пример v2 (модель `case1`).
- Эталонный сценарий: [`../cases/case1/case1_v2.py`](../cases/case1/case1_v2.py).
