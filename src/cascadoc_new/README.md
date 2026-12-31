# CascadOC — архитектура v2

Решение каскадных систем ДУЧП + ОДУ для задач оптимального управления.
Пользователь описывает задачу **коротким кодом на Python прямо в Jupyter**
(отдельного языка описания нет): объявляет переменные, создаёт блоки
`HypDiff`/`ODE`, выбирает **схемы вычислений** (`sys.use`), проверяет сетку
(`sys.plan`/`sys.validate`) и запускает решение (`sys.solve(mesh)`).

Полный сценарий на модели `case1` — `cases/case1/case1_v2.py`; план релиза и
математическая спецификация — `RELEASE_v2.md`.

## Ключевая идея

Пользовательский API сводится к цепочке **«переменные → блоки → схемы»**:

1. перечислить нужные буквы — `sys.numeric/analytic/const/linking`;
2. записать уравнения выражениями и создать блоки —
   `HypDiff(X, C, sys).right_side([...])`, `ODE(z, sys)`, `sys.add_dynamics(...)`;
3. выбрать/реализовать схему — `sys.use(...)`, `DefaultScheme` по умолчанию;
4. проверить сетку — `sys.plan(mesh)`/`sys.validate(mesh)`,
   `viz.plot_scheme_map(plan)` + `scheme_legend`;
5. запустить решение — `sys.solve(mesh)`;
6. построить неизвестную и невязку — `viz.plot_unknown`, `viz.plot_residual`.

Код задачи должен быть **не длиннее постановки** (для `case1` — ~32 строки).

## Три вида переменных

`Variable` (`core/variable.py`) — именованная величина на точках. По способу
получения значения ровно **три вида**:

| Вид | Класс | Смысл | Примеры |
|-----|-------|-------|---------|
| вычисляемая (аналитическая) | `AnalyticVariable` | `f(point)` считается при запросе, данные не хранятся | `B11`, `F1`, `N(t)`, `x0(s)` |
| численная | `NumericVariable` | хранит `np.ndarray(dim,)` в узлах | состояние `X`, сопряжённое `PSI`, `p` |
| связывающая (linking) | `LinkingVariable` | значение берётся из другой переменной **во время решения** | `z` ← `Z_numeric` |

```python
# 1. Вычисляемая (аналитическая): f(point), данные не хранятся.
var = AnalyticVariable('B11', lambda point: -2 * point[0], dim=1)

# 2. Численная: хранит np.ndarray(dim,) в каждом узле.
var = NumericVariable('X', dim=2)
var.store(Point(s, t), np.array([x, y]))
val = var.at(Point(s, t))                # → np.ndarray(2,)  либо None

# 3. Связывающая (linking): значение берётся из NumericVariable-источника
#    в ходе решения (блок-производитель заполняет источник).
var = LinkingVariable('z', source_name='Z_numeric')
```

Обратите внимание на формулировки:

* **`p` — это одномерная сопряжённая численная переменная** (`NumericVariable`,
  `dim=1`), такая же, как состояние `X` или сопряжённое `PSI`; никакого
  «граничного прокси»/«adjoint proxy» в коде нет.
* **`DeferredVariable` больше не отдельный вид** — это алиас
  `LinkingVariable` (сохранён для обратной совместимости). Противопоставления
  «2 типа переменных» нет: видов три.

У `LinkingVariable` два контракта доступа:

* `at(point)` — строгий: бросает `RuntimeError`, если источник не найден или
  значение на слое ещё не посчитано;
* `peek(point)` — непадающий: возвращает текущую оценку либо `None`. Нужен
  итерациям связанной группы (§8.2 плана).

Предикаты видов: `is_analytic`, `is_numeric`, `is_linking` (+ алиас
`is_deferred`).

## Точка `Point`

`Point` (`core/point.py`) — вектор произвольной размерности; единый аргумент
функций. Доступ к координатам — **только по индексу**; свойств `.s`/`.t`
**нет** (имена осей задаёт порядок координат, а не `Point`).

```python
Point(0, 1) | Point(2, 3)      # → Point(0, 1, 2, 3)   (конкатенация '|')
Point([0.0, 0.5])              # из последовательности
p = Point(0.0, 0.5)
p[0], p[1]                     # индексация
len(p); tuple(p); p.coords; p.dim; p.asarray(); p.as_tuple()
```

Инвариант хранилища: на данной точке хранится ровно одно значение переменной
(ключ — нормированные координаты), поэтому совпадающие по координате узлы —
один и тот же узел.

## Узел `Node`

`Node` (`system/node.py`) — тонкая обёртка точки над реестром переменных.
Конструктор **единый**: `Node(point: Point, system=None)`; никакого `Node(s, t)`
и свойств `.s`/`.t` нет.

```python
n = sys.node(Point(s, t))
n['X']            # чтение (dim=1 → float, dim>1 → np.ndarray)
n['B11']          # аналитика считается на лету
n['X'] = [x, y]   # запись (только в численную/связывающую)
'X' in n          # есть ли переменная в системе
n.is_computed('X')
n.node_class(mesh)   # == mesh.classify(n.point) → NodeClass
```

## Система `System`

`System(S=(S0, S1), T=(T0, T1))` — реестр переменных и композиция динамик.
`System` хранит **только** область/время (`S`, `T`) и реестр — **не** `C`
(матрица скоростей живёт в `HypDiff`).

### Объявление переменных (шаг 1)

Высокоуровневый сахар возвращает **хэндл-`Expr`**:

```python
sys = System(S=(0, 1), T=(0, 0.5))

B11 = sys.const('B11', -2.0)                     # константа (НЕ блок)
N   = sys.analytic('N', lambda p: 0.0)           # f(point)
X   = sys.numeric('X', dim=2)                    # состояние
z   = sys.linking('z')                           # z ← 'Z_numeric' (source авто)
```

Низкоуровневая регистрация (обратная совместимость): `sys.add(variable)`,
`sys.var_analytic`, `sys.var_const`, `sys.var_numeric`, `sys.var_deferred`
(связывающая), `sys.var_callable` (функция от состояния, `System.functions`).

### Выражения (`expr`)

`Expr` — маленькая ленивая алгебра (без sympy); вычисляется системой по узлам.
Поддержаны: индексирование `X[0]`, арифметика `+ - * / **`, унарный минус,
скаляры слева/справа, `sys.time()`, проекция на тот же слой `X.at(S0)`,
применение функции `Apply(f, [...])`. Низкоуровневые узлы —
`from cascadoc_new.expr import Add, Mul, Comp, Apply, Time, At` и т. д.

```python
rhs1 = B11 * X[0] + z                       # → Expr
f    = Apply(lambda t, z, x: x - z, [sys.time(), z, X.at(0.0)[0]])
```

### Блоки динамики (шаги 2–2c)

Блоков динамики **два**: `HypDiff` (гиперболический `u_τ + C u_σ = B u + F`) и
`ODE` (динамика ОДУ-связи). Границы, начальные условия и ОДУ-связь живут
**внутри** `HypDiff` — отдельных блоков границы/констант нет. `C` задаётся
**один раз** при создании `HypDiff` и больше нигде.

```python
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.expr import Apply

PDE = (HypDiff(X, [[-c1, 0], [0, c2]], sys)
       .right_side([B11 * X[0] + B12 * X[1] + F1,
                    B21 * X[0] + B22 * X[1] + F2])
       .initial([x0, y0])                 # x(s, T0), y(s, T0)
       .boundary(s=0, value=z)            # входящая компонента (роль из знаков C)
       .boundary(s=1, value=N)
       .add_to(sys))                      # == sys.add_dynamics(PDE)

ODE(z, sys).right_side(Apply(f, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(y0(0.0)).add_to(sys)
```

* `.boundary(s=0, value=z)` кладёт значение на границу; роль **входящей**
  компоненты выводится из знаков `λ(C)` (для `c1, c2 > 0`: `s=S0` входит `y`,
  `s=S1` входит `x`); явный `component=` — override для общих систем.
* `X.at(0.0)[0]` — ссылка на `x(S0, τ)` **того же слоя**, что делает связку
  `z ↔ x(S0,τ)` неявной (петля разрешается итерациями SCC, §8.2).
* `sys.add_dynamics(block)` (== `block.add_to(sys)`) выводит зависимости из
  потока переменных (`reads`/`writes`), поэтому порядок `add_dynamics` не важен.

### Схемы вычислений (шаг 3)

`Scheme` (`schemes/`) — «нить, задающая взаимодействие слоёв»: правило
дискретизации **одного узла** из его соседей. Контракт
`S = (id, Π_S(node), Φ_S, p_S, stab_S, prio_S)`:
`applies(node, mesh)` — предикат применимости (per-node), `step(ctx)` — шаг,
`order`/`stable`/`priority` — порядок/устойчивость/приоритет.

```python
from cascadoc_new.schemes import (DefaultScheme, ExplicitEuler, ImplicitEuler,
                                  RK2, RK4, FixedPointScheme, NewtonScheme, scheme)

sys.use(DefaultScheme())                 # трапеции (Crank–Nicolson), default
sys.use(RK4(), where='X')                # семейство только на узлах блока X
sys.use(FixedPointScheme(), where=('z', 'X@S0'))   # конфигурация SCC-связки
```

* **`DefaultScheme`** = трапеции (Crank–Nicolson), `order=2`, A-устойчива,
  самый широкий предикат и наинизший приоритет — покрывает всё непокрытое.
* Семейства (меняются **только** схемой, постановка не меняется):
  `ExplicitEuler`/`ImplicitEuler` (`order=1`), `RK2` (`order=2`), `RK4`
  (`order=4`), плюс `TrapezoidFamily` (нитевой драйвер трапеций).
* Итерационные схемы связок: `FixedPointScheme`, `NewtonScheme`
  (`family='iterative'`).
* Своя схема — наследование от `Scheme` и/или декоратор:

```python
@scheme('my_trapezoid')
class MyScheme(Scheme):
    family, order, stable = 'trapezoid', 2, True
    def applies(self, node, mesh): return mesh.classify(node.point).is_center
    def step(self, ctx): ...
```

Селекторы `where`: `None`/`'*'` (все), `'X'` (узлы блоков, представляющих `X`),
`('z', 'X@S0')` (группа ∪ регион `S0`/`S1`/`left`/`right`).

### Сетка, план и диагностика (шаг 4)

```python
sys.use(DefaultScheme())
mesh = CharacteristicMesh(sys, m=200)     # или h=<шаг по t>
plan = sys.plan(mesh)                     # → MeshPlan
report = sys.validate(mesh)               # → Diagnostics (κ(n))
assert plan.ok and report.ok
```

* `CharacteristicMesh(sys, ...)` строит узлы вдоль характеристик
  `ds/dt = +C1` и `ds/dt = -C2`; геометрию (`S0..T1`) берёт из `System`, а
  скорости `C1`/`C2` — из зарегистрированной **гиперболической динамики**
  (`sys.hyperbolic_dynamics().C`), если они не заданы переменными.
* `mesh.classify(point) → NodeClass`: приоритет — граница (`BOUNDARY_LEFT/
  RIGHT`), затем входной слой (`START_L/START_R`), затем выходной
  (`FINAL_L/FINAL_R`), иначе `CENTER`. `l`/`r` — метки семейств характеристик.
* `sys.validate(mesh)` возвращает отчёт покрытия `κ(n)`:
  `|κ| = 0` — «схема не задана» (серый), `|κ| > 1` при равных приоритетах —
  конфликт (красный); узлы с единственным `argmax priority` получают схему
  `sch(n)`. `Diagnostics.ok` истинно, если нет пробелов/конфликтов.
* `MeshPlan` — данные плана: `.node_scheme(node)`, `.node_color(node)`,
  `.node_class(node)`, `.coverage(node)`, `.categories()`, `.ok`.

### Решение (шаг 5)

```python
sys.solve(mesh)          # послойно по t; SCC + итерации связанных групп
```

`solve` собирает все слои `t`, разбивает блоки на сильно связные компоненты
(SCC, Tarjan) по графу зависимостей и на каждом слое:
одиночный ацикличный блок решается одним проходом (`solve_layer`), а
циклическая группа — итеративно (`_solve_group`) до сходимости. Молчаливый
неверный порядок исключён: обнаруженный цикл, который нельзя итерировать,
поднимает `CyclicDependencyError`. Диагностика последнего прогона —
`sys.last_group_results` (список `GroupResult`) и `sys.last_converged`.

Параметры: `sys.solve(mesh, tol=1e-12, max_iter=100, mode='gauss_seidel')`
(также `tol_residual`/`tol_snapshot`/`allow_lag`).

### Визуализация (шаг 6)

```python
from cascadoc_new import Plotter
viz = Plotter(sys, mesh)

viz.plot_scheme_map(plan, show_categories=True, labels=True)   # цвет = класс/схема
viz.scheme_legend(plan)                                        # «цвет → схема»
viz.plot_unknown('X', component=0)                             # найденная неизвестная
viz.plot_residual('X', lambda p: x_an(p[0], p[1]))             # невязка ||·||∞
```

Дополнительно: `plot_mesh`, `plot_field`, `plot_slice`, `plot_surface` (плюс
функции-обёртки с теми же именами). Связывающие переменные рисуются **по
узлам** (как численные) через непадающий `peek`; где значения нет — `NaN`.
Карта схем: серый «схема не задана», красный «конфликт схем», иначе цвет
класса узла с подписью имени схемы.

## Полный компактный пример (`case1`)

```python
import numpy as np
from cascadoc_new import System, CharacteristicMesh, Plotter
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.schemes import DefaultScheme, RK4
from cascadoc_new.expr import Apply

sys = System(S=(0, 1), T=(0, 0.5))
c1 = c2 = 1.0; a = -2.0
x0 = lambda s: np.sin(np.pi * s); y0 = lambda s: np.cos(np.pi * s)
f  = lambda t, z, x: -z + x

B11 = sys.const('B11', a); B12 = sys.const('B12', 1.0)
B21 = sys.const('B21', 1.0); B22 = sys.const('B22', a)
F1  = sys.const('F1', 0.0);  F2  = sys.const('F2', 0.0)
N   = sys.analytic('N', lambda p: 0.0)
X   = sys.numeric('X', dim=2)
z   = sys.linking('z')

(HypDiff(X, [[-c1, 0], [0, c2]], sys)
    .right_side([B11 * X[0] + B12 * X[1] + F1, B21 * X[0] + B22 * X[1] + F2])
    .initial([x0, y0])
    .boundary(s=0, value=z)
    .boundary(s=1, value=N)
    .add_to(sys))
ODE(z, sys).right_side(Apply(f, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(y0(0.0)).add_to(sys)

sys.use(DefaultScheme()); sys.use(RK4(), where='X')
mesh = CharacteristicMesh(sys, m=200)
plan = sys.plan(mesh); assert sys.validate(mesh).ok
viz = Plotter(sys, mesh); viz.plot_scheme_map(plan); viz.scheme_legend(plan)
sys.solve(mesh)
viz.plot_unknown('X', component=0)
viz.plot_residual('X', lambda p: x_an(p[0], p[1]))
```

Рабочая версия с эталонными данными и таблицей порядка сходимости —
`cases/case1/case1_v2.py`.

## Структура пакета

Направление зависимостей — строго «вниз», без циклов:
`core`/`expr` → `system` → `schemes`/`mesh` → `blocks` → `problem`; `viz` — лист.
`solvers` — параллельная ветвь-эталон.

```
cascadoc_new/
├── core/          примитивы
│   ├── point.py       Point (индексы, БЕЗ .s/.t)
│   ├── variable.py    Variable / AnalyticVariable / NumericVariable / LinkingVariable
│   └── utils.py       normalize_float, PRECISION
├── expr/          symbolic-lite выражения
│   ├── core.py        Expr, VarRef, Const, Time, Call1d, as_expr
│   ├── ops.py         Add/Sub/Mul/Div/Pow/Neg/Comp/At/Apply
│   └── eval.py        eval_expr
├── system/        реестр и композиция
│   ├── node.py        Node, NodeClass
│   ├── system.py      System (SCC, solve, plan, validate, use, add_dynamics)
│   └── block.py       Block, DynamicBlock
├── mesh/          геометрия/топология
│   └── mesh.py        CharacteristicMesh (classify)
├── schemes/       схемы вычислений
│   ├── scheme.py      Scheme (ABC), SchemeContext, SchemeSet, Neighbours, Diagnostics, NodeColor, scheme
│   ├── default.py     DefaultScheme (трапеции)
│   ├── predicates.py  bl/br/boundary/init/fin/center/mid/node_class
│   ├── families.py    ExplicitEuler, ImplicitEuler, RK2, RK4, TrapezoidFamily
│   ├── iterative.py   FixedPointScheme, NewtonScheme
│   └── plan.py        MeshPlan
├── blocks/        две динамики (+ legacy-блоки v1)
│   ├── hypdiff.py     HypDiff
│   └── ode.py         ODE
├── solvers/       монолитный эталон (legacy)
│   └── solver.py      Solver, TrapezoidalSolver
├── problem/       фасады сборки (legacy shim)
│   └── setup.py       build_hyp_system, build_hyp_blocks
└── viz/           визуализация
    └── plotter.py     Plotter (+ plot_scheme_map, scheme_legend, plot_unknown, plot_residual)
```

Публичный API «плоский»: классы и функции доступны прямо из `cascadoc_new`
(например, `from cascadoc_new import System, CharacteristicMesh, Plotter,
HypDiff, ODE, DefaultScheme`).

## Обратная совместимость

Часть сборки v1 сохранена (алиасами и legacy-путём) и не входит в основной
сценарий v2:

* `DeferredVariable` — алиас `LinkingVariable`; `is_deferred` — алиас
  `is_linking`.
* Старые регистраторы `var_analytic`/`var_const`/`var_numeric`/`var_deferred`/
  `var_callable` и `sys.add_block` продолжают работать.
* `build_hyp_blocks`/`build_hyp_system` и блоки v1 (`HypBlock`, `ODEBlock`,
  `PlainBoundaryBlock`, `ODESourceBlock`, `DeferredBoundaryBlock`,
  `CoupledBoundaryBlock`) сохранены как shim; шаги `boundary_ode_step`/
  `boundary_plain_step` переиспользуются реализациями схем.
* `solvers.TrapezoidalSolver` — монолитный эталон сверки.

Удалены/заменены относительно v1: свойства `Point.s/.t` и `Node.s/.t`,
двойной конструктор `Node(s, t)`, «2 типа переменных», сборка задачи
отдельными блоками границы/констант и монолитный решатель как единственный
путь.

## Для Rust

`NumericVariable._data` — плоский `Dict`. Для Rust потребуется
`Vec<(f64, f64, Array1<f64>)>` или `HashMap<(i64, i64), Array1<f64>>`;
`AnalyticVariable` → трейт с методом `at(&self, point: Point) -> Array1<f64>`.
Контракт интерфейса не меняется.
