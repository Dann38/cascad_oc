# Документация пакета `cascadoc_new` (v2)

`cascadoc_new` — библиотека для решения каскадных систем
ДУЧП + ОДУ (метод характеристик) в задачах оптимального управления.
Пользователь описывает задачу **коротким кодом на Python прямо в Jupyter**:
объявляет **переменные** (`sys.numeric/analytic/const/linking`), создаёт блоки
`HypDiff`/`ODE`, выбирает **схемы вычислений** (`sys.use`), проверяет сетку
(`sys.plan`/`sys.validate`) и запускает решение (`sys.solve(mesh)`).

Документация описывает **текущее** состояние кода (v2) и намеренно не
приукрашивает его: где механизм ограничен — это отмечено явно
(см. [Границы возможностей](architecture.md#known-limitations)).

> План релиза и математическая спецификация — в
> [`RELEASE_v2.md`](../RELEASE_v2.md).

---

## Карта разделов

| Раздел | Файл | Что внутри |
|--------|------|------------|
| Обзор архитектуры | [`architecture.md`](architecture.md) | карта слоёв, поток данных, схемы/SCC, границы возможностей |
| Базовые типы (`core`) | [`architecture/core.md`](architecture/core.md) | `Point`, `Variable`, `AnalyticVariable`, `NumericVariable`, `LinkingVariable`, утилиты |
| Система и композиция (`system`) | [`architecture/system.md`](architecture/system.md) | `Node`, `NodeClass`, `System`, `Block`/`DynamicBlock`, `plan`/`validate`, `solve()` (SCC + итерации) |
| Сетка, схемы, решатели (`mesh`, `schemes`, `solvers`) | [`architecture/mesh-and-solvers.md`](architecture/mesh-and-solvers.md) | `CharacteristicMesh`, `Scheme`/`DefaultScheme`/семейства, `MeshPlan`/`Diagnostics`, `TrapezoidalSolver` |
| Блоки (`blocks`) | [`architecture/blocks.md`](architecture/blocks.md) | `HypDiff`, `ODE`, границы внутри гип. системы, legacy-блоки v1 |
| Сборка и визуализация (`problem`, `viz`) | [`architecture/problem-and-viz.md`](architecture/problem-and-viz.md) | v2 fluent-API, `build_hyp_blocks` (legacy), `Plotter` (+ `plot_scheme_map`) |
| Границы возможностей | [`architecture.md#known-limitations`](architecture.md#known-limitations) | схемы/покрытие, итерации/порядок, прочие ограничения |
| Путеводитель (руководство) | [`guide.md`](guide.md) | пошагово: система, переменные, блоки `HypDiff`/`ODE`, схемы, запуск и результат |
| Пример | [`../example/cascadoc_new_blocks.ipynb`](../example/cascadoc_new_blocks.ipynb), [`../cases/case1/case1_v2.py`](../cases/case1/case1_v2.py) | рабочий пример v2: модель `case1`, план схем, решение и невязка |

---

## Подпакеты: назначение

Направление зависимостей — строго «вниз» (без циклов):
`core`/`expr` → `system` → `schemes`/`mesh` → `blocks` → `problem`; `viz` — лист.

| Подпакет | Модули | Назначение |
|----------|--------|------------|
| `core` | `point.py`, `variable.py`, `utils.py` | базовые типы: точка, три вида переменных, нормировка координат |
| `expr` | `core.py`, `ops.py`, `eval.py` | symbolic-lite выражения (`Expr`, `Add`/`Mul`/`Comp`/`At`/`Apply`) |
| `system` | `node.py`, `system.py`, `block.py` | реестр (`System`), узел (`Node`/`NodeClass`), блок (`Block`/`DynamicBlock`), SCC/solve |
| `schemes` | `scheme.py`, `default.py`, `predicates.py`, `families.py`, `iterative.py`, `plan.py` | схемы вычислений, реестр, покрытие, `MeshPlan` |
| `mesh` | `mesh.py` | характеристическая сетка (`CharacteristicMesh`, `classify`) |
| `blocks` | `hypdiff.py`, `ode.py` (+ legacy) | две динамики: `HypDiff`, `ODE` |
| `solvers` | `solver.py` | монолитный эталон `Solver`/`TrapezoidalSolver` |
| `problem` | `setup.py` | legacy-фасады `build_hyp_blocks`/`build_hyp_system` |
| `viz` | `plotter.py` | визуализация: сетка, поля, разрезы, 3D, карта схем |

Публичный API плоский: перечисленное доступно прямо из `cascadoc_new`
(например, `from cascadoc_new import System, CharacteristicMesh, Plotter,
HypDiff, ODE, DefaultScheme`).

---

## Быстрый взгляд

```python
from cascadoc_new import System, CharacteristicMesh, Plotter
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.schemes import DefaultScheme

sys = System(S=(0, 1), T=(0, 1))
B11 = sys.const('B11', 0.0); B12 = sys.const('B12', 1.0)
# … прочие коэффициенты
X = sys.numeric('X', dim=2); z = sys.linking('z')

(HypDiff(X, [[-1, 0], [0, 1]], sys)
    .right_side([B11 * X[0] + B12 * X[1] + F1, B21 * X[0] + B22 * X[1] + F2])
    .initial([x0, y0]).boundary(s=0, value=z).boundary(s=1, value=N)
    .add_to(sys))
ODE(z, sys).right_side(Apply(f, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(y0(0.0)).add_to(sys)

sys.use(DefaultScheme())
mesh = CharacteristicMesh(sys, m=200)
plan = sys.plan(mesh); assert sys.validate(mesh).ok
viz = Plotter(sys, mesh); viz.plot_scheme_map(plan)
sys.solve(mesh)
```

Подробности сборки и запуска — в разделе
[Сборка и визуализация](architecture/problem-and-viz.md), пошаговое
руководство — в [`guide.md`](guide.md), полный пример — в
[`../cases/case1/case1_v2.py`](../cases/case1/case1_v2.py).

---

## Как читать документацию

1. Начните с [обзора архитектуры](architecture.md) — карта связей и сквозной
   поток данных «производитель → хранилище → потребитель».
2. Затем — базовые типы ([`core`](architecture/core.md)) и
   система ([`system`](architecture/system.md)): без них блоки не читаются.
3. Дальше — по необходимости: [сетка/схемы/решатели](architecture/mesh-and-solvers.md),
   [блоки](architecture/blocks.md),
   [сборка/визуализация](architecture/problem-and-viz.md).

Каждая страница построена по одному шаблону: **назначение → публичный
интерфейс → связи с другими объектами → ограничения**.
