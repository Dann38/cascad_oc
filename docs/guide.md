# Путеводитель (v2): как собрать систему через Python-first API

Это пошаговое руководство отвечает на вопрос «**как этим пользоваться**» в
версии v2: как создать `System`, объявить переменные, создать блоки
`HypDiff`/`ODE`, выбрать **схему вычислений**, проверить сетку и запустить
решение. Всё показано на одном сквозном примере — модель `A` кейса `case1`.

Эталонная запускаемая версия — [`cases/case1/case1_v2.py`](../cases/case1/case1_v2.py);
интерактивная демонстрация — [`example/cascadoc_new_blocks.ipynb`](../example/cascadoc_new_blocks.ipynb).
Математическая спецификация — [`RELEASE_v2.md`](../RELEASE_v2.md) §5.6.

Перед чтением полезно просмотреть [обзор архитектуры](architecture.md) и
[базовые типы](architecture/core.md).

---

## 0. Что мы собираем (одной картинкой)

| Что | Объект | Роль в примере |
|-----|--------|----------------|
| Реестр всего | `System` | хранит переменные, динамики и реестр схем |
| Геометрия | `CharacteristicMesh` | сетка вдоль характеристик по `(s, t)` |
| ДУЧП внутри области | `HypDiff` | `x_τ − c1·x_σ = …`, `y_τ + c2·y_σ = …`; **владеет `C`** |
| ОДУ-связь | `ODE` | `dz/dτ = f(τ, z, x(S0,τ))`; пишет в `Z_numeric` |
| Схема | `DefaultScheme` | трапеции/Crank–Nicolson; шаг одного узла |
| Диагностика | `sys.plan`/`sys.validate`, `plot_scheme_map` | покрытие `κ(n)` по узлам |

Поток данных: `ODE` пишет `Z_numeric` → `LinkingVariable z` → граничное
значение `HypDiff`. Ссылка `X.at(S0)[0]` в правой части `ODE` замыкает петлю
`z ↔ x(S0,τ)`, которая разрешается итерациями (SCC) на каждом слое.

---

## 1. Постановка задачи

Неизвестные `x(s,t)`, `y(s,t)` и связывающая `z(t)`:
область `s ∈ [S0, S1]`, `t ∈ [T0, T1]`. Система — линейная 2×2:

```
x_t − c1·x_s = B11·x + B12·y + F1        (c1 > 0)
y_t + c2·y_s = B21·x + B22·y + F2        (c2 > 0)
```

НУ: `x(s,T0) = x0(s)`, `y(s,T0) = y0(s)`.
ГУ: `y(S0,t) = z(t)` (левая граница; входит `y`), `x(S1,t) = N(t)` (правая;
входит `x`). ОДУ-связь: `dz/dt = f(t, z, x(S0,t))`, `z(T0) = y0(S0)`.

Выбор границ **согласован с направлениями характеристик**: `x` переносится
вдоль `ds/dt = −c1` и входит через `s = S1`; `y` переносится вдоль
`ds/dt = +c2` и входит через `s = S0`. На каждой границе ровно одна входящая
компонента (вывод — [`RELEASE_v2.md`](../RELEASE_v2.md) §5.6.6).

Параметры модели `A` (эталон — `math/numerics/case1_reference.py`):

```python
c1 = c2 = 1; S0, S1, T0, T1 = 0, 1, 0, 1
B11 = B22 = 0; B12 = B21 = 1
x0 = lambda s: 1 + s; y0 = lambda s: 1 + s
N  = lambda t: 2 * np.exp(-t)
f  = lambda t, z, w: w - z
F1 = lambda s, t: -np.exp(-t) * (3 + 2*s + t + t*s)
F2 = lambda s, t: -np.exp(-t) * s * (1 + t)
```

---

## 2. Шаг 1. Создать `System` и объявить переменные

`System(S=..., T=...)` хранит область/время и реестр. Сахар
`const`/`analytic`/`numeric`/`linking` возвращает **хэндл-`Expr`**, который
используется в правых частях и граничных значениях.

```python
import numpy as np
from cascadoc_new import System, CharacteristicMesh, Plotter
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.schemes import DefaultScheme
from cascadoc_new.expr import Apply

sys = System(S=(0, 1), T=(0, 1))

B11 = sys.const('B11', 0.0); B12 = sys.const('B12', 1.0)
B21 = sys.const('B21', 1.0); B22 = sys.const('B22', 0.0)
F1  = sys.analytic('F1', lambda p: -np.exp(-p[1]) * (3 + 2*p[0] + p[1] + p[1]*p[0]))
F2  = sys.analytic('F2', lambda p: -np.exp(-p[1]) * p[0] * (1 + p[1]))
N   = sys.analytic('N',  lambda p: 2 * np.exp(-p[1]))
X   = sys.numeric('X', dim=2)     # состояние [x, y]
z   = sys.linking('z')            # связывающая z ← 'Z_numeric' (source авто)
```

Что произошло:

* `System(S=..., T=...)` зарегистрировал константы `S0/S1/T0/T1` (их читает
  `CharacteristicMesh`);
* `X` (`dim=2`, `NumericVariable`) — общее хранилище состояния;
* `z` (`LinkingVariable`) связана с источником `Z_numeric` (`NumericVariable`,
  создан автоматически); `Z_numeric` заполнит `ODE`;
* `F1`, `F2`, `N` — аналитические (`AnalyticVariable`), считаются по точке.

---

## 3. Шаг 2. Создать блоки `HypDiff` и `ODE`

Блоков динамики два. `HypDiff` задаёт ДУЧП **и владеет `C`**; границы и НУ —
его же `.initial`/`.boundary`. `ODE` задаёт связку.

```python
(HypDiff(X, [[-c1, 0], [0, c2]], sys)
    .right_side([B11 * X[0] + B12 * X[1] + F1,
                 B21 * X[0] + B22 * X[1] + F2])
    .initial([lambda s: 1 + s, lambda s: 1 + s])   # x(s,T0), y(s,T0)
    .boundary(s=0, value=z)                        # y(S0,t) = z(t)
    .boundary(s=1, value=N)                        # x(S1,t) = N(t)
    .add_to(sys))                                  # == sys.add_dynamics

ODE(z, sys).right_side(Apply(f, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(y0(0.0)).add_to(sys)
```

Разбор:

* `C = [[-c1, 0], [0, c2]]` задаётся **here и только here** (ни `System`, ни
  `CharacteristicMesh` его не принимают);
* `.right_side([...])` — список `Expr` правых частей (по компоненте);
* `.boundary(s=0, value=z)` — ГУ; роль **входящей** компоненты выводится из
  знаков `λ(C)`: `s=S0` входит `y`, `s=S1` входит `x`;
* `X.at(0.0)[0]` — ссылка на `x(S0, τ)` **того же слоя**; связка
  `z ↔ x(S0,τ)` неявная;
* `sys.add_dynamics` выводит зависимости из потока переменных (`reads`/
  `writes`), поэтому порядок добавления блоков не важен.

---

## 4. Шаг 3. Выбрать схему

По умолчанию работает `DefaultScheme` (трапеции/Crank–Nicolson, `order=2`,
A-устойчива). Можно менять семейство, не меняя постановку:

```python
sys.use(DefaultScheme())          # достаточно; default уже активен
# sys.use(RK4(), where='X')       # семейство только на внутренних узлах блока X
```

Селекторы `where`: `None`/`'*'` (все), `'X'` (узлы блоков, представляющих `X`),
`('z','X@S0')` (группа ∪ регион). Главное: **смена схемы не меняет
постановку** — меняется только дискретный оператор.

---

## 5. Шаг 4. Сетка, план и диагностика

```python
mesh = CharacteristicMesh(sys, m=40)     # C1/C2 берутся из HypDiff.C
plan = sys.plan(mesh)                    # → MeshPlan
report = sys.validate(mesh)              # → Diagnostics (κ(n))
assert plan.ok and report.ok
```

`sys.validate(mesh)` классифицирует каждый узел (`mesh.classify`), считает
покрытие `κ(n)` и сообщает узлы без схемы (`κ=0`, серые) и конфликты
(`|κ|>1`, красные). `plot_scheme_map(plan)` рисует карту, `scheme_legend(plan)`
— легенду «цвет → схема».

---

## 6. Шаг 5. Запуск: `sys.solve(mesh)`

```python
sys.solve(mesh)      # послойно по t; SCC + итерации связанных групп
```

`solve` собирает слои по возрастанию `t`, разбивает блоки на сильно связные
компоненты (SCC) и на каждом слое: одиночный ацикличный блок — одним проходом,
циклическая группа `{HypDiff, ODE}` — итеративно до сходимости (`residual`/
`snapshot`/`initial_guess`, `peek`). Диагностика: `sys.last_group_results`,
`sys.last_converged`.

---

## 7. Шаг 6. Чтение результата

**Через `Node`** (по узлам; удобно для полей):

```python
for node in mesh.nodes_center:
    s, t = node.point[0], node.point[1]     # только индексный доступ!
    x, y = node['X']                        # X: dim=2 → np.ndarray([x, y])
    if s == 0.0 and node['Z_numeric'] is not None:
        zt = float(node['Z_numeric'])       # z на левой границе
```

**Через `Variable.at(point)`** (произвольная точка):

```python
from cascadoc_new import Point
p = Point(1.0, 0.5)
sys.variables['X'].at(p)      # np.ndarray([x, y]) — состояние
sys.variables['z'].at(p)      # связывающая: читается из Z_numeric (строго)
sys.variables['F1'].at(p)     # аналитическая
```

**Через `Plotter`** (шаг 6):

```python
viz = Plotter(sys, mesh)
viz.plot_scheme_map(plan)
viz.plot_unknown('X', component=0)
viz.plot_residual('X', lambda p: x_an(p[0], p[1]))
```

---

## 8. Сверка с эталоном и порядок сходимости

Эталон модели `A`:

```python
x_an = lambda s, t: np.exp(-t) * (1 + s)
y_an = lambda s, t: np.exp(-t) * (1 + t) * (1 + s)
z_an = lambda t: np.exp(-t) * (1 + t)
```

Максимум отклонения по узлам (`||·||∞`) считается, как в
`case1_v2.errors`; невязка связки `max|R(z_k)|` — как в
`case1_v2.coupling_residual`. Наблюдаемый порядок сходимости
`p = log2(e_m / e_2m)` на `m = 20, 40, 80, 160` для `x, y, z` лежит в
`[1.8, 2.2]` (номинально `p ≈ 2.00`); невязка связки — на уровне машинной
точности. Готовая таблица печатается скриптом:

```bash
env/bin/python cases/case1/case1_v2.py
```

---

## 9. Полный листинг

Сквозной запускаемый код и таблица порядка — в
[`cases/case1/case1_v2.py`](../cases/case1/case1_v2.py). Интерактивная
демонстрация (план схем, графики неизвестной и невязки) — в
[`example/cascadoc_new_blocks.ipynb`](../example/cascadoc_new_blocks.ipynb).

---

## Ссылки

* План релиза и математика: [`RELEASE_v2.md`](../RELEASE_v2.md).
* Эталонный сценарий: [`cases/case1/case1_v2.py`](../cases/case1/case1_v2.py).
* Архитектура: [обзор](architecture.md), [`core`](architecture/core.md),
  [`system`](architecture/system.md), [`mesh-and-solvers`](architecture/mesh-and-solvers.md),
  [`blocks`](architecture/blocks.md), [`problem-and-viz`](architecture/problem-and-viz.md).
