# Блоки (`blocks`)

В v2 блоков **динамики ровно два**: `HypDiff` (гиперболический
`u_τ + C u_σ = B u + F`) и `ODE` (динамика ОДУ-связи). Границы, начальные
условия и ОДУ-связь задаются **внутри** `HypDiff`
(`.initial/.boundary`), а не отдельными блоками границы/констант. Оба —
подклассы `DynamicBlock` и регистрируются через `sys.add_dynamics(block)`
(== `block.add_to(sys)`).

Композиция запускается `System.solve(mesh)` (см. [`system`](system.md#solve)).

---

## Карта динамики

| Блок | Роль | `writes` | `reads` |
|------|------|----------|---------|
| `HypDiff` | гиперболический ДУЧП `u_τ + C u_σ = B u + F`; владеет `C`; НУ/границы | `{state_name}` (напр. `X`) | имена из правых частей/НУ/границ |
| `ODE` | динамика ОДУ-связи `dz/dτ = f(τ, z, x(S0,τ))` | `{source_name, link_name}` (напр. `Z_numeric`, `z`) | имена из правой части/НУ |

`C` — **свойство гиперболической динамики** и задаётся **один раз** при
создании `HypDiff` (`HypDiff(X, C, sys)`); больше нигде (`System` и
`CharacteristicMesh` его не принимают).

---

## `HypDiff` — гиперболическая динамика

**Файл:** `blocks/hypdiff.py`.

### Назначение

Дискретная реализация `u_τ + C u_σ = B u + F` на характеристической сетке.
Владеет состоянием-`NumericVariable` (обычно `X`) и «своим» подмножеством
узлов; шаг узла идёт **только** через схему (`Block.get_scheme` →
`System.scheme_for`): по умолчанию трапеции/Crank–Nicolson (`DefaultScheme`).

### Публичный интерфейс (fluent)

```python
PDE = (HypDiff(X, [[-c1, 0], [0, c2]], sys)
       .right_side([B11 * X[0] + B12 * X[1] + F1,
                    B21 * X[0] + B22 * X[1] + F2])
       .initial([x0, y0])              # x(s, T0), y(s, T0)
       .boundary(s=0, value=z)         # входящая компонента (роль из знаков C)
       .boundary(s=1, value=N)
       .add_to(sys))                   # == sys.add_dynamics(PDE)

PDE.C            # матрица скоростей (единственное место задания C)
PDE.state_name   # имя численной переменной состояния
PDE.writes       # {state_name}
PDE.reads        # имена переменных из Expr-ов (авто-зависимости)
```

- `.right_side(exprs)` — список `Expr` (по компоненте состояния).
- `.initial(values)` — НУ по компоненте (`Expr`/callable/константа).
- `.boundary(s, value=None, component=None, ode=None, side=None)` — ГУ на
  стороне (`s=0` → `S0`, `s=1` → `S1`). Роль **входящей** компоненты
  выводится из знаков `λ(C)` (для `c1, c2 > 0`: `s=S0` входит `y`, `s=S1`
  входит `x`); `component=` — override для общих систем (недиагональная `C` —
  `NotImplementedError`). `ode=ODE(...)` — граница как ОДУ-связь (вложенный
  `ODE` регистрируется и берёт значение своего состояния).
- `.add_to(system)` — регистрация (== `sys.add_dynamics`).

### Контракт M4 и SCC

`reads` (`Expr.names()`), `residual`/`initial_guess`/`snapshot`,
`contraction_estimate` (оценка `|β|` через `B12`). Благодаря `writes={X}` и
`ODE.reads={X}` ребро `HypDiff→ODE` выводится автоматически, а петля
`x(S0,τ) ↔ z` попадает в SCC `{HypDiff, ODE}` и решается итеративно.

---

## `ODE` — динамика ОДУ-связи

**Файл:** `blocks/ode.py`.

### Назначение

Динамика скалярного ОДУ-связи `dz/dτ = f(τ, z, x(S0,τ))`; `state` — целевая
переменная (обычно `LinkingVariable` `z`, пишущая в `Z_numeric`).

### Публичный интерфейс (fluent)

```python
ODE(z, sys).right_side(Apply(f, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(y0(0.0)).add_to(sys)

ODE(z, sys).link_name      # 'z'
ODE(z, sys).source_name    # 'Z_numeric'
```

- `.right_side(expr)` — `Expr` правой части `dz/dτ = f(τ, z, ...)`.
- `.initial(value)` — НУ `z(T0)` (общий случай: `Expr`/число/callable(t)).
- `.at_point(s)` — явно задать пространственную координату связи `σ = s`
  (иначе берётся из `X.at(...)` в правой части).
- `.add_to(system)` — регистрация.

`X.at(0.0)[0]` — **ссылка на `x(S0, τ)` того же слоя**, делающая связку
`z ↔ x(S0,τ)` неявной. Чтение слоя при итерации непадающее (`peek`) → G4,
без `depends_on=['hyp']`.

---

## Границы как схема

Отдельных блоков границы в v2 **нет**. Граничные значения — атрибуты
`HypDiff` (`.boundary`), а сам шаг граничного узла выполняет схема
(`DefaultScheme.step` маршрутизирует: центр — `center_solve`, границы —
`boundary_plain_step`/`boundary_ode_step`). Роль входящей компоненты
определяется знаком `λ(C)`, а не отдельным блоком.

Переиспользуемые шаги (`blocks/boundary.py`), которые вызывает
`DefaultScheme`:

```python
boundary_ode_step(system, point,
                  prev_point, prev_state,   # тот же граничный узел прошлого слоя
                  char_point, char_state,   # приходящая характеристика
                  side) -> np.ndarray

boundary_plain_step(system, point,
                    char_point, char_state,
                    value, side) -> np.ndarray
```

| Шаг | `side='left'` (`s=S0`) | `side='right'` (`s=S1`) |
|-----|------------------------|-------------------------|
| `boundary_ode_step` | ОДУ задаёт `y` (компонента 1); `x` по характеристике | ОДУ задаёт `x` (компонента 0); `y` по характеристике |
| `boundary_plain_step` | известно `y = value`; `x` по характеристике | известно `x = value`; `y` по характеристике |

---

## Legacy-блоки v1 (shim / эталон)

Сохранены для обратной совместимости и сверки; в основном сценарии v2 не
используются. Подробности — в [`problem-and-viz`](problem-and-viz.md) и
[`RELEASE_v2.md`](../RELEASE_v2.md) §6.4.9.

| Блок | Роль (v1) | Файл |
|------|-----------|------|
| `HypBlock` | внутренность + НУ/выходной слой | `blocks/hyp_block.py` |
| `ODEBlock` | граница как ОДУ с `G` | `blocks/ode_block.py` |
| `PlainBoundaryBlock` | граница, заданная напрямую | `blocks/plain_block.py` |
| `ODESourceBlock` | источник автономного ОДУ | `blocks/ode_source.py` |
| `DeferredBoundaryBlock` | граница из `LinkingVariable` | `blocks/deferred_block.py` |
| `CoupledBoundaryBlock` | связка внутри блока (v1) | `blocks/coupled_block.py` |

В v2 их роль схлопнута: границы/НУ — атрибуты `HypDiff`; итерации связки —
схемы `FixedPointScheme`/`NewtonScheme` + `System._solve_group`.

---

## Ссылки

- Назад: [`mesh-and-solvers`](mesh-and-solvers.md).
- Далее: [`problem-and-viz`](problem-and-viz.md).
- Схемы/итерации: [обзор §4–5](../architecture.md).
- Эталонный сценарий v2: [`../../cases/case1/case1_v2.py`](../../cases/case1/case1_v2.py).
