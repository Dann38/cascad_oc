# Сетка, схемы и решатели (`mesh`, `schemes`, `solvers`)

Модули: `mesh/mesh.py`, `schemes/*`, `solvers/solver.py`.

---

## `CharacteristicMesh` — характеристическая сетка

**Файл:** `mesh/mesh.py`.

### Назначение

Строит узлы `(i, j) → Node(Point(s, t))` вдоль характеристик
`ds/dt = +C1` и `ds/dt = -C2` для гиперболической системы. Отвечает **только
за геометрию и топологию** — решения не хранит (значения живут в `System`).

### Публичный интерфейс

```python
mesh = CharacteristicMesh(sys, m=5)      # либо h=<шаг по t>

# геометрия
mesh.S0, mesh.S1, mesh.T0, mesh.T1       # из System (единый источник правды)
mesh.C1, mesh.C2                         # из гиперболической динамики (или переменных)
mesh.dS, mesh.dT, mesh.d1T, mesh.d2T     # шаги

# классификация узлов (M3)
mesh.classify(point) → NodeClass         # приоритет: граница > start > final > center
mesh.classify_node(node) → NodeClass
mesh.classify_index(i, j) → NodeClass
mesh.mid_thread(point, family=None)      # Mid_f (середина характеристики)

# доступ к узлам
mesh.all_nodes()                         # уникальные узлы (по точке)
mesh.get_center_node(i, j)
mesh.get_center_node_left(i, j)          # сосед по характеристике L (или граничный)
mesh.get_center_node_right(i, j)         # сосед по характеристике R

# группы узлов
mesh.center / mesh.start_l / mesh.start_r / mesh.final_l / mesh.final_r
mesh.order_center / mesh.nodes_center / …    # индексы / списки по группам
mesh.get_border(type_border='start'|'final'|'left'|'right', sort_s, sort_t)
```

- Дискретизация задаётся **либо** `m` (число точек), **либо** `h` (шаг по `t`);
  иначе `ValueError`.
- `S0/S1/T0/T1` читаются из `System`; `C1`/`C2` — из **зарегистрированной
  гиперболической динамики** (`sys.hyperbolic_dynamics().C`), если не заданы
  переменными. `System` **не хранит** `C`.
- Классы узлов: `CENTER`, `START_L`/`START_R` (входной слой `t=T0`),
  `FINAL_L`/`FINAL_R` (выходной `t=T1`), `BOUNDARY_LEFT`/`BOUNDARY_RIGHT`
  (`s=S0`/`s=S1`). Метки `l`/`r` — метки **семейств** характеристик, а не
  «лево/право».
- Сетка **не хранит решения** — только узлы-точки. Визуализация вынесена:
  `mesh` не импортирует `matplotlib`.

### Связи

Создаётся поверх `System`; её узлы — те же `Point`, что и в хранилище
`NumericVariable`. Читается блоками, схемами и визуализацией.

---

## `schemes/` — схемы вычислений (ядро v2)

**Пакет:** `schemes/`. `Scheme` — «нить, задающая взаимодействие слоёв»:
правило дискретизации ОДНОГО узла (`applies` — per-node, `step` — шаг).

### Контракт `Scheme` (ABC)

```python
class Scheme(ABC):
    id: str; name: str; family: str
    priority: int        # приоритет разрешения конфликтов покрытия (default низший)
    order: int           # порядок аппроксимации p_S
    stable: bool         # A-устойчивость

    @abstractmethod
    def applies(self, node, mesh) -> bool: ...   # Π_S(node) — PER-NODE
    @abstractmethod
    def step(self, ctx: SchemeContext) -> np.ndarray: ...  # Φ_S

    def residual(self, ctx) -> float: ...        # несходимость (для итераций)
    def initial_guess(self, ctx) -> np.ndarray: ...
    def bind(self, system, solver=None) -> None: ...
```

`SchemeContext` — носитель данных шага: `system`, `node`, `point`,
`neighbours` (`Neighbours`: `left/right/prev/char`), `dt`, `side`, `kind`,
`value`, `mesh`, `owner`.

### Конкретные схемы

| Схема | `family` | `order` | Примечание |
|-------|----------|---------|------------|
| `DefaultScheme` | `trapezoid` | 2 | трапеции/Crank–Nicolson; default, `priority=0` (покрывает всё непокрытое) |
| `ExplicitEuler` | `euler` | 1 | явный; условно устойчив |
| `ImplicitEuler` | `euler` | 1 | неявный; A-, L-устойчив |
| `RK2` | `runge_kutta` | 2 | средней точки |
| `RK4` | `runge_kutta` | 4 | классический |
| `TrapezoidFamily` | `trapezoid` | 2 | нитевой драйвер трапеций |
| `FixedPointScheme` | `iterative` | — | простая итерация связки (`family='iterative'`) |
| `NewtonScheme` | `iterative` | — | Ньютон по невязке связки |

Смена семейства (Эйлер↔RK) — замена объекта `Scheme` в реестре
(`sys.use`); код блоков и системы не меняется, постановка инвариантна.

### Реестр и диагностика

```python
from cascadoc_new.schemes import (DefaultScheme, ExplicitEuler, ImplicitEuler,
                                  RK2, RK4, FixedPointScheme, NewtonScheme,
                                  MeshPlan, scheme)

sys.use(DefaultScheme())                          # реестр: catch-all, lowest priority
sys.use(RK4(), where='X')                         # селектор сужает узлы
sys.use(FixedPointScheme(), where=('z','X@S0'))   # конфигурация SCC-связки

plan = sys.plan(mesh)          # MeshPlan: node_scheme/node_color/node_class/coverage/categories
report = sys.validate(mesh)    # Diagnostics: missing (κ=0) / conflicts (|κ|>1) / chain (C3)
```

- `SchemeSet` хранит схемы + селекторы; `scheme_for(node)` = `argmax priority`
  среди применимых; `coverage` = `κ(n)`.
- Селекторы (`where`): `None`/`'*'`, `'X'`, `('z','X@S0')`.
- Предикаты `schemes/predicates.py`: `bl`, `br`, `boundary`, `init`, `fin`,
  `center`, `mid`, `node_class`.
- `@scheme('id')` — декоратор класса `Scheme` (регистрирует в `SCHEME_REGISTRY`).

---

## `Solver` / `TrapezoidalSolver` — монолитный эталон (legacy)

**Файл:** `solvers/solver.py`.

```python
class Solver(ABC):
    scheme: str = "base"
    def __init__(self, system: System): ...
    @abstractmethod
    def solve_forward(self, mesh) -> None: ...   # прямой ход: X
    @abstractmethod
    def solve_adjoint(self, mesh) -> None: ...   # сопряжённый: PSI (и p)

solver = TrapezoidalSolver(sys)
solver.solve_forward(mesh)      # = solve_initial + solve_center + solve_final
solver.solve_adjoint(mesh)      # сопряжённый ход
```

- Прямой ход: `solve_initial` (НУ `X = [x0, y0]`), `solve_center` (внутренние и
  граничные узлы), `solve_final` (выходной слой `t=T1`).
- Сопряжённый ход: терминальные `PSI = [phi_dx, phi_dy]`, `p` — одномерная
  сопряжённая численная переменная.
- Шаги `center_solve`/`left_solve`/`right_solve`, `*_conj_solve` собирают
  матрицу 2×2 и решают `np.linalg.solve`.

> `TrapezoidalSolver` — **эталон/legacy**: он не участвует в fluent-пути v2,
> но его шаги (`center_solve`/`left_solve`/`right_solve`) переиспользуются
> реализацией `DefaultScheme` (числа v1 не «плывут»). Монолитный путь
> (`build_hyp_system`) сохранён для сверки.

---

## Ссылки

- Назад: [`system`](system.md).
- Далее: [`blocks`](blocks.md).
- Сборка и визуализация: [`problem-and-viz`](problem-and-viz.md).
