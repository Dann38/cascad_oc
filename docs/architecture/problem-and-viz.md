# Сборка задачи и визуализация (`problem`, `viz`)

Модули: `problem/setup.py`, `viz/plotter.py`.

---

## Сборка задачи (v2): fluent-API

Основной путь сборки — Python-first fluent-API (см.
[`RELEASE_v2.md`](../RELEASE_v2.md) §6.4): переменные объявляются сахаром
`sys.numeric/analytic/const/linking`, блоки создаются `HypDiff`/`ODE` и
регистрируются `sys.add_dynamics`. Отдельного markdown-DSL нет. Шесть шагов
пользователя: переменные → блоки → схемы → `plan`/`validate` → `solve` →
графики. Рабочий сценарий на модели `case1`:

```python
sys = System(S=(0, 1), T=(0, 1))
B11 = sys.const('B11', 0.0); B12 = sys.const('B12', 1.0)
# … F1, F2, N
X = sys.numeric('X', dim=2); z = sys.linking('z')

(HypDiff(X, [[-c1, 0], [0, c2]], sys)
    .right_side([B11 * X[0] + B12 * X[1] + F1, B21 * X[0] + B22 * X[1] + F2])
    .initial([x0, y0]).boundary(s=0, value=z).boundary(s=1, value=N)
    .add_to(sys))
ODE(z, sys).right_side(Apply(f, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(y0(0.0)).add_to(sys)

sys.use(DefaultScheme())
mesh = CharacteristicMesh(sys, m=200)
assert sys.plan(mesh).ok and sys.validate(mesh).ok
sys.solve(mesh)
```

Полная версия — [`../../cases/case1/case1_v2.py`](../../cases/case1/case1_v2.py).

---

## `build_hyp_blocks` / `build_hyp_system` — legacy-фасады

**Файл:** `problem/setup.py`. Сохранены как shim/эталон (обратная
совместимость); в основном сценарии v2 не используются.

```python
sys, mesh, hyp = build_hyp_blocks(
    S=(0, 1), T=(0, 0.5), C=(1, 2),
    B=(B11, B12, B21, B22), F=(F1, F2), G=((G11, G12), (G21, G22)),
    x0=x0, y0=y0, phi_dx=phi_dx, phi_dy=phi_dy,
    m=100, boundaries='ode',            # 'ode' | 'plain' (+ bc_left/bc_right)
)
sys.solve()
```

- Регистрирует аналитические `C1,C2,S0,S1,T0,T1`, `B11..F2`, `G11..G22`,
  `x0,y0`; callable `phi_dx,phi_dy`; численные `X`(dim=2), `PSI`(dim=2),
  `p`(dim=1).
- `build_hyp_blocks` добавляет `HypBlock` и граничные блоки (`ODEBlock` или
  `PlainBoundaryBlock`) и возвращает `(System, CharacteristicMesh, HypBlock)`.
- `build_hyp_system` возвращает `(System, CharacteristicMesh,
  TrapezoidalSolver)` — **монолитный** путь без блоков (эталон сверки).

---

## `Plotter` — визуализация

**Файл:** `viz/plotter.py`.

### Назначение

Отдельный подпакет: ни сетка, ни решатель не знают о `matplotlib`. Вся
отрисовка работает поверх готовых `System` и `CharacteristicMesh`.

### Публичный интерфейс

```python
from cascadoc_new import Plotter
viz = Plotter(sys, mesh)

# геометрия и поля
viz.plot_mesh()                                  # геометрия сетки
viz.plot_field('X', component=0)                 # псевдоцветное поле
viz.plot_field(lambda p: p[0] * p[1])            # произвольная функция
viz.plot_slice([('X', 0), ('X', 1), x_an], t=mesh.T1, labels=[...])
viz.plot_surface('X', component=0)               # 3D-поверхность z = f(s, t)

# шаг 4: карта схем и диагностика
viz.plot_scheme_map(plan, show_categories=True, marker_by_category=True, labels=True)
viz.scheme_legend(plan)

# шаг 6: неизвестная и невязка
viz.plot_unknown('X', component=0)
viz.plot_residual('X', lambda p: x_an(p[0], p[1]))    # max|num − an| по узлам
```

- `plot_scheme_map`: узлы окрашиваются по покрытию `κ(n)` — серый «схема не
  задана» (`|κ|=0`), красный «конфликт схем» (`|κ|>1` при равных приоритетах),
  иначе цвет класса узла с подписью имени схемы; маркер — по классу; рядом —
  текстовый отчёт `sys.validate`.
- `scheme_legend`: «цвет → имя схемы» + «не задана»/«конфликт» + маркеры классов.
- `plot_unknown` — обёртка `plot_field` для неизвестной.
- `plot_residual(name, x_an)` считает `max|численное − аналитическое|` по узлам
  (`||·||∞`) и строит график; значение доступно как `ax.residual` (и
  `ax.metrics['residual']`), `return_value=True` → `(ax, residual)`.
- Связывающие переменные (`LinkingVariable`) рисуются **по узлам** (как
  численные) через непадающий `peek`; где значения нет — `NaN`.

Все методы принимают необязательный `ax` и **возвращают его же**, поэтому
графики легко компонуются в подграфики. Функция для отрисовки задаётся одним
из способов: `'X'` (имя переменной), `('X', 1)` (компонента), `lambda point:
...`, `lambda s, t: ...`, число. Численные/связывающие рисуются по узлам,
аналитические/callable — по непрерывной линии (`samples` точек).

### Функции-обёртки

```python
plot_mesh(mesh, **kw)
plot_field(mesh, expr, **kw)
plot_slice(mesh, exprs, **kw)
plot_surface(mesh, expr, **kw)
plot_scheme_map(plan, **kw)          # plan — MeshPlan или mesh
scheme_legend(plan, **kw)
plot_unknown(mesh, name, component=0, **kw)
plot_residual(mesh, name, x_an, component=0, **kw)
```

### Связи

Читает `System` (переменные, `node()`, `scheme_for`, `plan`/`validate`) и
`CharacteristicMesh` (узлы, `classify`, `S/T`). Ничего не пишет.

---

## Ссылки

- Назад: [`blocks`](blocks.md).
- Обзор: [архитектура](../architecture.md).
- Путеводитель [`guide.md`](../guide.md) — как собрать систему через v2-API.
- Пример [`../../example/cascadoc_new_blocks.ipynb`](../../example/cascadoc_new_blocks.ipynb) — рабочий пример v2.
