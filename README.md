# cascad_oc

Решение каскадных систем ДУЧП + ОДУ для задач оптимального управления.

Библиотека **`cascadoc_new`** реализует архитектуру **v2**: пользователь
описывает задачу коротким кодом на Python прямо в Jupyter (отдельного языка
описания нет) — объявляет переменные, создаёт блоки `HypDiff`/`ODE`, выбирает
**схемы вычислений**, проверяет сетку и запускает решение.

* Обзор архитектуры и API — [`src/cascadoc_new/README.md`](src/cascadoc_new/README.md).
* Документация (путеводитель, детальные разделы) — [`docs/index.md`](docs/index.md).
* План релиза и математическая спецификация — [`RELEASE_v2.md`](RELEASE_v2.md).
* Полный рабочий сценарий на модели `case1` —
  [`cases/case1/case1_v2.py`](cases/case1/case1_v2.py).
* Интерактивная демонстрация v2 —
  [`example/cascadoc_new_blocks.ipynb`](example/cascadoc_new_blocks.ipynb).

---

## Рабочий процесс (6 шагов)

1. перечислить нужные буквы — `sys.numeric/analytic/const/linking`;
2. записать уравнения и создать блоки — `HypDiff(X, C, sys).right_side([...])`,
   `ODE(z, sys)`, `sys.add_dynamics(...)`; границы/НУ — `.initial/.boundary`;
3. выбрать/реализовать схему — `sys.use(...)`, `DefaultScheme` по умолчанию;
4. проверить сетку — `sys.plan(mesh)`/`sys.validate(mesh)`,
   `viz.plot_scheme_map(plan)` + `scheme_legend`;
5. запустить решение — `sys.solve(mesh)`;
6. построить неизвестную и невязку — `viz.plot_unknown`, `viz.plot_residual`.

```python
import numpy as np
from cascadoc_new import System, CharacteristicMesh, Plotter
from cascadoc_new.blocks import HypDiff, ODE
from cascadoc_new.schemes import DefaultScheme
from cascadoc_new.expr import Apply

sys = System(S=(0, 1), T=(0, 1))
B11 = sys.const('B11', 0.0); B12 = sys.const('B12', 1.0)
B21 = sys.const('B21', 1.0); B22 = sys.const('B22', 0.0)
F1  = sys.analytic('F1', lambda p: 0.0); F2 = sys.analytic('F2', lambda p: 0.0)
N   = sys.analytic('N',  lambda p: 2 * np.exp(-p[1]))
X   = sys.numeric('X', dim=2)
z   = sys.linking('z')

(HypDiff(X, [[-1, 0], [0, 1]], sys)
    .right_side([B11 * X[0] + B12 * X[1] + F1, B21 * X[0] + B22 * X[1] + F2])
    .initial([lambda s: 1 + s, lambda s: 1 + s])
    .boundary(s=0, value=z)
    .boundary(s=1, value=N)
    .add_to(sys))
ODE(z, sys).right_side(Apply(lambda t, z, w: w - z, [sys.time(), z, X.at(0.0)[0]])) \
           .initial(1.0).add_to(sys)

sys.use(DefaultScheme())
mesh = CharacteristicMesh(sys, m=40)
plan = sys.plan(mesh); assert sys.validate(mesh).ok
sys.solve(mesh)
Plotter(sys, mesh).plot_unknown('X', component=0)
```

---

## Что изменилось относительно v1

Реализованы ранее отложенные механизмы (см. [`RELEASE_v2.md`](RELEASE_v2.md)
§1.2, §10.1):

* **Три вида переменных** (вычисляемые/численные/**связывающие**): явный
  `LinkingVariable` (ex-`DeferredVariable`) с непадающим `peek`.
* **`Point` без `.s/.t`**, **единый `Node(Point)`** (двойной конструктор
  удалён).
* **Подсистема схем** `schemes/`: `Scheme` (ABC) + `DefaultScheme` (трапеции) +
  семейства `ExplicitEuler`/`ImplicitEuler`/`RK2`/`RK4`.
* **Циклы разрешаются**: SCC + послойная итерация связанных групп (нет
  «молчаливого неверного порядка»).
* **Python-first API**: `sys.numeric/analytic/const/linking`,
  `HypDiff`/`ODE`, `sys.add_dynamics`, symbolic-lite `expr`.
* **Диагностика сетки**: цветовая карта схем (`plot_scheme_map`) + легенда.

Прежняя постановка «функция неизвестна заранее и разрешается через ОДУ»
реализована через `LinkingVariable` + `ODE`-связку (итеративное согласование
на слое). Legacy-путь v1 (`build_hyp_blocks`/`build_hyp_system` и блоки
`HypBlock`/`ODEBlock`/…) сохранён как shim/эталон.

---

## Тесты

```bash
cd tests
../env/bin/python -m unittest test_schemes test_m4_iteration test_m5_expr \
    test_m5_hypdiff_ode test_deferred_boundary test_m6_api \
    test_m6b_families test_m7_viz test_m8_acceptance
```
