"""Визуализация.

АРХИТЕКТУРНАЯ ЗАМЕТКА: кейс ``cases/case1`` (роль: архитектор).
Примечание: после смены постановки (ОДУ читает ``x(s0,t)``, связка на слое)
отрисовка НЕ меняется — рисовать по-прежнему ``X`` и ``Z_numeric``; замечание
ниже актуально. См. план ``.kilo/plans/1794223868393-case1-architecture.md``.

Требование кейса «отрисовать любую неизвестную и её срез (например
``x(s, t1)``)» закрывается штатно:
  * поле неизвестной: ``Plotter.plot_field('X', component=0)``;
  * срез по ``t``: ``Plotter.plot_slice([('X', 0)], t=mesh.T1)`` — ближайший
    уровень ``t`` (``plotter.py:134-141``), точки берутся по узлам сетки,
    сортируются по ``s`` (``plotter.py:270-286``);
  * срез по ``s``: ``Plotter.plot_slice(('X', 0), s=mesh.S0)``;
  * ``z(t)`` на границе: рисовать как ``plot_slice(('Z_numeric', 0), s=mesh.S0)``;
  * на том же графике удобно накладывать аналитический эталон (callable
    ``lambda s, t: ...`` рисуется непрерывной линией, ``plotter.py:287-291``).
Проверено: ``plot_slice([('X', 0), (lambda s,t: x_an(s,t))], t=mesh.T1)``
работает.

--- ПРОБЕЛ (viz) -----------------------------------------------------------

П1. ``_make_getter`` (``plotter.py:90-126``) считает «численной» ТОЛЬКО
    ``NumericVariable`` (``plotter.py:101``). ``LinkingVariable`` (ex-
    ``DeferredVariable``) попадает в ветку «аналитика»: в ``plot_slice``/
    ``plot_field`` значение досчитывается в НЕПРЕРЫВНЫХ точках
    (``plotter.py:287-291``), где ``Z_numeric`` пуст, и ``LinkingVariable.at``
    бросает ``RuntimeError`` (``core/variable.py``, ``at``).
    Проверено: ``plot_slice('Z', s=mesh.S0)`` падает, а
    ``plot_slice(('Z_numeric', 0), s=mesh.S0)`` работает.

    МИНИМАЛЬНОЕ ИЗМЕНЕНИЕ: в ``Plotter._make_getter`` трактовать
    ``LinkingVariable`` как численную (``is_numeric = isinstance(var,
    (NumericVariable, LinkingVariable))``), чтобы рисование шло по узлам
    сетки, где значение уже посчитано. До внесения — документировать правило
    «рисовать источник (``Z_numeric``), а не связывающую ссылку (``Z``)».

П2. ``plot_field`` отложенной/граничной величины покажет только столбец
    ``s = s0`` (у ``Z_numeric`` значения лишь на границе); для ``nan`` вне
    столбца ``plot_field`` уже отфильтровывает их (``plotter.py:217-218``).

============================================================================
M7 — ВАЛИДАЦИОННАЯ ВИЗУАЛИЗАЦИЯ (ДИЗАЙН; РЕАЛИЗАЦИИ ЗДЕСЬ НЕТ)
============================================================================
Источник истины: ``RELEASE_v2.md`` §7.1 (цветовая карта схем), §7.2 (закрытие
P13: отрисовка ``LinkingVariable``), §7.3 (``plot_unknown``/``plot_residual``,
норма ``||·||∞`` §5.6.5). Вход — ``MeshPlan`` из M6 (``schemes/plan.py``;
контракт — ``system/__init__.py`` §2 и ниже §8). Всё добавляется в
``viz/plotter.py`` + экспорт в этом файле. ИНВАРИАНТ M7: viz только ЧИТАЕТ
``System``/``CharacteristicMesh``/``MeshPlan`` и НИЧЕГО не пишет (ни в
переменные, ни в схемы, ни в сетку).

--- 1. Сигнатуры (зафиксированы §7.1/§7.3) --------------------------------

Методы ``Plotter`` (стиль — как у существующих методов, ``ax=None`` → создать)::

    Plotter.plot_scheme_map(self, plan, ax=None, show_categories=True,
                            marker_by_category=True, labels=True) -> Axes
    Plotter.scheme_legend(self, plan) -> Axes
    Plotter.plot_unknown(self, name, component=0, **kw) -> Axes
    Plotter.plot_residual(self, name, x_an, component=0, **kw) -> Axes
        # распознаваемые kw: ax, return_value=False, cmap, levels,
        # region='all', colorbar, title, grid, figsize (+ прочее в tripcolor)

Функции-обёртки уровня модуля (согласованы с ``plot_field(mesh, ...)``)::

    plot_scheme_map(plan, **kw) -> Axes        # plan ИЛИ mesh (fallback §7)
    scheme_legend(plan, **kw) -> Axes
    plot_unknown(mesh, name, component=0, **kw) -> Axes
    plot_residual(mesh, name, x_an, component=0, **kw) -> Axes

Экспорт: добавить эти 4 имени в ``from .plotter import ...`` и в ``__all__``
(сейчас там ``Plotter, plot_mesh, plot_field, plot_slice, plot_surface``).

--- 2. ``plot_scheme_map``: узлы, цвет, маркеры, подписи -------------------

2.1. Обход узлов. ``nodes = list(plan.nodes)`` (M6: ``mesh.all_nodes()`` —
дедуп по ``Point``). Fallback (передан ``CharacteristicMesh`` без
``node_color``): ``nodes = self._all_nodes()`` — объединение групп
``center/start_l/start_r/final_l/final_r`` с дедупом по нормированной
координате (как ``plotter.py:79-88``). Оба пути дают уникальные узлы.

2.2. Источник цвета — ДАННЫЕ ``plan.node_color(node) -> NodeColor`` (не
пересчитывать покрытие в viz):
  * ``'grey'`` (``COLOR_MISSING``) → серый «схема не задана»;
  * ``'red'`` (``COLOR_CONFLICT``) → красный «конфликт схем»;
  * int ``k`` из ``CLASS_COLOR`` (1..7 — класс узла) → ``_CLASS_PALETTE[k]``.
``_CLASS_PALETTE`` — новый модульный ``dict`` в ``plotter.py``: 7 устойчивых
цветов (первые 7 из ``tab10``) для значений 1..7 из ``CLASS_COLOR``. Роль
``plan.node_scheme(node)``/``NodeColor.scheme`` — ПОДПИСЬ (``scheme.name``),
не цвет. Так выполняется требование §7.1 «разные классы узлов — разными
цветами, каждый подписан схемой»: цвет кодирует класс узла (``CLASS_COLOR``),
подпись — имя схемы; в типовом случае «класс ↔ схема» — биекция, поэтому цвет
одновременно различает и схемы.

2.3. Маркеры. ``marker_by_category=True`` → маркер по
``NodeColor.node_class`` (``_CLASS_MARKER[NodeClass]``: center ``'o'``,
start_l ``'^'``, start_r ``'v'``, final_l ``'<'``, final_r ``'>'``,
boundary_left ``'s'``, boundary_right ``'D'``); ``node_class is None`` →
``'x'``. ``False`` → единый ``'o'``. ``_CLASS_MARKER`` — модульная константа.

2.4. Отрисовка. Узлы группируются по паре ``(color, marker)``; на каждую
группу — один ``ax.scatter(s, t, c=color, marker=marker, ...)`` (эффективно,
даёт чистую легенду). ``labels=True``: ``ax.annotate`` в точке узла —
``scheme.name`` для ``ok``, ``'не задана'`` для ``missing``, ``'конфликт'``
для ``conflict`` (мелкий шрифт). В углу осей — текстовый отчёт диагностики:
``ok``, ``missing=N``, ``conflicts=M`` (из ``plan.ok`` + ``plan.diagnostics``;
если ``diagnostics`` нет — подсчёт по ``plan.node_color``). При
``show_categories=True`` в легенду дополнительно добавляется по записи на
класс (маркер + имя класса). Возврат — тот же ``ax``; ``set_xlabel('s')``,
``set_ylabel('t')``, ``set_aspect('equal')``.

--- 3. ``scheme_legend(plan) -> Axes`` ------------------------------------

Отдельные оси (``fig, ax = plt.subplots()``; сама ось выключена). Собирает:
  * по одной записи на КАЖДОЕ различающееся ``scheme.name`` среди узлов со
    ``status=='ok'`` → ``Patch`` цвета репрезентативного класса схемы;
  * фиксированные записи: серый «схема не задана», красный «конфликт схем»;
  * маркерные записи классов (``_CLASS_MARKER``) — чтобы «граница/центр
    различимы также маркером/кантом» (§7.1).
Читает только ``plan.{nodes,node_scheme,node_color,node_class}``. Возвращает
``ax`` с ``ax.legend(...)``.

--- 4. Закрытие P13: ``Plotter._make_getter`` ----------------------------

Дефект (П1): ``is_numeric = isinstance(var, NumericVariable)``
(``plotter.py:101``); ``LinkingVariable`` уходит в ветку «аналитика», где
``plot_slice``/``plot_field`` досчитывают значение в НЕПРЕРЫВНЫХ точках
(``plotter.py:287-291``) и ``LinkingVariable.at`` бросает ``RuntimeError``.

Изменение (минимальное; пути callable/const/AnalyticVariable НЕ трогаем):
  * импорт: ``from ..core.variable import NumericVariable, LinkingVariable``;
  * в ветке ``name is not None``:
    ``is_numeric = isinstance(var, (NumericVariable, LinkingVariable))``;
  * ``get(node)``: для связывающей — НЕ ``node[name]`` (там строгий ``at``),
    а непадающий ``var.peek(node.point)``; ``None`` ⇒ ``np.nan``. Для
    численной — как раньше ``node[name]`` (``NumericVariable.at`` возвращает
    ``None`` ⇒ ``np.nan``). Нормализация формы/компоненты (``arr.ndim==0``,
    ``size==1``, ``arr[comp]``) — общая для обоих;
  * ``label``/``dim`` — как раньше.

Следствие: ``is_numeric=True`` ⇒ ``plot_slice``/``plot_field``/``plot_surface``
рисуют связывающую ПО УЗЛАМ сетки (значение источника уже посчитано на этих
узлах), ``NaN`` — где недоступно/до расчёта; ``plot_field``/``plot_surface``
отфильтровывают non-finite (``plotter.py:217-218``/``:317-318``), ``plot_slice``
оставляет разрывы. Callable/const/``AnalyticVariable`` не меняются (у них
``is_numeric=False``). Закрывает П1 выше и §7.2.

--- 5. ``plot_unknown`` --------------------------------------------------

``plot_unknown(name, component=0, **kw)`` — тонкая обёртка над ``plot_field``:
``return self.plot_field(name, component=component, **kw)`` (по умолчанию
``region='all'``, заголовок = label). Смысл — поле неизвестной (в т.ч.
связывающей ``z`` после §4) по узлам. Невязку НЕ считает.

--- 6. ``plot_residual(name, x_an, component=0, **kw)`` -------------------

6.1. Семантика (§7.3; ``||·||∞`` §5.6.5). По всем ``nodes`` (§2.1) считаются
``num(n)`` — значение ``name[component]`` по узлам (``NaN``, если нет) — и
``an(n)`` — эталон. ``err(n)=|num(n)−an(n)|``; берутся только пары с
конечными ``num`` и ``an``. ``residual = max_n err(n)`` (∞-норма). Если
конечных пар нет — ``residual = NaN`` и один ``RuntimeWarning`` (НЕ падать).

6.2. Разрешение ``x_an`` (``_reference_getter(x_an, component)``):
  * callable: ``>=2`` позиционных параметра → ``fn(s,t)``, иначе ``fn(point)``;
    результат приводится к ``np.asarray(...)``; массив ⇒ взять ``[component]``;
  * ``int/float`` → константа;
  * ``str`` / ``Variable`` / ``Expr`` → ``eval_expr(as_expr(x_an), self.sys,
    node.point, safe=True)`` (``safe=True`` ⇒ ``LinkingVariable`` читается
    через ``peek``; ``None`` ⇒ ``NaN``); массив ⇒ ``[component]``.
``num`` берётся тем же ``_make_getter((name, component))`` (после §4
связывающая тоже работает).

6.3. Отрисовка/возврат. Строится точечное поле ошибки ``err`` по узлам
(``tripcolor``/``tricontourf``, ``region='all'``, colorbar); заголовок
``f"{label} − x_an : max|Δ| = {residual:.3e}"``. Значение СЮРФАСИТСЯ ДВУМЯ
способами: (а) всегда ``ax.residual = residual`` (+ ``ax.metrics =
{'residual','component','n_nodes'}``); (б) kw ``return_value``: ``False``
(дефолт) → вернуть ``Axes``; ``True`` → вернуть ``(Axes, residual)``. Так
сохранён единый стиль обёрток (``-> Axes``) и значение доступно критериям §9
(``≤1e-12``) без второго прохода.

--- 7. Fallback: ``plan`` ИЛИ ``mesh`` ------------------------------------

Фиксированная сигнатура §7.1 принимает ``plan``. Допускается и ``mesh``
(тогда ``plot_scheme_map``/``scheme_legend`` работают без M6). План-подобность
определяется duck-typing: есть ``node_color`` + ``nodes`` + ``mesh``. Иначе:
  * предпочтительно ``plan = self.sys.plan(mesh)`` (M6);
  * иначе ``diag = self.sys.validate(mesh)`` и лёгкий адаптер с
    ``.mesh/.nodes/.node_color/.node_scheme/.node_class/.ok`` поверх ``diag``.
В обоих случаях геометрия берётся из ``node.point`` (``plan.mesh``), а НЕ из
``self.mesh``. Первый параметр метода назван ``plan``; при передаче
``CharacteristicMesh`` срабатывает fallback выше.

--- 8. Контракт интеграции (M6 → M7 → M8) ---------------------------------

M7 читает ровно: ``plan.mesh``, ``plan.nodes``, ``plan.node_color(node)``,
``plan.node_scheme(node)``, ``plan.node_class(node)``, ``plan.coverage(node)``,
``plan.categories()``, ``plan.ok`` (+ ``plan.diagnostics`` для текста). Пишет —
НИЧЕГО. ``node`` принимается как ``Node`` ИЛИ ``Point`` (M6). M8
(``cases/case1``) вызывает ровно §6.3/§6.4.8::

    viz = Plotter(sys, mesh)
    viz.plot_scheme_map(plan); viz.scheme_legend(plan)
    ...
    viz.plot_unknown('X', component=0)
    viz.plot_residual('X', x_an)          # x_an определяет M8

``x_an`` может быть callable/Expr/именем переменной — все формы поддержаны
§6.2; M7 реализации НЕ содержит (только этот дизайн).
"""
from .plotter import (Plotter, plot_mesh, plot_field, plot_slice, plot_surface,
                      plot_scheme_map, scheme_legend, plot_unknown, plot_residual)

__all__ = ['Plotter', 'plot_mesh', 'plot_field', 'plot_slice', 'plot_surface',
           'plot_scheme_map', 'scheme_legend', 'plot_unknown', 'plot_residual']
