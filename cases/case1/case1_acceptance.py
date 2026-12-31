"""Приёмка M8: прогон критериев §9 (RELEASE_v2) для case1 на API v2.

Проверяет на сетках ``m=20,40,80,160`` для ОБЕИХ моделей case1 — линейной (A) и
нелинейной (В) — и печатает таблицы:

  §9.1 порядок сходимости ``p∈[1.8,2.2]`` по ``x,y,z`` (номинал 2.00),
       сверка данных модели с эталоном ``math/numerics/case1_reference.py``
       (в т.ч. ЖИВОЙ пересчёт max|Δz| эталоном, ``REF_DZ_A`` — вторичная
       страховка от дрейфа констант);
  §9.2 невязка связки ``max_k|R(z_k)|≤1e-12`` на каждом слое;
  §9.3 smoke-тест (B=F=0) ``||e||∞≤1e-13`` и угловая согласованность
       ``N(T0)-x0(S1)=0``, ``z(T0)-y0(S0)=0`` (аналитика) + ЧИСЛЕННАЯ проверка
       угловых узлов РЕШЁННОЙ сетки на гранично-начальных данных;
  §9.4 независимость результата от порядка ``add_dynamics`` (порог ``1e-11``);
  §9.6 ``LinkingVariable.peek`` (непадающий доступ; ``at`` строгий).

Запуск::

    env/bin/python cases/case1/case1_acceptance.py
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import case1_v2
from case1_v2 import (MODELS, S0, S1, T0, T1, build, errors, solve,
                      coupling_residual, order_table)
from cascadoc_new import Point, LinkingVariable

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
# ВТОРИЧНАЯ (жёстко зашитая) страховка от дрейфа эталонных max|Δz| модели A
# (math/numerics/case1_reference.py, §5.6.5). Основная сверка — ЖИВАЯ
# (``live_reference_errors`` ниже), читающая эталон напрямую.
REF_DZ_A = {20: 9.369e-05, 40: 2.341e-05, 80: 5.852e-06}
MS = (20, 40, 80, 160)

# Имена сущностей моделей в эталоне ``case1_reference.py`` (A → ``A_*``,
# В → ``C_*``), используемые для живого пересчёта Ньютоном.
_REF_MODELS = {
    'A': dict(B=(0, 1, 1, 0), F1='A_F1', F2='A_F2', x0='A_x0', y0='A_y0',
              N='A_N', f='A_f', x='A_x', y='A_y', z='A_z'),
    'В': dict(B=(0, 1, 1, 0), F1='C_F1', F2='C_F2', x0='C_x0', y0='C_y0',
              N='C_N', f='C_f', x='C_x', y='C_y', z='C_z'),
}

_results = []


def check(name, ok, detail=''):
    _results.append((name, bool(ok)))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name} {detail}".rstrip())


def _load_reference():
    """Импортировать эталон ``math/numerics/case1_reference.py`` (переиспользование)."""
    path = os.path.join(_ROOT, 'math', 'numerics', 'case1_reference.py')
    spec = importlib.util.spec_from_file_location('case1_reference', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live_reference_errors(ref, model, ms=MS):
    """ЖИВОЙ пересчёт ``max|Δx|,max|Δy|,max|Δz|`` эталоном (Ньютон).

    Прогоняет ``ref.solve_coupled`` (через ``ref.run``) для модели ``model``
    на сетках ``ms`` и возвращает ``{m: (ex, ey, ez)}``. Так приёмка
    самозащищается от дрейфа эталона (аудит, слабое место #5), а не только
    сравнивается с зашитыми ``REF_DZ_A``.
    """
    spec = _REF_MODELS[model]
    md = dict(B=spec['B'],
              F1=getattr(ref, spec['F1']), F2=getattr(ref, spec['F2']),
              x0=getattr(ref, spec['x0']), y0=getattr(ref, spec['y0']),
              N=getattr(ref, spec['N']), f=getattr(ref, spec['f']))
    xt, yt, zt = (getattr(ref, spec[k]) for k in ('x', 'y', 'z'))
    out = {}
    for m in ms:
        _, mesh, _ = ref.run(m, md, method='newton')
        out[m] = ref._errors(mesh, xt, yt, zt)
    return out


def numerical_corner_defect(model, mesh):
    """ЧИСЛЕННАЯ проверка углов (§9.3, аудит слабое место #4).

    Берёт угловые узлы РЕШЁННОЙ сетки (``s∈{S0,S1}``, ``t∈{T0,T1}``) и
    проверяет, что их значения удовлетворяют данным задачи:

      * начальные данные ``t=T0``:  ``x(s,T0)=x0(s)``, ``y(s,T0)=y0(s)``;
      * левое ГУ ``s=S0``:          ``y(S0,t)=z(t)`` (числ. ``Z_numeric``);
      * правое ГУ ``s=S1``:         ``x(S1,t)=N(t)``.

    Возвращает ``(worst, details)``, где ``details[(s,t)]`` — локальный
    максимум отклонения в узле. Решатель здесь участвует, в отличие от
    аналитической угловой сверки по данным моделей.
    """
    d = MODELS[model]
    worst, details = 0.0, {}
    for node in mesh.nodes_center:
        s, t = node.point
        if s not in (S0, S1) or t not in (T0, T1):
            continue
        X = node['X']
        devs = []
        if t == T0:
            devs.append(abs(float(X[0]) - d['x0'](s)))
            devs.append(abs(float(X[1]) - d['y0'](s)))
        if s == S0 and node['Z_numeric'] is not None:
            devs.append(abs(float(X[1]) - float(node['Z_numeric'])))
        if s == S1:
            devs.append(abs(float(X[0]) - d['N'](t)))
        if devs:
            local = max(devs)
            details[(s, t)] = local
            worst = max(worst, local)
    return worst, details


# ---------------------------------------------------------------------------
# §9.1 — порядок + сверка с эталоном
# ---------------------------------------------------------------------------
def check_order(ref):
    print('\n§9.1  порядок сходимости p∈[1.8,2.2] (x,y,z) на m=20,40,80,160')
    # сверка модели A/В с эталоном в точках-образцах (переиспользование данных).
    pts = [(0.3, 0.4), (0.7, 0.2), (0.5, 0.9)]
    for s, t in pts:
        assert abs(MODELS['A']['x'](s, t) - ref.A_x(s, t)) < 1e-14
        assert abs(MODELS['A']['z'](t) - ref.A_z(t)) < 1e-14
        assert abs(MODELS['В']['x'](s, t) - ref.C_x(s, t)) < 1e-14
        assert abs(MODELS['В']['y'](s, t) - ref.C_y(s, t)) < 1e-14
        assert abs(MODELS['В']['z'](t) - ref.C_z(t)) < 1e-14
    check('данные моделей A/В совпадают с case1_reference.py', True)
    for model in ('A', 'В'):
        rows = order_table(model, ms=MS)
        ps = [p for r in rows[1:] for p in r['p']]
        check(f'{model}: порядок p∈[1.8,2.2] по всем m',
              all(1.8 <= p <= 2.2 for p in ps),
              f"p={[round(p, 3) for p in ps]}")
        check(f'{model}: все группы сошлись', all(r['conv'] for r in rows))
    # ЖИВАЯ сверка max|Δz| обеих моделей с эталоном (Ньютон) на всех сетках;
    # ``REF_DZ_A`` ниже остаётся вторичной страховкой от дрейфа констант.
    for model in ('A', 'В'):
        live = live_reference_errors(ref, model, ms=MS)
        for m in MS:
            ez = errors(model, *solve(model, m))[2]
            ref_ez = live[m][2]
            check(f'{model}: max|Δz|(m={m}) ≈ эталон (live)',
                  abs(ez - ref_ez) <= 0.05 * abs(ref_ez),
                  f'v2 {ez:.3e} vs ref {ref_ez:.3e}')
    # вторичная сверка с зашитыми константами (§5.6.5)
    rowsA = order_table('A', ms=(20, 40, 80), verbose=False)
    for r in rowsA:
        ref_z = REF_DZ_A[r['m']]
        check(f'A: max|Δz|(m={r["m"]}) ≈ REF_DZ_A (вторично)',
              abs(r['ez'] - ref_z) <= 0.05 * ref_z,
              f"got {r['ez']:.3e} vs {ref_z:.3e}")


# ---------------------------------------------------------------------------
# §9.2 — невязка связки
# ---------------------------------------------------------------------------
def check_residual():
    print('\n§9.2  невязка связки max_k|R(z_k)| ≤ 1e-12')
    for model in ('A', 'В'):
        worst = 0.0
        for m in MS:
            sys, mesh = solve(model, m)
            r = coupling_residual(model, sys, mesh)
            worst = max(worst, r)
        check(f'{model}: max_k|R(z_k)| ≤ 1e-12 (все m)', worst <= 1e-12,
              f'max={worst:.2e}')
    # Примечание (§9.2): верхние границы по сеткам по аудиту —
    # A ≈5.4e-16, В ≈3.3e-16 (обе ≪ порога 1e-12).
    print('  примечание: по аудиту max|R| ≈ 5.4e-16 (A) / 3.3e-16 (В)')


# ---------------------------------------------------------------------------
# §9.3 — smoke (B=F=0) и угловая согласованность
# ---------------------------------------------------------------------------
def _build_smoke(m):
    """Линейный smoke (B=F=0): x=s+t, y=t−s, z=t, f=w−z+1."""
    from cascadoc_new import System, CharacteristicMesh
    from cascadoc_new.blocks import HypDiff, ODE
    from cascadoc_new.schemes import DefaultScheme
    from cascadoc_new.expr import Apply
    sys = System(S=(S0, S1), T=(T0, T1))
    z0 = sys.const
    B11 = z0('B11', 0.0); B12 = z0('B12', 0.0)
    B21 = z0('B21', 0.0); B22 = z0('B22', 0.0)
    F1 = z0('F1', 0.0); F2 = z0('F2', 0.0)
    N = sys.analytic('N', lambda p: 1.0 + p[1])
    X = sys.numeric('X', dim=2)
    z = sys.linking('z')
    (HypDiff(X, [[-1.0, 0], [0, 1.0]], sys)
        .right_side([B11 * X[0] + B12 * X[1] + F1, B21 * X[0] + B22 * X[1] + F2])
        .initial([lambda s: s, lambda s: -s])
        .boundary(s=0, value=z).boundary(s=1, value=N).add_to(sys))
    (ODE(z, sys)
        .right_side(Apply(lambda t, zz, w: w - zz + 1.0,
                          [sys.time(), z, X.at(S0)[0]]))
        .initial(0.0).add_to(sys))
    sys.use(DefaultScheme())
    return sys, CharacteristicMesh(sys, m=m)


def check_smoke():
    print('\n§9.3  smoke (B=F=0) ||e||∞ ≤ 1e-13 и углы (машинная точность)')
    worst = 0.0
    for m in (20, 40, 80):
        sys, mesh = _build_smoke(m)
        sys.solve(mesh)
        e = 0.0
        for node in mesh.nodes_center:
            s, t = node.point
            xn, yn = node['X']
            e = max(e, abs(xn - (s + t)), abs(yn - (t - s)))
            if s == S0 and node['Z_numeric'] is not None:
                e = max(e, abs(float(node['Z_numeric']) - t))
        worst = max(worst, e)
    check('smoke ||e||∞ ≤ 1e-13', worst <= 1e-13, f'max={worst:.3e}')
    for model in ('A', 'В'):
        d = MODELS[model]
        a1 = d['N'](T0) - d['x0'](S1)
        a2 = d['z'](T0) - d['y0'](S0)
        check(f'{model}: N(T0)-x0(S1)=0 и z(T0)-y0(S0)=0',
              abs(a1) <= 1e-15 and abs(a2) <= 1e-15, f'{a1:.1e}, {a2:.1e}')


def check_numerical_corners():
    """§9.3 — численные углы РЕШЁННОЙ сетки (аудит слабое место #4)."""
    print('\n§9.3  численная проверка углов решённой сетки (машинная точность)')
    worst = 0.0
    for model in ('A', 'В'):
        local = 0.0
        for m in MS:
            sys, mesh = solve(model, m)
            w, _ = numerical_corner_defect(model, mesh)
            local = max(local, w)
        worst = max(worst, local)
        check(f'{model}: угловые узлы == гранично-начальным данным',
              local <= 1e-13, f'max={local:.3e}')
    check('численные углы ≤1e-13 (обе модели)', worst <= 1e-13,
          f'max={worst:.3e}')


# ---------------------------------------------------------------------------
# §9.4 — независимость от порядка add_dynamics
# ---------------------------------------------------------------------------
def _build_ordered(model, m, order):
    from cascadoc_new import System, CharacteristicMesh
    from cascadoc_new.blocks import HypDiff, ODE
    from cascadoc_new.schemes import DefaultScheme
    from cascadoc_new.expr import Apply
    d = MODELS[model]
    b11, b12, b21, b22 = d['B']
    sys = System(S=(S0, S1), T=(T0, T1))
    B11 = sys.const('B11', b11); B12 = sys.const('B12', b12)
    B21 = sys.const('B21', b21); B22 = sys.const('B22', b22)
    F1 = sys.analytic('F1', lambda p: d['F1'](p[0], p[1]))
    F2 = sys.analytic('F2', lambda p: d['F2'](p[0], p[1]))
    N = sys.analytic('N', lambda p: d['N'](p[1]))
    X = sys.numeric('X', dim=2)
    z = sys.linking('z')
    pde = (HypDiff(X, [[-1.0, 0], [0, 1.0]], sys)
           .right_side([B11 * X[0] + B12 * X[1] + F1,
                        B21 * X[0] + B22 * X[1] + F2])
           .initial([d['x0'], d['y0']])
           .boundary(s=0, value=z).boundary(s=1, value=N))
    ode = (ODE(z, sys)
           .right_side(Apply(d['f'], [sys.time(), z, X.at(S0)[0]]))
           .initial(d['y0'](S0)))
    for b in ([pde, ode] if order == 'pde_first' else [ode, pde]):
        b.add_to(sys)
    sys.use(DefaultScheme())
    return sys, CharacteristicMesh(sys, m=m)


def _z_layer(sys, mesh):
    return {(round(n.point[0], 12), round(n.point[1], 12)): float(n['Z_numeric'])
            for n in mesh.nodes_center
            if n.point[0] == S0 and n['Z_numeric'] is not None}


def check_order_independence():
    print('\n§9.4  независимость от порядка add_dynamics (порог max|Δz|≤1e-11)')
    for model in ('A', 'В'):
        s1, m1 = _build_ordered(model, 40, 'pde_first'); s1.solve(m1)
        s2, m2 = _build_ordered(model, 40, 'ode_first'); s2.solve(m2)
        z1, z2 = _z_layer(s1, m1), _z_layer(s2, m2)
        dmax = max((abs(z1[k] - z2[k]) for k in set(z1) & set(z2)), default=0.0)
        check(f'{model}: результат не зависит от порядка (max|Δz|≤1e-11)',
              set(z1) == set(z2) and dmax <= 1e-11, f'max|Δz|={dmax:.2e}')


# ---------------------------------------------------------------------------
# §9.6 — peek
# ---------------------------------------------------------------------------
def check_peek():
    print('\n§9.6  LinkingVariable.peek (непадающий) vs at (строгий)')
    sys, mesh = build('A', 20)
    link = sys.variables['z']
    check('z — LinkingVariable', isinstance(link, LinkingVariable))
    p = Point(S0, 0.5)
    before = link.peek(p)
    raised = False
    try:
        link.at(p)
    except RuntimeError:
        raised = True
    check('до решения peek→None, at→RuntimeError', before is None and raised,
          f'peek={before}, at raised={raised}')
    sys.solve(mesh)
    after = link.peek(p)
    check('после решения peek возвращает значение',
          after is not None and np.isfinite(float(np.asarray(after).ravel()[0])),
          f'peek={after}')


# ---------------------------------------------------------------------------
def main():
    print('=' * 72)
    print('ПРИЁМКА M8 — критерии §9 (case1 на v2)')
    print('=' * 72)
    ref = _load_reference()
    check_order(ref)
    check_residual()
    check_smoke()
    check_numerical_corners()
    check_order_independence()
    check_peek()
    failed = [n for n, ok in _results if not ok]
    print('\n' + '=' * 72)
    print(f'ИТОГО: {len(_results) - len(failed)}/{len(_results)} проверок пройдено')
    if failed:
        for n in failed:
            print(f'  FAIL: {n}')
        print('ПРИЁМКА НЕ ПРОЙДЕНА')
        return 1
    print('ПРИЁМКА ПРОЙДЕНА (§9.1–§9.4, §9.6)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
