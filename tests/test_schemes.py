"""M2: схемы как first-class + ДОКАЗАТЕЛЬСТВО сохранения чисел v1 (§9/§12.2).

Ключевой тест: ``DefaultScheme.step`` — точный маршрутизатор к legacy-коду
(``TrapezoidalSolver.center_solve/left_solve/right_solve`` и
``boundary_ode_step``/``boundary_plain_step``). Проверяется ПОБИТОВОЕ равенство
(``np.array_equal``) результатов схемного шага и прямого вызова.

Дополнительно: минимальный реестр ``SchemeSet``, точки интеграции
``System.use/scheme_for``, ``Block.scheme/get_scheme``, ``DynamicBlock``.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest

import numpy as np

from cascadoc_new import (
    System, CharacteristicMesh, Point, NodeClass,
    HypBlock, PlainBoundaryBlock,
)
from cascadoc_new.solvers.solver import TrapezoidalSolver
from cascadoc_new.blocks.boundary import boundary_ode_step, boundary_plain_step
from cascadoc_new.schemes import Scheme, SchemeContext, SchemeSet, DefaultScheme
from cascadoc_new.schemes import Neighbours, Diagnostics, NodeColor
from cascadoc_new.schemes import (ExplicitEuler, ImplicitEuler, RK2, RK4,
                                  bl, br, init, fin, mid, boundary)
from cascadoc_new.system import Block, DynamicBlock


# ---------------------------------------------------------------------------
# Кейс (аналитические коэффициенты; значения не важны — важна побитовость)
# ---------------------------------------------------------------------------
C1, C2 = 1.0, 1.0
S0, S1 = 0.0, 1.0
T0, T1 = 0.0, 0.5

x_an = lambda s, t: np.exp(s + C1 * t)
y_an = lambda s, t: np.exp(-s + C2 * t)


def _build_solved(m: int = 40):
    """Собрать систему (hyp + plain-границы), решить и вернуть ``(sys, mesh)``.

    Ненулевые ``B``/``F`` — репрезентативный стенсил (не тривиальный центр).
    """
    sys = System()
    for name, val in (('C1', C1), ('C2', C2), ('S0', S0), ('S1', S1),
                      ('T0', T0), ('T1', T1)):
        sys.var_analytic(name, val)
    sys.var_analytic('B11', lambda p: 0.3)
    sys.var_analytic('B12', lambda p: 0.7)
    sys.var_analytic('B21', lambda p: -0.4)
    sys.var_analytic('B22', lambda p: 0.2)
    sys.var_analytic('F1', lambda p: 1.0 + p[0] - 0.5 * p[1])
    sys.var_analytic('F2', lambda p: -0.3 + p[1] * p[0])
    # G-коэффициенты — для сверки граничной ODE-ветви (в solve не используются).
    sys.var_analytic('G11', lambda p: C1)
    sys.var_analytic('G12', lambda p: 0.0)
    sys.var_analytic('G21', lambda p: 0.0)
    sys.var_analytic('G22', lambda p: C2)
    sys.var_analytic('x0', lambda p: x_an(p[0], T0))
    sys.var_analytic('y0', lambda p: y_an(p[0], T0))
    sys.var_numeric('X', dim=2)

    mesh = CharacteristicMesh(sys, m=m)
    sys.add_block(HypBlock('hyp', sys, mesh))
    # Левая граница: y(s0,t) задано значением (plain), x — по характеристике.
    sys.add_block(PlainBoundaryBlock(
        'left', sys, mesh, 'left', lambda t: y_an(S0, t)))
    # Правая граница: x(s1,t) задано значением, y — по характеристике.
    sys.add_block(PlainBoundaryBlock(
        'right', sys, mesh, 'right', lambda t: x_an(S1, t)))
    sys.solve()
    return sys, mesh


class TestDefaultSchemeBitEqual(unittest.TestCase):
    """DefaultScheme.step побитово равен прямым вызовам v1 (не дрейфует)."""

    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _build_solved()
        cls.solver = TrapezoidalSolver(cls.sys)

    def _scheme(self):
        s = DefaultScheme()
        s.bind(self.sys, self.solver)
        return s

    # --------------------------------------------------- center_solve (зеркало)
    def test_center_delegates_bit_equal(self):
        scheme = self._scheme()
        mesh = self.mesh
        checked = 0
        for (i, j) in mesh.order_center:
            node = mesh.center[(i, j)]
            s, t = node.point
            if s == S0 or s == S1 or t == T0 or t == T1:
                continue
            left = mesh.get_center_node_left(i, j)
            right = mesh.get_center_node_right(i, j)
            ctx = SchemeContext(
                system=self.sys, node=node, point=node.point,
                neighbours=Neighbours(left=left, right=right),
                mesh=mesh, kind='center')
            got = scheme.step(ctx)
            ref = self.solver.center_solve(
                node.point, left.point, right.point, left['X'], right['X'])
            self.assertTrue(np.array_equal(got, ref),
                            f"center: step != center_solve @ {tuple(node.point)}")
            self.assertTrue(np.array_equal(got, node['X']),
                            f"center: step != stored X @ {tuple(node.point)}")
            checked += 1
        self.assertGreater(checked, 0, "не проверено ни одного центрального узла")

    # ------------------------------------------- left_solve / right_solve (зеркало)
    def test_left_right_delegate_bit_equal(self):
        scheme = self._scheme()
        mesh = self.mesh
        n_left = n_right = 0
        for (i, j) in mesh.order_center:
            node = mesh.center[(i, j)]
            s, t = node.point
            if s not in (S0, S1) or t == T0 or t == T1:
                continue
            if s == S0:
                left = mesh.get_s0_node_left(i, j)
                right = mesh.get_center_node_right(i, j)
                ref = self.solver.left_solve(
                    node.point, left.point, right.point, left['X'], right['X'])
                n_left += 1
            else:
                left = mesh.get_center_node_left(i, j)
                right = mesh.get_s1_node_right(i, j)
                ref = self.solver.right_solve(
                    node.point, left.point, right.point, left['X'], right['X'])
                n_right += 1
            ctx = SchemeContext(
                system=self.sys, node=node, point=node.point,
                neighbours=Neighbours(left=left, right=right),
                mesh=mesh, kind='center')
            got = scheme.step(ctx)
            self.assertTrue(np.array_equal(got, ref),
                            f"boundary-mirror: step != *_solve @ {tuple(node.point)}")
        self.assertGreater(n_left + n_right, 0)

    # ------------------------------------------------------------ boundary plain
    def test_boundary_plain_delegates_bit_equal(self):
        scheme = self._scheme()
        mesh = self.mesh
        checked = 0
        for (i, j) in mesh.order_center:
            node = mesh.center[(i, j)]
            s, t = node.point
            if s not in (S0, S1) or t == T0 or t == T1:
                continue
            if s == S0:
                char = mesh.get_center_node_right(i, j)
                side, value = 'left', y_an(S0, t)
            else:
                char = mesh.get_center_node_left(i, j)
                side, value = 'right', x_an(S1, t)
            ctx = SchemeContext(
                system=self.sys, node=node, point=node.point,
                neighbours=Neighbours(char=char),
                mesh=mesh, kind='boundary', side=side, value=value)
            got = scheme.step(ctx)
            ref = boundary_plain_step(
                self.sys, node.point, char.point, char['X'], value, side)
            self.assertTrue(np.array_equal(got, ref),
                            f"plain: step != boundary_plain_step @ {tuple(node.point)}")
            self.assertTrue(np.array_equal(got, node['X']))
            checked += 1
        self.assertGreater(checked, 0)

    # -------------------------------------------------------------- boundary ode
    def test_boundary_ode_delegates_bit_equal(self):
        scheme = self._scheme()
        mesh = self.mesh
        checked = 0
        for (i, j) in mesh.order_center:
            node = mesh.center[(i, j)]
            s, t = node.point
            if s not in (S0, S1) or t == T0 or t == T1:
                continue
            if s == S0:
                prev = mesh.get_s0_node_left(i, j)
                char = mesh.get_center_node_right(i, j)
                side = 'left'
            else:
                prev = mesh.get_s1_node_right(i, j)
                char = mesh.get_center_node_left(i, j)
                side = 'right'
            ctx = SchemeContext(
                system=self.sys, node=node, point=node.point,
                neighbours=Neighbours(prev=prev, char=char),
                mesh=mesh, kind='boundary', side=side)
            got = scheme.step(ctx)
            ref = boundary_ode_step(
                self.sys, node.point,
                prev.point, prev['X'], char.point, char['X'], side)
            self.assertTrue(np.array_equal(got, ref),
                            f"ode: step != boundary_ode_step @ {tuple(node.point)}")
            checked += 1
        self.assertGreater(checked, 0)


class TestSchemeContract(unittest.TestCase):
    """Контракт ``Scheme``: атрибуты, заглушки, ABC."""

    def test_attributes(self):
        s = DefaultScheme()
        self.assertEqual(s.id, 'trapezoid')
        self.assertEqual(s.family, 'trapezoid')
        self.assertEqual(s.order, 2)
        self.assertTrue(s.stable)
        self.assertEqual(s.priority, 0)
        self.assertTrue(s.applies(None, None))  # catch-all в M2

    def test_abstract(self):
        with self.assertRaises(TypeError):
            Scheme()  # cannot instantiate abstract class

    def test_stub_methods(self):
        s = DefaultScheme()
        sys = System()
        sys.var_numeric('X', dim=2)
        node = sys.node(__import__('cascadoc_new').Point(0.1, 0.2))
        ctx = SchemeContext(system=sys, node=node)
        self.assertEqual(s.residual(ctx), 0.0)
        self.assertEqual(s.initial_guess(ctx).shape, (2,))

    def test_repr(self):
        self.assertIn("id='trapezoid'", repr(DefaultScheme()))


class _HighScheme(Scheme):
    id = 'high'
    name = 'High'
    family = 'test'
    priority = 100
    order = 1
    stable = False

    def applies(self, node, mesh):
        return True

    def step(self, ctx):
        return np.zeros(2)


class TestSchemeSetAndIntegration(unittest.TestCase):
    """Реестр ``SchemeSet`` и точки интеграции ``System``/``Block``."""

    def setUp(self):
        self.sys, self.mesh = _build_solved(20)
        node = self.mesh.center[self.mesh.order_center[0]]
        self.node = node

    def test_default_set(self):
        ss = SchemeSet.default()
        self.assertEqual(len(ss.schemes), 1)
        self.assertIsInstance(ss.schemes[0], DefaultScheme)
        self.assertIsInstance(ss.scheme_for(self.node, self.mesh), DefaultScheme)

    def test_priority_wins(self):
        ss = SchemeSet.default()
        ss.register(_HighScheme())
        picked = ss.scheme_for(self.node, self.mesh)
        self.assertIsInstance(picked, _HighScheme)

    def test_register_replaces_same_id(self):
        ss = SchemeSet([_HighScheme()])
        repl = _HighScheme()
        ss.register(repl)
        self.assertEqual(len(ss.schemes), 1)
        self.assertIs(ss.schemes[0], repl)

    def test_coverage_validate_implemented(self):
        ss = SchemeSet.default()
        kappa = ss.coverage(self.node, self.mesh)
        self.assertEqual(len(kappa), 1)
        self.assertIsInstance(next(iter(kappa)), DefaultScheme)
        report = ss.validate(self.mesh)
        self.assertTrue(report.ok)
        self.assertEqual(report.missing, [])
        self.assertEqual(report.conflicts, [])
        self.assertIsInstance(report.scheme[self.node.point], DefaultScheme)
        self.assertIs(report.color[self.node.point].status, 'ok')

    def test_system_scheme_for_lazy_default(self):
        self.assertIsNone(self.sys._schemes)
        picked = self.sys.scheme_for(self.node, self.mesh)
        self.assertIsInstance(picked, DefaultScheme)
        self.assertIsNotNone(self.sys._schemes)

    def test_system_use_registers(self):
        high = _HighScheme()
        returned = self.sys.use(high, where='*')
        self.assertIs(returned, high)
        self.assertIsInstance(self.sys.scheme_for(self.node, self.mesh), _HighScheme)

    def test_block_get_scheme(self):
        class _Blk(Block):
            def layer_times(self):
                return []
            def solve_layer(self, t):
                pass

        blk = _Blk('b', self.sys)
        self.assertIsInstance(blk.get_scheme(self.node, self.mesh), DefaultScheme)
        # если схема задана блоку явно — отдаётся она
        own = _HighScheme()
        blk.scheme = own
        self.assertIs(blk.get_scheme(self.node, self.mesh), own)

    def test_dynamic_block_is_block(self):
        self.assertTrue(issubclass(DynamicBlock, Block))


# ---------------------------------------------------------------------------
# M3: NodeClass / mesh.classify / предикаты
# ---------------------------------------------------------------------------
def _plain_mesh(m: int = 6):
    """Сетка без блоков — только геометрия/классификация (M3)."""
    sys = System()
    for name, val in (('C1', C1), ('C2', C2), ('S0', S0), ('S1', S1),
                      ('T0', T0), ('T1', T1)):
        sys.var_analytic(name, val)
    sys.var_numeric('X', dim=2)
    return sys, CharacteristicMesh(sys, m=m)


class TestNodeClassAndClassify(unittest.TestCase):
    """``mesh.classify``: приоритет границы над слоем, центр, l/r-метки."""

    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _plain_mesh(6)

    def test_enum_values(self):
        self.assertEqual(NodeClass.CENTER.value, 'center')
        self.assertEqual(NodeClass.START_L.value, 'start_l')
        self.assertEqual(NodeClass.START_R.value, 'start_r')
        self.assertEqual(NodeClass.FINAL_L.value, 'final_l')
        self.assertEqual(NodeClass.FINAL_R.value, 'final_r')
        self.assertEqual(NodeClass.BOUNDARY_LEFT.value, 'boundary_left')
        self.assertEqual(NodeClass.BOUNDARY_RIGHT.value, 'boundary_right')
        self.assertTrue(NodeClass.CENTER.is_center)
        self.assertTrue(NodeClass.BOUNDARY_LEFT.is_boundary)
        self.assertTrue(NodeClass.START_R.is_start)
        self.assertTrue(NodeClass.FINAL_L.is_final)

    def test_boundary_priority_over_layer(self):
        # Углы принадлежат и границе, и слою — приоритет у границы (§4.5).
        self.assertIs(self.mesh.classify(Point(S0, T0)), NodeClass.BOUNDARY_LEFT)
        self.assertIs(self.mesh.classify(Point(S0, T1)), NodeClass.BOUNDARY_LEFT)
        self.assertIs(self.mesh.classify(Point(S1, T0)), NodeClass.BOUNDARY_RIGHT)
        self.assertIs(self.mesh.classify(Point(S1, T1)), NodeClass.BOUNDARY_RIGHT)

    def test_layers_and_center(self):
        self.assertIs(self.mesh.classify(Point(0.25, T0)), NodeClass.START_L)
        self.assertIs(self.mesh.classify(Point(0.75, T0)), NodeClass.START_R)
        self.assertIs(self.mesh.classify(Point(0.25, T1)), NodeClass.FINAL_L)
        self.assertIs(self.mesh.classify(Point(0.75, T1)), NodeClass.FINAL_R)
        self.assertIs(self.mesh.classify(Point(0.5, (T0 + T1) / 2)),
                      NodeClass.CENTER)

    def test_every_mesh_node_classified(self):
        for node in self.mesh.all_nodes():
            cls = self.mesh.classify(node.point)
            self.assertIsInstance(cls, NodeClass)
            # согласованность с границами слоёв
            s, t = node.point
            if s == S0:
                self.assertIs(cls, NodeClass.BOUNDARY_LEFT)
            elif s == S1:
                self.assertIs(cls, NodeClass.BOUNDARY_RIGHT)
            elif t == T0:
                self.assertTrue(cls.is_start)
            elif t == T1:
                self.assertTrue(cls.is_final)
            else:
                self.assertIs(cls, NodeClass.CENTER)

    def test_predicates(self):
        mesh = self.mesh
        # предикаты берут (node, mesh); строим узлы из точек
        n_bl = self.sys.node(Point(S0, (T0 + T1) / 2))
        n_br = self.sys.node(Point(S1, (T0 + T1) / 2))
        n_init = self.sys.node(Point(0.5, T0))
        n_fin = self.sys.node(Point(0.5, T1))
        n_mid = self.sys.node(Point(0.5, (T0 + T1) / 2))
        self.assertTrue(bl(n_bl, mesh) and not br(n_bl, mesh))
        self.assertTrue(br(n_br, mesh) and not bl(n_br, mesh))
        self.assertTrue(init(n_init, mesh) and not fin(n_init, mesh))
        self.assertTrue(fin(n_fin, mesh) and not init(n_fin, mesh))
        self.assertTrue(boundary(n_bl, mesh) and boundary(n_br, mesh))
        self.assertTrue(mid(n_mid, mesh))
        self.assertFalse(mid(n_bl, mesh))
        self.assertFalse(mid(n_init, mesh))


# ---------------------------------------------------------------------------
# M3/R1: пер-семейный Mid_f и его эквивалентность CENTER (следствие)
# ---------------------------------------------------------------------------
class TestPerFamilyMidF(unittest.TestCase):
    """R1: ``Mid_f(n) := (n^-_f≠∅)∧(n^+_f≠∅)`` — пер-семейный предикат."""

    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _plain_mesh(6)
        cls.center = [n for n in cls.mesh.all_nodes()
                      if cls.mesh.classify(n.point) is NodeClass.CENTER][0]
        cls.boundary = [n for n in cls.mesh.all_nodes()
                        if cls.mesh.classify(n.point).is_boundary][0]

    def test_mid_f_per_family_on_center_and_boundary(self):
        for fam in ('x', 'r', 'y', 'l'):
            self.assertTrue(mid(self.center, self.mesh, fam))
            self.assertFalse(mid(self.boundary, self.mesh, fam))

    def test_mid_x_equivalence_is_consequence_not_definition(self):
        """``Mid_x=Mid_y ⟺ classify==CENTER`` — проверяемое следствие (§11.2)."""
        for n in self.mesh.all_nodes():
            mx = mid(n, self.mesh, 'x')
            my = mid(n, self.mesh, 'y')
            self.assertEqual(mx, my, f"Mid_x != Mid_y @ {tuple(n.point)}")
            self.assertEqual(
                mx, self.mesh.classify(n.point) is NodeClass.CENTER,
                f"Mid_f != (classify==CENTER) @ {tuple(n.point)}")

    def test_mid_f_truly_per_family_on_truncated_thread(self):
        """На усечённой (неполной) нити ``Mid_x ≠ Mid_y`` — family реально учтён.

        Обрезаем x-предшественник внутреннего узла: ``Mid_x=⊥``, ``Mid_y=⊤``.
        """
        sys, mesh = _plain_mesh(6)
        node = mesh.center[(0, 0)]
        orig = mesh.is_from_center

        def patched(i, j):
            if (i, j) == (1, 0):      # x-предшественник (i+1,j) узла (0,0)
                return False
            return orig(i, j)

        mesh.is_from_center = patched
        try:
            self.assertFalse(mid(node, mesh, 'x'))
            self.assertTrue(mid(node, mesh, 'y'))
            # family-агностически нужны обе нити → False
            self.assertFalse(mid(node, mesh))
            # та же логика через Π_S семейств
            self.assertFalse(ExplicitEuler(thread='x').applies(node, mesh))
            self.assertTrue(ExplicitEuler(thread='y').applies(node, mesh))
        finally:
            mesh.is_from_center = orig


# ---------------------------------------------------------------------------
# M3/R2: предшественник привязан к нити семейства (_prev_node)
# ---------------------------------------------------------------------------
class TestPrevNodeThreadBinding(unittest.TestCase):
    """R2: ``_prev_node`` берёт ``n^-_f`` строго по нити ``f``."""

    def test_prev_node_follows_thread(self):
        from cascadoc_new.schemes.families import _prev_node

        left, right, prev, pn = object(), object(), object(), object()
        ctx = SchemeContext(neighbours=Neighbours(left=left, right=right,
                                                  prev=prev), prev_node=pn)
        self.assertIs(_prev_node(ctx, 'x'), right)   # x: right=−c1
        self.assertIs(_prev_node(ctx, 'r'), right)
        self.assertIs(_prev_node(ctx, 'y'), left)    # y: left=+c2
        self.assertIs(_prev_node(ctx, 'l'), left)
        self.assertIs(_prev_node(ctx, None), left)   # агностический порядок прежний

    def test_prev_node_falls_back_when_thread_absent(self):
        from cascadoc_new.schemes.families import _prev_node

        left = object()
        ctx = SchemeContext(neighbours=Neighbours(left=left))
        # нить x недоступна (right пуст) → берём резерв left
        self.assertIs(_prev_node(ctx, 'x'), left)


# ---------------------------------------------------------------------------
# M3/R3: пер-узловое разрешение l/r по нити (не по стороне σ)
# ---------------------------------------------------------------------------
class TestLayerClassThreadResolution(unittest.TestCase):
    """R3: класс слоя разрешается пер-узлово по нити; сторона — tie-break."""

    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _plain_mesh(6)

    def test_group_thread_semantics(self):
        """Группы слоёв соответствуют нитям (Утв.11.1/§11.0)."""
        m = self.mesh
        for (i, j) in m.order_start_l:      # start_l ⟺ нет y-предшественника
            self.assertFalse(m.has_thread_predecessor(i, j, 'y'))
        for (i, j) in m.order_start_r:      # start_r ⟺ нет x-предшественника
            self.assertFalse(m.has_thread_predecessor(i, j, 'x'))
        for (i, j) in m.order_final_l:      # final_l ⟺ нет x-преемника
            self.assertFalse(m.has_thread_successor(i, j, 'x'))
        for (i, j) in m.order_final_r:      # final_r ⟺ нет y-преемника
            self.assertFalse(m.has_thread_successor(i, j, 'y'))

    def test_resolve_layer_class_per_thread(self):
        m = self.mesh
        L = Point(0.1, T0)
        # различимая нить → её класс (start: y→L, x→R)
        self.assertIs(m._resolve_layer_class(True, True, False, L), NodeClass.START_L)
        self.assertIs(m._resolve_layer_class(True, False, True, L), NodeClass.START_R)
        # final: y→R, x→L
        self.assertIs(m._resolve_layer_class(False, True, False, L), NodeClass.FINAL_R)
        self.assertIs(m._resolve_layer_class(False, False, True, L), NodeClass.FINAL_L)
        # вырожденность (обе нити) → tie-break по стороне σ
        left_pt, right_pt = Point(0.1, T0), Point(0.9, T0)
        self.assertIs(m._resolve_layer_class(True, True, True, left_pt),
                      NodeClass.START_L)
        self.assertIs(m._resolve_layer_class(True, True, True, right_pt),
                      NodeClass.START_R)
        self.assertIs(m._resolve_layer_class(False, True, True, left_pt),
                      NodeClass.FINAL_L)
        self.assertIs(m._resolve_layer_class(False, True, True, right_pt),
                      NodeClass.FINAL_R)

    def test_classify_node_matches_classify(self):
        for n in self.mesh.all_nodes():
            self.assertIs(self.mesh.classify_node(n), self.mesh.classify(n.point))

    def test_classify_index_on_boundary(self):
        m = self.mesh
        # угловые индексы → границы (приоритет границы, §4.5)
        self.assertIs(m.classify_index(0, 0, Point(S0, T0)),
                      NodeClass.BOUNDARY_LEFT)
        self.assertIs(m.classify_index(0, 0, Point(S1, T0)),
                      NodeClass.BOUNDARY_RIGHT)


# ---------------------------------------------------------------------------
# M3/R6: C3 — согласованность цепочки (стенсил) в validate
# ---------------------------------------------------------------------------
class _CenterStencilScheme(RK4):
    """RK4-подобная схема, объявляющая непокрытый узел стенсила (для C3)."""

    priority = 10

    def stencil_nodes(self, node, mesh):
        boundary = [n for n in mesh.all_nodes()
                    if mesh.classify(n.point).is_boundary]
        return boundary[:1]


class TestChainConsistencyC3(unittest.TestCase):
    """R6: ``validate`` проверяет C3, если схема объявляет стенсил."""

    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _plain_mesh(6)

    def test_chain_empty_for_schemes_without_stencil(self):
        report = SchemeSet([RK4()]).validate(self.mesh)
        self.assertEqual(report.chain, [])

    def test_chain_flags_uncovered_stencil_node(self):
        report = SchemeSet([_CenterStencilScheme()]).validate(self.mesh)
        self.assertGreater(len(report.chain), 0)
        node, stencil = report.chain[0]
        # узел стенсила действительно не покрыт
        self.assertEqual(self.mesh.classify(stencil.point).is_boundary, True)
        self.assertEqual(len(report.coverage.get(stencil.point, set())), 0)
        self.assertFalse(report.ok)

    def test_default_has_no_chain_violation(self):
        report = SchemeSet.default().validate(self.mesh)
        self.assertEqual(report.chain, [])
        self.assertTrue(report.ok)



# ---------------------------------------------------------------------------
# M3: покрытие κ(n) и validate (диагностика, не падение)
# ---------------------------------------------------------------------------
class _PriorityScheme(RK4):
    """Тестовая схема с настраиваемым приоритетом (применима к Mid_f)."""

    def __init__(self, id_, priority):
        super().__init__()
        self.id = id_
        self.priority = priority


class _AlwaysScheme(RK4):
    """Схема, применимая к любому узлу (для конфликтов на всех узлах)."""

    def applies(self, node, mesh):
        return True


class TestCoverageAndValidate(unittest.TestCase):
    """κ(n) и ``validate``: узел без схемы → диагностика; конфликт → отмечен."""

    @classmethod
    def setUpClass(cls):
        cls.sys, cls.mesh = _plain_mesh(6)
        cls.center_node = [n for n in cls.mesh.all_nodes()
                           if cls.mesh.classify(n.point) is NodeClass.CENTER][0]
        cls.boundary_node = [n for n in cls.mesh.all_nodes()
                             if cls.mesh.classify(n.point).is_boundary][0]

    def test_coverage_mid_f_only_for_rk4(self):
        ss = SchemeSet([RK4()])
        self.assertEqual(len(ss.coverage(self.center_node, self.mesh)), 1)
        self.assertEqual(ss.coverage(self.boundary_node, self.mesh), set())

    def test_validate_reports_missing_without_panic(self):
        ss = SchemeSet([RK4()])   # не покрывает границы/вход/выход
        report = ss.validate(self.mesh)
        self.assertIsInstance(report, Diagnostics)
        self.assertFalse(report.ok)
        self.assertGreater(len(report.missing), 0)
        self.assertEqual(report.conflicts, [])
        # «схема не задана» — серый цвет, без исключений
        miss = report.missing[0]
        self.assertEqual(report.color[miss.point].status, 'missing')
        self.assertEqual(report.color[miss.point].color, 'grey')
        # узел-середина покрыт RK4
        self.assertIs(report.scheme[self.center_node.point].__class__, RK4)

    def test_validate_no_missing_when_default_is_present(self):
        report = SchemeSet.default().validate(self.mesh)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.missing), 0)
        self.assertEqual(len(report.conflicts), 0)

    def test_conflict_on_equal_priorities(self):
        ss = SchemeSet([_PriorityScheme('a', 5), _PriorityScheme('b', 5)])
        self.assertEqual(len(ss.coverage(self.center_node, self.mesh)), 2)
        report = ss.validate(self.mesh)
        self.assertFalse(report.ok)
        self.assertGreater(len(report.conflicts), 0)
        self.assertEqual(report.color[self.center_node.point].status, 'conflict')
        self.assertEqual(report.color[self.center_node.point].color, 'red')
        # argmax при равенстве приоритетов остаётся определённым (первая схема),
        # но покрытие помечено конфликтом (диагностика важнее неоднозначности).
        self.assertIn(ss.scheme_for(self.center_node, self.mesh), (ss.schemes[0],
                                                                  ss.schemes[1]))

    def test_no_conflict_on_distinct_priorities(self):
        low = _PriorityScheme('low', 5)
        high = _PriorityScheme('high', 50)
        ss = SchemeSet([low, high])
        self.assertEqual(len(ss.coverage(self.center_node, self.mesh)), 2)
        report = ss.validate(self.mesh)
        self.assertEqual(report.conflicts, [])
        self.assertIs(ss.scheme_for(self.center_node, self.mesh), high)

    def test_color_data_for_classes(self):
        from cascadoc_new.schemes import CLASS_COLOR
        ss = SchemeSet.default()
        c = ss.color(self.center_node, self.mesh)
        self.assertEqual(c.color, CLASS_COLOR[NodeClass.CENTER])
        b = ss.color(self.boundary_node, self.mesh)
        self.assertIn(b.color, (CLASS_COLOR[NodeClass.BOUNDARY_LEFT],
                                CLASS_COLOR[NodeClass.BOUNDARY_RIGHT]))

    def test_system_validate_delegates(self):
        self.sys.use(DefaultScheme())
        report = self.sys.validate(self.mesh)
        self.assertTrue(report.ok)


# ---------------------------------------------------------------------------
# M3: порядки семейств на тестовом ОДУ u' = λu
# ---------------------------------------------------------------------------
class TestFamiliesOrder(unittest.TestCase):
    """Эмпирическое подтверждение формул §5.6.4.2: p≈1/1/2/4."""

    LAM = -2.0

    def _integrate(self, scheme, n_steps, t_end=1.0):
        exact = np.exp(self.LAM * t_end)
        h = t_end / n_steps
        u = np.array([1.0])
        t = 0.0
        for _ in range(n_steps):
            t_next = t + h
            ctx = SchemeContext(
                point=Point(0.0, t_next), dt=h, y_prev=u,
                rhs=lambda tau, uu: self.LAM * uu, tau=t_next)
            u = scheme.step(ctx)
            t = t_next
        return abs(float(np.asarray(u).ravel()[0]) - exact)

    def _order(self, scheme, n1=8, n2=16, n3=32):
        e1 = self._integrate(scheme, n1)
        e2 = self._integrate(scheme, n2)
        e3 = self._integrate(scheme, n3)
        p = np.log2(e2 / e3)
        return p

    def test_explicit_euler_order_1(self):
        self.assertAlmostEqual(self._order(ExplicitEuler()), 1.0, delta=0.2)

    def test_implicit_euler_order_1(self):
        self.assertAlmostEqual(self._order(ImplicitEuler()), 1.0, delta=0.2)

    def test_rk2_order_2(self):
        self.assertAlmostEqual(self._order(RK2()), 2.0, delta=0.25)

    def test_rk4_order_4(self):
        p = self._order(RK4(), n1=8, n2=16, n3=32)
        self.assertAlmostEqual(p, 4.0, delta=0.4)

    def test_attributes(self):
        self.assertEqual((ExplicitEuler().family, ExplicitEuler().order,
                          ExplicitEuler().stable), ('euler', 1, False))
        self.assertEqual((ImplicitEuler().family, ImplicitEuler().order,
                          ImplicitEuler().stable), ('euler', 1, True))
        self.assertEqual((RK2().family, RK2().order, RK2().stable),
                         ('runge_kutta', 2, False))
        self.assertEqual((RK4().family, RK4().order, RK4().stable),
                         ('runge_kutta', 4, False))

    def test_applies_is_mid_f(self):
        sys, mesh = _plain_mesh(6)
        center = [n for n in mesh.all_nodes()
                  if mesh.classify(n.point) is NodeClass.CENTER][0]
        boundary = [n for n in mesh.all_nodes()
                    if mesh.classify(n.point).is_boundary][0]
        for s in (ExplicitEuler(), ImplicitEuler(), RK2(), RK4()):
            self.assertTrue(s.applies(center, mesh))
            self.assertFalse(s.applies(boundary, mesh))

    def test_not_default(self):
        """Семейства НЕ применяются по умолчанию: default остаётся трапеции."""
        self.assertIsInstance(SchemeSet.default().schemes[0], DefaultScheme)


if __name__ == '__main__':
    unittest.main()
