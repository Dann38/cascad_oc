"""``MeshPlan`` — план схем по узлам сетки (M6, §6.4.6).

Источник истины: ``RELEASE_v2.md`` §5.3, §6.4.6; дизайн —
``.kilo/plans/1794260950907-m6-python-first-api-design.md`` §2.

``MeshPlan`` живёт в ``schemes/`` (рядом с ``Diagnostics``/``NodeColor``: он
ссылается на ``Scheme``/``NodeClass``/``NodeColor``). Его строит ``System.plan``
ЛЕНИВЫМ импортом → направление ``system ↛ schemes`` сохраняется.

Переиспользуется ОДИН проход ``SchemeSet.validate(mesh)`` (``Diagnostics`` уже
несёт κ(n), цвет, класс и ``sch(n)``); второй скан сетки не нужен. ``C`` берётся
из ``hyperbolic_dynamics().C`` (§3.1) — ``System`` его НЕ хранит.

Публичный контракт (для M7 ``plot_scheme_map``): ``.mesh``/``.nodes``/``.C``/
``.diagnostics``; аксессоры принимают ``Node`` ИЛИ ``Point``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

from .scheme import Diagnostics, NodeColor, Scheme

if TYPE_CHECKING:  # pragma: no cover - только аннотации
    from ..system.node import Node, NodeClass
    from ..mesh.mesh import CharacteristicMesh


@dataclass
class MeshPlan:
    """План схем по узлам сетки: данные для диагностики и визуализации (§6.4.6).

    Поля:

      * ``mesh``        — ``CharacteristicMesh``;
      * ``C``           — матрица скоростей ``hyperbolic_dynamics().C`` (§3.1);
      * ``diagnostics`` — ``SchemeSet.validate(mesh)`` (κ(n)/цвет/класс/sch(n));
      * ``nodes``       — ``mesh.all_nodes()``.
    """

    mesh: 'CharacteristicMesh'
    C: object
    diagnostics: Diagnostics
    nodes: List['Node'] = field(default_factory=list)

    # --------------------------------------------------------------- служебное
    @staticmethod
    def _point(node):
        """``Point`` из ``Node`` или из самой точки (аксессоры берут оба)."""
        return getattr(node, 'point', node)

    # ------------------------------------------------------- публичный контракт
    def node_scheme(self, node) -> Optional[Scheme]:
        """``sch(n)`` — выбранная схема (``argmax priority``) или ``None``.

        ``None`` при κ(n)=∅ (схема не задана) либо неоднозначном ``argmax``
        (конфликт) — диагностика, а не исключение.
        """
        return self.diagnostics.scheme.get(self._point(node))

    def node_color(self, node) -> NodeColor:
        """Цвет узла как данные (``status`` ∈ ``{ok, missing, conflict}``)."""
        return self.diagnostics.color.get(self._point(node))

    def node_class(self, node) -> Optional['NodeClass']:
        """Класс узла (``NodeClass``) или ``None``."""
        return self.diagnostics.node_class.get(self._point(node))

    def coverage(self, node) -> frozenset:
        """κ(n) — покрытие узла (frozenset схем)."""
        return frozenset(self.diagnostics.coverage.get(self._point(node), set()))

    def categories(self):
        """``Dict[NodeClass, List[Node]]`` — узлы, сгруппированные по классам."""
        cats: Dict[object, List['Node']] = {}
        for n in self.nodes:
            cats.setdefault(self.node_class(n), []).append(n)
        return cats

    @property
    def ok(self) -> bool:
        """``True`` ⟺ ``diagnostics.ok`` (нет пробелов/конфликтов/нарушений C3)."""
        return self.diagnostics.ok

    def items(self):
        """Итератор ``(node, scheme, color)`` по узлам плана (для viz)."""
        for n in self.nodes:
            yield n, self.node_scheme(n), self.node_color(n)


__all__ = ['MeshPlan']
