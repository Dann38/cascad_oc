"""Предикаты применимости схем — роли узлов (RELEASE_v2 §5.2, §5.6.3.2).

Роли узла (σ=point[0], τ=point[1]):

    Init(n)  ⟺ τ(n)=T0        — входной слой;
    Fin(n)   ⟺ τ(n)=T1        — выходной слой;
    BL(n)    ⟺ σ(n)=S0        — левая граница;
    BR(n)    ⟺ σ(n)=S1        — правая граница;
    Mid_f(n) ⟺ у узла есть оба соседа по нити-характеристике семейства f
               (узел-середина характеристики, двусторонний стенсил).

``Mid_f`` вычисляется **пер-семейно** по нити ``f`` (§5.6.3.2):
``Mid_f(n) := (n^-_f≠∅) ∧ (n^+_f≠∅)`` — через смежность сетки
(``mesh.mid_thread``). Эквивалентность ``Mid_f ⟺ classify == CENTER`` (при
``f∈{x,y}`` и ``Mid_x=Mid_y``) — **доказанное следствие** на данной
равномерной сетке (Следствие 11.2), а не определение; вынесено в тест.
Нить ``x`` (λ=−c1, ``j=const``, предшественник ``(i+1,j)``) и нить ``y``
(λ=+c2, ``i=const``, предшественник ``(i,j−1)``); псевдонимы ``r``↔``x``,
``l``↔``y`` (см. ``Neighbours``: ``right``=−c1/x, ``left``=+c2/y).

Предикаты — **per-node** (Π_S(node)), пригодны для ``Scheme.applies(node, mesh)``.
``mesh is None`` трактуется как «предикат невычислим → считаем применимым» (True):
это сохраняет тотальность ``applies`` и не мешает ``DefaultScheme``.
"""
from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from ..system.node import NodeClass

if TYPE_CHECKING:  # pragma: no cover - только аннотации
    from ..mesh.mesh import CharacteristicMesh


def _point(node_or_point: Any):
    """Достать ``Point`` из узла (``.point``) либо из самой точки."""
    if node_or_point is None:
        return None
    return getattr(node_or_point, 'point', node_or_point)


def node_class(node: Any, mesh: 'CharacteristicMesh') -> Optional[NodeClass]:
    """Класс узла (обёртка над ``mesh.classify``); ``None`` при отсутствии сетки."""
    if mesh is None:
        return None
    return mesh.classify(_point(node))


def bl(node: Any, mesh: 'CharacteristicMesh') -> bool:
    """Π_S: BL(σ=S0) — левая граница."""
    p = _point(node)
    if p is None or mesh is None:
        return True
    return p[0] == mesh.S0


def br(node: Any, mesh: 'CharacteristicMesh') -> bool:
    """Π_S: BR(σ=S1) — правая граница."""
    p = _point(node)
    if p is None or mesh is None:
        return True
    return p[0] == mesh.S1


def boundary(node: Any, mesh: 'CharacteristicMesh') -> bool:
    """Π_S: BL ∨ BR."""
    return bl(node, mesh) or br(node, mesh)


def init(node: Any, mesh: 'CharacteristicMesh') -> bool:
    """Π_S: Init(τ=T0) — входной слой."""
    p = _point(node)
    if p is None or mesh is None:
        return True
    return p[1] == mesh.T0


def fin(node: Any, mesh: 'CharacteristicMesh') -> bool:
    """Π_S: Fin(τ=T1) — выходной слой."""
    p = _point(node)
    if p is None or mesh is None:
        return True
    return p[1] == mesh.T1


def center(node: Any, mesh: 'CharacteristicMesh') -> bool:
    """Π_S: «центр» — строго внутренний узел (``S0<σ<S1``, ``T0<τ<T1``)."""
    p = _point(node)
    if p is None or mesh is None:
        return True
    return (mesh.S0 < p[0] < mesh.S1) and (mesh.T0 < p[1] < mesh.T1)


def mid(node: Any, mesh: 'CharacteristicMesh', family: Optional[str] = None) -> bool:
    """Π_S: ``Mid_f`` — узел-середина характеристики семейства ``f``.

    Пер-семейный предикат ``(n^-_f≠∅) ∧ (n^+_f≠∅)`` (§5.6.3.2). ``family``:
    ``'x'``/``'r'`` (нить λ=−c1) или ``'y'``/``'l'`` (нить λ=+c2); ``None`` —
    конъюнкция обеих нитей (эквивалент внутреннего узла, Следствие 11.2).
    Для точек вне сетки — координатный fallback ``mesh.mid_thread``.
    """
    p = _point(node)
    if p is None or mesh is None:
        return True
    return mesh.mid_thread(p, family)


__all__ = ['node_class', 'bl', 'br', 'boundary', 'init', 'fin', 'center', 'mid']
