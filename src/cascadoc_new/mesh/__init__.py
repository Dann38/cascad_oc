"""Характеристическая сетка.

АРХИТЕКТУРНАЯ ЗАМЕТКА: кейс ``cases/case1`` (роль: архитектор).
Примечание: сетка не зависит от смены постановки (ОДУ читает ``x(s0,t)``):
узлы ``s=s0`` по-прежнему отстоят по времени на ``dT=d1T+d2T`` — это шаг
интегрирования ОДУ связки. См. план
``.kilo/plans/1794223868393-case1-architecture.md``.

Для низкоуровневой сверки (этап Э5 ноутбука) удобно брать след границы через
``CharacteristicMesh.get_border`` (``mesh.py:242-259``):
``get_border(type_border='left'/'right', sort_t=True)`` даёт узлы ``s=s0`` /
``s=s1`` по возрастанию ``t`` (значения ``node['X']``, ``node['Z_numeric']``);
``get_border('final', sort_s=True)`` — выходной слой ``t=t1`` (срез ``x(s,t1)``).
Геометрия (``S0..T1``, ``C1, C2``) читается сеткой из аналитических переменных
системы (``mesh.py:52-53``), поэтому порядок регистрации ``S0,S1,T0,T1,C1,C2``
до создания сетки обязателен — его обеспечивает ``build_hyp_system``.
"""
from .mesh import CharacteristicMesh
from ..system.node import NodeClass

__all__ = ['CharacteristicMesh', 'NodeClass']
