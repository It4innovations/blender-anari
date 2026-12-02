# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Assignment of mesh attributes to the generic ANARI attributes (port of material.h)."""

from __future__ import annotations

MAX_SLOTS = 8


class AttributeSlots:
    """``attribute0`` is always the default UV map, the others are requested by the material."""

    def __init__(self, num_slots=4):
        self.num_slots = num_slots
        # Name of the attribute in every used slot, empty for the default UV map in slot 0.
        self.slots = [""]
        # Changes whenever the slots change, geometries need to be exported again then.
        self.version = 0

    @property
    def num_used(self):
        return len(self.slots)

    def find(self, name):
        """Slot of the attribute, -1 when it has none."""
        try:
            return self.slots.index(name)
        except ValueError:
            return -1

    def slot_for(self, name):
        """Find or assign a slot for the attribute, -1 when all slots are used."""
        slot = self.find(name)
        if slot >= 0:
            return slot
        if len(self.slots) >= self.num_slots:
            return -1
        self.slots.append(name)
        self.version += 1
        return len(self.slots) - 1

    def copy(self):
        other = AttributeSlots(self.num_slots)
        other.slots = list(self.slots)
        other.version = self.version
        return other


class ShaderSlots:
    """The slots are per shader: a mesh is exported as one ANARI geometry per shader anyway."""

    def __init__(self, num_slots=4):
        self.num_slots = num_slots
        self._tables = {}
        self._restarted = {}

    def get(self, shader):
        table = self._tables.get(shader)
        if table is None:
            table = self._tables[shader] = AttributeSlots(self.num_slots)
        table.num_slots = self.num_slots
        return table

    def restart(self, shader):
        """Start over for a shader which changed: its attributes are requested again."""
        table = self._tables.get(shader)
        if table is None or shader in self._restarted:
            return
        self._restarted[shader] = table.copy()
        table.slots = [""]

    def finish(self):
        """Compare with the slots before, the version only changes when the slots differ."""
        for shader, before in self._restarted.items():
            table = self._tables[shader]
            table.version = before.version + (table.slots != before.slots)
        self._restarted.clear()

    def forget(self, shader):
        self._tables.pop(shader, None)
        self._restarted.pop(shader, None)
