# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WmmaOrderPass -- issue the WMMAs of every trip in the order `WmmaOrder` states.

THE CONTRACT.  Only the WMMAs move.  Every other instruction of a block (the register reads, the
global->LDS copies, the marks) keeps its order among themselves, and keeps its place in the stream
measured in WMMAs: an instruction that followed `a` WMMAs still waits for `a` WMMAs.  Nothing that
fixes which value sits in which register is changed, so the register file holds the same values at
the end of a block as before.

WHAT CAN GO WRONG IS A REGISTER.  A WMMA must see the value it was planned to see, so it
  * follows the read that fills each of its register sources   (RAW), and
  * precedes the read that next overwrites a register it sources (WAR).
The nest model sized the rings for the order its nest walks.  An order that consumes a value after
the ring has refilled its register has no legal schedule, and is refused -- naming the WMMA, the
refill, and the register -- rather than emitted wrong.  Raising `VgprAlloc` (a deeper ring) is what
makes room.  `run_pipeline` still re-checks the whole program's register dataflow afterwards.

A block is cut at anything that is not a register read, a copy, a mark or a WMMA (a store, say):
a WMMA never crosses one.
"""

from __future__ import annotations

from collections import defaultdict

from ....Components.LoopModel.WmmaOrder import digest, normalize
from ..emit_plan import _project
from ..nodes import FILL_OPS, Mark, Mma, Move
from ..render import inst_line
from .base import Pass


def mma_key(prog, inst) -> tuple:
    """`(m, n, k)` of one WMMA -- the same projection the emit plan makes of its coordinate."""
    red = prog.meta.get("summation_axes", [])
    free = prog.meta.get("free_axes", {})
    order = prog.meta.get("inner_axis_order", [])
    ext = prog.meta.get("axis_extents", {})
    inputs = prog.meta.get("mma_inputs", [])
    coord = {axis: (int(value) if value is not None else 0) for axis, value in inst.coord}
    in0 = inputs[0] if len(inputs) > 0 else None
    in1 = inputs[1] if len(inputs) > 1 else None
    m = _project(coord, set(free.get(in0, [])), order, ext) if in0 else 0
    n = _project(coord, set(free.get(in1, [])), order, ext) if in1 else 0
    k = _project(coord, set(red), order, ext)
    return (m, n, k)


def _read_keys(inst) -> tuple:
    """The registers a WMMA sources: `(operand, group, slot, unit)`, as the dataflow check names them."""
    return tuple((ref.tile.operand, ref.group, ref.slot, ref.unit_index)
                 for ref in inst.srcs
                 if ref.tile.space == "register" and ref.slot is not None)


def _write_keys(inst) -> tuple:
    """The registers a register read fills -- one per lifetime unit it defines."""
    keys = []
    for ref in inst.dsts:
        if ref.tile.space != "register" or ref.slot is None:
            continue
        for unit in (tuple(ref.unit_indexes) or (ref.unit_index,)):
            keys.append((ref.tile.operand, ref.group, ref.slot, unit))
    return tuple(keys)


def _is_barrier(inst) -> bool:
    """Anything a WMMA may not be moved across."""
    if isinstance(inst, (Mma, Mark)):
        return False
    if isinstance(inst, Move):
        return inst.op not in FILL_OPS and inst.op != "tensor_load"
    return True


def _describe(key) -> str:
    operand, group, slot, unit = key
    return "%s group %s slot %s unit %s" % (operand, group, slot, unit)


def schedule_segment(segment, rank_of, label) -> list:
    """`segment` with its WMMAs in walk order and everything else where the contract keeps it."""
    mmas = [inst for inst in segment if isinstance(inst, Mma)]
    if len(mmas) < 2:
        return list(segment)
    others = [inst for inst in segment if not isinstance(inst, Mma)]

    ordinal = {id(inst): index for index, inst in enumerate(mmas)}
    anchor, seen = [], 0
    for inst in segment:
        if isinstance(inst, Mma):
            seen += 1
        else:
            anchor.append(seen)

    # What the ORIGINAL order promises each WMMA and each register write.
    writer_of = {}                    # register -> index (into `others`) of its latest write
    readers = defaultdict(set)        # register -> WMMAs that read its current value
    needs = [-1] * len(mmas)          # latest `others` index a WMMA must follow
    waits = [set() for _ in others]   # WMMAs a register write must follow
    position = 0
    for inst in segment:
        if isinstance(inst, Mma):
            index = ordinal[id(inst)]
            for key in _read_keys(inst):
                if key in writer_of:
                    needs[index] = max(needs[index], writer_of[key])
                readers[key].add(index)
        else:
            if isinstance(inst, Move):
                for key in _write_keys(inst):
                    waits[position] |= readers[key]
                    readers[key] = set()
                    writer_of[key] = position
            position += 1

    keys = [rank_of(inst) for inst in mmas]
    walk = sorted(range(len(mmas)), key=lambda index: (keys[index][0], index))

    out, done, pointer = [], set(), 0
    for step, index in enumerate(walk):
        # A write is due once `anchor` WMMAs have issued, or at once when this WMMA needs it.
        while pointer < len(others) and (pointer <= needs[index] or anchor[pointer] <= step):
            if not waits[pointer] <= done:
                if pointer <= needs[index]:
                    stuck = sorted(waits[pointer] - done)
                    raise RuntimeError(
                        "WmmaOrder cannot be issued in block %s: the WMMA at %s needs a value "
                        "that is only filled by\n    %s\n  but that read first overwrites a "
                        "register that %d WMMA(s) later in the order still source, e.g. %s "
                        "(%s).\n  The register ring is too shallow for this order -- raise "
                        "VgprAllocA/VgprAllocB (a deeper ring) or reorder the walk so that tile "
                        "is consumed first."
                        % (label, list(keys[index][1]), inst_line(others[pointer]), len(stuck),
                           list(keys[stuck[0]][1]),
                           ", ".join(_describe(key) for key in _write_keys(others[pointer])[:2])))
                break
            out.append(others[pointer])
            pointer += 1
        out.append(mmas[index])
        done.add(index)
    out.extend(others[pointer:])
    return out


def reorder_block(prog, block, rank) -> bool:
    """Reorder `block.body`; True when anything moved."""
    def rank_of(inst):
        key = mma_key(prog, inst)
        if key not in rank:
            raise RuntimeError(
                "WmmaOrder has no entry for the WMMA (m=%d, n=%d, k=%d) of block %s -- the order "
                "must name every WMMA the trip issues" % (key + (block.label,)))
        return (rank[key], key)

    new, segment = [], []
    for inst in block.body:
        if _is_barrier(inst):
            new.extend(schedule_segment(segment, rank_of, block.label))
            new.append(inst)
            segment = []
        else:
            segment.append(inst)
    new.extend(schedule_segment(segment, rank_of, block.label))
    if all(a is b for a, b in zip(new, block.body)) and len(new) == len(block.body):
        return False
    block.body[:] = new
    return True


class WmmaOrderPass(Pass):
    """Issue every block's WMMAs in the explicit order `WmmaOrder` gives."""

    def __init__(self, order):
        self.order = normalize(order)

    def run(self, prog, am):
        if not self.order:
            return
        rank = {entry: position for position, entry in enumerate(self.order)}
        changed = False
        for block in prog.blocks.values():
            if any(isinstance(inst, Mma) for inst in block.body):
                changed |= reorder_block(prog, block, rank)
        prog.meta["wmma_order"] = digest(self.order)
        if changed:
            prog.bump()
