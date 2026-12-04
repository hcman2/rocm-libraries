# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WmmaOrder -- an explicit issue order for the WMMAs of one trip of the main loop.

`WmmaOrder` is a list with one `[m, n, k]` entry per WMMA of the trip, in issue order:

    m  index of the A wave tile        0 <= m < MIWaveTile[0]
    n  index of the B wave tile        0 <= n < MIWaveTile[1]
    k  reduction substep of the trip   0 <= k < LoopIters

`[]` (the default) keeps the order the WmmaInnerOrder / WmmaOuterOrder / WmmaFactor nest derives.

Nothing about a nest is needed to state or to check an order.  The list is the order, and the only
rules are structural: every `(m, n, k)` appears exactly once.  Whether the registers can carry the
order is decided later, on the GIR of the finished kernel (`Lowering.gir.passes.wmma_order`).
"""

import hashlib


#: The default: no explicit order, the nest decides.
NEST = ()


def normalize(value) -> tuple:
  """`value` as a tuple of `(m, n, k)` int tuples.  `None` and `[]` are the empty order."""
  if value is None:
    return NEST
  if isinstance(value, (str, bytes)):
    raise ValueError(
        "WmmaOrder=%r must be a list of [m, n, k] entries (or [] for the nest order)" % (value,))
  try:
    entries = list(value)
  except TypeError:
    raise ValueError("WmmaOrder=%r must be a list of [m, n, k] entries" % (value,))
  order = []
  for position, entry in enumerate(entries):
    if isinstance(entry, (str, bytes)) or not hasattr(entry, "__len__") or len(entry) != 3:
      raise ValueError("WmmaOrder[%d]=%r must be [m, n, k]" % (position, entry))
    triple = []
    for part in entry:
      if isinstance(part, bool) or not isinstance(part, int):
        raise ValueError("WmmaOrder[%d]=%r must hold three integers" % (position, entry))
      triple.append(part)
    order.append(tuple(triple))
  return tuple(order)


def shape(kernel) -> tuple:
  """`(m_tiles, n_tiles, k_steps)` -- the grid one trip of the main loop covers."""
  tiles = kernel["MIWaveTile"]
  return int(tiles[0]), int(tiles[1]), max(1, int(kernel["LoopIters"]))


def problems(order, grid) -> list:
  """Every reason `order` is not a permutation of `grid`, as short messages (empty when valid)."""
  m_tiles, n_tiles, k_steps = grid
  want = m_tiles * n_tiles * k_steps
  found = []
  if len(order) != want:
    found.append("has %d entries but one trip issues %d WMMAs (%d x %d x %d: MIWaveTile[0] x "
                 "MIWaveTile[1] x LoopIters)" % (len(order), want, m_tiles, n_tiles, k_steps))
  out_of_range = [(position, entry) for position, entry in enumerate(order)
                  if not (0 <= entry[0] < m_tiles and 0 <= entry[1] < n_tiles
                          and 0 <= entry[2] < k_steps)]
  if out_of_range:
    position, entry = out_of_range[0]
    found.append("entry %d = %s is outside m<%d, n<%d, k<%d (%d such entries)"
                 % (position, list(entry), m_tiles, n_tiles, k_steps, len(out_of_range)))
  seen, repeated = {}, []
  for position, entry in enumerate(order):
    if entry in seen:
      repeated.append((position, seen[entry], entry))
    seen.setdefault(entry, position)
  if repeated:
    position, first, entry = repeated[0]
    found.append("entry %d repeats %s, first issued at entry %d (%d repeated entries)"
                 % (position, list(entry), first, len(repeated)))
  if not out_of_range and not repeated and len(order) == want:
    return found
  missing = [(m, n, k) for m in range(m_tiles) for n in range(n_tiles) for k in range(k_steps)
             if (m, n, k) not in seen]
  if missing and len(order) <= want:
    found.append("never issues %s%s" % (
        ", ".join(str(list(entry)) for entry in missing[:4]),
        " (%d missing)" % len(missing) if len(missing) > 4 else ""))
  return found


def calculate(kernel):
  """Normalize and check `WmmaOrder`, storing the canonical list-of-lists form.

  Raises ValueError for anything that is not a valid order for this solution's wave tile.
  """
  order = normalize(kernel.get("WmmaOrder"))
  if not order:
    kernel["WmmaOrder"] = []
    return
  if not kernel.get("UseLoopModel"):
    raise ValueError("WmmaOrder requires UseLoopModel (the issue order is a LoopModel-only knob)")
  if int(kernel.get("InitCIterWmma", 0) or 0):
    raise ValueError(
        "WmmaOrder cannot be combined with InitCIterWmma: that clones the first WMMA of every "
        "accumulator chain, and an explicit order moves the chain heads")
  if int(kernel.get("HalfPLR", 0) or 0):
    raise ValueError(
        "WmmaOrder cannot be combined with HalfPLR: the half-trip copies split the trip, and an "
        "explicit order is stated for the whole trip")
  grid = shape(kernel)
  found = problems(order, grid)
  if found:
    raise ValueError("WmmaOrder is not a permutation of the trip's WMMAs: " + "; ".join(found))
  kernel["WmmaOrder"] = [list(entry) for entry in order]


def rank(order) -> dict:
  """`{(m, n, k): issue position}`."""
  return {entry: position for position, entry in enumerate(order)}


def digest(order) -> str:
  """A short, stable name for an order -- what a kernel name says in place of the whole list."""
  text = ";".join("%d,%d,%d" % entry for entry in normalize(order))
  return hashlib.sha256(text.encode("ascii")).hexdigest()[:8]


# --- generators: ways to WRITE an order, not part of the parameter ------------------------------
# The parameter is always the explicit list.  These exist so a config, a test or a script does not
# have to type 128 entries by hand; what they return is checked exactly like a hand-written order.

def serpentine(m_tiles, n_tiles, k_steps, k_inner=True):
  """Rows of C walked back and forth.  `k_inner` issues every k of a tile back to back."""
  def row(index):
    return range(n_tiles) if index % 2 == 0 else range(n_tiles - 1, -1, -1)
  if k_inner:
    return [[m, n, k] for m in range(m_tiles) for n in row(m) for k in range(k_steps)]
  return [[m, n, k] for k in range(k_steps) for m in range(m_tiles) for n in row(m)]


def _segment(rows, columns, k_steps):
  """`rows` x `columns`, each row walked the other way from the one before, k innermost."""
  out = []
  for index, m in enumerate(rows):
    for n in (columns if index % 2 == 0 else columns[::-1]):
      out.extend([m, n, k] for k in range(k_steps))
  return out


def chain(segments, k_steps):
  """Segments of `(rows, columns)` walked one after another.

  A segment starts from whichever end of its columns is nearer the column the walk just ended on,
  so the walk never jumps across the tile when it moves from one segment to the next.
  """
  walk = []
  for rows, columns in segments:
    columns = list(columns)
    if not columns or not list(rows):
      continue
    if walk:
      last = walk[-1][1]
      if abs(columns[0] - last) > abs(columns[-1] - last):
        columns = columns[::-1]
    walk.extend(_segment(list(rows), columns, k_steps))
  return walk


def c_major(m_tiles, n_tiles, k_steps, split_m=3, split_n=None):
  """The ReuseC walk: every C tile is visited once, its k steps back to back.

  The first `split_m` rows are walked over the left `split_n` columns, then back up over the right
  columns; the remaining rows go down the right columns and back up the left ones.  For an 8x8 tile
  with `split_m=3`, `split_n=4` that is the path of the ReuseC proposal.
  """
  split_n = n_tiles // 2 if split_n is None else split_n
  left, right = list(range(split_n)), list(range(split_n, n_tiles))
  top, bottom = list(range(split_m)), list(range(split_m, m_tiles))
  return chain([(top, left), (top[::-1], right), (bottom, right), (bottom[::-1], left)], k_steps)
