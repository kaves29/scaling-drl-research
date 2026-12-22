"""Seeded layout generators for the five environment types, and the grid tools built on them.

A layout is a list of convex prisms ({poly, height, material}) inside a square arena, plus base
stations, goals and starts. Everything downstream (collision mesh, range scan, radio map, obstacle
map, geodesic distance) is derived from the same prisms. The occupancy-grid view follows JaxNav
(FLAIROx/JaxMARL, Apache-2.0); no code is copied.

Units are metres in the arena frame: x right, y up, origin at the arena's lower-left corner. Grids
are indexed [row = y, column = x].
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_array
from scipy.sparse.csgraph import dijkstra

from utils.atomic_io import atomic_write_bytes, atomic_write_text

ENVIRONMENTS = ("e1_open", "e2_maze", "e3_rooms", "e4_warehouse", "e5_collapse")
SPLITS = ("train", "heldout")


class LayoutRejected(Exception):
    """The drawn layout does not meet the layout rules; draw another."""


def _rect(cx, cy, lx, ly, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[-lx, -ly], [lx, -ly], [lx, ly], [-lx, ly]]) / 2
    return corners @ np.array([[c, s], [-s, c]]) + (cx, cy)


def _disc(cx, cy, radius, sides=12, jitter=None, rng=None):
    angle = np.arange(sides) * 2 * np.pi / sides
    r = radius if jitter is None else radius * rng.uniform(1 - jitter, 1, sides)
    pts = np.stack([np.cos(angle) * r + cx, np.sin(angle) * r + cy], 1)
    if jitter is None:
        return pts
    from scipy.spatial import ConvexHull

    return pts[ConvexHull(pts).vertices]


def _prism(poly, height, material):
    return {"poly": np.round(np.asarray(poly, dtype=float), 4).tolist(), "height": float(height), "material": material}


def open_clutter(rng, arena, p):
    out = []
    for _ in range(rng.integers(p["obstacles"][0], p["obstacles"][1] + 1)):
        cx, cy = rng.uniform(0.3, arena - 0.3, 2)
        if rng.random() < p["cylinder_share"]:
            poly = _disc(cx, cy, rng.uniform(*p["cylinder_radius"]))
        else:
            poly = _rect(cx, cy, *rng.uniform(*p["box_side"], 2), rng.uniform(0, np.pi))
        out.append(_prism(poly, p["height"], str(rng.choice(p["materials"]))))
    return out


def corridor_maze(rng, arena, p):
    """Recursive-backtracker maze; opening extra walls adds the loops."""
    n, w, size = p["cells"], p["wall"], arena / p["cells"]
    closed = {(x, y, d) for x in range(n) for y in range(n) for d in (0, 1) if (x, y)[d] < n - 1}
    stack, seen = [(0, 0)], {(0, 0)}
    while stack:
        x, y = stack[-1]
        options = [
            (x + dx, y + dy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= x + dx < n and 0 <= y + dy < n and (x + dx, y + dy) not in seen
        ]
        if not options:
            stack.pop()
            continue
        nx, ny = options[rng.integers(len(options))]
        closed.discard((min(x, nx), min(y, ny), 0 if nx != x else 1))
        seen.add((nx, ny))
        stack.append((nx, ny))
    out = []
    for x, y, d in sorted(closed):
        if rng.random() < p["extra_openings"]:
            continue
        cx, cy = ((x + 1) * size, (y + 0.5) * size) if d == 0 else ((x + 0.5) * size, (y + 1) * size)
        out.append(
            _prism(
                _rect(cx, cy, *((w, size + w) if d == 0 else (size + w, w))),
                p["height"],
                str(rng.choice(p["materials"])),
            )
        )
    return out


def rooms(rng, arena, p):
    """Binary space partition; every dividing wall has a door, some have two."""
    pieces = []

    def split(x0, y0, x1, y1):
        spans = (x1 - x0, y1 - y0)
        axes = [a for a in (0, 1) if spans[a] >= 2 * p["min_room"]]
        if not axes:
            return
        axis = max(axes, key=lambda a: spans[a] + rng.uniform(0, 1))
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        at = rng.uniform(lo + p["min_room"], hi - p["min_room"])
        a, b = (y0, y1) if axis == 0 else (x0, x1)
        doors = 1 + int(rng.random() < p["extra_doors"])
        edges = np.linspace(a, b, doors + 1)
        material, start = str(rng.choice(p["materials"])), a
        for k in range(doors):
            width = rng.uniform(*p["door"])
            door = rng.uniform(edges[k] + 0.2, max(edges[k] + 0.2, edges[k + 1] - 0.2 - width))
            pieces.append((axis, at, start, door, material))
            start = door + width
        pieces.append((axis, at, start, b, material))
        if axis == 0:
            split(x0, y0, at, y1)
            split(at, y0, x1, y1)
        else:
            split(x0, y0, x1, at)
            split(x0, at, x1, y1)

    split(0.0, 0.0, arena, arena)
    out = []
    for axis, at, a, b, material in pieces:
        if b - a < 0.05:
            continue
        box = (at, (a + b) / 2, p["wall"], b - a) if axis == 0 else ((a + b) / 2, at, b - a, p["wall"])
        out.append(_prism(_rect(*box), p["height"], material))
    return out


def warehouse(rng, arena, p):
    """Parallel shelf rows cut by cross aisles; some segments are missing."""
    out, y = [], rng.uniform(*p["aisle"])
    swap = rng.random() < 0.5
    while True:
        depth = rng.uniform(*p["shelf_depth"])
        if y + depth + p["aisle"][0] > arena:
            break
        x = rng.uniform(0, p["cross_aisle"][1])
        while x < arena - 0.5:
            length = min(rng.uniform(*p["segment"]), arena - x)
            if rng.random() >= p["drop"]:
                poly = _rect(x + length / 2, y + depth / 2, length, depth)
                out.append(_prism(poly[:, ::-1][::-1] if swap else poly, p["height"], str(rng.choice(p["materials"]))))
            x += length + rng.uniform(*p["cross_aisle"])
        y += depth + rng.uniform(*p["aisle"])
    for _ in range(rng.integers(p["pallets"][0], p["pallets"][1] + 1)):
        cx, cy = rng.uniform(0.4, arena - 0.4, 2)
        out.append(_prism(_rect(cx, cy, 0.8, 0.6, rng.uniform(0, np.pi)), p["height"] / 2, p["pallet_material"]))
    return out


def collapse(rng, arena, p):
    """Fallen slabs at any angle and irregular rubble; many gaps are too narrow to use."""
    out = []
    for _ in range(rng.integers(p["slabs"][0], p["slabs"][1] + 1)):
        cx, cy = rng.uniform(0, arena, 2)
        out.append(
            _prism(
                _rect(cx, cy, rng.uniform(*p["slab_length"]), rng.uniform(*p["slab_width"]), rng.uniform(0, np.pi)),
                p["height"],
                p["materials"][0],
            )
        )
    for _ in range(rng.integers(p["rubble"][0], p["rubble"][1] + 1)):
        cx, cy = rng.uniform(0.2, arena - 0.2, 2)
        poly = _disc(cx, cy, rng.uniform(*p["rubble_radius"]), sides=7, jitter=0.5, rng=rng)
        out.append(_prism(poly, p["height"], str(rng.choice(p["materials"]))))
    return out


GENERATORS = {f.__name__: f for f in (open_clutter, corridor_maze, rooms, warehouse, collapse)}


# ---------------------------------------------------------------- grid tools


def cell_centres(size, cell):
    return (np.arange(size) + 0.5) * cell


def rasterize(prisms, size, cell):
    """True where a cell centre is inside a prism."""
    c = cell_centres(size, cell)
    x, y = np.meshgrid(c, c)
    grid = np.zeros((size, size), bool)
    for prism in prisms:
        poly = np.asarray(prism["poly"])
        edge = np.roll(poly, -1, 0) - poly
        cross = [e[0] * (y - v[1]) - e[1] * (x - v[0]) for v, e in zip(poly, edge)]
        grid |= np.all(np.stack(cross) >= 0, 0) | np.all(np.stack(cross) <= 0, 0)
    return grid


def obstacle_distance(occupied, cell):
    """Distance from each cell centre to the nearest obstacle or arena wall surface (0 inside obstacles)."""
    padded = np.pad(occupied, 1, constant_values=True)
    return np.maximum(distance_transform_edt(~padded)[1:-1, 1:-1] - 0.5, 0) * cell


def geodesic(drivable, sources, cell):
    """Shortest drivable path length (m) from every cell to each source cell; [S, size, size].

    16-connected Dijkstra, so lengths are at most 2.7% above the true ones. Cells that are not
    drivable take the value of the nearest drivable cell plus the distance to it, which keeps the
    field continuous for a rover that hugs a wall.
    """
    size = len(drivable)
    index = np.arange(size * size).reshape(size, size)
    rows, cols, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (2, -1), (1, -2)):
        a = np.s_[0 : size - dy, max(0, -dx) : size - max(0, dx)]
        b = np.s_[dy:size, max(0, dx) : size + min(0, dx)]
        ok = drivable[a] & drivable[b]
        rows.append(index[a][ok])
        cols.append(index[b][ok])
        costs.append(np.full(ok.sum(), np.hypot(dx, dy) * cell))
    graph = coo_array((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), (size**2,) * 2).tocsr()
    sources = np.asarray(sources)
    dist = dijkstra(graph, directed=False, indices=index[sources[:, 0], sources[:, 1]]).reshape(-1, size, size)
    off, near = distance_transform_edt(~drivable, return_indices=True)
    return (dist[:, near[0], near[1]] + off * cell).astype(np.float32)


# ---------------------------------------------------------------- layouts


def make_layout(generator, params, cfg, seed_words):
    """One valid layout: (json-able dict, grids). Redraws until every layout rule holds."""
    size = round(cfg["arena"] / cfg["cell"])
    for attempt in range(cfg["max_tries"]):
        rng = np.random.default_rng([*seed_words, attempt])
        try:
            prisms = GENERATORS[generator](rng, cfg["arena"], params)
            points, grids = _place(rng, rasterize(prisms, size, cfg["cell"]), cfg)
        except LayoutRejected:
            continue
        layout = {"prisms": prisms, "attempt": attempt, **points}
        layout["hash"] = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:16]
        return layout, grids
    raise RuntimeError(f"no valid {generator} layout after {cfg['max_tries']} tries (seed {seed_words})")


def wide_enough(clear, cfg):
    """Half the narrowest passage on each side, so every path used is at least that wide."""
    return clear >= cfg["min_passage"] / 2 - 1e-6


def _place(rng, occupied, cfg):
    cell = cfg["cell"]
    clear = obstacle_distance(occupied, cell)
    regions, _ = label(wide_enough(clear, cfg), np.ones((3, 3)))
    counts = np.bincount(regions.ravel())[1:]
    if not len(counts) or counts.max() < cfg["min_free_component"] * counts.sum():
        raise LayoutRejected
    drivable = regions == counts.argmax() + 1
    cells = np.argwhere(drivable)
    sites = np.argwhere(clear >= cfg["base_station_margin"])
    base = sites[rng.choice(len(sites), cfg["base_station_candidates"], replace=False)]
    centres = cell_centres(len(occupied), cell)
    xy = lambda rc: np.stack([centres[rc[..., 1]], centres[rc[..., 0]]], -1)
    goals, starts, fields = [], [], []
    for goal in rng.permutation(cells)[: 10 * cfg["goals"]]:
        field = geodesic(drivable, goal[None], cell)[0]
        path = field[cells[:, 0], cells[:, 1]]
        straight = np.linalg.norm(xy(cells) - xy(goal), axis=1)
        ok = cells[(path >= cfg["min_path"]) & (path >= cfg["min_path_ratio"] * straight)]
        if len(ok) < cfg["starts"]:
            continue
        goals.append(xy(goal))
        starts.append(xy(ok[rng.choice(len(ok), cfg["starts"], replace=False)]))
        fields.append(field)
        if len(goals) == cfg["goals"]:
            points = {"base_stations": xy(base).round(4).tolist()}
            return points, {
                "occupied": occupied,
                "clear": clear.astype(np.float32),
                "goals": np.float32(goals),
                "starts": np.float32(starts),
                "geodesic": np.stack(fields),
            }
    raise LayoutRejected


def split_ids(cfg, split):
    return np.arange(cfg["train"]) if split == "train" else cfg["train"] + np.arange(cfg["heldout"])


def build(env_cfg, cfg, out_dir):
    """Writes layouts.json and grids.npz for one environment type."""
    env = ENVIRONMENTS.index(env_cfg["env_name"].removeprefix("app_"))
    layouts, grids = [], []
    for i in range(cfg["train"] + cfg["heldout"]):
        layout, grid = make_layout(env_cfg["generator"], env_cfg["params"], cfg, (cfg["seed"], env, i))
        layouts.append({"id": i, "split": SPLITS[i >= cfg["train"]], **layout})
        grids.append(grid)
    out_dir = Path(out_dir)
    save_npz(out_dir / "grids.npz", {k: np.stack([g[k] for g in grids]) for k in grids[0]})
    atomic_write_text(
        out_dir / "layouts.json",
        json.dumps(
            {
                "env_name": env_cfg["env_name"],
                "generator": env_cfg["generator"],
                "params": env_cfg["params"],
                "config": cfg,
                "layouts": layouts,
            }
        ),
    )
    return layouts


def save_npz(path, arrays):
    data = io.BytesIO()
    np.savez_compressed(data, **arrays)
    atomic_write_bytes(path, data.getvalue())


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_assets(directory, need_radio=True):
    """layouts.json + grids.npz + radio.npz of one environment type, with their file hashes."""
    directory = Path(directory)
    meta = json.loads((directory / "layouts.json").read_text())
    with np.load(directory / "grids.npz", allow_pickle=False) as data:
        assets = {k: data[k] for k in data.files}
    names = ["layouts.json", "grids.npz"]
    if need_radio:
        with np.load(directory / "radio.npz", allow_pickle=False) as data:
            if data["layout_hashes"].tolist() != [x["hash"] for x in meta["layouts"]]:
                raise ValueError(f"{directory}: radio.npz was built from other layouts; rebuild it")
            assets["rssi"] = data["rssi_dbm"]
            assets["base_stations"] = data["base_stations"]
            assets["tx_power_dbm"] = float(data["tx_power_dbm"])
        names.append("radio.npz")
    assets["layouts"], assets["config"] = meta["layouts"], meta["config"]
    assets["sha256"] = {n: file_sha256(directory / n) for n in names}
    return assets


def collision_mesh(layouts, cfg):
    """One static mesh with every arena on a square grid of tiles, and each tile's origin [L, 2]."""
    import trimesh

    arena, pitch = cfg["arena"], cfg["arena"] + cfg["tile_gap"]
    side = int(np.ceil(np.sqrt(len(layouts))))
    # Centred on the world origin, so float32 positions stay accurate.
    origins = np.stack(np.divmod(np.arange(len(layouts)), side)[::-1], 1) * pitch - side * pitch / 2
    parts = []
    for layout, origin in zip(layouts, origins):
        height = max([1.0, *(p["height"] for p in layout["prisms"])])
        for prism in [*layout["prisms"], *outer_walls(arena, height)]:
            parts.append(extrude(prism, origin))
    return trimesh.util.concatenate(parts), origins.astype(np.float32)


def outer_walls(arena, height, thickness=0.2, material="concrete"):
    mid, far, span = arena / 2, arena + thickness / 2, arena + 2 * thickness
    boxes = (
        (mid, -thickness / 2, span, thickness),
        (mid, far, span, thickness),
        (-thickness / 2, mid, thickness, span),
        (far, mid, thickness, span),
    )
    return [_prism(_rect(*b), height, material) for b in boxes]


def extrude(prism, origin=(0.0, 0.0)):
    import trimesh

    poly = np.asarray(prism["poly"]) + origin
    # 1 cm into the floor, so the bottom face never lies on the ground plane.
    pts = np.concatenate([np.c_[poly, np.full(len(poly), z)] for z in (-0.01, prism["height"])])
    return trimesh.convex.convex_hull(pts)
