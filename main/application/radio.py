"""Offline radio maps with Sionna RT (NVlabs/sionna-rt, Apache-2.0), one per (layout, base station).

Runs in its own environment (requirements-app-radio.txt). Writes radio.npz: received power in dBm on
the layout grid. One transmit power per environment type is chosen so that the mean dead-zone share
of the free area hits radio.dead_zone_target; it is a stand-in for a longer link, not a real radio.
"""

import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

from application.layouts import extrude, load_assets, outer_walls, save_npz

NO_POWER = 1e-30


def path_gain(layout, arena, cell, cfg):
    """Path gain [base station, y, x] of one layout (linear)."""
    import mitsuba as mi
    import sionna.rt as rt
    import trimesh

    scene = rt.load_scene()
    scene.frequency = float(cfg["frequency"])
    prisms = [*layout["prisms"], *outer_walls(arena, cfg["ceiling_height"])]
    slabs = [trimesh.creation.box((arena + 1, arena + 1, 0.1)) for _ in range(2)]
    for slab, z in zip(slabs, (-0.05, cfg["ceiling_height"] + 0.05)):
        slab.apply_translation((arena / 2, arena / 2, z))
    meshes = {("floor", "concrete"): slabs}  # floor and ceiling
    for prism in prisms:
        meshes.setdefault(("walls", prism["material"]), []).append(extrude(prism))
    with tempfile.TemporaryDirectory() as tmp:
        objects = []
        for (part, material), group in meshes.items():
            path = f"{tmp}/{part}_{material}.ply"
            trimesh.util.concatenate(group).export(path)
            # Walls are closed solids: rays cross two faces, so each face carries half of the wall.
            thickness = cfg["floor_thickness"] if part == "floor" else cfg["face_thickness"]
            objects.append(
                rt.SceneObject(
                    fname=path,
                    name=f"{part}_{material}",
                    radio_material=rt.ITURadioMaterial(f"mat_{part}_{material}", material, thickness=thickness),
                )
            )
        scene.edit(add=objects)
        scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        for i, (x, y) in enumerate(layout["base_stations"]):
            scene.add(rt.Transmitter(f"bs{i}", position=[x, y, cfg["tx_height"]]))
        radio_map = rt.RadioMapSolver()(
            scene,
            center=mi.Point3f(arena / 2, arena / 2, cfg["rx_height"]),
            orientation=mi.Point3f(0, 0, 0),
            size=mi.Point2f(arena, arena),
            cell_size=mi.Point2f(cell, cell),
            max_depth=int(cfg["max_depth"]),
            samples_per_tx=int(cfg["samples_per_tx"]),
            diffraction=bool(cfg["diffraction"]),
            edge_diffraction=bool(cfg["diffraction"]),
            seed=layout["id"] + 1,
        )
        return np.array(radio_map.path_gain)


def local_mean_db(gain, free, window):
    """Local-mean path gain in dB: linear power averaged over the free cells of a small window.

    An RSSI reading is a local mean over a few wavelengths (12.5 cm at 2.4 GHz); this also removes the
    ray tracer's sampling speckle."""
    weight = uniform_filter(free.astype(float), window, mode="constant")
    power = np.stack([uniform_filter(np.where(free, g, 0.0), window, mode="constant") for g in gain])
    return 10 * np.log10(np.maximum(power / np.maximum(weight, 1e-9), NO_POWER))


def transmit_power(gain, free, threshold, target):
    """TX power (dBm) at which the mean over maps of the free-area share below threshold is `target`."""
    lo, hi = -200.0, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if dead_share(gain + mid, free, threshold).mean() > target else (lo, mid)
    return hi


def dead_share(rssi, free, threshold):
    """[layout, base station] share of the free area below threshold."""
    free = free[:, None]
    return ((rssi < threshold) & free).sum((2, 3)) / free.sum((2, 3))


def fill_obstacles(rssi, occupied):
    """Cells inside obstacles take the nearest free cell's value, so interpolation near walls stays physical."""
    near = distance_transform_edt(occupied, return_distances=False, return_indices=True)
    return rssi[..., near[0], near[1]]


def build(directory, cfg, threshold):
    assets = load_assets(directory, need_radio=False)
    layouts, arena, cell = assets["layouts"], assets["config"]["arena"], assets["config"]["cell"]
    start, gain = time.time(), []
    for layout in layouts:
        free = ~assets["occupied"][len(gain)]
        gain.append(local_mean_db(path_gain(layout, arena, cell, cfg), free, int(cfg["mean_window_cells"])))
        if len(gain) % 25 == 0:
            print(
                f"[radio] {Path(directory).name}: {len(gain)}/{len(layouts)} layouts, "
                f"{(time.time() - start) / len(gain):.1f} s each",
                flush=True,
            )
    gain = np.stack(gain).astype(np.float32)
    free = ~assets["occupied"]
    power = transmit_power(gain, free, threshold, cfg["dead_zone_target"])
    rssi = np.maximum(gain + power, cfg["floor_dbm"])
    share = dead_share(rssi, free, threshold)
    lo, hi = cfg["dead_zone_range"]
    outside = np.maximum(np.maximum(lo - share, share - hi), 0)
    keep = np.argsort(outside, axis=1, kind="stable")[:, : assets["config"]["base_stations"]]
    pick = lambda x: np.take_along_axis(x, keep.reshape(*keep.shape, *[1] * (x.ndim - 2)), 1)
    rssi, share = pick(rssi), pick(share)
    rssi = np.stack([fill_obstacles(r, o) for r, o in zip(rssi, assets["occupied"])]).astype(np.float32)
    save_npz(
        Path(directory) / "radio.npz",
        {
            "rssi_dbm": rssi,
            "tx_power_dbm": power,
            "dead_share": share,
            "base_stations": pick(np.array([x["base_stations"] for x in layouts], np.float32)),
            "layout_hashes": np.array([x["hash"] for x in layouts]),
        },
    )
    inside = ((share >= lo) & (share <= hi)).mean()
    print(
        f"[radio] {Path(directory).name}: TX power {power:.1f} dBm; dead-zone share mean {share.mean():.2f}, "
        f"5-95% {np.percentile(share, 5):.2f}-{np.percentile(share, 95):.2f}; "
        f"{inside:.0%} of maps inside {lo:.0%}-{hi:.0%}",
        flush=True,
    )
    return share
