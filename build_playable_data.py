"""
Renders clean, enemy-free E1M1 Hangar-to-Nukage 3D rail frames from DOOM1.WAD
so live shootable OAM sprite enemies pop cleanly against the 3D environment,
and compiles both MMC3 (15 frames) and MMC5 (30 frames) sequences.
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import List

import numpy as np

from nes_compiler import compile_mmc3_sequence, compile_mmc5_sequence
from wad_renderer import DoomMap, DoomSoftwareRenderer, WadFile, generate_e1m1_rail_keyframes


def resolve_wad_path(explicit: str | None = None) -> str:
    candidates = [explicit] if explicit else []
    candidates += [
        os.environ.get("DOOM_WAD"),
        "doom1.wad",
        "DOOM1.WAD",
        os.path.join("assets", "doom1.wad"),
        os.path.join("assets", "DOOM1.WAD"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return str(Path(c).resolve())
    raise FileNotFoundError(
        "Could not find DOOM Shareware WAD (doom1.wad).\n"
        "Place doom1.wad in the repository root (or assets/doom1.wad), or pass --wad <path>."
    )


def build_data(wad_path: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)

    wad = WadFile(wad_path)
    dmap = DoomMap(wad, "E1M1")
    renderer = DoomSoftwareRenderer(wad, dmap, width=256, height=160, fov_deg=86.0)

    # Render clean 3D architecture (render_things=False so no frozen enemies are baked into the walls!)
    kfs_3 = generate_e1m1_rail_keyframes(15)
    kfs_5 = generate_e1m1_rail_keyframes(30)

    print("Rendering 15 clean E1M1 frames for playable MMC3 build...")
    frames_3: List[np.ndarray] = [renderer.render_frame(x, y, a, render_things=False)[0] for x, y, a in kfs_3]

    print("Rendering 30 clean E1M1 frames for playable MMC5 build...")
    frames_5: List[np.ndarray] = [renderer.render_frame(x, y, a, render_things=False)[0] for x, y, a in kfs_5]

    print("Compiling MMC3 Scanline-Split...")
    seq_mmc3 = compile_mmc3_sequence(frames_3, band_rows=5)
    print("  MMC3:", seq_mmc3.stats)

    print("Compiling MMC5 ExGrafix...")
    seq_mmc5 = compile_mmc5_sequence(frames_5, max_tiles=14000, merge_thresh=4)
    print("  MMC5:", seq_mmc5.stats)

    pkl_path = os.path.join(out_dir, "playable_sequences.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"mmc3": seq_mmc3, "mmc5": seq_mmc5}, f)
    print(f"Saved {pkl_path}!")
    return pkl_path


def main():
    p = argparse.ArgumentParser(description="Render E1M1 keyframes and compile MMC3/MMC5 NES tile data.")
    p.add_argument("--wad", default=None, help="Path to user-supplied doom1.wad")
    p.add_argument("--out", default="output", help="Output directory (default: ./output)")
    args = p.parse_args()
    build_data(resolve_wad_path(args.wad), args.out)


if __name__ == "__main__":
    main()
