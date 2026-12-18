"""One-command builder for both playable Stock-1985-NES DOOM E1M1 Rail-Shooter ROMs (MMC3 & MMC5).

Usage:
    python build_roms.py --wad path/to/doom1.wad
"""

from __future__ import annotations

import argparse
import os
import pickle

from build_playable_data import build_data, resolve_wad_path
from playable_rom_builder import build_playable_mmc3, build_playable_mmc5
from wad_renderer import WadFile


def main() -> None:
    p = argparse.ArgumentParser(
        description="Compile E1M1 from your own DOOM1.WAD into playable NES MMC3 and MMC5 ROMs."
    )
    p.add_argument(
        "--wad",
        default=None,
        help="Path to your DOOM Shareware WAD (doom1.wad). Auto-detects ./doom1.wad or ./assets/doom1.wad if omitted.",
    )
    p.add_argument(
        "--out",
        default="output",
        help="Output directory for generated .nes ROMs (default: ./output)",
    )
    p.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Skip WAD rendering/quantization if output/playable_sequences.pkl already exists.",
    )
    args = p.parse_args()

    wad_path = resolve_wad_path(args.wad)
    os.makedirs(args.out, exist_ok=True)
    pkl_path = os.path.join(args.out, "playable_sequences.pkl")

    if not (args.reuse_cache and os.path.isfile(pkl_path)):
        build_data(wad_path, args.out)
    else:
        print(f"Reusing cached compiled tile sequences from {pkl_path}")

    wad = WadFile(wad_path)
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    mmc5_out = os.path.join(args.out, "doom_rail_mmc5.nes")
    mmc3_out = os.path.join(args.out, "doom_rail_mmc3.nes")
    build_playable_mmc5(data["mmc5"], wad, mmc5_out)
    build_playable_mmc3(data["mmc3"], wad, mmc3_out)

    print("\nDone! Load either ROM in Mesen (recommended for full MMC5 ExGrafix accuracy):")
    print(f"  - MMC5 (Mapper 5, 30 frames, 8x8 ExGrafix):  {mmc5_out}")
    print(f"  - MMC3 (Mapper 4, 15 frames, scanline IRQ):  {mmc3_out}")


if __name__ == "__main__":
    main()
