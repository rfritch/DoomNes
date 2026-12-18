# DOOM on a Stock 1985 NES — Offline WAD-to-NES Compiler & Playable 6502 Engine

**Watch the full engineering documentary on ImpossibleSilicon:**
https://www.youtube.com/watch?v=cCIaQYCGdBA

An open-source Python WAD-to-NES compiler, custom 6502 assembler (`Asm6502`), and playable rail-shooter engine that compiles DOOM's iconic **E1M1 (Hangar -> Computer Room -> Nukage Zigzag Bridge)** into genuine **320 KB iNES ROMs** running natively on an **unmodified 1985 Nintendo Entertainment System** (1.79 MHz 6502 CPU, 2 KB internal RAM, zero coprocessors/Raspberry Pis inside the cartridge).

Inspired by **Oblo the Gnome's** retro-engineering breakthrough, this project builds **two** distinct hardware-accurate cartridge targets from the same pipeline:

| Build Target | Mapper | Keyframes | Graphics Technique | Hardware Compatibility |
|---|---|---|---|---|
| `doom_rail_mmc5.nes` | **MMC5 (Mapper 5)** | 30 smooth frames | 8×8 per-tile **ExGrafix** attributes + 16,384-tile codebook | Accurate emulators (**Mesen** recommended) & MMC5-capable flash carts |
| `doom_rail_mmc3.nes` | **MMC3 (Mapper 4)** | 15 frames | Mid-frame **scanline IRQ** CHR bank-switching | Standard emulators (Mesen, FCEUX) & standard physical MMC3 / EverDrive N8 carts |

![Live Mesen MMC3 vs MMC5 Gameplay Comparison](docs/live_mesen_mmc3_vs_mmc5.gif)

---

## Features Running Natively in ~2.7 KB of 6502 Machine Code
- **3 E1M1 Combat Arenas:** Spawn Blue Carpet -> Computer Room -> Green Nukage Zigzag Bridge with smooth automatic 3D corridor glides between waves.
- **15 Live Shootable OAM Enemies:** Zombiemen & Imps quantized from `DOOM1.WAD` sprites with cover timing, weapon-raise telegraphs, attack timers, and hit/death splats.
- **Live VBlank-Updated HUD:** Real-time `AMMO`, `HEALTH`, and `KILLS` counters + 2-palette OAM Shotgun with recoil & muzzle flash.
- **Dual Controls (Gamepad + NES Zapper!):** Play with a standard NES controller/keyboard **or** an authentic **Port-2 NES Zapper** light gun (1-frame white hitbox flash + `$4017` light-sense polling).
- **2A03 Chiptune Audio:** Driving E1M1-inspired Triangle + Pulse 2 bassline and 5 hardware SFX.

![PC vs NES MMC3 vs NES MMC5 Frame Comparison](docs/comparison_pc_vs_mmc3_vs_mmc5.png)

---

## Quick Start: Build Both `.nes` ROMs Locally (~15 Seconds)

> **Why aren't `.nes` binaries or `DOOM1.WAD` committed to this repo?**
> To respect id Software / ZeniMax copyright, this repository contains **100% original compiler & 6502 engine source code only**—no copyrighted DOOM textures, sprites, or WAD data. Supply your own copy of the 1993 DOOM Shareware WAD (`doom1.wad`) and build both playable `.nes` ROMs locally in one command.

### 1. Install Python dependencies (Python 3.10+)
```bash
git clone https://github.com/rfritch/DoomNes.git
cd DoomNes
pip install -r requirements.txt
```

### 2. Supply your own `doom1.wad` and build
Drop `doom1.wad` (DOOM Shareware v1.9) into the repo root (or pass `--wad <path>`):

```bash
python build_roms.py --wad path/to/doom1.wad
```

This generates two bootable 320 KB iNES ROMs in `output/`:
- `output/doom_rail_mmc5.nes` (MMC5 ExGrafix — **recommended in Mesen**)
- `output/doom_rail_mmc3.nes` (MMC3 Scanline IRQ — standard cart / EverDrive compatible)

### 3. Play in an Emulator (or Flash Cart)
- **Recommended Emulator:** [Mesen](https://www.mesen.ca/) (best cycle-accurate MMC5 ExGrafix, MMC3 scanline IRQ, and Port-2 Zapper mouse emulation).
- **Controls:**
  - **D-Pad / Arrow Keys:** Move crosshair
  - **A Button:** Fire shotgun
  - **B Button:** Reload (`AMMO 08`)
  - **Port-2 NES Zapper:** Enable *Zapper* in Mesen Port 2 input settings and click directly on enemies to shoot!

---

## Repository Architecture
- `build_roms.py` — One-command CLI to compile `doom1.wad` into both playable `.nes` ROMs.
- `wad_renderer.py` — Pure-Python DOOM WAD parser & 3D BSP software renderer for E1M1 keyframes.
- `nes_compiler.py` — Mesen-calibrated 2C02 NTSC palette quantizer, 2bpp planar CHR encoder, MMC3 scanline-band splitter, and MMC5 ExGrafix tile-codebook deduplicator.
- `playable_rom_builder.py` — Full playable 6502 rail-shooter engine (enemies, AI waves, HUD, shotgun OAM, 2A03 music/SFX, Zapper support) emitting both MMC3 and MMC5 iNES ROMs.
- `rom_builder.py` — Custom Python 6502 macro assembler (`Asm6502`) and non-interactive flythrough ROM builder.
- `build_playable_data.py` — Standalone tile-compilation step (writes `output/playable_sequences.pkl`).
- `generate_comparison.py` — Generates PC vs. MMC3 vs. MMC5 visual comparison sheets & GIFs.
- `mesen_verify.lua` — Mesen2 Lua verification script for automated emulator frame captures.

---

## Credits & Legal
- **Documentary & Repo:** [ImpossibleSilicon on YouTube](https://www.youtube.com/@impossiblesilicon)
- **Inspiration:** Oblo the Gnome's NES DOOM / BX3D ExGrafix architecture research.
- **License:** Original Python & 6502 code in this repository is released under the [MIT License](LICENSE). *DOOM* and `DOOM1.WAD` are © id Software / ZeniMax Media Inc. and are not included in this repository.
