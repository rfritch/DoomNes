"""
Full Playable NES DOOM E1M1 Rail-Shooter ROM Builder (BOTH MMC5 ExGrafix & MMC3 Physical Cart!).

Features 100% genuine stock-NES playable arcade gameplay:
  - 3 E1M1 Combat Arenas (Spawn Blue Carpet -> Computer Room -> Green Nukage Zigzag Bridge)
  - 15 live shootable OAM sprite enemies across 3 waves (real DOOM1.WAD Zombiemen & Imps!)
    with cover spots, weapon-raise telegraph warnings, attack timers, and crimson death splats
  - Smooth automatic 3D corridor glides between arenas once you clear each wave!
  - Live updating HUD counters (AMMO 08, HEALTH 100, KILLS 00) updated in VBlank
  - Sleek 2-palette black/steel/wood OAM Doom Shotgun with recoil & muzzle flash
  - Dual controls: Keyboard / Gamepad crosshair + A to shoot + B to reload, AND authentic
    Port-2 NES Zapper light-gun target detection (1-frame white hitbox flash + $4017 poll)!
  - Driving E1M1-inspired 2A03 chiptune metal bassline (Triangle + Pulse 2) + 5 distinct SFX!
"""

from __future__ import annotations

import os
import pickle
import struct
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from nes_compiler import (
    DOOM_BG_PALETTE_RED,
    NES_PALETTE,
    CompiledSequence,
    encode_chr_tile,
    quantize_frame_to_nes,
)
from rom_builder import Asm6502, pack_mmc3_frame_attributes
from wad_renderer import WadFile


# ==============================================================================
# 1. Crisp 8x8 Bold Pixel Digit Font (0..9) for Live Updating HUD Counters!
# ==============================================================================
DIGIT_PATTERNS = {
    0: [
        "01111100",
        "11000110",
        "11001110",
        "11010110",
        "11100110",
        "11000110",
        "01111100",
        "00000000",
    ],
    1: [
        "00111000",
        "01111000",
        "00011000",
        "00011000",
        "00011000",
        "00011000",
        "01111110",
        "00000000",
    ],
    2: [
        "01111100",
        "11000110",
        "00000110",
        "00111100",
        "01100000",
        "11000000",
        "11111110",
        "00000000",
    ],
    3: [
        "01111100",
        "11000110",
        "00000110",
        "00111100",
        "00000110",
        "11000110",
        "01111100",
        "00000000",
    ],
    4: [
        "00011100",
        "00111100",
        "01101100",
        "11001100",
        "11111110",
        "00001100",
        "00001100",
        "00000000",
    ],
    5: [
        "11111110",
        "11000000",
        "11111100",
        "00000110",
        "00000110",
        "11000110",
        "01111100",
        "00000000",
    ],
    6: [
        "01111100",
        "11000000",
        "11111100",
        "11000110",
        "11000110",
        "11000110",
        "01111100",
        "00000000",
    ],
    7: [
        "11111110",
        "00000110",
        "00001100",
        "00011000",
        "00110000",
        "00110000",
        "00110000",
        "00000000",
    ],
    8: [
        "01111100",
        "11000110",
        "11000110",
        "01111100",
        "11000110",
        "11000110",
        "01111100",
        "00000000",
    ],
    9: [
        "01111100",
        "11000110",
        "11000110",
        "01111110",
        "00000110",
        "00001100",
        "01111000",
        "00000000",
    ],
}


def build_playable_hud(wad: WadFile) -> Tuple[bytes, bytes, bytes, bytes]:
    """
    Builds the 256x64 NES Doom HUD CHR bank (<=240 tiles) + reserves tiles $F0..$F9 for live
    bright-green 0..9 digits!
    Live digit tile cells (all on tile row 23 = HUD row 3, so $22E0+col):
      - AMMO (2 digits):   cols 2, 3    ($22E2, $22E3)
      - HEALTH (3 digits): cols 8, 9, 10 ($22E8, $22E9, $22EA)
      - KILLS (2 digits):  cols 21, 22  ($22F5, $22F6)
    """
    hud = Image.new("RGB", (256, 64), (0, 0, 0))
    stbar = wad.decode_patch("STBAR")
    if stbar is not None:
        pw, ph, _, _, pimg = stbar
        rgb = np.zeros((ph, pw, 3), dtype=np.uint8)
        m = pimg >= 0
        rgb[m] = wad.palette[pimg[m]]
        hud.paste(Image.fromarray(rgb).resize((256, 44), Image.Resampling.NEAREST), (0, 12))

    d = ImageDraw.Draw(hud)
    d.rectangle([0, 0, 255, 11], fill=(0, 0, 0))
    d.line([(0, 11), (255, 11)], fill=(173, 173, 173))
    d.rectangle([0, 56, 255, 63], fill=(0, 0, 0))
    d.text((6, 1), "DOOM E1M1  S:FIRE  A:RELOAD", fill=(153, 78, 0))

    # Crisp 16x16-aligned recessed black boxes for AMMO (x=16..32), HEALTH (x=64..88), KILLS (x=168..184)
    # Aligned to 16px boundaries so MMC3 16x16 attribute blocks cleanly assign Palette 2 (Acid Green)!
    d.rectangle([12, 16, 36, 36], fill=(0, 0, 0), outline=(0, 82, 0))
    d.rectangle([60, 16, 92, 36], fill=(0, 0, 0), outline=(0, 82, 0))
    d.rectangle([164, 16, 188, 36], fill=(0, 0, 0), outline=(0, 82, 0))

    # Clean labels below KILLS box (replacing ARMOR with KILLS so player tracks score!)
    d.rectangle([156, 40, 200, 52], fill=(79, 79, 79))
    d.text((160, 41), "KILLS", fill=(173, 173, 173))

    # Iconic Doomguy face centered cleanly
    d.rectangle([111, 14, 145, 52], fill=(0, 0, 0), outline=(102, 102, 102))
    face = wad.decode_patch("STFST01")
    if face is not None:
        fw, fh, _, _, fimg = face
        frgb = np.zeros((fh, fw, 4), dtype=np.uint8)
        fm = fimg >= 0
        frgb[fm, :3] = wad.palette[fimg[fm]]
        frgb[fm, 3] = 255
        hud.paste(Image.fromarray(frgb, "RGBA").resize((28, 34), Image.Resampling.NEAREST), (114, 16))

    hud_rgb = np.array(hud, dtype=np.uint8)
    hud_pals = DOOM_BG_PALETTE_RED.copy()
    hud_pals[3] = hud_pals[0]
    px_2bpp, tile_pal = quantize_frame_to_nes(hud_rgb, hud_pals, block_mode="mmc3", dither_strength=14.0)
    tile_pal[tile_pal == 3] = 0

    # Force the 16x16 attribute blocks covering our live digit boxes to Palette 2 (Acid Green $0A/$1A/$2A)!
    for bx in (1, 4, 5, 10, 11):  # 16px cols covering cols 2..3, 8..10, 20..22
        tile_pal[2:4, bx * 2 : (bx + 1) * 2] = 2

    chr_tiles: List[bytes] = []
    tile_map: Dict[bytes, int] = {}
    nt = bytearray()
    exram_pals = bytearray()

    for ty in range(8):
        for tx in range(32):
            tb = encode_chr_tile(px_2bpp[ty * 8 : (ty + 1) * 8, tx * 8 : (tx + 1) * 8])
            idx = tile_map.get(tb)
            if idx is None:
                if len(chr_tiles) >= 240:
                    idx = 0
                else:
                    idx = len(chr_tiles)
                    tile_map[tb] = idx
                    chr_tiles.append(tb)
            nt.append(idx)
            exram_pals.append(int(tile_pal[ty, tx]))

    # Pad up to tile $F0 (240), then write crisp 0..9 digit tiles at $F0..$F9!
    while len(chr_tiles) < 240:
        chr_tiles.append(b"\x00" * 16)
    for digit in range(10):
        arr = np.zeros((8, 8), dtype=np.uint8)
        for r, row_s in enumerate(DIGIT_PATTERNS[digit]):
            for c, ch in enumerate(row_s):
                if ch == "1":
                    arr[r, c] = 3  # Brightest color in Palette 2 = $2A Neon Acid Green!
        chr_tiles.append(encode_chr_tile(arr))
    while len(chr_tiles) < 256:
        chr_tiles.append(b"\x00" * 16)

    chr_4kb = b"".join(chr_tiles)

    attr = bytearray()
    for arow in range(2):
        for acol in range(8):
            ty0, tx0 = arow * 4, acol * 4
            tl = int(tile_pal[ty0, tx0]) & 3
            tr = int(tile_pal[ty0, tx0 + 2]) & 3
            bl = int(tile_pal[ty0 + 2, tx0]) & 3
            br = int(tile_pal[ty0 + 2, tx0 + 2]) & 3
            attr.append(tl | (tr << 2) | (bl << 4) | (br << 6))

    return chr_4kb, bytes(nt), bytes(attr), bytes(exram_pals)


# ==============================================================================
# 2. Full Playable OAM Sprite Bank: Crosshair + Shotgun + Real Doom Enemies!
# ==============================================================================
def _quantize_wad_sprite_2x3(wad: WadFile, lump_name: str, nes_colors: List[int]) -> List[bytes]:
    """Extracts a DOOM1.WAD sprite lump and quantizes it cleanly to 16x24 (2x3 = 6 NES OAM tiles)."""
    patch = wad.decode_patch(lump_name)
    if patch is None:
        return [b"\x00" * 16] * 6
    pw, ph, _, _, pimg = patch
    rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    m = pimg >= 0
    rgba[m, :3] = wad.palette[pimg[m]]
    rgba[m, 3] = 255
    # Preserve aspect ratio cleanly inside 16x24 anchored at bottom
    scale = min(16.0 / pw, 24.0 / ph)
    nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
    resized = Image.fromarray(rgba, "RGBA").resize((nw, nh), Image.Resampling.NEAREST)
    canvas = Image.new("RGBA", (16, 24), (0, 0, 0, 0))
    canvas.paste(resized, ((16 - nw) // 2, 24 - nh))
    sp = np.array(canvas)

    pal_rgb = NES_PALETTE[nes_colors].astype(np.float32)  # 3 visible colors (1, 2, 3)
    px = np.zeros((24, 16), dtype=np.uint8)
    vis = sp[:, :, 3] > 128
    if np.any(vis):
        pix = np.clip(sp[vis, :3].astype(np.float32) * 1.15, 0.0, 255.0)
        dists = np.sum((pix[:, None, :] - pal_rgb[None, :, :]) ** 2, axis=2)
        px[vis] = (np.argmin(dists, axis=1) + 1).astype(np.uint8)

    out = []
    for ty in range(3):
        for tx in range(2):
            out.append(encode_chr_tile(px[ty * 8 : (ty + 1) * 8, tx * 8 : (tx + 1) * 8]))
    return out


def build_playable_sprite_bank(wad: WadFile) -> Tuple[bytes, List[Tuple[int, int, int, int]]]:
    """
    Creates the 4KB OAM Sprite CHR Bank + compact non-empty Shotgun sprite list [(dx, dy, tile, pal), ...]:
      - $01: Crosshair reticle
      - $02: Muzzle flash burst
      - $03: Enemy incoming-shot warning '!' spark
      - $04: Solid 8x8 white Zapper light-gun hitbox block!
      - $10..$2F: Trimmed non-empty 2-palette Doom Shotgun (SHTGA0) (~18-24 OAM sprites!)
      - $40..$45: Zombieman Idle (POSSA1)       [16x24]
      - $46..$4B: Zombieman Firing (POSSF1)     [16x24]
      - $4C..$51: Zombieman Death Splat (POSSI0)[16x24]
      - $54..$59: Imp Charge (TROOA1)           [16x24]
      - $5A..$5F: Imp Fireball Pose (TROOG1)    [16x24]
      - $60..$65: Imp Death Splat (TROOJ0)      [16x24]
    """
    tiles = [b"\x00" * 16 for _ in range(256)]

    # $01: Crosshair reticle
    ch = np.zeros((8, 8), dtype=np.uint8)
    for i in (0, 1, 6, 7):
        ch[3, i] = 3; ch[4, i] = 3; ch[i, 3] = 3; ch[i, 4] = 3
    ch[3, 3] = 2; ch[4, 4] = 2
    tiles[1] = encode_chr_tile(ch)

    # $02: Muzzle flash burst
    mf = np.zeros((8, 8), dtype=np.uint8)
    for y in range(8):
        for x in range(8):
            d = abs(x - 3.5) + abs(y - 3.5)
            mf[y, x] = 3 if d < 2.5 else (2 if d < 4.5 else 0)
    tiles[2] = encode_chr_tile(mf)

    # $03: Crisp '!' Enemy Warning icon
    ex = np.zeros((8, 8), dtype=np.uint8)
    ex[0:5, 3:5] = 3
    ex[6:8, 3:5] = 2
    tiles[3] = encode_chr_tile(ex)

    # $04: Solid bright white 8x8 tile for real Port-2 NES Zapper light-gun detection!
    tiles[4] = encode_chr_tile(np.full((8, 8), 3, dtype=np.uint8))

    # $10..$2F: Trimmed sleek Doom Shotgun (SHTGA0) — only emit non-empty tiles!
    sg_entries: List[Tuple[int, int, int, int]] = []  # (x, y, tile_id, pal)
    patch = wad.decode_patch("SHTGA0")
    if patch is not None:
        pw, ph, _, _, pimg = patch
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        m = pimg >= 0
        rgba[m, :3] = wad.palette[pimg[m]]
        rgba[m, 3] = 255
        scale = min(48.0 / pw, 48.0 / ph)
        nw, nh = int(round(pw * scale)), int(round(ph * scale))
        resized = Image.fromarray(rgba, "RGBA").resize((nw, nh), Image.Resampling.NEAREST)
        canvas = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        canvas.paste(resized, ((48 - nw) // 2, 48 - nh))
        sp = np.array(canvas)

        pal_steel = NES_PALETTE[[0x0F, 0x00, 0x20]].astype(np.float32)
        pal_wood = NES_PALETTE[[0x0F, 0x07, 0x17]].astype(np.float32)

        next_t = 0x10
        for ty in range(6):
            for tx in range(6):
                sub = sp[ty * 8 : (ty + 1) * 8, tx * 8 : (tx + 1) * 8]
                vis = sub[:, :, 3] > 128
                if not np.any(vis):
                    continue
                px_2bpp = np.zeros((8, 8), dtype=np.uint8)
                pix = sub[vis, :3].astype(np.float32)
                d1 = np.sum((pix[:, None, :] - pal_steel[None, :, :]) ** 2, axis=2)
                d2 = np.sum((pix[:, None, :] - pal_wood[None, :, :]) ** 2, axis=2)
                i1, e1 = np.argmin(d1, axis=1), float(np.sum(np.min(d1, axis=1)))
                i2, e2 = np.argmin(d2, axis=1), float(np.sum(np.min(d2, axis=1)))
                if e2 * 1.15 < e1 and ty >= 3:
                    best_p = 2
                    px_2bpp[vis] = (i2 + 1).astype(np.uint8)
                else:
                    best_p = 1
                    px_2bpp[vis] = (i1 + 1).astype(np.uint8)
                tiles[next_t] = encode_chr_tile(px_2bpp)
                sg_entries.append((104 + tx * 8, 112 + ty * 8, next_t, best_p))
                next_t += 1

    # Enemy Sprites (real DOOM1.WAD lumps quantized to crisp 16x24 NES OAM sprites!)
    # Pal 0 = [0F, 16, 20] (Black, Crimson Blood/Red, Bright White)
    # Pal 2 = [0F, 07, 17] (Black, Dark Brown/Green-Olive, Warm Tan Skin/Armor)
    # Pal 3 = [0F, 16, 27] (Black, Fiery Red, Bright Gold/Yellow Telegraph!)
    for base_t, lump, cols in [
        (0x40, "POSSA1", [0x0F, 0x07, 0x17]),  # Zombieman Idle
        (0x46, "POSSF1", [0x0F, 0x16, 0x27]),  # Zombieman Firing (bright red/gold!)
        (0x4C, "POSSI0", [0x0F, 0x16, 0x20]),  # Zombieman Death Splat (crimson!)
        (0x54, "TROOA1", [0x0F, 0x07, 0x17]),  # Imp Idle
        (0x5A, "TROOG1", [0x0F, 0x16, 0x27]),  # Imp Attacking
        (0x60, "TROOJ0", [0x0F, 0x16, 0x20]),  # Imp Death Splat
    ]:
        for k, tb in enumerate(_quantize_wad_sprite_2x3(wad, lump, cols)):
            tiles[base_t + k] = tb

    print(f"Packed playable sprite bank: {len(sg_entries)} non-empty shotgun sprites + 6 Doom enemy poses!")
    return b"".join(tiles), sg_entries


# ==============================================================================
# 3. Shared Playable 6502 Gameplay Core (Arenas, AI, Shooting, Zapper, Audio!)
# ==============================================================================
# Zero-Page Layout (shared identically by MMC3 and MMC5 engines!)
ZP_PTR_LO     = 0x00
ZP_PTR_HI     = 0x01
ZP_FRAME      = 0x02  # Displayed 3D frame
ZP_NEXT_FRAME = 0x03  # Target frame being streamed (MMC3) / loaded (MMC5)
ZP_FRONT_NT   = 0x04  # MMC3: 0=$2000 visible, 1=$2400 visible
ZP_STREAM_ST  = 0x05  # MMC3: 0..8 streaming, $FF=idle; MMC5: 1=load needed, 0=idle
ZP_GLIDE_TMR  = 0x06
ZP_STATE      = 0x07  # 0=COMBAT, 1=GLIDE, 2=DEAD
ZP_ARENA      = 0x08  # 0, 1, 2
ZP_IRQ_BAND   = 0x09  # MMC3 scanline IRQ state
ZP_BAND0      = 0x0A
ZP_BAND1      = 0x0B
ZP_BAND2      = 0x0C
ZP_BAND3      = 0x0D
ZP_PAD        = 0x0E
ZP_PAD_PREV   = 0x0F
ZP_PAD_NEW    = 0x10
ZP_CUR_X      = 0x11
ZP_CUR_Y      = 0x12
ZP_FLASH_TMR  = 0x13
ZP_NMI_FLAG   = 0x14
ZP_HURT_TMR   = 0x15
ZP_AMMO       = 0x16  # 0..8
ZP_HP         = 0x17  # 0..100
ZP_KILLS      = 0x18  # 0..99
ZP_WAVE_REM   = 0x19  # Remaining enemies to spawn in current arena
ZP_SPAWN_TMR  = 0x1A
ZP_CLEAR_TMR  = 0x1B
ZP_WAVE_NUM   = 0x1C  # Loops completed (speeds up enemies!)
ZP_RNG        = 0x1D  # 8-bit Galois LFSR RNG
ZP_ZAP_PREV   = 0x1E
ZP_ZAP_NEW    = 0x1F
ZP_PAL_BUF    = 0x20  # 16 bytes ($20..$2F)
ZP_MUS_TMR    = 0x30  # E1M1 music step timer
ZP_MUS_IDX    = 0x31  # E1M1 riff index (0..31)
ZP_OAM_OFF    = 0x32  # Dynamic OAM byte cursor
ZP_TMP0       = 0x33
ZP_TMP1       = 0x34
ZP_TMP2       = 0x35
ZP_ZAP_SLOT   = 0x36  # $FF = off, 0..2 = active white-box Zapper test slot!
ZP_ZAP_HIT    = 0x37
ZP_MANUAL     = 0x38  # 0 = arcade playable mode, 1 = manual frame inspection

# 3 Live Enemy Slots ($40..$51)
E_ST   = 0x40  # 3 bytes: 0=empty, 1=alive, 2=telegraphing, 3=dying
E_TYPE = 0x43  # 3 bytes: 0=Zombieman, 1=Imp
E_X    = 0x46  # 3 bytes
E_Y    = 0x49  # 3 bytes
E_TMR  = 0x4C  # 3 bytes
E_ANIM = 0x4F  # 3 bytes

# 7 Live HUD Digit Tile IDs ($58..$5E): Ammo(2), HP(3), Kills(2)
ZP_HUD_DIG = 0x58

# Classic E1M1 "At Doom's Gate" 32-step bassline periods (NES NTSC Triangle/Pulse11-bit timer lo/hi)
# Notes: E2=$2A8, E3=$153, D3=$17D, C3=$1AC, Bb2=$1E1, B2=$1C6, G2=$23B, A2=$1FC
E1M1_NOTES = [
    0x2A8, 0x2A8, 0x153, 0x2A8, 0x2A8, 0x17D, 0x2A8, 0x2A8,
    0x1AC, 0x2A8, 0x2A8, 0x1E1, 0x2A8, 0x2A8, 0x1C6, 0x1AC,
    0x2A8, 0x2A8, 0x153, 0x2A8, 0x2A8, 0x17D, 0x2A8, 0x2A8,
    0x1AC, 0x2A8, 0x2A8, 0x1E1, 0x23B, 0x1FC, 0x1C6, 0x1AC,
]


def emit_shared_gameplay_routines(
    a: Asm6502,
    num_frames: int,
    arena_frames: List[int],
    sg_entries: List[Tuple[int, int, int, int]],
    is_mmc5: bool,
):
    """Emits the full playable 6502 engine: audio, input, enemy AI, shooting, Zapper, HUD digits, OAM."""

    # --- RNG (8-bit Galois LFSR) ---
    a.label("next_rng")
    a.op("LDA", "zp", ZP_RNG)
    a.op("LSR", "acc")
    a.op("BCC", "rel", "rng_ok")
    a.op("EOR", "imm", 0xB8)
    a.label("rng_ok")
    a.op("STA", "zp", ZP_RNG)
    a.op("RTS")

    # --- E1M1-Inspired 2A03 Chiptune Bassline (Triangle + Pulse 2, runs once per NMI) ---
    a.label("tick_music")
    a.op("LDA", "zp", ZP_STATE)
    a.op("CMP", "imm", 2)          # Silence bassline on Game Over
    a.op("BEQ", "rel", "mus_mute")
    a.op("DEC", "zp", ZP_MUS_TMR)
    a.op("BPL", "rel", "mus_ret")
    a.op("LDA", "imm", 7)          # 8 frames per 16th-note (~112 BPM thrash pulse!)
    a.op("STA", "zp", ZP_MUS_TMR)

    a.op("LDA", "imm", 0x0F)
    a.op("STA", "abs", 0x4015)
    a.op("LDX", "zp", ZP_MUS_IDX)
    # Triangle channel ($4008-$400B): punchy bass!
    a.op("LDA", "imm", 0xA8)
    a.op("STA", "abs", 0x4008)
    a.op("LDA", "abx", "tbl_mus_lo")
    a.op("STA", "abs", 0x400A)
    a.op("LDA", "abx", "tbl_mus_hi")
    a.op("ORA", "imm", 0x08)
    a.op("STA", "abs", 0x400B)
    # Pulse 2 channel ($4004-$4007): 25% duty gritty metal rhythm guitar!
    a.op("LDA", "imm", 0x45)       # Short decay, quiet enough so SFX punch above it!
    a.op("STA", "abs", 0x4004)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x4005)
    a.op("LDA", "abx", "tbl_mus_lo")
    a.op("STA", "abs", 0x4006)
    a.op("LDA", "abx", "tbl_mus_hi")
    a.op("ORA", "imm", 0x08)
    a.op("STA", "abs", 0x4007)

    a.op("INX")
    a.op("TXA")
    a.op("AND", "imm", 31)
    a.op("STA", "zp", ZP_MUS_IDX)
    a.label("mus_ret")
    a.op("RTS")
    a.label("mus_mute")
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x4008)
    a.op("RTS")

    # --- Distinct APU Sound Effects (Pulse 1 + Noise) ---
    a.label("sfx_shotgun")
    a.op("LDA", "imm", 0x0F); a.op("STA", "abs", 0x4015)
    a.op("LDA", "imm", 0x1F); a.op("STA", "abs", 0x400C)  # Loud gritty noise
    a.op("LDA", "imm", 0x0D); a.op("STA", "abs", 0x400E)
    a.op("LDA", "imm", 0x38); a.op("STA", "abs", 0x400F)
    a.op("LDA", "imm", 0x9F); a.op("STA", "abs", 0x4000)  # Low kick sweep
    a.op("LDA", "imm", 0x8B); a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0x80); a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x28); a.op("STA", "abs", 0x4003)
    a.op("RTS")

    a.label("sfx_kill")
    a.op("LDA", "imm", 0x0F); a.op("STA", "abs", 0x4015)
    a.op("LDA", "imm", 0x1D); a.op("STA", "abs", 0x400C)  # Crunchy splat
    a.op("LDA", "imm", 0x86); a.op("STA", "abs", 0x400E)  # Metallic short-loop noise!
    a.op("LDA", "imm", 0x40); a.op("STA", "abs", 0x400F)
    a.op("LDA", "imm", 0x8F); a.op("STA", "abs", 0x4000)  # Downward monster groan
    a.op("LDA", "imm", 0x8C); a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0xE0); a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x41); a.op("STA", "abs", 0x4003)
    a.op("RTS")

    a.label("sfx_reload")
    a.op("LDA", "imm", 0x0F); a.op("STA", "abs", 0x4015)
    a.op("LDA", "imm", 0x5A); a.op("STA", "abs", 0x4000)  # Crisp upward "chk-chk"
    a.op("LDA", "imm", 0x9A); a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0x90); a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x18); a.op("STA", "abs", 0x4003)
    a.op("RTS")

    a.label("sfx_hurt")
    a.op("LDA", "imm", 0x0F); a.op("STA", "abs", 0x4015)
    a.op("LDA", "imm", 0xDF); a.op("STA", "abs", 0x4000)  # Harsh damage buzz
    a.op("LDA", "imm", 0x8E); a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0xF0); a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x49); a.op("STA", "abs", 0x4003)
    a.op("RTS")

    a.label("sfx_clear")
    a.op("LDA", "imm", 0x0F); a.op("STA", "abs", 0x4015)
    a.op("LDA", "imm", 0x9E); a.op("STA", "abs", 0x4000)  # Triumphant rising chime!
    a.op("LDA", "imm", 0x99); a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0xB0); a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x38); a.op("STA", "abs", 0x4003)
    a.op("RTS")

    # --- Input Reader (Controller 1 + Port 2 NES Zapper Trigger!) ---
    a.label("read_input")
    a.op("LDA", "zp", ZP_PAD)
    a.op("STA", "zp", ZP_PAD_PREV)
    a.op("LDA", "imm", 1); a.op("STA", "abs", 0x4016)
    a.op("LDA", "imm", 0); a.op("STA", "abs", 0x4016)
    a.op("LDX", "imm", 8)
    a.label("pad_lp")
    a.op("LDA", "abs", 0x4016)
    a.op("LSR", "acc")
    a.op("ROL", "zp", ZP_PAD)
    a.op("DEX")
    a.op("BNE", "rel", "pad_lp")
    a.op("LDA", "zp", ZP_PAD_PREV)
    a.op("EOR", "imm", 0xFF)
    a.op("AND", "zp", ZP_PAD)
    a.op("STA", "zp", ZP_PAD_NEW)

    # Port 2 Zapper Trigger ($4017 bit 4) rising-edge detection (separate from D-pad A!)
    a.op("LDA", "zp", ZP_ZAP_PREV)
    a.op("STA", "zp", ZP_TMP0)
    a.op("LDA", "abs", 0x4017)
    a.op("AND", "imm", 0x10)
    a.op("STA", "zp", ZP_ZAP_PREV)
    a.op("LDA", "zp", ZP_TMP0)
    a.op("EOR", "imm", 0x10)
    a.op("AND", "zp", ZP_ZAP_PREV)
    a.op("STA", "zp", ZP_ZAP_NEW)
    a.op("RTS")

    # --- Convert AMMO (0..8), HP (0..100), KILLS (0..99) -> 7 HUD Tile IDs ($F0..$F9) ---
    a.label("update_hud_digits")
    # AMMO: 2 digits ($58, $59)
    a.op("LDA", "imm", 0xF0)
    a.op("STA", "zp", ZP_HUD_DIG + 0)
    a.op("LDA", "zp", ZP_AMMO)
    a.op("CLC")
    a.op("ADC", "imm", 0xF0)
    a.op("STA", "zp", ZP_HUD_DIG + 1)

    # HP: 3 digits ($5A, $5B, $5C)
    a.op("LDA", "zp", ZP_HP)
    a.op("CMP", "imm", 100)
    a.op("BCC", "rel", "hp_lt100")
    a.op("LDA", "imm", 0xF1); a.op("STA", "zp", ZP_HUD_DIG + 2)
    a.op("LDA", "imm", 0xF0); a.op("STA", "zp", ZP_HUD_DIG + 3)
    a.op("STA", "zp", ZP_HUD_DIG + 4)
    a.op("JMP", "abs", "dig_kills")
    a.label("hp_lt100")
    a.op("LDA", "imm", 0xF0); a.op("STA", "zp", ZP_HUD_DIG + 2)
    a.op("LDX", "imm", 0)
    a.op("LDA", "zp", ZP_HP)
    a.label("hp_div10")
    a.op("CMP", "imm", 10)
    a.op("BCC", "rel", "hp_div_done")
    a.op("SEC")
    a.op("SBC", "imm", 10)
    a.op("INX")
    a.op("JMP", "abs", "hp_div10")
    a.label("hp_div_done")
    a.op("CLC"); a.op("ADC", "imm", 0xF0); a.op("STA", "zp", ZP_HUD_DIG + 4)
    a.op("TXA"); a.op("CLC"); a.op("ADC", "imm", 0xF0); a.op("STA", "zp", ZP_HUD_DIG + 3)

    # KILLS: 2 digits ($5D, $5E)
    a.label("dig_kills")
    a.op("LDX", "imm", 0)
    a.op("LDA", "zp", ZP_KILLS)
    a.label("kl_div10")
    a.op("CMP", "imm", 10)
    a.op("BCC", "rel", "kl_div_done")
    a.op("SEC")
    a.op("SBC", "imm", 10)
    a.op("INX")
    a.op("JMP", "abs", "kl_div10")
    a.label("kl_div_done")
    a.op("CLC"); a.op("ADC", "imm", 0xF0); a.op("STA", "zp", ZP_HUD_DIG + 6)
    a.op("TXA"); a.op("CLC"); a.op("ADC", "imm", 0xF0); a.op("STA", "zp", ZP_HUD_DIG + 5)
    a.op("RTS")

    # --- Init / Reset New Playable Game ---
    a.label("init_game_state")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_STATE)       # Start in COMBAT Arena 0!
    a.op("STA", "zp", ZP_ARENA)
    a.op("STA", "zp", ZP_KILLS)
    a.op("STA", "zp", ZP_WAVE_NUM)
    a.op("STA", "zp", ZP_HURT_TMR)
    a.op("STA", "zp", ZP_CLEAR_TMR)
    a.op("STA", "zp", ZP_FLASH_TMR)
    a.op("STA", "zp", ZP_MANUAL)
    a.op("STA", "zp", ZP_MUS_IDX)
    a.op("LDA", "imm", 8); a.op("STA", "zp", ZP_AMMO)
    a.op("LDA", "imm", 100); a.op("STA", "zp", ZP_HP)
    a.op("LDA", "imm", 124); a.op("STA", "zp", ZP_CUR_X)
    a.op("LDA", "imm", 72); a.op("STA", "zp", ZP_CUR_Y)
    a.op("LDA", "imm", 0xFF); a.op("STA", "zp", ZP_ZAP_SLOT)
    a.op("LDA", "imm", 0xA7); a.op("STA", "zp", ZP_RNG)
    a.op("JSR", "abs", "start_arena_wave")
    a.op("JSR", "abs", "update_hud_digits")
    a.op("RTS")

    # --- Start Wave for current ZP_ARENA ---
    a.label("start_arena_wave")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", E_ST + 0)
    a.op("STA", "zp", E_ST + 1)
    a.op("STA", "zp", E_ST + 2)
    a.op("LDX", "zp", ZP_ARENA)
    a.op("LDA", "abx", "tbl_wave_cnt")
    a.op("STA", "zp", ZP_WAVE_REM)
    a.op("LDA", "imm", 12)
    a.op("STA", "zp", ZP_SPAWN_TMR)
    a.op("RTS")

    # --- Kill Enemy in Slot X ---
    a.label("kill_enemy_x")
    a.op("LDA", "imm", 3)             # STATE = DYING (crimson splat!)
    a.op("STA", "zpx", E_ST)
    a.op("LDA", "imm", 22)
    a.op("STA", "zpx", E_TMR)
    a.op("LDA", "zp", ZP_KILLS)
    a.op("CMP", "imm", 99)
    a.op("BCS", "rel", "kl_max")
    a.op("INC", "zp", ZP_KILLS)
    a.label("kl_max")
    a.op("JSR", "abs", "sfx_kill")
    a.op("RTS")

    # --- Update Enemy Spawning, Telegraphing & Attacks (during STATE_COMBAT) ---
    a.label("tick_enemies")
    # 1. Try spawning into an empty slot if ZP_WAVE_REM > 0
    a.op("LDA", "zp", ZP_WAVE_REM)
    a.op("BEQ", "rel", "te_update_slots")
    a.op("DEC", "zp", ZP_SPAWN_TMR)
    a.op("BPL", "rel", "te_update_slots")
    a.op("LDA", "imm", 32)
    a.op("STA", "zp", ZP_SPAWN_TMR)

    # Find first empty slot 0..2
    a.op("LDX", "imm", 0)
    a.label("find_empty")
    a.op("LDA", "zpx", E_ST)
    a.op("BEQ", "rel", "do_spawn_x")
    a.op("INX")
    a.op("CPX", "imm", 3)
    a.op("BNE", "rel", "find_empty")
    a.op("JMP", "abs", "te_update_slots")

    a.label("do_spawn_x")
    a.op("LDA", "imm", 1)             # ALIVE
    a.op("STA", "zpx", E_ST)
    a.op("DEC", "zp", ZP_WAVE_REM)
    # Pick arena-matched cover position: idx = ZP_ARENA * 3 + X
    a.op("LDA", "zp", ZP_ARENA)
    a.op("ASL", "acc")
    a.op("CLC")
    a.op("ADC", "zp", ZP_ARENA)       # A = arena * 3
    a.op("STX", "zp", ZP_TMP0)
    a.op("CLC")
    a.op("ADC", "zp", ZP_TMP0)
    a.op("TAY")
    a.op("LDA", "aby", "tbl_sp_x")
    a.op("STA", "zpx", E_X)
    a.op("LDA", "aby", "tbl_sp_y")
    a.op("STA", "zpx", E_Y)
    a.op("LDA", "aby", "tbl_sp_type")
    a.op("STA", "zpx", E_TYPE)
    # Aim timer = 95 + (RNG & 63) - (WAVE_NUM * 16, clamped)
    a.op("JSR", "abs", "next_rng")
    a.op("AND", "imm", 63)
    a.op("CLC")
    a.op("ADC", "imm", 90)
    a.op("STA", "zpx", E_TMR)
    a.op("LDA", "imm", 0)
    a.op("STA", "zpx", E_ANIM)

    # 2. Tick all 3 enemy slots
    a.label("te_update_slots")
    a.op("LDX", "imm", 0)
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_TMP1)        # Count active/alive/dying enemies
    a.label("te_slot_lp")
    a.op("LDA", "zpx", E_ST)
    a.op("BEQ", "rel", "te_next")
    a.op("INC", "zp", ZP_TMP1)

    a.op("CMP", "imm", 1)
    a.op("BEQ", "rel", "te_alive")
    a.op("CMP", "imm", 2)
    a.op("BEQ", "rel", "te_tele")
    # State 3 = DYING
    a.op("DEC", "zpx", E_TMR)
    a.op("BNE", "rel", "te_next")
    a.op("LDA", "imm", 0)
    a.op("STA", "zpx", E_ST)          # Vanish!
    a.op("JMP", "abs", "te_next")

    a.label("te_alive")
    # Gentle horizontal strafe every 4 frames!
    a.op("INC", "zpx", E_ANIM)
    a.op("LDA", "zpx", E_ANIM)
    a.op("AND", "imm", 0x03)
    a.op("BNE", "rel", "te_alive_tmr")
    a.op("LDA", "zpx", E_ANIM)
    a.op("AND", "imm", 0x40)
    a.op("BNE", "rel", "te_mv_l")
    a.op("INC", "zpx", E_X)
    a.op("JMP", "abs", "te_alive_tmr")
    a.label("te_mv_l")
    a.op("DEC", "zpx", E_X)
    a.label("te_alive_tmr")
    a.op("DEC", "zpx", E_TMR)
    a.op("BNE", "rel", "te_next")
    # Enter TELEGRAPH state (38 frames warning before hitting player!)
    a.op("LDA", "imm", 2)
    a.op("STA", "zpx", E_ST)
    a.op("LDA", "imm", 38)
    a.op("STA", "zpx", E_TMR)
    a.op("JMP", "abs", "te_next")

    a.label("te_tele")
    a.op("DEC", "zpx", E_TMR)
    a.op("BNE", "rel", "te_next")
    # Enemy shoots the player!
    a.op("LDA", "imm", 1)
    a.op("STA", "zpx", E_ST)
    a.op("LDA", "imm", 110)
    a.op("STA", "zpx", E_TMR)
    a.op("LDA", "imm", 14)
    a.op("STA", "zp", ZP_HURT_TMR)
    a.op("JSR", "abs", "sfx_hurt")
    a.op("LDA", "zp", ZP_HP)
    a.op("CMP", "imm", 11)
    a.op("BCS", "rel", "hp_sub")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_HP)
    a.op("LDA", "imm", 2)             # GAME OVER!
    a.op("STA", "zp", ZP_STATE)
    a.op("JMP", "abs", "te_next")
    a.label("hp_sub")
    a.op("SEC")
    a.op("SBC", "imm", 10)
    a.op("STA", "zp", ZP_HP)

    a.label("te_next")
    a.op("INX")
    a.op("CPX", "imm", 3)
    a.op("BNE", "rel", "te_slot_lp")

    # 3. Check if Arena Wave is 100% cleared!
    a.op("LDA", "zp", ZP_STATE)
    a.op("BNE", "rel", "te_done")
    a.op("LDA", "zp", ZP_WAVE_REM)
    a.op("ORA", "zp", ZP_TMP1)
    a.op("BNE", "rel", "te_done")
    # All enemies cleared -> brief celebration then GLIDE to next arena!
    a.op("LDA", "zp", ZP_CLEAR_TMR)
    a.op("BNE", "rel", "te_clr_wait")
    a.op("JSR", "abs", "sfx_clear")
    a.op("LDA", "imm", 8)             # Free ammo top-up on Arena Clear!
    a.op("STA", "zp", ZP_AMMO)
    a.op("LDA", "imm", 35)
    a.op("STA", "zp", ZP_CLEAR_TMR)
    a.op("RTS")
    a.label("te_clr_wait")
    a.op("DEC", "zp", ZP_CLEAR_TMR)
    a.op("BNE", "rel", "te_done")
    # Advance Arena (0 -> 1 -> 2 -> 0) and enter STATE_GLIDE!
    a.op("LDX", "zp", ZP_ARENA)
    a.op("INX")
    a.op("CPX", "imm", 3)
    a.op("BCC", "rel", "set_ar")
    a.op("LDX", "imm", 0)
    a.op("INC", "zp", ZP_WAVE_NUM)
    a.label("set_ar")
    a.op("STX", "zp", ZP_ARENA)
    a.op("LDA", "imm", 1)             # STATE_GLIDE!
    a.op("STA", "zp", ZP_STATE)
    a.op("LDA", "imm", 2)
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.label("te_done")
    a.op("RTS")

    # --- Player Shooting Logic (Crosshair Hitbox Check!) ---
    a.label("fire_shotgun_crosshair")
    a.op("LDA", "zp", ZP_AMMO)
    a.op("BNE", "rel", "has_ammo")
    # Empty click -> instant auto-reload!
    a.op("LDA", "imm", 8)
    a.op("STA", "zp", ZP_AMMO)
    a.op("JSR", "abs", "sfx_reload")
    a.op("RTS")

    a.label("has_ammo")
    a.op("DEC", "zp", ZP_AMMO)
    a.op("LDA", "imm", 7)
    a.op("STA", "zp", ZP_FLASH_TMR)
    a.op("JSR", "abs", "sfx_shotgun")

    # Test crosshair center (CUR_X+4, CUR_Y+4) against all 3 enemy slots (generous 24x32 box!)
    a.op("LDX", "imm", 0)
    a.label("hit_lp")
    a.op("LDA", "zpx", E_ST)
    a.op("CMP", "imm", 1)
    a.op("BEQ", "rel", "hit_test_x")
    a.op("CMP", "imm", 2)
    a.op("BNE", "rel", "hit_nxt")

    a.label("hit_test_x")
    # Check: (CUR_X + 8) >= E_X  AND  CUR_X <= (E_X + 18)
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("CLC"); a.op("ADC", "imm", 8)
    a.op("CMP", "zpx", E_X)
    a.op("BCC", "rel", "hit_nxt")
    a.op("LDA", "zpx", E_X)
    a.op("CLC"); a.op("ADC", "imm", 18)
    a.op("CMP", "zp", ZP_CUR_X)
    a.op("BCC", "rel", "hit_nxt")
    # Check: (CUR_Y + 8) >= E_Y  AND  CUR_Y <= (E_Y + 26)
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("CLC"); a.op("ADC", "imm", 8)
    a.op("CMP", "zpx", E_Y)
    a.op("BCC", "rel", "hit_nxt")
    a.op("LDA", "zpx", E_Y)
    a.op("CLC"); a.op("ADC", "imm", 26)
    a.op("CMP", "zp", ZP_CUR_Y)
    a.op("BCC", "rel", "hit_nxt")
    # HIT!!
    a.op("JSR", "abs", "kill_enemy_x")
    a.op("RTS")

    a.label("hit_nxt")
    a.op("INX")
    a.op("CPX", "imm", 3)
    a.op("BNE", "rel", "hit_lp")
    a.op("RTS")

    # --- Build OAM Buffer ($0200..$02FF): Crosshair + Live Enemies + Shotgun + Muzzle Flash ---
    a.label("update_oam")
    a.op("LDA", "imm", 0xFE)
    a.op("LDX", "imm", 0)
    a.label("uo_clr")
    a.op("STA", "abx", 0x0200)
    a.op("INX")
    a.op("BNE", "rel", "uo_clr")

    # If authentic Port-2 Zapper white-box test is active (ZP_ZAP_SLOT in 0..2), ONLY draw a solid white
    # 16x24 target box for that exact enemy slot so $4017 photodiode reads light ONLY on that enemy!
    a.op("LDA", "zp", ZP_ZAP_SLOT)
    a.op("CMP", "imm", 3)
    a.op("BCS", "rel", "uo_normal")
    a.op("TAX")
    a.op("LDA", "zpx", E_X); a.op("STA", "zp", ZP_TMP0)
    a.op("LDA", "zpx", E_Y); a.op("STA", "zp", ZP_TMP1)
    a.op("LDY", "imm", 0)             # 6 white tiles (2x3)
    a.op("LDX", "imm", 0)             # OAM offset
    a.label("zap_box_lp")
    a.op("LDA", "zp", ZP_TMP1)
    a.op("CLC"); a.op("ADC", "aby", "tbl_en_dy")
    a.op("STA", "abx", 0x0200)
    a.op("LDA", "imm", 0x04)          # Solid white tile $04!
    a.op("STA", "abx", 0x0201)
    a.op("LDA", "imm", 0x00)          # Pal 0 (color 3 = $20 bright white!)
    a.op("STA", "abx", 0x0202)
    a.op("LDA", "zp", ZP_TMP0)
    a.op("CLC"); a.op("ADC", "aby", "tbl_en_dx")
    a.op("STA", "abx", 0x0203)
    a.op("INX"); a.op("INX"); a.op("INX"); a.op("INX")
    a.op("INY")
    a.op("CPY", "imm", 6)
    a.op("BNE", "rel", "zap_box_lp")
    a.op("RTS")

    a.label("uo_normal")
    # 1. Sprite 0: Crosshair Reticle
    a.op("LDA", "zp", ZP_CUR_Y); a.op("STA", "abs", 0x0200)
    a.op("LDA", "imm", 0x01);    a.op("STA", "abs", 0x0201)
    a.op("LDA", "imm", 0x00);    a.op("STA", "abs", 0x0202)
    a.op("LDA", "zp", ZP_CUR_X); a.op("STA", "abs", 0x0203)
    a.op("LDA", "imm", 4)
    a.op("STA", "zp", ZP_OAM_OFF)

    # 2. Live Enemy Sprites (up to 3 enemies x 6 tiles + optional '!' alert sprite = max 21 sprites)
    a.op("LDX", "imm", 0)
    a.label("uo_en_lp")
    a.op("LDA", "zpx", E_ST)
    a.op("BNE", "rel", "uo_en_draw")
    a.op("JMP", "abs", "uo_en_next")
    a.label("uo_en_draw")
    # Pick base tile + sprite palette based on E_TYPE (0=Zombieman $40, 1=Imp $54) and E_ST (1=idle, 2=fire, 3=splat)
    a.op("STA", "zp", ZP_TMP2)        # save state (1, 2, 3)
    a.op("LDA", "zpx", E_TYPE)
    a.op("BEQ", "rel", "en_is_zomb")
    a.op("LDA", "imm", 0x54)          # Imp base
    a.op("JMP", "abs", "en_add_st")
    a.label("en_is_zomb")
    a.op("LDA", "imm", 0x40)          # Zombieman base
    a.label("en_add_st")
    a.op("LDY", "zp", ZP_TMP2)
    a.op("CPY", "imm", 2)
    a.op("BCC", "rel", "en_st_ok")
    a.op("BEQ", "rel", "en_st2")
    a.op("CLC"); a.op("ADC", "imm", 12)  # +12 => death splat!
    a.op("JMP", "abs", "en_st_ok")
    a.label("en_st2")
    a.op("CLC"); a.op("ADC", "imm", 6)   # +6 => telegraph/firing pose!
    a.label("en_st_ok")
    a.op("STA", "zp", ZP_TMP0)        # base tile ID

    # Choose palette: state 1 => Pal 2 (tan/brown), state 2 => Pal 3 (fiery warning!), state 3 => Pal 0 (blood red!)
    a.op("LDY", "zp", ZP_TMP2)
    a.op("LDA", "aby", "tbl_en_pal")
    a.op("STA", "zp", ZP_TMP1)

    # Save X (enemy index 0..2) on stack while emitting 6 tiles
    a.op("TXA"); a.op("PHA")
    a.op("LDY", "imm", 0)
    a.label("uo_6t")
    # Load OAM cursor into X, enemy index from stack peak? Easier: read E_X/E_Y before pushing X!
    a.op("PLA"); a.op("TAX"); a.op("PHA")
    a.op("LDA", "zpx", E_Y)
    a.op("CLC"); a.op("ADC", "aby", "tbl_en_dy")
    a.op("LDX", "zp", ZP_OAM_OFF)
    a.op("STA", "abx", 0x0200)        # Y
    a.op("TYA")
    a.op("CLC"); a.op("ADC", "zp", ZP_TMP0)
    a.op("STA", "abx", 0x0201)        # Tile
    a.op("LDA", "zp", ZP_TMP1)
    a.op("STA", "abx", 0x0202)        # Palette
    a.op("PLA"); a.op("TAX"); a.op("PHA")
    a.op("LDA", "zpx", E_X)
    a.op("CLC"); a.op("ADC", "aby", "tbl_en_dx")
    a.op("LDX", "zp", ZP_OAM_OFF)
    a.op("STA", "abx", 0x0203)        # X
    a.op("TXA"); a.op("CLC"); a.op("ADC", "imm", 4); a.op("STA", "zp", ZP_OAM_OFF)
    a.op("INY")
    a.op("CPY", "imm", 6)
    a.op("BNE", "rel", "uo_6t")

    # If state == 2 (TELEGRAPHING), draw flashing '!' warning sprite right above head!
    a.op("PLA"); a.op("TAX")
    a.op("LDA", "zp", ZP_TMP2)
    a.op("CMP", "imm", 2)
    a.op("BNE", "rel", "uo_en_next")
    a.op("LDA", "zpx", E_TMR)
    a.op("AND", "imm", 0x04)          # Blink rapidly!
    a.op("BEQ", "rel", "uo_en_next")
    a.op("LDY", "zp", ZP_OAM_OFF)
    a.op("LDA", "zpx", E_Y); a.op("SEC"); a.op("SBC", "imm", 9)
    a.op("STA", "aby", 0x0200)
    a.op("LDA", "imm", 0x03); a.op("STA", "aby", 0x0201)
    a.op("LDA", "imm", 0x03); a.op("STA", "aby", 0x0202)
    a.op("LDA", "zpx", E_X); a.op("CLC"); a.op("ADC", "imm", 4)
    a.op("STA", "aby", 0x0203)
    a.op("TYA"); a.op("CLC"); a.op("ADC", "imm", 4); a.op("STA", "zp", ZP_OAM_OFF)

    a.label("uo_en_next")
    a.op("INX")
    a.op("CPX", "imm", 3)
    a.op("BEQ", "rel", "uo_sg")
    a.op("JMP", "abs", "uo_en_lp")

    # 3. Trimmed Sleek 2-Palette Doom Shotgun (only non-empty tiles!)
    a.label("uo_sg")
    a.op("LDY", "imm", 0)
    a.label("uo_sg_lp")
    a.op("LDX", "zp", ZP_OAM_OFF)
    a.op("LDA", "aby", "tbl_sg_y")
    a.op("LDX", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "uo_sg_nr")
    a.op("CLC"); a.op("ADC", "imm", 4)  # Kickback recoil!
    a.label("uo_sg_nr")
    a.op("LDX", "zp", ZP_OAM_OFF)
    a.op("STA", "abx", 0x0200)
    a.op("LDA", "aby", "tbl_sg_t")
    a.op("STA", "abx", 0x0201)
    a.op("LDA", "aby", "tbl_sg_p")
    a.op("STA", "abx", 0x0202)
    a.op("LDA", "aby", "tbl_sg_x")
    a.op("STA", "abx", 0x0203)
    a.op("TXA"); a.op("CLC"); a.op("ADC", "imm", 4); a.op("STA", "zp", ZP_OAM_OFF)
    a.op("INY")
    a.op("CPY", "imm", len(sg_entries))
    a.op("BNE", "rel", "uo_sg_lp")

    # 4. Shotgun Muzzle Flash (2 sprites above barrel when firing!)
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "uo_done")
    a.op("LDX", "zp", ZP_OAM_OFF)
    a.op("LDA", "imm", 116); a.op("STA", "abx", 0x0200)
    a.op("LDA", "imm", 0x02); a.op("STA", "abx", 0x0201)
    a.op("LDA", "imm", 0x03); a.op("STA", "abx", 0x0202)
    a.op("LDA", "imm", 120); a.op("STA", "abx", 0x0203)
    a.op("LDA", "imm", 116); a.op("STA", "abx", 0x0204)
    a.op("LDA", "imm", 0x02); a.op("STA", "abx", 0x0205)
    a.op("LDA", "imm", 0x43); a.op("STA", "abx", 0x0206)
    a.op("LDA", "imm", 128); a.op("STA", "abx", 0x0207)
    a.label("uo_done")
    a.op("RTS")

    # --- Per-Frame Gameplay Tick (called inside main_loop after NMI!) ---
    a.label("tick_gameplay")
    a.op("JSR", "abs", "tick_music")
    a.op("JSR", "abs", "read_input")

    # Handle Authentic Port-2 Zapper Multi-Frame White-Box Light Detection!
    a.op("LDA", "zp", ZP_ZAP_SLOT)
    a.op("CMP", "imm", 3)
    a.op("BCS", "rel", "no_zap_poll")
    # Poll $4017 bit 3 across active scanlines (~180 scanlines) to catch photodiode light pulse!
    # Bit 3 == 0 means LIGHT DETECTED on the white target box!
    a.op("LDY", "imm", 160)
    a.label("zap_scan_y")
    a.op("LDX", "imm", 12)
    a.label("zap_scan_x")
    a.op("LDA", "abs", 0x4017)
    a.op("AND", "imm", 0x08)
    a.op("BEQ", "rel", "zap_light_hit")
    a.op("DEX")
    a.op("BNE", "rel", "zap_scan_x")
    a.op("DEY")
    a.op("BNE", "rel", "zap_scan_y")
    # No hit on this slot -> try next alive slot!
    a.op("JMP", "abs", "zap_advance")

    a.label("zap_light_hit")
    a.op("LDX", "zp", ZP_ZAP_SLOT)
    a.op("JSR", "abs", "kill_enemy_x")
    a.op("LDA", "imm", 0xFF)
    a.op("STA", "zp", ZP_ZAP_SLOT)
    a.op("JMP", "abs", "gp_finish")

    a.label("zap_advance")
    a.op("LDX", "zp", ZP_ZAP_SLOT)
    a.label("zap_find_next")
    a.op("INX")
    a.op("CPX", "imm", 3)
    a.op("BCS", "rel", "zap_end")
    a.op("LDA", "zpx", E_ST)
    a.op("CMP", "imm", 1)
    a.op("BEQ", "rel", "zap_set")
    a.op("CMP", "imm", 2)
    a.op("BNE", "rel", "zap_find_next")
    a.label("zap_set")
    a.op("STX", "zp", ZP_ZAP_SLOT)
    a.op("JMP", "abs", "gp_finish")
    a.label("zap_end")
    a.op("LDA", "imm", 0xFF)
    a.op("STA", "zp", ZP_ZAP_SLOT)
    a.op("JMP", "abs", "gp_finish")

    a.label("no_zap_poll")
    # Decrement timers
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "dec_hurt")
    a.op("DEC", "zp", ZP_FLASH_TMR)
    a.label("dec_hurt")
    a.op("LDA", "zp", ZP_HURT_TMR)
    a.op("BEQ", "rel", "chk_dead")
    a.op("DEC", "zp", ZP_HURT_TMR)

    # Game Over Restart Check (STATE_DEAD == 2)
    a.label("chk_dead")
    a.op("LDA", "zp", ZP_STATE)
    a.op("CMP", "imm", 2)
    a.op("BNE", "rel", "move_cursor")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x90)          # A ($80) or Start ($10) restarts!
    a.op("ORA", "zp", ZP_ZAP_NEW)
    a.op("BEQ", "rel", "gp_finish_j")
    a.op("JSR", "abs", "init_game_state")
    a.op("LDA", "imm", 0)
    a.op("JSR", "abs", "request_frame_a")
    a.label("gp_finish_j")
    a.op("JMP", "abs", "gp_finish")

    # D-Pad Crosshair Movement (fast snappy 3px/frame!)
    a.label("move_cursor")
    a.op("LDA", "zp", ZP_PAD); a.op("AND", "imm", 0x01); a.op("BEQ", "rel", "mc_l")
    a.op("LDA", "zp", ZP_CUR_X); a.op("CMP", "imm", 242); a.op("BCS", "rel", "mc_l")
    a.op("CLC"); a.op("ADC", "imm", 3); a.op("STA", "zp", ZP_CUR_X)
    a.label("mc_l")
    a.op("LDA", "zp", ZP_PAD); a.op("AND", "imm", 0x02); a.op("BEQ", "rel", "mc_d")
    a.op("LDA", "zp", ZP_CUR_X); a.op("CMP", "imm", 6); a.op("BCC", "rel", "mc_d")
    a.op("SEC"); a.op("SBC", "imm", 3); a.op("STA", "zp", ZP_CUR_X)
    a.label("mc_d")
    a.op("LDA", "zp", ZP_PAD); a.op("AND", "imm", 0x04); a.op("BEQ", "rel", "mc_u")
    a.op("LDA", "zp", ZP_CUR_Y); a.op("CMP", "imm", 146); a.op("BCS", "rel", "mc_u")
    a.op("CLC"); a.op("ADC", "imm", 3); a.op("STA", "zp", ZP_CUR_Y)
    a.label("mc_u")
    a.op("LDA", "zp", ZP_PAD); a.op("AND", "imm", 0x08); a.op("BEQ", "rel", "chk_btns")
    a.op("LDA", "zp", ZP_CUR_Y); a.op("CMP", "imm", 6); a.op("BCC", "rel", "chk_btns")
    a.op("SEC"); a.op("SBC", "imm", 3); a.op("STA", "zp", ZP_CUR_Y)

    # Action Buttons: A ($80) = Fire Crosshair, B ($40) = Reload, Port-2 Zapper = Light-Gun Fire!
    a.label("chk_btns")
    a.op("LDA", "zp", ZP_PAD_NEW); a.op("AND", "imm", 0x40); a.op("BEQ", "rel", "chk_fire_a")
    a.op("LDA", "imm", 8); a.op("STA", "zp", ZP_AMMO)
    a.op("JSR", "abs", "sfx_reload")

    a.label("chk_fire_a")
    a.op("LDA", "zp", ZP_PAD_NEW); a.op("AND", "imm", 0x80); a.op("BEQ", "rel", "chk_zapper_trig")
    a.op("JSR", "abs", "fire_shotgun_crosshair")

    a.label("chk_zapper_trig")
    a.op("LDA", "zp", ZP_ZAP_NEW)
    a.op("BEQ", "rel", "chk_state_tick")
    # Trigger authentic Zapper white-box sequence on first alive enemy!
    a.op("LDA", "zp", ZP_AMMO)
    a.op("BNE", "rel", "zap_ammo_ok")
    a.op("LDA", "imm", 8); a.op("STA", "zp", ZP_AMMO)
    a.op("JSR", "abs", "sfx_reload")
    a.op("JMP", "abs", "chk_state_tick")
    a.label("zap_ammo_ok")
    a.op("DEC", "zp", ZP_AMMO)
    a.op("LDA", "imm", 7); a.op("STA", "zp", ZP_FLASH_TMR)
    a.op("JSR", "abs", "sfx_shotgun")
    a.op("LDX", "imm", 0)
    a.label("zap_start_lp")
    a.op("LDA", "zpx", E_ST)
    a.op("CMP", "imm", 1); a.op("BEQ", "rel", "zap_begin")
    a.op("CMP", "imm", 2); a.op("BEQ", "rel", "zap_begin")
    a.op("INX"); a.op("CPX", "imm", 3); a.op("BNE", "rel", "zap_start_lp")
    a.op("JMP", "abs", "chk_state_tick")
    a.label("zap_begin")
    a.op("STX", "zp", ZP_ZAP_SLOT)
    a.op("JMP", "abs", "gp_finish")

    # State Dispatch: 0=COMBAT, 1=GLIDE
    a.label("chk_state_tick")
    a.op("LDA", "zp", ZP_STATE)
    a.op("BNE", "rel", "do_glide_tick")
    a.op("JSR", "abs", "tick_enemies")
    a.op("JMP", "abs", "gp_finish")

    # STATE_GLIDE: step ZP_FRAME toward tbl_arena_frame[ZP_ARENA]!
    a.label("do_glide_tick")
    # Wait if hardware frame streaming is still busy
    if not is_mmc5:
        a.op("LDA", "zp", ZP_STREAM_ST)
        a.op("CMP", "imm", 0xFF)
        a.op("BNE", "rel", "gp_finish")
    else:
        a.op("LDA", "zp", ZP_STREAM_ST)
        a.op("BNE", "rel", "gp_finish")

    a.op("DEC", "zp", ZP_GLIDE_TMR)
    a.op("BPL", "rel", "gp_finish")
    a.op("LDA", "imm", 3 if is_mmc5 else 2)
    a.op("STA", "zp", ZP_GLIDE_TMR)

    a.op("LDX", "zp", ZP_ARENA)
    a.op("LDA", "abx", "tbl_arena_frame")
    a.op("CMP", "zp", ZP_FRAME)
    a.op("BEQ", "rel", "glide_arrived")
    a.op("BCS", "rel", "glide_fwd")
    # Target < current (looping back to Arena 0!) -> step backward smoothly!
    a.op("LDA", "zp", ZP_FRAME)
    a.op("SEC"); a.op("SBC", "imm", 1)
    a.op("JSR", "abs", "request_frame_a")
    a.op("JMP", "abs", "gp_finish")
    a.label("glide_fwd")
    a.op("LDA", "zp", ZP_FRAME)
    a.op("CLC"); a.op("ADC", "imm", 1)
    a.op("JSR", "abs", "request_frame_a")
    a.op("JMP", "abs", "gp_finish")

    a.label("glide_arrived")
    a.op("LDA", "imm", 0)             # Back into COMBAT!
    a.op("STA", "zp", ZP_STATE)
    a.op("JSR", "abs", "start_arena_wave")

    a.label("gp_finish")
    a.op("JSR", "abs", "update_hud_digits")
    a.op("JSR", "abs", "update_oam")
    a.op("RTS")

    # --- Shared Gameplay Tables ---
    a.label("tbl_arena_frame")
    a.db(*arena_frames)
    a.label("tbl_wave_cnt")
    a.db(4, 5, 6)                     # Arena 1: 4 Zombiemen, Arena 2: 5 Enemies, Arena 3: 6 Imps/Zombiemen!
    # Cover positions (3 slots x 3 arenas = 9 entries): matched directly to E1M1 pillars/platforms/nukage bridge!
    a.label("tbl_sp_x")
    a.db(
        52, 118, 184,                 # Arena 0 (E1M1 Spawn): Left pillar, Center carpet, Right pillar
        48, 108, 168,                 # Arena 1 (Computer Room): Elevated platform 3 lanes
        46, 114, 180,                 # Arena 2 (Green Nukage Bridge): Left bridge, Center zigzag, Right ledge
    )
    a.label("tbl_sp_y")
    a.db(
        64, 58, 64,                   # Arena 0
        62, 60, 64,                   # Arena 1
        68, 62, 70,                   # Arena 2
    )
    a.label("tbl_sp_type")
    a.db(
        0, 0, 0,                      # Arena 0: Zombiemen
        0, 1, 0,                      # Arena 1: Zombiemen + Imp
        1, 1, 0,                      # Arena 2: Imps + Shotgunner!
    )
    a.label("tbl_en_dx")
    a.db(0, 8, 0, 8, 0, 8)
    a.label("tbl_en_dy")
    a.db(0, 0, 8, 8, 16, 16)
    a.label("tbl_en_pal")
    a.db(0, 2, 3, 0)                  # index 1=Pal2(tan), 2=Pal3(fire warning!), 3=Pal0(crimson splat!)
    a.label("tbl_mus_lo")
    a.db(*[p & 0xFF for p in E1M1_NOTES])
    a.label("tbl_mus_hi")
    a.db(*[(p >> 8) & 0x07 for p in E1M1_NOTES])
    a.label("tbl_spr_pal")
    a.db(
        0x0F, 0x0F, 0x16, 0x20,       # Pal 0: Black / Crimson Blood / Bright White (Crosshair + Death Splat + Zapper Box!)
        0x0F, 0x0F, 0x00, 0x20,       # Pal 1: Black / Dark Steel / White (Shotgun Barrel)
        0x0F, 0x0F, 0x07, 0x17,       # Pal 2: Black / Dark Brown / Warm Tan (Shotgun Wood + Enemies!)
        0x0F, 0x0F, 0x16, 0x27,       # Pal 3: Black / Fiery Red / Bright Gold (Muzzle Flash + Enemy Warning!)
    )
    a.label("tbl_sg_x")
    a.db(*[e[0] for e in sg_entries])
    a.label("tbl_sg_y")
    a.db(*[e[1] for e in sg_entries])
    a.label("tbl_sg_t")
    a.db(*[e[2] for e in sg_entries])
    a.label("tbl_sg_p")
    a.db(*[e[3] for e in sg_entries])


# ==============================================================================
# 4. Build Playable MMC5 ROM (30 Smooth Frames, Per-8x8-Tile Oblo ExGrafix!)
# ==============================================================================
def build_playable_mmc5(seq: CompiledSequence, wad: WadFile, out_path: str):
    num_frames = len(seq.frames)
    hud_chr_4kb, hud_nt, _, hud_ex_pals = build_playable_hud(wad)
    spr_chr_4kb, sg_entries = build_playable_sprite_bank(wad)

    HUD_4K_BANK = 62
    SPR_4K_BANK = 63
    assert len(seq.chr_tiles) <= HUD_4K_BANK * 256

    chr_rom = bytearray(b"".join(seq.chr_tiles))
    while len(chr_rom) < HUD_4K_BANK * 4096:
        chr_rom.extend(b"\x00" * 16)
    chr_rom.extend(hud_chr_4kb)
    chr_rom.extend(spr_chr_4kb)
    assert len(chr_rom) == 256 * 1024

    FRAME_REC_SIZE = 1296
    FRAMES_PER_16K = 12
    prg_banks = [bytearray(16384) for _ in range(4)]
    frame_prg_reg, frame_addr_lo, frame_addr_hi = [], [], []
    for fi, f in enumerate(seq.frames):
        b16, slot = fi // FRAMES_PER_16K, fi % FRAMES_PER_16K
        off = slot * FRAME_REC_SIZE
        tids = f.tile_ids.reshape(-1)
        tpals = f.tile_pals.reshape(-1)
        rec = (tids & 0xFF).astype(np.uint8).tobytes() + (
            ((tpals & 3) << 6) | ((tids >> 8) & 0x3F)
        ).astype(np.uint8).tobytes() + f.palettes.astype(np.uint8).tobytes()
        prg_banks[b16][off : off + FRAME_REC_SIZE] = rec
        addr = 0x8000 + off
        frame_prg_reg.append(0x80 | (b16 << 1))
        frame_addr_lo.append(addr & 0xFF)
        frame_addr_hi.append((addr >> 8) & 0xFF)

    hud_exram = bytes(((p & 3) << 6) | (HUD_4K_BANK & 0x3F) for p in hud_ex_pals)

    a = Asm6502(0xE000)

    # --- MMC5-specific frame request ---
    a.label("request_frame_a")
    a.op("STA", "zp", ZP_FRAME)
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_STREAM_ST)
    a.op("RTS")

    # --- MMC5 Full Frame Upload (NT + ExRAM + Palettes) ---
    a.label("upload_mmc5_frame")
    a.op("LDX", "zp", ZP_FRAME)
    a.op("LDA", "abx", "tbl_f_reg"); a.op("STA", "abs", 0x5115)
    a.op("LDA", "abx", "tbl_f_lo");  a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "abx", "tbl_f_hi");  a.op("STA", "zp", ZP_PTR_HI)

    a.op("LDA", "imm", 0x20); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 2); a.op("LDY", "imm", 0)
    a.label("m5_nt256")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007)
    a.op("INY"); a.op("BNE", "rel", "m5_nt256")
    a.op("INC", "zp", ZP_PTR_HI); a.op("DEX"); a.op("BNE", "rel", "m5_nt256")
    a.op("LDY", "imm", 0)
    a.label("m5_nt128")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007)
    a.op("INY"); a.op("CPY", "imm", 128); a.op("BNE", "rel", "m5_nt128")

    a.op("LDA", "zp", ZP_PTR_LO); a.op("CLC"); a.op("ADC", "imm", 128); a.op("STA", "zp", ZP_PTR_LO)
    a.op("BCC", "rel", "m5_nc1"); a.op("INC", "zp", ZP_PTR_HI)
    a.label("m5_nc1")

    a.op("LDA", "imm", 0x02); a.op("STA", "abs", 0x5104)  # Ordinary RAM mode
    a.op("LDY", "imm", 0)
    a.label("m5_e0")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "aby", 0x5C00); a.op("INY"); a.op("BNE", "rel", "m5_e0")
    a.op("INC", "zp", ZP_PTR_HI)
    a.op("LDY", "imm", 0)
    a.label("m5_e1")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "aby", 0x5D00); a.op("INY"); a.op("BNE", "rel", "m5_e1")
    a.op("INC", "zp", ZP_PTR_HI)
    a.op("LDY", "imm", 0)
    a.label("m5_e2")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "aby", 0x5E00); a.op("INY"); a.op("CPY", "imm", 128); a.op("BNE", "rel", "m5_e2")

    a.op("LDA", "imm", 0x3F); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("m5_bp")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY"); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "m5_bp")
    a.op("LDX", "imm", 0)
    a.label("m5_sp")
    a.op("LDA", "abx", "tbl_spr_pal"); a.op("STA", "abs", 0x2007); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "m5_sp")

    a.op("LDA", "imm", 0x01); a.op("STA", "abs", 0x5104)  # Back to ExGrafix!
    a.op("RTS")

    # --- Write 7 Live HUD Digit Tiles to $22E2, $22E8, $22F5 (in VBlank!) ---
    a.label("write_hud_digits_ppu")
    a.op("LDA", "imm", 0x22); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xE2); a.op("STA", "abs", 0x2006)
    a.op("LDA", "zp", ZP_HUD_DIG + 0); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 1); a.op("STA", "abs", 0x2007)
    a.op("LDA", "imm", 0x22); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xE8); a.op("STA", "abs", 0x2006)
    a.op("LDA", "zp", ZP_HUD_DIG + 2); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 3); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 4); a.op("STA", "abs", 0x2007)
    a.op("LDA", "imm", 0x22); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xF5); a.op("STA", "abs", 0x2006)
    a.op("LDA", "zp", ZP_HUD_DIG + 5); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 6); a.op("STA", "abs", 0x2007)
    a.op("RTS")

    emit_shared_gameplay_routines(a, num_frames, [0, 16, num_frames - 1], sg_entries, is_mmc5=True)

    # --- RESET ---
    a.label("RESET")
    a.op("SEI"); a.op("CLD")
    a.op("LDA", "imm", 0x40); a.op("STA", "abs", 0x4017)
    a.op("LDX", "imm", 0xFF); a.op("TXS")
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2000); a.op("STA", "abs", 0x2001); a.op("STA", "abs", 0x4010); a.op("STA", "abs", 0x5204)
    a.label("vw1"); a.op("BIT", "abs", 0x2002); a.op("BPL", "rel", "vw1")
    a.op("LDA", "imm", 0); a.op("TAX")
    a.label("czp"); a.op("STA", "zpx", 0x00); a.op("INX"); a.op("BNE", "rel", "czp")
    a.label("vw2"); a.op("BIT", "abs", 0x2002); a.op("BPL", "rel", "vw2")

    a.op("LDA", "imm", 0x01); a.op("STA", "abs", 0x5100)
    a.op("LDA", "imm", 0x86); a.op("STA", "abs", 0x5117)
    a.op("LDA", "imm", 0x01); a.op("STA", "abs", 0x5101)
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x5130)
    a.op("LDA", "imm", SPR_4K_BANK); a.op("STA", "abs", 0x5123); a.op("STA", "abs", 0x5127)
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x5105)
    a.op("LDA", "imm", 0x02); a.op("STA", "abs", 0x5104)

    # Upload HUD NT + ExRAM
    a.op("LDA", "imm", 0x22); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x80); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("hlp")
    a.op("LDA", "abx", "tbl_hud_nt"); a.op("STA", "abs", 0x2007)
    a.op("LDA", "abx", "tbl_hud_ex"); a.op("STA", "abx", 0x5E80)
    a.op("INX"); a.op("BNE", "rel", "hlp")

    a.op("JSR", "abs", "init_game_state")
    a.op("JSR", "abs", "upload_mmc5_frame")
    a.op("JSR", "abs", "write_hud_digits_ppu")
    a.op("JSR", "abs", "update_oam")

    a.op("LDA", "imm", 0); a.op("STA", "abs", 0x2005); a.op("STA", "abs", 0x2005)
    a.op("LDA", "imm", 0x88); a.op("STA", "abs", 0x2000)
    a.op("LDA", "imm", 0x1E); a.op("STA", "abs", 0x2001)

    a.label("main_loop")
    a.op("LDA", "zp", ZP_NMI_FLAG); a.op("BEQ", "rel", "main_loop")
    a.op("LDA", "imm", 0); a.op("STA", "zp", ZP_NMI_FLAG)
    a.op("JSR", "abs", "tick_gameplay")
    a.op("JMP", "abs", "main_loop")

    # --- NMI ---
    a.label("NMI")
    a.op("PHA"); a.op("TXA"); a.op("PHA"); a.op("TYA"); a.op("PHA")
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x2003)
    a.op("LDA", "imm", 0x02); a.op("STA", "abs", 0x4014)

    a.op("LDA", "zp", ZP_STREAM_ST)
    a.op("BEQ", "rel", "nmi_hud_only")
    a.op("LDA", "imm", 0); a.op("STA", "zp", ZP_STREAM_ST); a.op("STA", "abs", 0x2001)
    a.op("JSR", "abs", "upload_mmc5_frame")
    a.op("JSR", "abs", "write_hud_digits_ppu")
    a.label("m5_rvb"); a.op("BIT", "abs", 0x2002); a.op("BPL", "rel", "m5_rvb")
    a.op("JMP", "abs", "nmi_mask")

    a.label("nmi_hud_only")
    a.op("JSR", "abs", "write_hud_digits_ppu")

    a.label("nmi_mask")
    # If Port-2 Zapper white-box test active -> Sprites ONLY ($14, black BG + bright white box)!
    a.op("LDA", "zp", ZP_ZAP_SLOT)
    a.op("CMP", "imm", 3)
    a.op("BCS", "rel", "nmi_chk_hurt")
    a.op("LDA", "imm", 0x14)          # Sprites ON, BG OFF (black screen + white target box!)
    a.op("JMP", "abs", "nmi_set_m")

    a.label("nmi_chk_hurt")
    a.op("LDA", "zp", ZP_HURT_TMR)
    a.op("ORA", "zp", ZP_STATE)       # Wait: check hurt OR state==2 (DEAD)
    a.op("LDA", "zp", ZP_HURT_TMR)
    a.op("BNE", "rel", "nmi_red")
    a.op("LDA", "zp", ZP_STATE)
    a.op("CMP", "imm", 2)
    a.op("BEQ", "rel", "nmi_red")
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("CMP", "imm", 5)
    a.op("BCS", "rel", "nmi_flash")
    a.op("LDA", "imm", 0x1E)
    a.op("JMP", "abs", "nmi_set_m")
    a.label("nmi_red")
    a.op("LDA", "imm", 0x3E)          # Red pain emphasis!
    a.op("JMP", "abs", "nmi_set_m")
    a.label("nmi_flash")
    a.op("LDA", "imm", 0x5E)          # Muzzle flash green/gold lift!
    a.label("nmi_set_m")
    a.op("STA", "abs", 0x2001)

    a.op("LDA", "imm", 0); a.op("STA", "abs", 0x2005); a.op("STA", "abs", 0x2005)
    a.op("LDA", "imm", 0x88); a.op("STA", "abs", 0x2000)
    a.op("LDA", "imm", 1); a.op("STA", "zp", ZP_NMI_FLAG)
    a.op("PLA"); a.op("TAY"); a.op("PLA"); a.op("TAX"); a.op("PLA"); a.op("RTI")

    a.label("IRQ"); a.op("RTI")

    a.label("tbl_f_reg"); a.db(*frame_prg_reg)
    a.label("tbl_f_lo");  a.db(*frame_addr_lo)
    a.label("tbl_f_hi");  a.db(*frame_addr_hi)
    a.label("tbl_hud_nt"); a.db(hud_nt)
    a.label("tbl_hud_ex"); a.db(hud_exram)

    code = a.emit()
    assert len(code) <= 8192 - 6, f"MMC5 playable code overflow: {len(code)}"
    prg_banks[3][8192 : 8192 + len(code)] = code
    struct.pack_into("<HHH", prg_banks[3], 16384 - 6, a.labels["NMI"], a.labels["RESET"], a.labels["IRQ"])

    header = struct.pack("<4sBBBB8x", b"NES\x1A", 4, 32, (5 & 0x0F) << 4 | 0x01, 5 & 0xF0)
    with open(out_path, "wb") as f:
        f.write(header)
        for b in prg_banks:
            f.write(b)
        f.write(chr_rom)
    print(f"Built PLAYABLE MMC5 ROM: {out_path} ({os.path.getsize(out_path):,} bytes, code={len(code)} bytes)")


# ==============================================================================
# 5. Build Playable MMC3 ROM (15 Double-Buffered Frames, Mass-Producible Cart!)
# ==============================================================================
def build_playable_mmc3(seq: CompiledSequence, wad: WadFile, out_path: str):
    num_frames = len(seq.frames)
    hud_chr_4kb, hud_nt, hud_attr, _ = build_playable_hud(wad)
    spr_chr_4kb, sg_entries = build_playable_sprite_bank(wad)

    chr_rom = bytearray()
    for b_idx in range(len(seq.chr_tiles) // 256):
        chr_rom.extend(b"".join(seq.chr_tiles[b_idx * 256 : (b_idx + 1) * 256]))
    while len(chr_rom) < 60 * 4096:
        chr_rom.extend(b"\x00" * 4096)
    HUD_4K_BANK, SPR_4K_BANK = 60, 61
    chr_rom.extend(hud_chr_4kb)
    chr_rom.extend(spr_chr_4kb)
    while len(chr_rom) < 256 * 1024:
        chr_rom.extend(b"\x00" * 4096)

    FRAME_REC_SIZE = 704
    FRAMES_PER_8K = 10
    prg_banks = [bytearray(8192) for _ in range(8)]
    frame_prg_bank, frame_addr_lo, frame_addr_hi = [], [], []
    for fi, f in enumerate(seq.frames):
        b_idx, slot = fi // FRAMES_PER_8K, fi % FRAMES_PER_8K
        off = slot * FRAME_REC_SIZE
        rec = (
            f.tile_ids.astype(np.uint8).tobytes()
            + pack_mmc3_frame_attributes(f.tile_pals)
            + f.palettes.astype(np.uint8).tobytes()
            + bytes(seq.mmc3_band_banks[fi])
            + b"\x00\x00\x00\x00"
        )
        prg_banks[b_idx][off : off + FRAME_REC_SIZE] = rec
        addr = 0x8000 + off
        frame_prg_bank.append(b_idx)
        frame_addr_lo.append(addr & 0xFF)
        frame_addr_hi.append((addr >> 8) & 0xFF)

    HUD_NT_ADDR, HUD_ATTR_ADDR = 0xC000, 0xC100
    prg_banks[6][0:256] = hud_nt
    prg_banks[6][256:272] = hud_attr

    a = Asm6502(0xE000)

    a.label("request_frame_a")
    a.op("STA", "zp", ZP_NEXT_FRAME)
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_STREAM_ST)
    a.op("RTS")

    a.label("set_bg_4k")
    a.op("ASL", "acc"); a.op("ASL", "acc"); a.op("TAX")
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x8000); a.op("STX", "abs", 0x8001)
    a.op("INX"); a.op("INX")
    a.op("LDA", "imm", 0x01); a.op("STA", "abs", 0x8000); a.op("STX", "abs", 0x8001)
    a.op("RTS")

    a.label("select_frame_prg")
    a.op("LDA", "imm", 0x06); a.op("STA", "abs", 0x8000)
    a.op("LDA", "abx", "tbl_f_bank"); a.op("STA", "abs", 0x8001)
    a.op("LDA", "abx", "tbl_f_lo"); a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "abx", "tbl_f_hi"); a.op("STA", "zp", ZP_PTR_HI)
    a.op("RTS")

    a.label("write_hud_to_nt")
    a.op("PHA"); a.op("CLC"); a.op("ADC", "imm", 0x02); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x80); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("hnt_lp")
    a.op("LDA", "abx", HUD_NT_ADDR); a.op("STA", "abs", 0x2007); a.op("INX"); a.op("BNE", "rel", "hnt_lp")
    a.op("PLA"); a.op("CLC"); a.op("ADC", "imm", 0x03); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xE8); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("hat_lp")
    a.op("LDA", "abx", HUD_ATTR_ADDR); a.op("STA", "abs", 0x2007); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "hat_lp")
    a.op("RTS")

    a.label("write_hud_digits_front")
    # Write 7 live digits to currently displayed nametable ($22 if FRONT_NT==0 else $26)
    a.op("LDA", "zp", ZP_FRONT_NT)
    a.op("BNE", "rel", "hd_26")
    a.op("LDA", "imm", 0x22)
    a.op("JMP", "abs", "hd_go")
    a.label("hd_26")
    a.op("LDA", "imm", 0x26)
    a.label("hd_go")
    a.op("TAX")
    a.op("STX", "abs", 0x2006); a.op("LDA", "imm", 0xE2); a.op("STA", "abs", 0x2006)
    a.op("LDA", "zp", ZP_HUD_DIG + 0); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 1); a.op("STA", "abs", 0x2007)
    a.op("STX", "abs", 0x2006); a.op("LDA", "imm", 0xE8); a.op("STA", "abs", 0x2006)
    a.op("LDA", "zp", ZP_HUD_DIG + 2); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 3); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 4); a.op("STA", "abs", 0x2007)
    a.op("STX", "abs", 0x2006); a.op("LDA", "imm", 0xF5); a.op("STA", "abs", 0x2006)
    a.op("LDA", "zp", ZP_HUD_DIG + 5); a.op("STA", "abs", 0x2007)
    a.op("LDA", "zp", ZP_HUD_DIG + 6); a.op("STA", "abs", 0x2007)
    a.op("RTS")

    a.label("upload_palettes")
    a.op("LDA", "imm", 0x3F); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("ub_lp"); a.op("LDA", "zpx", ZP_PAL_BUF); a.op("STA", "abs", 0x2007); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "ub_lp")
    a.op("LDX", "imm", 0)
    a.label("us_lp"); a.op("LDA", "abx", "tbl_spr_pal"); a.op("STA", "abs", 0x2007); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "us_lp")
    a.op("RTS")

    a.label("load_frame_full_nt0")
    a.op("LDX", "zp", ZP_FRAME); a.op("JSR", "abs", "select_frame_prg")
    a.op("LDA", "imm", 0x20); a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 2); a.op("LDY", "imm", 0)
    a.label("lf256")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY"); a.op("BNE", "rel", "lf256")
    a.op("INC", "zp", ZP_PTR_HI); a.op("DEX"); a.op("BNE", "rel", "lf256")
    a.op("LDY", "imm", 0)
    a.label("lf128")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY"); a.op("CPY", "imm", 128); a.op("BNE", "rel", "lf128")
    a.op("LDA", "imm", 0x23); a.op("STA", "abs", 0x2006); a.op("LDA", "imm", 0xC0); a.op("STA", "abs", 0x2006)
    a.label("lfa"); a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY"); a.op("CPY", "imm", 168); a.op("BNE", "rel", "lfa")
    a.op("LDX", "imm", 0)
    a.label("lfp"); a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "zpx", ZP_PAL_BUF); a.op("INY"); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "lfp")
    a.op("LDX", "imm", 0)
    a.label("lfb"); a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "zpx", ZP_BAND0); a.op("INY"); a.op("INX"); a.op("CPX", "imm", 4); a.op("BNE", "rel", "lfb")
    a.op("RTS")

    emit_shared_gameplay_routines(a, num_frames, [0, 8, num_frames - 1], sg_entries, is_mmc5=False)

    # --- RESET ---
    a.label("RESET")
    a.op("SEI"); a.op("CLD")
    a.op("LDA", "imm", 0x40); a.op("STA", "abs", 0x4017)
    a.op("LDX", "imm", 0xFF); a.op("TXS")
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2000); a.op("STA", "abs", 0x2001); a.op("STA", "abs", 0x4010); a.op("STA", "abs", 0xE000)
    a.label("vw1"); a.op("BIT", "abs", 0x2002); a.op("BPL", "rel", "vw1")
    a.op("LDA", "imm", 0); a.op("TAX")
    a.label("czp"); a.op("STA", "zpx", 0x00); a.op("INX"); a.op("BNE", "rel", "czp")
    a.label("vw2"); a.op("BIT", "abs", 0x2002); a.op("BPL", "rel", "vw2")

    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0xA000)
    for r in range(4):
        a.op("LDA", "imm", 2 + r); a.op("STA", "abs", 0x8000)
        a.op("LDA", "imm", SPR_4K_BANK * 4 + r); a.op("STA", "abs", 0x8001)

    a.op("LDA", "imm", 0xFF); a.op("STA", "zp", ZP_STREAM_ST)
    a.op("LDA", "imm", 0x20); a.op("JSR", "abs", "write_hud_to_nt")
    a.op("LDA", "imm", 0x24); a.op("JSR", "abs", "write_hud_to_nt")
    a.op("JSR", "abs", "init_game_state")
    a.op("JSR", "abs", "load_frame_full_nt0")
    a.op("JSR", "abs", "upload_palettes")
    a.op("JSR", "abs", "write_hud_digits_front")
    a.op("JSR", "abs", "update_oam")
    a.op("LDA", "zp", ZP_BAND0); a.op("JSR", "abs", "set_bg_4k")
    a.op("LDA", "imm", 0x88); a.op("STA", "abs", 0x2000)
    a.op("LDA", "imm", 0x1E); a.op("STA", "abs", 0x2001)
    a.op("CLI")

    a.label("main_loop")
    a.op("LDA", "zp", ZP_NMI_FLAG); a.op("BEQ", "rel", "main_loop")
    a.op("LDA", "imm", 0); a.op("STA", "zp", ZP_NMI_FLAG)
    a.op("JSR", "abs", "tick_gameplay")
    a.op("JMP", "abs", "main_loop")

    # --- NMI (OAM DMA + 80B Double-Buffer Chunk OR HUD Digits + MMC3 Scanline IRQ Arm) ---
    a.label("NMI")
    a.op("PHA"); a.op("TXA"); a.op("PHA"); a.op("TYA"); a.op("PHA")
    a.op("LDA", "imm", 0x00); a.op("STA", "abs", 0x2003)
    a.op("LDA", "imm", 0x02); a.op("STA", "abs", 0x4014)

    a.op("LDA", "zp", ZP_STREAM_ST)
    a.op("CMP", "imm", 0xFF)
    a.op("BNE", "rel", "m3_do_st")
    # Idle (in COMBAT!) -> update live HUD digits every frame!
    a.op("JSR", "abs", "write_hud_digits_front")
    a.op("JMP", "abs", "m3_fin")

    a.label("m3_do_st")
    a.op("CMP", "imm", 8)
    a.op("BNE", "rel", "m3_chk")
    a.op("JMP", "abs", "m3_flip")

    a.label("m3_chk")
    a.op("LDX", "zp", ZP_NEXT_FRAME); a.op("JSR", "abs", "select_frame_prg")
    a.op("LDX", "zp", ZP_STREAM_ST)
    a.op("LDA", "zp", ZP_PTR_LO); a.op("CLC"); a.op("ADC", "abx", "tbl_chk_lo"); a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "zp", ZP_PTR_HI); a.op("ADC", "abx", "tbl_chk_hi"); a.op("STA", "zp", ZP_PTR_HI)
    a.op("LDA", "zp", ZP_FRONT_NT); a.op("BNE", "rel", "b20")
    a.op("LDA", "imm", 0x24); a.op("JMP", "abs", "bsethi")
    a.label("b20"); a.op("LDA", "imm", 0x20)
    a.label("bsethi")
    a.op("CLC"); a.op("ADC", "abx", "tbl_chk_hi"); a.op("STA", "abs", 0x2006)
    a.op("LDA", "abx", "tbl_chk_lo"); a.op("STA", "abs", 0x2006)
    a.op("LDY", "imm", 0)
    a.label("c80")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY")
    a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY")
    a.op("CPY", "imm", 80); a.op("BNE", "rel", "c80")
    a.op("INC", "zp", ZP_STREAM_ST)
    a.op("JMP", "abs", "m3_fin")

    a.label("m3_flip")
    a.op("LDX", "zp", ZP_NEXT_FRAME); a.op("JSR", "abs", "select_frame_prg")
    a.op("LDA", "zp", ZP_PTR_LO); a.op("CLC"); a.op("ADC", "imm", 0x80); a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "zp", ZP_PTR_HI); a.op("ADC", "imm", 0x02); a.op("STA", "zp", ZP_PTR_HI)
    a.op("LDA", "zp", ZP_FRONT_NT); a.op("BNE", "rel", "a23")
    a.op("LDA", "imm", 0x27); a.op("JMP", "abs", "asethi")
    a.label("a23"); a.op("LDA", "imm", 0x23)
    a.label("asethi")
    a.op("STA", "abs", 0x2006); a.op("LDA", "imm", 0xC0); a.op("STA", "abs", 0x2006)
    a.op("LDY", "imm", 0)
    a.label("falp"); a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "abs", 0x2007); a.op("INY"); a.op("CPY", "imm", 40); a.op("BNE", "rel", "falp")
    a.op("LDX", "imm", 0)
    a.label("fplp"); a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "zpx", ZP_PAL_BUF); a.op("INY"); a.op("INX"); a.op("CPX", "imm", 16); a.op("BNE", "rel", "fplp")
    a.op("LDX", "imm", 0)
    a.label("fblp"); a.op("LDA", "iny", ZP_PTR_LO); a.op("STA", "zpx", ZP_BAND0); a.op("INY"); a.op("INX"); a.op("CPX", "imm", 4); a.op("BNE", "rel", "fblp")
    a.op("JSR", "abs", "upload_palettes")
    a.op("LDA", "zp", ZP_FRONT_NT); a.op("EOR", "imm", 1); a.op("STA", "zp", ZP_FRONT_NT)
    a.op("LDA", "zp", ZP_NEXT_FRAME); a.op("STA", "zp", ZP_FRAME)
    a.op("LDA", "imm", 0xFF); a.op("STA", "zp", ZP_STREAM_ST)

    a.label("m3_fin")
    a.op("LDA", "zp", ZP_BAND0); a.op("JSR", "abs", "set_bg_4k")
    a.op("LDA", "zp", ZP_ZAP_SLOT); a.op("CMP", "imm", 3); a.op("BCS", "rel", "m3_ch")
    a.op("LDA", "imm", 0x14); a.op("JMP", "abs", "m3_sm")
    a.label("m3_ch")
    a.op("LDA", "zp", ZP_HURT_TMR); a.op("BNE", "rel", "m3_red")
    a.op("LDA", "zp", ZP_STATE); a.op("CMP", "imm", 2); a.op("BEQ", "rel", "m3_red")
    a.op("LDA", "zp", ZP_FLASH_TMR); a.op("CMP", "imm", 5); a.op("BCS", "rel", "m3_fl")
    a.op("LDA", "imm", 0x1E); a.op("JMP", "abs", "m3_sm")
    a.label("m3_red"); a.op("LDA", "imm", 0x3E); a.op("JMP", "abs", "m3_sm")
    a.label("m3_fl"); a.op("LDA", "imm", 0x5E)
    a.label("m3_sm"); a.op("STA", "abs", 0x2001)

    a.op("LDA", "imm", 0); a.op("STA", "abs", 0x2005); a.op("STA", "abs", 0x2005)
    a.op("LDA", "zp", ZP_FRONT_NT); a.op("ORA", "imm", 0x88); a.op("STA", "abs", 0x2000)

    a.op("LDA", "imm", 1); a.op("STA", "zp", ZP_IRQ_BAND)
    a.op("STA", "abs", 0xE000)
    a.op("LDA", "imm", 40); a.op("STA", "abs", 0xC000); a.op("STA", "abs", 0xC001); a.op("STA", "abs", 0xE001)
    a.op("LDA", "imm", 1); a.op("STA", "zp", ZP_NMI_FLAG)
    a.op("PLA"); a.op("TAY"); a.op("PLA"); a.op("TAX"); a.op("PLA"); a.op("RTI")

    # --- MMC3 Scanline IRQ ---
    a.label("IRQ")
    a.op("PHA"); a.op("TXA"); a.op("PHA"); a.op("STA", "abs", 0xE000)
    a.op("LDX", "zp", ZP_IRQ_BAND)
    a.op("CPX", "imm", 4); a.op("BEQ", "rel", "iq_hud")
    a.op("LDA", "zpx", ZP_BAND0); a.op("JSR", "abs", "set_bg_4k")
    a.op("INC", "zp", ZP_IRQ_BAND)
    a.op("LDA", "imm", 39); a.op("STA", "abs", 0xC000); a.op("STA", "abs", 0xC001); a.op("STA", "abs", 0xE001)
    a.op("JMP", "abs", "iq_end")
    a.label("iq_hud")
    a.op("LDA", "imm", HUD_4K_BANK); a.op("JSR", "abs", "set_bg_4k")
    a.label("iq_end")
    a.op("PLA"); a.op("TAX"); a.op("PLA"); a.op("RTI")

    a.label("tbl_f_bank"); a.db(*frame_prg_bank)
    a.label("tbl_f_lo");   a.db(*frame_addr_lo)
    a.label("tbl_f_hi");   a.db(*frame_addr_hi)
    a.label("tbl_chk_lo"); a.db(*[(i * 80) & 0xFF for i in range(8)])
    a.label("tbl_chk_hi"); a.db(*[((i * 80) >> 8) & 0xFF for i in range(8)])

    code = a.emit()
    assert len(code) <= 8192 - 6, f"MMC3 playable code overflow: {len(code)}"
    prg_banks[7][0 : len(code)] = code
    struct.pack_into("<HHH", prg_banks[7], 8192 - 6, a.labels["NMI"], a.labels["RESET"], a.labels["IRQ"])

    header = struct.pack("<4sBBBB8x", b"NES\x1A", 4, 32, (4 & 0x0F) << 4 | 0x01, 4 & 0xF0)
    with open(out_path, "wb") as f:
        f.write(header)
        for b in prg_banks:
            f.write(b)
        f.write(chr_rom)
    print(f"Built PLAYABLE MMC3 ROM: {out_path} ({os.path.getsize(out_path):,} bytes, code={len(code)} bytes)")


def main():
    import argparse
    from build_playable_data import resolve_wad_path

    p = argparse.ArgumentParser(description="Assemble playable MMC3 and MMC5 NES ROMs from compiled sequence data.")
    p.add_argument("--wad", default=None, help="Path to user-supplied doom1.wad")
    p.add_argument("--out", default="output", help="Output directory containing playable_sequences.pkl (default: ./output)")
    args = p.parse_args()

    out_dir = args.out
    wad = WadFile(resolve_wad_path(args.wad))
    with open(os.path.join(out_dir, "playable_sequences.pkl"), "rb") as f:
        data = pickle.load(f)
    build_playable_mmc5(data["mmc5"], wad, os.path.join(out_dir, "doom_rail_mmc5.nes"))
    build_playable_mmc3(data["mmc3"], wad, os.path.join(out_dir, "doom_rail_mmc3.nes"))


if __name__ == "__main__":
    main()
