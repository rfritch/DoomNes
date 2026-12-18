"""
Bootable NES ROM Builder for BOTH:
  1. doom_rail_mmc3.nes (iNES Mapper 4 — MMC3 Scanline-Split, mass-producible cart!)
     - 64 KB PRG-ROM, 256 KB CHR-ROM (60 x 4KB 3D bands + 4KB HUD + 4KB OAM Sprites)
     - Double-buffered nametables ($2000 <-> $2400) for ZERO-tearing 3D corridor glides
     - Cycle-accurate MMC3 Scanline IRQ bank-switching at scanlines 40, 80, 120, and 160 (HUD)
     - Interactive D-pad OAM Crosshair + A / Port-2 NES Zapper Trigger shotgun blast + APU SFX
  2. doom_rail_mmc5.nes (iNES Mapper 5 — MMC5 ExGrafix, Oblo BX3D tech!)
     - 64 KB PRG-ROM, 128 KB CHR-ROM (shared BX3D tile codebook + HUD + OAM Sprites)
     - Authentic MMC5 ExGrafix mode ($5104=%01, switched to %10 during VBlank updates)
     - Per-8x8-tile palettes + 16,384-tile addressing
     - Same D-pad Crosshair + Auto-Rail + Zapper Trigger + APU shotgun SFX!

Includes a clean, self-contained 2-pass 6502 assembler so zero external tools are required.
"""

from __future__ import annotations

import os
import pickle
import struct
from typing import Dict, List, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

from generate_comparison import build_doom_hud_image
from nes_compiler import (
    DOOM_BG_PALETTE_RED,
    NES_PALETTE,
    CompiledSequence,
    encode_chr_tile,
    quantize_frame_to_nes,
)
from wad_renderer import WadFile


# ==============================================================================
# Clean 2-Pass 6502 Assembler (with exact opcode table & branch range checking)
# ==============================================================================
class Asm6502:
    """Minimal, rock-solid 2-pass 6502 assembler."""

    OPCODES = {
        # Implied / Accumulator
        ("NOP", "imp"): 0xEA, ("SEI", "imp"): 0x78, ("CLI", "imp"): 0x58,
        ("CLD", "imp"): 0xD8, ("CLC", "imp"): 0x18, ("SEC", "imp"): 0x38,
        ("TXS", "imp"): 0x9A, ("TSX", "imp"): 0xBA, ("TAX", "imp"): 0xAA,
        ("TXA", "imp"): 0x8A, ("TAY", "imp"): 0xA8, ("TYA", "imp"): 0x98,
        ("INX", "imp"): 0xE8, ("DEX", "imp"): 0xCA, ("INY", "imp"): 0xC8,
        ("DEY", "imp"): 0x88, ("PHA", "imp"): 0x48, ("PLA", "imp"): 0x68,
        ("PHP", "imp"): 0x08, ("PLP", "imp"): 0x28, ("RTS", "imp"): 0x60,
        ("RTI", "imp"): 0x40, ("ASL", "acc"): 0x0A, ("LSR", "acc"): 0x4A,
        ("ROL", "acc"): 0x2A, ("ROR", "acc"): 0x6A,
        # Immediate
        ("LDA", "imm"): 0xA9, ("LDX", "imm"): 0xA2, ("LDY", "imm"): 0xA0,
        ("CMP", "imm"): 0xC9, ("CPX", "imm"): 0xE0, ("CPY", "imm"): 0xC0,
        ("ADC", "imm"): 0x69, ("SBC", "imm"): 0xE9, ("AND", "imm"): 0x29,
        ("ORA", "imm"): 0x09, ("EOR", "imm"): 0x49,
        # Zero Page
        ("LDA", "zp"): 0xA5, ("LDX", "zp"): 0xA6, ("LDY", "zp"): 0xA4,
        ("STA", "zp"): 0x85, ("STX", "zp"): 0x86, ("STY", "zp"): 0x84,
        ("INC", "zp"): 0xE6, ("DEC", "zp"): 0xC6, ("CMP", "zp"): 0xC5,
        ("CPX", "zp"): 0xE4, ("CPY", "zp"): 0xC4, ("ADC", "zp"): 0x65,
        ("SBC", "zp"): 0xE5, ("AND", "zp"): 0x25, ("ORA", "zp"): 0x05,
        ("EOR", "zp"): 0x45, ("BIT", "zp"): 0x24, ("ASL", "zp"): 0x06,
        ("LSR", "zp"): 0x46, ("ROL", "zp"): 0x26, ("ROR", "zp"): 0x66,
        # Zero Page, X
        ("LDA", "zpx"): 0xB5, ("STA", "zpx"): 0x95, ("LDY", "zpx"): 0xB4,
        ("STY", "zpx"): 0x94, ("INC", "zpx"): 0xF6, ("DEC", "zpx"): 0xD6,
        ("ADC", "zpx"): 0x75, ("CMP", "zpx"): 0xD5, ("AND", "zpx"): 0x35,
        ("ORA", "zpx"): 0x15, ("EOR", "zpx"): 0x55,
        # Absolute
        ("LDA", "abs"): 0xAD, ("LDX", "abs"): 0xAE, ("LDY", "abs"): 0xAC,
        ("STA", "abs"): 0x8D, ("STX", "abs"): 0x8E, ("STY", "abs"): 0x8C,
        ("INC", "abs"): 0xEE, ("DEC", "abs"): 0xCE, ("CMP", "abs"): 0xCD,
        ("ADC", "abs"): 0x6D, ("SBC", "abs"): 0xED, ("AND", "abs"): 0x2D,
        ("ORA", "abs"): 0x0D, ("EOR", "abs"): 0x4D, ("BIT", "abs"): 0x2C,
        ("JMP", "abs"): 0x4C, ("JSR", "abs"): 0x20,
        # Absolute, X / Y
        ("LDA", "abx"): 0xBD, ("STA", "abx"): 0x9D, ("LDY", "abx"): 0xBC,
        ("CMP", "abx"): 0xDD, ("ADC", "abx"): 0x7D, ("ORA", "abx"): 0x1D,
        ("AND", "abx"): 0x3D,
        ("LDA", "aby"): 0xB9, ("STA", "aby"): 0x99, ("LDX", "aby"): 0xBE,
        ("CMP", "aby"): 0xD9, ("ADC", "aby"): 0x79,
        # Indirect, Y
        ("LDA", "iny"): 0xB1, ("STA", "iny"): 0x91, ("ADC", "iny"): 0x71,
        ("ORA", "iny"): 0x11, ("AND", "iny"): 0x31, ("CMP", "iny"): 0xD1,
        # Relative branches
        ("BPL", "rel"): 0x10, ("BMI", "rel"): 0x30, ("BVC", "rel"): 0x50,
        ("BVS", "rel"): 0x70, ("BCC", "rel"): 0x90, ("BCS", "rel"): 0xB0,
        ("BNE", "rel"): 0xD0, ("BEQ", "rel"): 0xF0,
    }

    def __init__(self, org: int):
        self.org = org
        self.pc = org
        self.items: List[Tuple] = []
        self.labels: Dict[str, int] = {}

    def label(self, name: str):
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = self.pc

    def op(self, mnem: str, mode: str = "imp", arg: Union[int, str, Tuple[str, str], None] = None):
        code = self.OPCODES[(mnem.upper(), mode)]
        size = 1 if mode in ("imp", "acc") else (2 if mode in ("imm", "zp", "zpx", "iny", "rel") else 3)
        self.items.append(("op", self.pc, code, mode, arg, size))
        self.pc += size

    def db(self, *vals: Union[int, bytes, bytearray]):
        buf = bytearray()
        for v in vals:
            if isinstance(v, (bytes, bytearray)):
                buf.extend(v)
            else:
                buf.append(v & 0xFF)
        self.items.append(("raw", self.pc, bytes(buf)))
        self.pc += len(buf)

    def dw(self, *vals: Union[int, str]):
        for v in vals:
            self.items.append(("dw", self.pc, v))
            self.pc += 2

    def _resolve(self, arg) -> int:
        if isinstance(arg, int):
            return arg
        if isinstance(arg, str):
            return self.labels[arg]
        if isinstance(arg, tuple):
            kind, name = arg
            val = self.labels[name] if isinstance(name, str) else int(name)
            if kind == "lo":
                return val & 0xFF
            if kind == "hi":
                return (val >> 8) & 0xFF
            if kind == "add":
                return val + int(arg[2])
        raise ValueError(f"Cannot resolve arg: {arg!r}")

    def emit(self) -> bytes:
        out = bytearray()
        for item in self.items:
            kind = item[0]
            if kind == "raw":
                out.extend(item[2])
            elif kind == "dw":
                val = self._resolve(item[2])
                out.append(val & 0xFF)
                out.append((val >> 8) & 0xFF)
            elif kind == "op":
                _, pc, code, mode, arg, size = item
                out.append(code)
                if size == 2:
                    if mode == "rel":
                        target = self._resolve(arg)
                        delta = target - (pc + 2)
                        if delta < -128 or delta > 127:
                            raise ValueError(f"Branch out of range ({delta}) at ${pc:04X} -> {arg}")
                        out.append(delta & 0xFF)
                    else:
                        out.append(self._resolve(arg) & 0xFF)
                elif size == 3:
                    val = self._resolve(arg)
                    out.append(val & 0xFF)
                    out.append((val >> 8) & 0xFF)
        return bytes(out)


# ==============================================================================
# Shared HUD + OAM Crosshair/Shotgun Tile Generators
# ==============================================================================
def build_hud_chr_and_nt(wad: WadFile) -> Tuple[bytes, bytes, bytes, bytes]:
    """
    Quantizes our 256x64 NES Doom HUD into 1 standard 4KB CHR bank (<=256 tiles),
    strictly restricting HUD palettes to 0, 1, 2 (which stay identical across all rooms,
    so HUD colors never shift when Palette 3 switches between Blue Carpet and Red Lights!).
    """
    hud_rgb = build_doom_hud_image(wad)
    # Copy Palette 0 into slot 3 during HUD quantization so HUD only ever uses invariant Palettes 0, 1, 2!
    hud_pals = DOOM_BG_PALETTE_RED.copy()
    hud_pals[3] = hud_pals[0]
    px_2bpp, tile_pal = quantize_frame_to_nes(hud_rgb, hud_pals, block_mode="mmc3", dither_strength=16.0)
    tile_pal[tile_pal == 3] = 0

    chr_tiles: List[bytes] = []
    tile_map: Dict[bytes, int] = {}
    nt = bytearray()
    exram_pals = bytearray()

    for ty in range(8):
        for tx in range(32):
            tb = encode_chr_tile(px_2bpp[ty * 8 : (ty + 1) * 8, tx * 8 : (tx + 1) * 8])
            idx = tile_map.get(tb)
            if idx is None:
                idx = len(chr_tiles)
                tile_map[tb] = idx
                chr_tiles.append(tb)
            nt.append(idx)
            exram_pals.append(int(tile_pal[ty, tx]))

    chr_4kb = b"".join(chr_tiles) + b"\x00" * (16 * (256 - len(chr_tiles)))

    attr = bytearray()
    for arow in range(2):
        for acol in range(8):
            ty0 = arow * 4
            tx0 = acol * 4
            tl = int(tile_pal[ty0, tx0]) & 3
            tr = int(tile_pal[ty0, tx0 + 2]) & 3
            bl = int(tile_pal[ty0 + 2, tx0]) & 3
            br = int(tile_pal[ty0 + 2, tx0 + 2]) & 3
            attr.append(tl | (tr << 2) | (bl << 4) | (br << 6))

    return chr_4kb, bytes(nt), bytes(attr), bytes(exram_pals)


def build_sprite_4kb_bank(wad: WadFile) -> Tuple[bytes, List[int]]:
    """
    Creates a 4KB OAM sprite CHR bank + per-tile sprite palette table (for 6x6 = 36 shotgun tiles):
      - Tile $00: Empty transparent
      - Tile $01: Crisp Zapper/D-pad Crosshair reticle (8x8)
      - Tile $02: Shotgun Muzzle Flash burst (8x8)
      - Tiles $10..$33: Sleek 48x48 (6x6) 2-palette Doom Shotgun (SHTGA0) WITH TRUE BLACK ($0F)!
          Palette 1 = Black/Steel Barrel (1=$0F black, 2=$00 dark steel, 3=$20 bright white glint)
          Palette 2 = Black/Wood Stock   (1=$0F black, 2=$07 dark wood,  3=$17 warm tan)
    """
    tiles = [b"\x00" * 16 for _ in range(256)]
    sg_tile_pals = [1] * 36

    # Tile $01: Crosshair reticle
    ch = np.zeros((8, 8), dtype=np.uint8)
    for i in (0, 1, 6, 7):
        ch[3, i] = 3
        ch[4, i] = 3
        ch[i, 3] = 3
        ch[i, 4] = 3
    ch[3, 3] = 2
    ch[4, 4] = 2
    tiles[1] = encode_chr_tile(ch)

    # Tile $02: Muzzle flash burst
    mf = np.zeros((8, 8), dtype=np.uint8)
    for y in range(8):
        for x in range(8):
            d = abs(x - 3.5) + abs(y - 3.5)
            if d < 2.5:
                mf[y, x] = 3
            elif d < 4.5:
                mf[y, x] = 2
    tiles[2] = encode_chr_tile(mf)

    # Tiles $10..$33: 6x6 (48x48) Shotgun preserving exact SHTGA0 aspect ratio inside a 48x48 canvas!
    patch = wad.decode_patch("SHTGA0")
    if patch is not None:
        pw, ph, _, _, pimg = patch
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        m = pimg >= 0
        rgba[m, :3] = wad.palette[pimg[m]]
        rgba[m, 3] = 255
        # Preserve exact aspect ratio (SHTGA0 is 79x60 -> scale to 48x36 and anchor at bottom of 48x48!)
        scale = min(48.0 / pw, 48.0 / ph)
        nw, nh = int(round(pw * scale)), int(round(ph * scale))
        resized = Image.fromarray(rgba, "RGBA").resize((nw, nh), Image.Resampling.NEAREST)
        canvas = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        canvas.paste(resized, ((48 - nw) // 2, 48 - nh))
        sp = np.array(canvas)

        # CRITICAL: Include TRUE BLACK ($0F) as color 1 in BOTH sprite palettes so dark shadows/outlines
        # stay razor-sharp black instead of turning into a solid grey/brown silhouette!
        pal_steel = NES_PALETTE[[0x0F, 0x00, 0x20]].astype(np.float32)  # Pal 1: Black / Dark Steel / White
        pal_wood = NES_PALETTE[[0x0F, 0x07, 0x17]].astype(np.float32)   # Pal 2: Black / Dark Wood / Tan

        for ty in range(6):
            for tx in range(6):
                sub = sp[ty * 8 : (ty + 1) * 8, tx * 8 : (tx + 1) * 8]
                vis = sub[:, :, 3] > 128
                px_2bpp = np.zeros((8, 8), dtype=np.uint8)
                best_p = 1
                if np.any(vis):
                    pix = sub[vis, :3].astype(np.float32)
                    d1 = np.sum((pix[:, None, :] - pal_steel[None, :, :]) ** 2, axis=2)
                    d2 = np.sum((pix[:, None, :] - pal_wood[None, :, :]) ** 2, axis=2)
                    i1, e1 = np.argmin(d1, axis=1), float(np.sum(np.min(d1, axis=1)))
                    i2, e2 = np.argmin(d2, axis=1), float(np.sum(np.min(d2, axis=1)))
                    # Use steel palette for barrel/upper receiver, wood palette only where warm brown dominates
                    if e2 * 1.15 < e1 and ty >= 3:
                        best_p = 2
                        px_2bpp[vis] = (i2 + 1).astype(np.uint8)
                    else:
                        best_p = 1
                        px_2bpp[vis] = (i1 + 1).astype(np.uint8)
                idx = ty * 6 + tx
                sg_tile_pals[idx] = best_p
                tiles[0x10 + idx] = encode_chr_tile(px_2bpp)

    return b"".join(tiles), sg_tile_pals


def pack_mmc3_frame_attributes(tile_pals: np.ndarray) -> bytes:
    """Packs 20x32 per-tile palettes (already 16x16 aligned) into 40 NES attribute bytes (rows 0..19)."""
    attr = bytearray()
    for arow in range(5):  # 5 attribute rows = 20 tile rows (160px)
        for acol in range(8):
            ty0 = arow * 4
            tx0 = acol * 4
            tl = int(tile_pals[ty0, tx0]) & 3
            tr = int(tile_pals[ty0, tx0 + 2]) & 3
            bl = int(tile_pals[ty0 + 2, tx0]) & 3
            br = int(tile_pals[ty0 + 2, tx0 + 2]) & 3
            attr.append(tl | (tr << 2) | (bl << 4) | (br << 6))
    return bytes(attr)


# ==============================================================================
# ROM 1: MMC3 (Mapper 4) — Double-Buffered Scanline-Split 3D Rail Shooter!
# ==============================================================================
def build_mmc3_rom(seq: CompiledSequence, wad: WadFile, out_path: str):
    """
    Emits a 100% genuine, bootable iNES Mapper 4 (MMC3) ROM:
      - 64 KB PRG-ROM (8 x 8KB banks)
      - 256 KB CHR-ROM (60 x 4KB 3D bands + bank 60 HUD + bank 61 Sprites + 2 spare)
      - Double-buffered nametables ($2000 <-> $2400) for ZERO-flicker 3D glides!
      - Scanline IRQ swaps CHR banks cleanly at scanlines 40, 80, 120, and 160 (HUD)!
    """
    num_frames = len(seq.frames)
    assert num_frames <= 15, "MMC3 256KB CHR holds up to 15 4-band frames + HUD + Sprites"

    hud_chr_4kb, hud_nt, hud_attr, _ = build_hud_chr_and_nt(wad)
    spr_chr_4kb, sg_tile_pals = build_sprite_4kb_bank(wad)

    # Assemble 256 KB CHR-ROM (64 x 4KB banks)
    chr_rom = bytearray()
    for bank_idx in range(len(seq.chr_tiles) // 256):
        chr_rom.extend(b"".join(seq.chr_tiles[bank_idx * 256 : (bank_idx + 1) * 256]))
    # Pad up to bank 60
    while len(chr_rom) < 60 * 4096:
        chr_rom.extend(b"\x00" * 4096)
    HUD_4K_BANK = 60
    SPR_4K_BANK = 61
    chr_rom.extend(hud_chr_4kb)
    chr_rom.extend(spr_chr_4kb)
    while len(chr_rom) < 256 * 1024:
        chr_rom.extend(b"\x00" * 4096)
    assert len(chr_rom) == 256 * 1024

    # Pack frame data into PRG Banks 0..5 (8 KB each, mapped at $8000-$9FFF)
    # Each frame record = 704 bytes ($2C0):
    #   [0..639]:   640 nametable tile bytes (rows 0..19)
    #   [640..679]: 40 attribute bytes (attr rows 0..4)
    #   [680..695]: 16 BG palette bytes
    #   [696..699]: 4 band 4KB CHR bank numbers
    #   [700..703]: pad
    FRAME_REC_SIZE = 704
    FRAMES_PER_8K = 10  # 10 * 704 = 7040 <= 8192

    prg_banks = [bytearray(8192) for _ in range(8)]
    frame_prg_bank = []
    frame_addr_lo = []
    frame_addr_hi = []

    for fi, f in enumerate(seq.frames):
        b_idx = fi // FRAMES_PER_8K
        slot = fi % FRAMES_PER_8K
        off = slot * FRAME_REC_SIZE
        rec = bytearray()
        rec.extend(f.tile_ids.astype(np.uint8).tobytes())       # 640
        rec.extend(pack_mmc3_frame_attributes(f.tile_pals))     # 40
        rec.extend(f.palettes.astype(np.uint8).tobytes())       # 16
        rec.extend(bytes(seq.mmc3_band_banks[fi]))              # 4
        rec.extend(b"\x00\x00\x00\x00")                         # 4
        assert len(rec) == FRAME_REC_SIZE
        prg_banks[b_idx][off : off + FRAME_REC_SIZE] = rec

        addr = 0x8000 + off
        frame_prg_bank.append(b_idx)
        frame_addr_lo.append(addr & 0xFF)
        frame_addr_hi.append((addr >> 8) & 0xFF)

    # Store HUD NT (256B) + HUD Attr (16B) in Bank 6 ($C000)
    HUD_NT_ADDR = 0xC000
    HUD_ATTR_ADDR = 0xC100
    prg_banks[6][0:256] = hud_nt
    prg_banks[6][256:272] = hud_attr

    # Zero-page variable layout
    ZP_PTR_LO     = 0x00
    ZP_PTR_HI     = 0x01
    ZP_FRAME      = 0x02  # Currently displayed frame (0..14)
    ZP_NEXT_FRAME = 0x03  # Frame being streamed into back nametable
    ZP_FRONT_NT   = 0x04  # 0 => $2000 visible ($2400 back), 1 => $2400 visible ($2000 back)
    ZP_STREAM_ST  = 0x05  # 0..4 = streaming chunk, 5 = ready to flip, 0xFF = idle
    ZP_GLIDE_TMR  = 0x06  # Countdown frames before advancing to next rail frame
    ZP_AUTO_MODE  = 0x07  # 1 = auto-rail glide, 0 = manual
    ZP_DIR        = 0x08  # 0 = forward, 1 = backward (ping-pong!)
    ZP_IRQ_BAND   = 0x09  # 1..4 inside scanline IRQ
    ZP_BAND0      = 0x0A  # Active 4KB bank for band 0..3
    ZP_BAND1      = 0x0B
    ZP_BAND2      = 0x0C
    ZP_BAND3      = 0x0D
    ZP_PAD        = 0x0E
    ZP_PAD_PREV   = 0x0F
    ZP_PAD_NEW    = 0x10
    ZP_CUR_X      = 0x11
    ZP_CUR_Y      = 0x12
    ZP_FLASH_TMR  = 0x13  # Shotgun muzzle flash countdown
    ZP_NMI_FLAG   = 0x14
    ZP_TEMP       = 0x15
    ZP_PPU_HI     = 0x16
    ZP_PPU_LO     = 0x17
    ZP_PAL_BUF    = 0x20  # 16 bytes ($20..$2F) active BG palettes
    ZP_NEXT_BANDS = 0x30  # 4 bytes ($30..$33) staged bands for next frame

    # Assemble Fixed Bank 7 at $E000-$FFFF
    a = Asm6502(0xE000)

    # --- Helper: set_mmc3_bg_4k(A = 4KB bank index) ---
    a.label("set_bg_4k")
    a.op("ASL", "acc")
    a.op("ASL", "acc")             # A = 1KB bank index (bank * 4)
    a.op("TAX")
    a.op("LDA", "imm", 0x00)       # MMC3 R0 ($0000-$07FF)
    a.op("STA", "abs", 0x8000)
    a.op("STX", "abs", 0x8001)
    a.op("INX")
    a.op("INX")
    a.op("LDA", "imm", 0x01)       # MMC3 R1 ($0800-$0FFF)
    a.op("STA", "abs", 0x8000)
    a.op("STX", "abs", 0x8001)
    a.op("RTS")

    # --- Helper: select_frame_prg(X = frame index) -> sets PRG bank & ZP_PTR ---
    a.label("select_frame_prg")
    a.op("LDA", "imm", 0x06)       # MMC3 R6 ($8000-$9FFF)
    a.op("STA", "abs", 0x8000)
    a.op("LDA", "abx", "tbl_f_bank")
    a.op("STA", "abs", 0x8001)
    a.op("LDA", "abx", "tbl_f_lo")
    a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "abx", "tbl_f_hi")
    a.op("STA", "zp", ZP_PTR_HI)
    a.op("RTS")

    # --- Helper: write_hud_to_nt(A = base NT high byte: $20 or $24) ---
    a.label("write_hud_to_nt")
    a.op("PHA")
    a.op("CLC")
    a.op("ADC", "imm", 0x02)       # $2280 or $2680 (tile row 20)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x80)
    a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0x00)
    a.label("hud_nt_loop")
    a.op("LDA", "abx", HUD_NT_ADDR)
    a.op("STA", "abs", 0x2007)
    a.op("INX")
    a.op("BNE", "rel", "hud_nt_loop")
    # HUD attributes: $23E8 or $27E8 (16 bytes)
    a.op("PLA")
    a.op("CLC")
    a.op("ADC", "imm", 0x03)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xE8)
    a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0x00)
    a.label("hud_attr_loop")
    a.op("LDA", "abx", HUD_ATTR_ADDR)
    a.op("STA", "abs", 0x2007)
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "hud_attr_loop")
    a.op("RTS")

    # --- Helper: load_frame_full_nt0 (initial boot upload while rendering off) ---
    a.label("load_frame_full_nt0")
    a.op("LDX", "zp", ZP_FRAME)
    a.op("JSR", "abs", "select_frame_prg")
    a.op("LDA", "imm", 0x20)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2006)
    # 640 bytes = 2 * 256 + 128
    a.op("LDX", "imm", 2)
    a.op("LDY", "imm", 0)
    a.label("lf_p256")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("BNE", "rel", "lf_p256")
    a.op("INC", "zp", ZP_PTR_HI)
    a.op("DEX")
    a.op("BNE", "rel", "lf_p256")
    # Final 128 NT bytes
    a.op("LDY", "imm", 0)
    a.label("lf_p128")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("CPY", "imm", 128)
    a.op("BNE", "rel", "lf_p128")
    # 40 attribute bytes at $23C0 (offset 128..167 from current ZP_PTR)
    a.op("LDA", "imm", 0x23)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xC0)
    a.op("STA", "abs", 0x2006)
    a.label("lf_attr")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("CPY", "imm", 168)
    a.op("BNE", "rel", "lf_attr")
    # 16 palette bytes -> ZP_PAL_BUF (offset 168..183)
    a.op("LDX", "imm", 0)
    a.label("lf_pal")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "zpx", ZP_PAL_BUF)
    a.op("INY")
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "lf_pal")
    # 4 band banks -> ZP_BAND0..3 (offset 184..187)
    a.op("LDX", "imm", 0)
    a.label("lf_bands")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "zpx", ZP_BAND0)
    a.op("INY")
    a.op("INX")
    a.op("CPX", "imm", 4)
    a.op("BNE", "rel", "lf_bands")
    a.op("RTS")

    # --- Helper: upload_palettes (writes 16 BG + 16 Sprite palettes to $3F00) ---
    a.label("upload_palettes")
    a.op("LDA", "imm", 0x3F)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("up_bg_loop")
    a.op("LDA", "zpx", ZP_PAL_BUF)
    a.op("STA", "abs", 0x2007)
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "up_bg_loop")
    a.op("LDX", "imm", 0)
    a.label("up_sp_loop")
    a.op("LDA", "abx", "tbl_spr_pal")
    a.op("STA", "abs", 0x2007)
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "up_sp_loop")
    a.op("RTS")

    # --- Helper: play_shotgun_sfx (punchy NES APU Noise + Triangle blast!) ---
    a.label("play_shotgun_sfx")
    a.op("LDA", "imm", 0x0F)
    a.op("STA", "abs", 0x4015)     # Enable APU channels
    a.op("LDA", "imm", 0x1F)       # Noise: loud decay envelope
    a.op("STA", "abs", 0x400C)
    a.op("LDA", "imm", 0x0D)       # Deep gritty shotgun blast pitch
    a.op("STA", "abs", 0x400E)
    a.op("LDA", "imm", 0x38)       # Length counter
    a.op("STA", "abs", 0x400F)
    # Low punchy thump on Pulse 1 sweep
    a.op("LDA", "imm", 0x9F)
    a.op("STA", "abs", 0x4000)
    a.op("LDA", "imm", 0x8B)       # Downward pitch sweep!
    a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0x80)
    a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x28)
    a.op("STA", "abs", 0x4003)
    a.op("RTS")

    # --- Helper: update_oam (builds Crosshair + 4x5 Shotgun + optional Muzzle Flash at $0200) ---
    a.label("update_oam")
    # Clear OAM ($0200..$02FF) off-screen ($FE)
    a.op("LDA", "imm", 0xFE)
    a.op("LDX", "imm", 0)
    a.label("clr_oam")
    a.op("STA", "abx", 0x0200)
    a.op("INX")
    a.op("BNE", "rel", "clr_oam")

    # Sprite 0: Zapper/D-pad Crosshair reticle (palette 0 = bright red/white)
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("STA", "abs", 0x0200)
    a.op("LDA", "imm", 0x01)
    a.op("STA", "abs", 0x0201)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x0202)
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("STA", "abs", 0x0203)

    # Sprites 1..36: Full-size 6x6 (48x48) 2-palette Shotgun centered at bottom of 160px viewport!
    # Recoil shifts shotgun down 4px while ZP_FLASH_TMR > 0!
    a.op("LDY", "imm", 0)          # 0..35 tile loop
    a.label("sg_loop")
    a.op("LDA", "aby", "tbl_sg_y")
    a.op("LDX", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "sg_no_rec")
    a.op("CLC")
    a.op("ADC", "imm", 4)          # Shotgun kickback recoil!
    a.label("sg_no_rec")
    a.op("PHA")
    a.op("TYA")
    a.op("CLC")
    a.op("ADC", "imm", 1)
    a.op("ASL", "acc")
    a.op("ASL", "acc")
    a.op("TAX")
    a.op("PLA")
    a.op("STA", "abx", 0x0200)     # Y
    a.op("TYA")
    a.op("CLC")
    a.op("ADC", "imm", 0x10)       # Tile $10..$33
    a.op("STA", "abx", 0x0201)
    a.op("LDA", "aby", "tbl_sg_pal")  # Per-tile Steel (1) or Wood (2) palette!
    a.op("STA", "abx", 0x0202)
    a.op("LDA", "aby", "tbl_sg_x")
    a.op("STA", "abx", 0x0203)     # X
    a.op("INY")
    a.op("CPY", "imm", 36)
    a.op("BNE", "rel", "sg_loop")

    # Optional Muzzle Flash sprites (Sprites 37..38 at $0294, $0298) when firing!
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "no_mflash")
    a.op("LDA", "imm", 104)
    a.op("STA", "abs", 0x0294)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x0295)
    a.op("LDA", "imm", 0x03)       # Palette 3 (yellow/orange fire!)
    a.op("STA", "abs", 0x0296)
    a.op("LDA", "imm", 120)
    a.op("STA", "abs", 0x0297)
    a.op("LDA", "imm", 104)
    a.op("STA", "abs", 0x0298)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x0299)
    a.op("LDA", "imm", 0x43)       # H-flip + Palette 3
    a.op("STA", "abs", 0x029A)
    a.op("LDA", "imm", 128)
    a.op("STA", "abs", 0x029B)
    a.label("no_mflash")
    a.op("RTS")

    # --- Helper: read_input (Controller 1 + Port 2 NES Zapper trigger!) ---
    a.label("read_input")
    a.op("LDA", "zp", ZP_PAD)
    a.op("STA", "zp", ZP_PAD_PREV)
    a.op("LDA", "imm", 1)
    a.op("STA", "abs", 0x4016)
    a.op("LDA", "imm", 0)
    a.op("STA", "abs", 0x4016)
    a.op("LDX", "imm", 8)
    a.label("pad_loop")
    a.op("LDA", "abs", 0x4016)
    a.op("LSR", "acc")
    a.op("ROL", "zp", ZP_PAD)
    a.op("DEX")
    a.op("BNE", "rel", "pad_loop")
    # Also OR in Port 2 NES Zapper Trigger ($4017 bit 4 = $10 -> map to A button bit 7 = $80!)
    a.op("LDA", "abs", 0x4017)
    a.op("AND", "imm", 0x10)
    a.op("BEQ", "rel", "no_zapper")
    a.op("LDA", "zp", ZP_PAD)
    a.op("ORA", "imm", 0x80)
    a.op("STA", "zp", ZP_PAD)
    a.label("no_zapper")
    # Newly pressed = PAD & ~PAD_PREV
    a.op("LDA", "zp", ZP_PAD_PREV)
    a.op("EOR", "imm", 0xFF)
    a.op("AND", "zp", ZP_PAD)
    a.op("STA", "zp", ZP_PAD_NEW)
    a.op("RTS")

    # ==========================================================================
    # RESET Entry Point
    # ==========================================================================
    a.label("RESET")
    a.op("SEI")
    a.op("CLD")
    a.op("LDA", "imm", 0x40)
    a.op("STA", "abs", 0x4017)     # Disable APU frame IRQ
    a.op("LDX", "imm", 0xFF)
    a.op("TXS")
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2000)
    a.op("STA", "abs", 0x2001)
    a.op("STA", "abs", 0x4010)
    a.op("STA", "abs", 0xE000)     # Disable MMC3 IRQ

    # Wait 2 VBlanks for PPU warm-up
    a.label("vwait1")
    a.op("BIT", "abs", 0x2002)
    a.op("BPL", "rel", "vwait1")
    # Clear zero page
    a.op("LDA", "imm", 0)
    a.op("TAX")
    a.label("clr_zp")
    a.op("STA", "zpx", 0x00)
    a.op("INX")
    a.op("BNE", "rel", "clr_zp")
    a.label("vwait2")
    a.op("BIT", "abs", 0x2002)
    a.op("BPL", "rel", "vwait2")

    # MMC3 Init: Vertical mirroring ($A000=0 => $2000 & $2400 distinct for double buffering!)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0xA000)
    # Fixed PRG bank 6 at $A000? Wait: MMC3 R7 maps $A000-$BFFF, $C000-$DFFF is second-to-last (bank 6), $E000-$FFFF is last (bank 7)!
    # Map Sprite 4KB bank (61 => 1KB banks 244..247) to R2..R5 ($1000-$1FFF)
    for reg_i in range(4):
        a.op("LDA", "imm", 2 + reg_i)
        a.op("STA", "abs", 0x8000)
        a.op("LDA", "imm", SPR_4K_BANK * 4 + reg_i)
        a.op("STA", "abs", 0x8001)

    # Initial game state
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_FRAME)
    a.op("STA", "zp", ZP_FRONT_NT)
    a.op("LDA", "imm", 0xFF)
    a.op("STA", "zp", ZP_STREAM_ST)
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_AUTO_MODE)
    a.op("LDA", "imm", 25)
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.op("LDA", "imm", 124)
    a.op("STA", "zp", ZP_CUR_X)
    a.op("LDA", "imm", 76)
    a.op("STA", "zp", ZP_CUR_Y)

    # Load HUD into BOTH nametables ($2000 & $2400) so double-buffer flips keep HUD rock solid!
    a.op("LDA", "imm", 0x20)
    a.op("JSR", "abs", "write_hud_to_nt")
    a.op("LDA", "imm", 0x24)
    a.op("JSR", "abs", "write_hud_to_nt")

    # Load Frame 0 into NT0 ($2000) & palettes
    a.op("JSR", "abs", "load_frame_full_nt0")
    a.op("JSR", "abs", "upload_palettes")
    a.op("JSR", "abs", "update_oam")

    # Set Band 0 CHR bank & enable NMI + rendering (BG at $0000, Sprites at $1000)
    a.op("LDA", "zp", ZP_BAND0)
    a.op("JSR", "abs", "set_bg_4k")
    a.op("LDA", "imm", 0x88)       # NMI on, Sprites=$1000, BG=$0000, NT=$2000
    a.op("STA", "abs", 0x2000)
    a.op("LDA", "imm", 0x1E)       # Show BG + Sprites
    a.op("STA", "abs", 0x2001)
    a.op("CLI")

    # ==========================================================================
    # MAIN LOOP (runs once per NMI)
    # ==========================================================================
    a.label("main_loop")
    a.op("LDA", "zp", ZP_NMI_FLAG)
    a.op("BEQ", "rel", "main_loop")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_NMI_FLAG)

    a.op("JSR", "abs", "read_input")

    # Crosshair D-pad movement (Up=$08, Down=$04, Left=$02, Right=$01)
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x01)       # Right
    a.op("BEQ", "rel", "chk_left")
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("CMP", "imm", 244)
    a.op("BCS", "rel", "chk_left")
    a.op("ADC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_X)
    a.label("chk_left")
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x02)       # Left
    a.op("BEQ", "rel", "chk_down")
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("CMP", "imm", 4)
    a.op("BCC", "rel", "chk_down")
    a.op("SEC")
    a.op("SBC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_X)
    a.label("chk_down")
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x04)       # Down
    a.op("BEQ", "rel", "chk_up")
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("CMP", "imm", 148)
    a.op("BCS", "rel", "chk_up")
    a.op("ADC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_Y)
    a.label("chk_up")
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x08)       # Up
    a.op("BEQ", "rel", "chk_fire")
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("CMP", "imm", 4)
    a.op("BCC", "rel", "chk_fire")
    a.op("SEC")
    a.op("SBC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_Y)

    # Fire Shotgun (A button $80 or Zapper trigger!)
    a.label("chk_fire")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x80)
    a.op("BEQ", "rel", "chk_select")
    a.op("LDA", "imm", 8)
    a.op("STA", "zp", ZP_FLASH_TMR)
    a.op("JSR", "abs", "play_shotgun_sfx")

    # SELECT ($20) toggles Auto-Rail vs Manual Step
    a.label("chk_select")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x20)
    a.op("BEQ", "rel", "chk_flash_dec")
    a.op("LDA", "zp", ZP_AUTO_MODE)
    a.op("EOR", "imm", 1)
    a.op("STA", "zp", ZP_AUTO_MODE)

    a.label("chk_flash_dec")
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "chk_rail")
    a.op("DEC", "zp", ZP_FLASH_TMR)

    # Rail Frame Stepper (only start a new double-buffered stream if ZP_STREAM_ST == $FF)
    a.label("chk_rail")
    a.op("LDA", "zp", ZP_STREAM_ST)
    a.op("CMP", "imm", 0xFF)
    a.op("BNE", "rel", "done_rail")

    # Manual controls: START ($10) = next frame, B ($40) = prev frame
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x10)
    a.op("BNE", "rel", "step_fwd")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x40)
    a.op("BNE", "rel", "step_back")

    # Auto-Rail glide timer
    a.op("LDA", "zp", ZP_AUTO_MODE)
    a.op("BEQ", "rel", "done_rail")
    a.op("DEC", "zp", ZP_GLIDE_TMR)
    a.op("BNE", "rel", "done_rail")

    # Check direction (0 = forward, 1 = ping-pong back)
    a.op("LDA", "zp", ZP_DIR)
    a.op("BNE", "rel", "auto_back")
    a.label("step_fwd")
    a.op("LDA", "zp", ZP_FRAME)
    a.op("CLC")
    a.op("ADC", "imm", 1)
    a.op("CMP", "imm", num_frames)
    a.op("BCC", "rel", "start_stream")
    # Hit Nukage Arena end -> flip direction & pause longer!
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_DIR)
    a.op("LDA", "imm", 60)         # 1-second pause on iconic Nukage Bridge!
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.op("JMP", "abs", "done_rail")

    a.label("auto_back")
    a.label("step_back")
    a.op("LDA", "zp", ZP_FRAME)
    a.op("BEQ", "rel", "hit_start")
    a.op("SEC")
    a.op("SBC", "imm", 1)
    a.op("JMP", "abs", "start_stream")
    a.label("hit_start")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_DIR)
    a.op("LDA", "imm", 45)
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.op("JMP", "abs", "done_rail")

    a.label("start_stream")
    a.op("STA", "zp", ZP_NEXT_FRAME)
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_STREAM_ST)  # NMI will stream 5 chunks into hidden NT then flip!
    a.op("LDA", "imm", 4)            # Fast smooth glide (~10-12 FPS)
    a.op("STA", "zp", ZP_GLIDE_TMR)

    a.label("done_rail")
    a.op("JSR", "abs", "update_oam")
    a.op("JMP", "abs", "main_loop")

    # ==========================================================================
    # NMI Handler (VBlank: OAM DMA + Double-Buffered Chunk Streaming + MMC3 IRQ Arm)
    # ==========================================================================
    a.label("NMI")
    a.op("PHA")
    a.op("TXA")
    a.op("PHA")
    a.op("TYA")
    a.op("PHA")

    # 1. OAM DMA ($0200)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2003)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x4014)

    # 2. Check if double-buffered streaming is active (ZP_STREAM_ST in 0..8)
    # 8 chunks x 80 NT bytes = 640 bytes (~1,770 cycles total incl. OAM DMA < 2,273 NTSC VBlank cycles!)
    a.op("LDA", "zp", ZP_STREAM_ST)
    a.op("CMP", "imm", 0xFF)
    a.op("BNE", "rel", "nmi_do_stream")
    a.op("JMP", "abs", "nmi_finish")

    a.label("nmi_do_stream")
    a.op("CMP", "imm", 8)
    a.op("BNE", "rel", "nmi_stream_chunk")
    a.op("JMP", "abs", "nmi_flip_frame")

    # Stream 80 NT bytes (chunks 0..7) into hidden nametable (2x unrolled = ~13.5 cycles/byte!)
    a.label("nmi_stream_chunk")
    a.op("LDX", "zp", ZP_NEXT_FRAME)
    a.op("JSR", "abs", "select_frame_prg")

    # Compute source offset = chunk * 80 -> add to ZP_PTR
    a.op("LDX", "zp", ZP_STREAM_ST)
    a.op("LDA", "zp", ZP_PTR_LO)
    a.op("CLC")
    a.op("ADC", "abx", "tbl_chk_lo")
    a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "zp", ZP_PTR_HI)
    a.op("ADC", "abx", "tbl_chk_hi")
    a.op("STA", "zp", ZP_PTR_HI)

    # Compute back NT PPU address = ($2400 if FRONT_NT==0 else $2000) + chunk * 80
    a.op("LDA", "zp", ZP_FRONT_NT)
    a.op("BNE", "rel", "back_is_20")
    a.op("LDA", "imm", 0x24)
    a.op("JMP", "abs", "back_set_hi")
    a.label("back_is_20")
    a.op("LDA", "imm", 0x20)
    a.label("back_set_hi")
    a.op("CLC")
    a.op("ADC", "abx", "tbl_chk_hi")
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "abx", "tbl_chk_lo")
    a.op("STA", "abs", 0x2006)

    # Copy 80 NT bytes (2x unrolled => 1,080 cycles, leaving ~500+ cycles VBlank headroom!)
    a.op("LDY", "imm", 0)
    a.label("chk_nt_loop")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("CPY", "imm", 80)
    a.op("BNE", "rel", "chk_nt_loop")

    a.op("INC", "zp", ZP_STREAM_ST)
    a.op("JMP", "abs", "nmi_finish")

    # Chunk 5: Write 40 Attribute bytes to back NT + load new palettes & bands + ATOMIC FLIP!
    a.label("nmi_flip_frame")
    a.op("LDX", "zp", ZP_NEXT_FRAME)
    a.op("JSR", "abs", "select_frame_prg")
    # Offset 640 ($280) = attributes (40B), palettes (16B), bands (4B)
    a.op("LDA", "zp", ZP_PTR_LO)
    a.op("CLC")
    a.op("ADC", "imm", 0x80)
    a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "zp", ZP_PTR_HI)
    a.op("ADC", "imm", 0x02)
    a.op("STA", "zp", ZP_PTR_HI)

    # Back NT attribute address: $27C0 if FRONT_NT==0 else $23C0
    a.op("LDA", "zp", ZP_FRONT_NT)
    a.op("BNE", "rel", "attr_is_23")
    a.op("LDA", "imm", 0x27)
    a.op("JMP", "abs", "attr_set_hi")
    a.label("attr_is_23")
    a.op("LDA", "imm", 0x23)
    a.label("attr_set_hi")
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0xC0)
    a.op("STA", "abs", 0x2006)

    a.op("LDY", "imm", 0)
    a.label("flip_attr_loop")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("CPY", "imm", 40)
    a.op("BNE", "rel", "flip_attr_loop")

    # Copy 16 palettes to ZP_PAL_BUF & upload to $3F00
    a.op("LDX", "imm", 0)
    a.label("flip_pal_loop")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "zpx", ZP_PAL_BUF)
    a.op("INY")
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "flip_pal_loop")

    # Copy 4 band CHR bank numbers to ZP_BAND0..3
    a.op("LDX", "imm", 0)
    a.label("flip_band_loop")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "zpx", ZP_BAND0)
    a.op("INY")
    a.op("INX")
    a.op("CPX", "imm", 4)
    a.op("BNE", "rel", "flip_band_loop")

    a.op("JSR", "abs", "upload_palettes")

    # Atomic Flip!
    a.op("LDA", "zp", ZP_FRONT_NT)
    a.op("EOR", "imm", 1)
    a.op("STA", "zp", ZP_FRONT_NT)
    a.op("LDA", "zp", ZP_NEXT_FRAME)
    a.op("STA", "zp", ZP_FRAME)
    a.op("LDA", "imm", 0xFF)
    a.op("STA", "zp", ZP_STREAM_ST)

    # 3. Finish NMI: Reset scroll, set PPU_CTRL to FRONT_NT, load Band 0, arm MMC3 Scanline IRQ!
    a.label("nmi_finish")
    a.op("LDA", "zp", ZP_BAND0)
    a.op("JSR", "abs", "set_bg_4k")

    # Subtle shotgun muzzle flash tint via PPU emphasis bits when ZP_FLASH_TMR >= 5
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("CMP", "imm", 5)
    a.op("BCC", "rel", "mask_normal")
    a.op("LDA", "imm", 0x3E)       # Red emphasis flash!
    a.op("JMP", "abs", "mask_store")
    a.label("mask_normal")
    a.op("LDA", "imm", 0x1E)
    a.label("mask_store")
    a.op("STA", "abs", 0x2001)

    a.op("LDA", "imm", 0)
    a.op("STA", "abs", 0x2005)
    a.op("STA", "abs", 0x2005)
    a.op("LDA", "zp", ZP_FRONT_NT)
    a.op("ORA", "imm", 0x88)       # NMI on, Sprites=$1000, BG=$0000, NT=$2000 or $2400
    a.op("STA", "abs", 0x2000)

    # Arm MMC3 Scanline IRQ for scanline 40 (pre-render clocks reload 40 -> scanlines 0..39 decrement to 0!)
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_IRQ_BAND)
    a.op("STA", "abs", 0xE000)     # Disable/ack IRQ
    a.op("LDA", "imm", 40)         # Exact 40-scanline boundary (fires at end of scanline 39!)
    a.op("STA", "abs", 0xC000)
    a.op("STA", "abs", 0xC001)     # Reload latch
    a.op("STA", "abs", 0xE001)     # Enable IRQ

    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_NMI_FLAG)

    a.op("PLA")
    a.op("TAY")
    a.op("PLA")
    a.op("TAX")
    a.op("PLA")
    a.op("RTI")

    # ==========================================================================
    # MMC3 Scanline IRQ Handler — Swaps 4KB CHR Banks Mid-Screen at Y=40,80,120,160!
    # ==========================================================================
    a.label("IRQ")
    a.op("PHA")
    a.op("TXA")
    a.op("PHA")
    a.op("STA", "abs", 0xE000)     # Ack/disable IRQ

    a.op("LDX", "zp", ZP_IRQ_BAND)
    a.op("CPX", "imm", 4)
    a.op("BEQ", "rel", "irq_hud")
    # Load ZP_BAND0 + X (bands 1, 2, 3)
    a.op("LDA", "zpx", ZP_BAND0)
    a.op("JSR", "abs", "set_bg_4k")
    a.op("INC", "zp", ZP_IRQ_BAND)
    # Re-arm for next 40-scanline strip!
    a.op("LDA", "imm", 39)
    a.op("STA", "abs", 0xC000)
    a.op("STA", "abs", 0xC001)
    a.op("STA", "abs", 0xE001)
    a.op("JMP", "abs", "irq_done")

    a.label("irq_hud")
    # Scanline 160 -> Switch to Doom HUD 4KB bank (60) and stop IRQs until next VBlank!
    a.op("LDA", "imm", HUD_4K_BANK)
    a.op("JSR", "abs", "set_bg_4k")

    a.label("irq_done")
    a.op("PLA")
    a.op("TAX")
    a.op("PLA")
    a.op("RTI")

    # --- Lookup Tables ---
    a.label("tbl_f_bank")
    a.db(*frame_prg_bank)
    a.label("tbl_f_lo")
    a.db(*frame_addr_lo)
    a.label("tbl_f_hi")
    a.db(*frame_addr_hi)
    a.label("tbl_chk_lo")
    a.db(*[(i * 80) & 0xFF for i in range(8)])
    a.label("tbl_chk_hi")
    a.db(*[((i * 80) >> 8) & 0xFF for i in range(8)])
    a.label("tbl_spr_pal")
    a.db(
        0x0F, 0x16, 0x26, 0x20,   # Pal 0: Red/White Zapper Crosshair
        0x0F, 0x0F, 0x00, 0x20,   # Pal 1: Black / Dark Steel / Bright White Shotgun Barrel
        0x0F, 0x0F, 0x07, 0x17,   # Pal 2: Black / Dark Wood / Warm Tan Stock
        0x0F, 0x16, 0x27, 0x37,   # Pal 3: Muzzle Flash Fire!
    )
    a.label("tbl_sg_y")
    a.db(*[112 + (i // 6) * 8 for i in range(36)])
    a.label("tbl_sg_x")
    a.db(*[104 + (i % 6) * 8 for i in range(36)])
    a.label("tbl_sg_pal")
    a.db(*sg_tile_pals)

    code = a.emit()
    assert len(code) <= 8192 - 6, f"MMC3 code overflow: {len(code)}"
    prg_banks[7][0 : len(code)] = code
    # 6502 Interrupt Vectors at $FFFA-$FFFF
    struct.pack_into("<HHH", prg_banks[7], 8192 - 6, a.labels["NMI"], a.labels["RESET"], a.labels["IRQ"])

    # Build 16-byte iNES Header (Mapper 4 = MMC3, 4x16KB PRG = 64KB, 32x8KB CHR = 256KB)
    header = struct.pack(
        "<4sBBBB8x",
        b"NES\x1A",
        4,             # PRG ROM in 16KB units (64KB)
        32,            # CHR ROM in 8KB units (256KB)
        (4 & 0x0F) << 4 | 0x01,  # Mapper 4 low nibble + vertical mirroring
        (4 & 0xF0),              # Mapper 4 high nibble
    )
    with open(out_path, "wb") as f:
        f.write(header)
        for b in prg_banks:
            f.write(b)
        f.write(chr_rom)
    print(f"Built bootable MMC3 ROM: {out_path} ({os.path.getsize(out_path):,} bytes, code={len(code)} bytes)")


# ==============================================================================
# ROM 2: MMC5 (Mapper 5) — Authentic Oblo BX3D ExGrafix Mode!
# ==============================================================================
def build_mmc5_rom(seq: CompiledSequence, wad: WadFile, out_path: str):
    """
    Emits a 100% genuine, bootable iNES Mapper 5 (MMC5 ExGrafix) ROM:
      - 64 KB PRG-ROM (4 x 16KB banks; Bank 3 fixed at $C000-$FFFF)
      - 128 KB CHR-ROM (32 x 4KB banks: banks 0..29 = shared BX3D codebook, 30 = HUD, 31 = Sprites)
      - Authentic MMC5 ExGrafix ($5104=%01, switched to %10 during VBlank/upload!)
      - Per-8x8-tile palettes + shared tile codebook + D-pad Crosshair + Zapper + APU Shotgun SFX!
    """
    num_frames = len(seq.frames)
    hud_chr_4kb, hud_nt, _, hud_ex_pals = build_hud_chr_and_nt(wad)
    spr_chr_4kb, sg_tile_pals = build_sprite_4kb_bank(wad)

    # 256 KB CHR-ROM = 64 x 4KB banks: banks 0..61 = up to 15,872 shared BX3D tiles, 62 = HUD, 63 = Sprites!
    HUD_4K_BANK = 62
    SPR_4K_BANK = 63
    assert len(seq.chr_tiles) <= HUD_4K_BANK * 256, f"Too many MMC5 CHR tiles: {len(seq.chr_tiles)}"

    chr_rom = bytearray(b"".join(seq.chr_tiles))
    while len(chr_rom) < HUD_4K_BANK * 4096:
        chr_rom.extend(b"\x00" * 16)
    chr_rom.extend(hud_chr_4kb)
    chr_rom.extend(spr_chr_4kb)
    assert len(chr_rom) == 256 * 1024

    # Pack frame data into PRG 16KB Banks 0..2 (mapped at $8000-$BFFF via MMC5 PRG Mode 1: $5115)
    # Each frame record = 1,296 bytes ($510):
    #   [0..639]:    640 nametable tile low-bytes
    #   [640..1279]: 640 ExRAM bytes = (pal << 6) | ((tile_id >> 8) & 0x3F)
    #   [1280..1295]: 16 BG palette bytes
    FRAME_REC_SIZE = 1296
    FRAMES_PER_16K = 12  # 12 * 1296 = 15552 <= 16384

    prg_banks = [bytearray(16384) for _ in range(4)]
    frame_prg_reg = []   # Value written to $5115 (MMC5 PRG Mode 1 uses 8KB bank*2 | $80!)
    frame_addr_lo = []
    frame_addr_hi = []

    for fi, f in enumerate(seq.frames):
        b16 = fi // FRAMES_PER_16K
        slot = fi % FRAMES_PER_16K
        off = slot * FRAME_REC_SIZE
        tids = f.tile_ids.reshape(-1)
        tpals = f.tile_pals.reshape(-1)
        nt_bytes = (tids & 0xFF).astype(np.uint8).tobytes()
        ex_bytes = (((tpals & 0x03) << 6) | ((tids >> 8) & 0x3F)).astype(np.uint8).tobytes()
        rec = nt_bytes + ex_bytes + f.palettes.astype(np.uint8).tobytes()
        assert len(rec) == FRAME_REC_SIZE
        prg_banks[b16][off : off + FRAME_REC_SIZE] = rec

        addr = 0x8000 + off
        # In MMC5 PRG Mode 1, $5115 selects 16KB bank at $8000-$BFFF using bits 1..6 (bit 0 ignored, bit 7=1 for ROM)
        frame_prg_reg.append(0x80 | (b16 << 1))
        frame_addr_lo.append(addr & 0xFF)
        frame_addr_hi.append((addr >> 8) & 0xFF)

    # HUD ExRAM bytes for rows 20..27: (pal << 6) | HUD_4K_BANK
    hud_exram = bytes(((p & 3) << 6) | (HUD_4K_BANK & 0x3F) for p in hud_ex_pals)

    # Zero-page layout
    ZP_PTR_LO    = 0x00
    ZP_PTR_HI    = 0x01
    ZP_FRAME     = 0x02
    ZP_NEED_LOAD = 0x03
    ZP_GLIDE_TMR = 0x04
    ZP_AUTO_MODE = 0x05
    ZP_DIR       = 0x06
    ZP_PAD       = 0x07
    ZP_PAD_PREV  = 0x08
    ZP_PAD_NEW   = 0x09
    ZP_CUR_X     = 0x0A
    ZP_CUR_Y     = 0x0B
    ZP_FLASH_TMR = 0x0C
    ZP_NMI_FLAG  = 0x0D
    ZP_PAL_BUF   = 0x20  # 16 bytes

    # Assemble Fixed 8KB Reset Bank at $E000-$FFFF (MMC5 guarantees last 8KB is mapped to $E000-$FFFF on power-on!)
    a = Asm6502(0xE000)

    # --- Helper: upload_mmc5_frame (called with PPU rendering OFF during clean frame flip!) ---
    a.label("upload_mmc5_frame")
    # Select 16KB PRG bank at $8000-$BFFF
    a.op("LDX", "zp", ZP_FRAME)
    a.op("LDA", "abx", "tbl_f_reg")
    a.op("STA", "abs", 0x5115)
    a.op("LDA", "abx", "tbl_f_lo")
    a.op("STA", "zp", ZP_PTR_LO)
    a.op("LDA", "abx", "tbl_f_hi")
    a.op("STA", "zp", ZP_PTR_HI)

    # 1. Write 640 Nametable bytes to $2000..$227F
    a.op("LDA", "imm", 0x20)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 2)
    a.op("LDY", "imm", 0)
    a.label("m5_nt256")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("BNE", "rel", "m5_nt256")
    a.op("INC", "zp", ZP_PTR_HI)
    a.op("DEX")
    a.op("BNE", "rel", "m5_nt256")
    a.op("LDY", "imm", 0)
    a.label("m5_nt128")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("CPY", "imm", 128)
    a.op("BNE", "rel", "m5_nt128")

    # Advance ZP_PTR by 128 -> now points to 640 ExRAM bytes!
    a.op("LDA", "zp", ZP_PTR_LO)
    a.op("CLC")
    a.op("ADC", "imm", 128)
    a.op("STA", "zp", ZP_PTR_LO)
    a.op("BCC", "rel", "m5_no_c1")
    a.op("INC", "zp", ZP_PTR_HI)
    a.label("m5_no_c1")

    # 2. Switch MMC5 ExRAM to Ordinary RAM mode ($5104 = $02) so VBlank/disabled-PPU writes succeed on REAL hardware!
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x5104)

    # Write 640 ExRAM bytes to $5C00, $5D00, $5E00..$5E7F
    a.op("LDY", "imm", 0)
    a.label("m5_ex0")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "aby", 0x5C00)
    a.op("INY")
    a.op("BNE", "rel", "m5_ex0")
    a.op("INC", "zp", ZP_PTR_HI)

    a.op("LDY", "imm", 0)
    a.label("m5_ex1")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "aby", 0x5D00)
    a.op("INY")
    a.op("BNE", "rel", "m5_ex1")
    a.op("INC", "zp", ZP_PTR_HI)

    a.op("LDY", "imm", 0)
    a.label("m5_ex2")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "aby", 0x5E00)
    a.op("INY")
    a.op("CPY", "imm", 128)
    a.op("BNE", "rel", "m5_ex2")

    # 3. Copy 16 BG palettes (offset 128..143) -> $3F00 + 16 Sprite palettes!
    a.op("LDA", "imm", 0x3F)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("m5_bgpal")
    a.op("LDA", "iny", ZP_PTR_LO)
    a.op("STA", "abs", 0x2007)
    a.op("INY")
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "m5_bgpal")
    a.op("LDX", "imm", 0)
    a.label("m5_sppal")
    a.op("LDA", "abx", "tbl_spr_pal")
    a.op("STA", "abs", 0x2007)
    a.op("INX")
    a.op("CPX", "imm", 16)
    a.op("BNE", "rel", "m5_sppal")

    # 4. Flip MMC5 ExRAM back into Extended Attribute (ExGrafix) mode ($5104 = $01)!
    a.op("LDA", "imm", 0x01)
    a.op("STA", "abs", 0x5104)
    a.op("RTS")

    # --- Helper: play_shotgun_sfx ---
    a.label("play_shotgun_sfx")
    a.op("LDA", "imm", 0x0F)
    a.op("STA", "abs", 0x4015)
    a.op("LDA", "imm", 0x1F)
    a.op("STA", "abs", 0x400C)
    a.op("LDA", "imm", 0x0D)
    a.op("STA", "abs", 0x400E)
    a.op("LDA", "imm", 0x38)
    a.op("STA", "abs", 0x400F)
    a.op("LDA", "imm", 0x9F)
    a.op("STA", "abs", 0x4000)
    a.op("LDA", "imm", 0x8B)
    a.op("STA", "abs", 0x4001)
    a.op("LDA", "imm", 0x80)
    a.op("STA", "abs", 0x4002)
    a.op("LDA", "imm", 0x28)
    a.op("STA", "abs", 0x4003)
    a.op("RTS")

    # --- Helper: update_oam ---
    a.label("update_oam")
    a.op("LDA", "imm", 0xFE)
    a.op("LDX", "imm", 0)
    a.label("m5_clroam")
    a.op("STA", "abx", 0x0200)
    a.op("INX")
    a.op("BNE", "rel", "m5_clroam")
    # Crosshair
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("STA", "abs", 0x0200)
    a.op("LDA", "imm", 0x01)
    a.op("STA", "abs", 0x0201)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x0202)
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("STA", "abs", 0x0203)
    # 6x6 Full-size 2-palette Shotgun sprites
    a.op("LDY", "imm", 0)
    a.label("m5_sg")
    a.op("LDA", "aby", "tbl_sg_y")
    a.op("LDX", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "m5_norec")
    a.op("CLC")
    a.op("ADC", "imm", 4)
    a.label("m5_norec")
    a.op("PHA")
    a.op("TYA")
    a.op("CLC")
    a.op("ADC", "imm", 1)
    a.op("ASL", "acc")
    a.op("ASL", "acc")
    a.op("TAX")
    a.op("PLA")
    a.op("STA", "abx", 0x0200)
    a.op("TYA")
    a.op("CLC")
    a.op("ADC", "imm", 0x10)
    a.op("STA", "abx", 0x0201)
    a.op("LDA", "aby", "tbl_sg_pal")
    a.op("STA", "abx", 0x0202)
    a.op("LDA", "aby", "tbl_sg_x")
    a.op("STA", "abx", 0x0203)
    a.op("INY")
    a.op("CPY", "imm", 36)
    a.op("BNE", "rel", "m5_sg")
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "m5_nomf")
    a.op("LDA", "imm", 104)
    a.op("STA", "abs", 0x0294)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x0295)
    a.op("LDA", "imm", 0x03)
    a.op("STA", "abs", 0x0296)
    a.op("LDA", "imm", 120)
    a.op("STA", "abs", 0x0297)
    a.op("LDA", "imm", 104)
    a.op("STA", "abs", 0x0298)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x0299)
    a.op("LDA", "imm", 0x43)
    a.op("STA", "abs", 0x029A)
    a.op("LDA", "imm", 128)
    a.op("STA", "abs", 0x029B)
    a.label("m5_nomf")
    a.op("RTS")

    # --- Helper: read_input ---
    a.label("read_input")
    a.op("LDA", "zp", ZP_PAD)
    a.op("STA", "zp", ZP_PAD_PREV)
    a.op("LDA", "imm", 1)
    a.op("STA", "abs", 0x4016)
    a.op("LDA", "imm", 0)
    a.op("STA", "abs", 0x4016)
    a.op("LDX", "imm", 8)
    a.label("m5_pad")
    a.op("LDA", "abs", 0x4016)
    a.op("LSR", "acc")
    a.op("ROL", "zp", ZP_PAD)
    a.op("DEX")
    a.op("BNE", "rel", "m5_pad")
    # Zapper trigger on Port 2 ($4017 bit 4)
    a.op("LDA", "abs", 0x4017)
    a.op("AND", "imm", 0x10)
    a.op("BEQ", "rel", "m5_nozap")
    a.op("LDA", "zp", ZP_PAD)
    a.op("ORA", "imm", 0x80)
    a.op("STA", "zp", ZP_PAD)
    a.label("m5_nozap")
    a.op("LDA", "zp", ZP_PAD_PREV)
    a.op("EOR", "imm", 0xFF)
    a.op("AND", "zp", ZP_PAD)
    a.op("STA", "zp", ZP_PAD_NEW)
    a.op("RTS")

    # ==========================================================================
    # RESET Entry Point (MMC5 ExGrafix!)
    # ==========================================================================
    a.label("RESET")
    a.op("SEI")
    a.op("CLD")
    a.op("LDA", "imm", 0x40)
    a.op("STA", "abs", 0x4017)
    a.op("LDX", "imm", 0xFF)
    a.op("TXS")
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2000)
    a.op("STA", "abs", 0x2001)
    a.op("STA", "abs", 0x4010)
    a.op("STA", "abs", 0x5204)     # Disable MMC5 scanline IRQ

    a.label("m5_vw1")
    a.op("BIT", "abs", 0x2002)
    a.op("BPL", "rel", "m5_vw1")
    a.op("LDA", "imm", 0)
    a.op("TAX")
    a.label("m5_clrzp")
    a.op("STA", "zpx", 0x00)
    a.op("INX")
    a.op("BNE", "rel", "m5_clrzp")
    a.label("m5_vw2")
    a.op("BIT", "abs", 0x2002)
    a.op("BPL", "rel", "m5_vw2")

    # Configure MMC5 Registers:
    # PRG Mode 1 ($5100=$01): $8000-$BFFF switchable 16KB ($5115), $C000-$FFFF fixed 16KB ($5117=$86)
    a.op("LDA", "imm", 0x01)
    a.op("STA", "abs", 0x5100)
    a.op("LDA", "imm", 0x86)       # Bank 3 (8KB bank 6..7) at $C000-$FFFF
    a.op("STA", "abs", 0x5117)
    # CHR Mode 1 ($5101=$01): 4KB CHR banks! Sprite bank ($5127) = SPR_4K_BANK (31)
    a.op("LDA", "imm", 0x01)
    a.op("STA", "abs", 0x5101)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x5130)     # Upper CHR bits = 0
    a.op("LDA", "imm", SPR_4K_BANK)
    a.op("STA", "abs", 0x5123)     # $0000-$0FFF sprite/bg fallback
    a.op("STA", "abs", 0x5127)     # $1000-$1FFF OAM Sprites = bank 31!
    # Nametable mapping: 1-screen CIRAM 0 (required clean setup for ExGrafix)
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x5105)
    # Switch ExRAM to Ordinary RAM ($5104=$02) to upload HUD into rows 20..27 ($2280..$237F & $5E80..$5F7F)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x5104)

    # Write HUD nametable (256B at $2280) & HUD ExRAM (256B at $5E80)
    a.op("LDA", "imm", 0x22)
    a.op("STA", "abs", 0x2006)
    a.op("LDA", "imm", 0x80)
    a.op("STA", "abs", 0x2006)
    a.op("LDX", "imm", 0)
    a.label("m5_hud_loop")
    a.op("LDA", "abx", "tbl_hud_nt")
    a.op("STA", "abs", 0x2007)
    a.op("LDA", "abx", "tbl_hud_ex")
    a.op("STA", "abx", 0x5E80)
    a.op("INX")
    a.op("BNE", "rel", "m5_hud_loop")

    # Initial state
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_FRAME)
    a.op("STA", "zp", ZP_NEED_LOAD)
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_AUTO_MODE)
    a.op("LDA", "imm", 25)
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.op("LDA", "imm", 124)
    a.op("STA", "zp", ZP_CUR_X)
    a.op("LDA", "imm", 76)
    a.op("STA", "zp", ZP_CUR_Y)

    # Upload Frame 0 & switch $5104=$01 (ExGrafix!)
    a.op("JSR", "abs", "upload_mmc5_frame")
    a.op("JSR", "abs", "update_oam")

    a.op("LDA", "imm", 0)
    a.op("STA", "abs", 0x2005)
    a.op("STA", "abs", 0x2005)
    a.op("LDA", "imm", 0x88)       # NMI on, Sprites=$1000, BG=$0000
    a.op("STA", "abs", 0x2000)
    a.op("LDA", "imm", 0x1E)
    a.op("STA", "abs", 0x2001)

    # ==========================================================================
    # MAIN LOOP
    # ==========================================================================
    a.label("main_loop")
    a.op("LDA", "zp", ZP_NMI_FLAG)
    a.op("BEQ", "rel", "main_loop")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_NMI_FLAG)

    a.op("JSR", "abs", "read_input")

    # D-pad crosshair
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x01)
    a.op("BEQ", "rel", "m5_cl")
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("CMP", "imm", 244)
    a.op("BCS", "rel", "m5_cl")
    a.op("ADC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_X)
    a.label("m5_cl")
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x02)
    a.op("BEQ", "rel", "m5_cd")
    a.op("LDA", "zp", ZP_CUR_X)
    a.op("CMP", "imm", 4)
    a.op("BCC", "rel", "m5_cd")
    a.op("SEC")
    a.op("SBC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_X)
    a.label("m5_cd")
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x04)
    a.op("BEQ", "rel", "m5_cu")
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("CMP", "imm", 148)
    a.op("BCS", "rel", "m5_cu")
    a.op("ADC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_Y)
    a.label("m5_cu")
    a.op("LDA", "zp", ZP_PAD)
    a.op("AND", "imm", 0x08)
    a.op("BEQ", "rel", "m5_cf")
    a.op("LDA", "zp", ZP_CUR_Y)
    a.op("CMP", "imm", 4)
    a.op("BCC", "rel", "m5_cf")
    a.op("SEC")
    a.op("SBC", "imm", 2)
    a.op("STA", "zp", ZP_CUR_Y)

    a.label("m5_cf")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x80)
    a.op("BEQ", "rel", "m5_csel")
    a.op("LDA", "imm", 8)
    a.op("STA", "zp", ZP_FLASH_TMR)
    a.op("JSR", "abs", "play_shotgun_sfx")

    a.label("m5_csel")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x20)
    a.op("BEQ", "rel", "m5_fdec")
    a.op("LDA", "zp", ZP_AUTO_MODE)
    a.op("EOR", "imm", 1)
    a.op("STA", "zp", ZP_AUTO_MODE)

    a.label("m5_fdec")
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("BEQ", "rel", "m5_rail")
    a.op("DEC", "zp", ZP_FLASH_TMR)

    a.label("m5_rail")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x10)
    a.op("BNE", "rel", "m5_fwd")
    a.op("LDA", "zp", ZP_PAD_NEW)
    a.op("AND", "imm", 0x40)
    a.op("BNE", "rel", "m5_back")

    a.op("LDA", "zp", ZP_AUTO_MODE)
    a.op("BEQ", "rel", "m5_drail")
    a.op("DEC", "zp", ZP_GLIDE_TMR)
    a.op("BNE", "rel", "m5_drail")
    a.op("LDA", "zp", ZP_DIR)
    a.op("BNE", "rel", "m5_back")

    a.label("m5_fwd")
    a.op("LDA", "zp", ZP_FRAME)
    a.op("CLC")
    a.op("ADC", "imm", 1)
    a.op("CMP", "imm", num_frames)
    a.op("BCC", "rel", "m5_trig")
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_DIR)
    a.op("LDA", "imm", 60)
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.op("JMP", "abs", "m5_drail")

    a.label("m5_back")
    a.op("LDA", "zp", ZP_FRAME)
    a.op("BEQ", "rel", "m5_h0")
    a.op("SEC")
    a.op("SBC", "imm", 1)
    a.op("JMP", "abs", "m5_trig")
    a.label("m5_h0")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_DIR)
    a.op("LDA", "imm", 45)
    a.op("STA", "zp", ZP_GLIDE_TMR)
    a.op("JMP", "abs", "m5_drail")

    a.label("m5_trig")
    a.op("STA", "zp", ZP_FRAME)
    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_NEED_LOAD)
    a.op("LDA", "imm", 5)          # Smooth ~10-12 FPS 30-frame corridor glide!
    a.op("STA", "zp", ZP_GLIDE_TMR)

    a.label("m5_drail")
    a.op("JSR", "abs", "update_oam")
    a.op("JMP", "abs", "main_loop")

    # ==========================================================================
    # NMI Handler
    # ==========================================================================
    a.label("NMI")
    a.op("PHA")
    a.op("TXA")
    a.op("PHA")
    a.op("TYA")
    a.op("PHA")

    # OAM DMA
    a.op("LDA", "imm", 0x00)
    a.op("STA", "abs", 0x2003)
    a.op("LDA", "imm", 0x02)
    a.op("STA", "abs", 0x4014)

    # Check if new 3D frame needs upload
    a.op("LDA", "zp", ZP_NEED_LOAD)
    a.op("BEQ", "rel", "m5_nmi_ok")
    a.op("LDA", "imm", 0)
    a.op("STA", "zp", ZP_NEED_LOAD)
    a.op("STA", "abs", 0x2001)     # Briefly blank for 1 frame so full 640 NT + 640 ExRAM uploads cleanly
    a.op("JSR", "abs", "upload_mmc5_frame")
    # Wait for next VBlank edge before re-enabling rendering so frame starts cleanly at scanline 0!
    a.label("m5_rearm_vb")
    a.op("BIT", "abs", 0x2002)
    a.op("BPL", "rel", "m5_rearm_vb")

    a.label("m5_nmi_ok")
    a.op("LDA", "zp", ZP_FLASH_TMR)
    a.op("CMP", "imm", 5)
    a.op("BCC", "rel", "m5_mnorm")
    a.op("LDA", "imm", 0x3E)
    a.op("JMP", "abs", "m5_mset")
    a.label("m5_mnorm")
    a.op("LDA", "imm", 0x1E)
    a.label("m5_mset")
    a.op("STA", "abs", 0x2001)

    a.op("LDA", "imm", 0)
    a.op("STA", "abs", 0x2005)
    a.op("STA", "abs", 0x2005)
    a.op("LDA", "imm", 0x88)
    a.op("STA", "abs", 0x2000)

    a.op("LDA", "imm", 1)
    a.op("STA", "zp", ZP_NMI_FLAG)

    a.op("PLA")
    a.op("TAY")
    a.op("PLA")
    a.op("TAX")
    a.op("PLA")
    a.op("RTI")

    a.label("IRQ")
    a.op("RTI")

    # --- Tables ---
    a.label("tbl_f_reg")
    a.db(*frame_prg_reg)
    a.label("tbl_f_lo")
    a.db(*frame_addr_lo)
    a.label("tbl_f_hi")
    a.db(*frame_addr_hi)
    a.label("tbl_hud_nt")
    a.db(hud_nt)
    a.label("tbl_hud_ex")
    a.db(hud_exram)
    a.label("tbl_spr_pal")
    a.db(
        0x0F, 0x16, 0x26, 0x20,   # Pal 0: Red/White Zapper Crosshair
        0x0F, 0x0F, 0x00, 0x20,   # Pal 1: Black / Dark Steel / Bright White Shotgun Barrel
        0x0F, 0x0F, 0x07, 0x17,   # Pal 2: Black / Dark Wood / Warm Tan Stock
        0x0F, 0x16, 0x27, 0x37,   # Pal 3: Muzzle Flash Fire!
    )
    a.label("tbl_sg_y")
    a.db(*[112 + (i // 6) * 8 for i in range(36)])
    a.label("tbl_sg_x")
    a.db(*[104 + (i % 6) * 8 for i in range(36)])
    a.label("tbl_sg_pal")
    a.db(*sg_tile_pals)

    code = a.emit()
    assert len(code) <= 8192 - 6, f"MMC5 code overflow: {len(code)}"
    prg_banks[3][8192 : 8192 + len(code)] = code
    struct.pack_into("<HHH", prg_banks[3], 16384 - 6, a.labels["NMI"], a.labels["RESET"], a.labels["IRQ"])

    # Build 16-byte iNES Header (Mapper 5 = MMC5, 4x16KB PRG = 64KB, 32x8KB CHR = 256KB)
    header = struct.pack(
        "<4sBBBB8x",
        b"NES\x1A",
        4,             # 64KB PRG
        32,            # 256KB CHR (up to 15,872 shared BX3D tiles!)
        (5 & 0x0F) << 4 | 0x01,  # Mapper 5 low nibble
        (5 & 0xF0),
    )
    with open(out_path, "wb") as f:
        f.write(header)
        for b in prg_banks:
            f.write(b)
        f.write(chr_rom)
    print(f"Built bootable MMC5 ROM: {out_path} ({os.path.getsize(out_path):,} bytes, code={len(code)} bytes)")


def main():
    import argparse
    from build_playable_data import resolve_wad_path

    p = argparse.ArgumentParser(description="Build prototype flythrough MMC3/MMC5 NES ROMs.")
    p.add_argument("--wad", default=None, help="Path to user-supplied doom1.wad")
    p.add_argument("--out", default="output", help="Output directory (default: ./output)")
    args = p.parse_args()

    out_dir = args.out
    wad_path = resolve_wad_path(args.wad)
    pkl_path = os.path.join(out_dir, "compiled_sequences.pkl")

    wad = WadFile(wad_path)
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    build_mmc3_rom(data["mmc3"], wad, os.path.join(out_dir, "doom_rail_mmc3.nes"))
    build_mmc5_rom(data["mmc5"], wad, os.path.join(out_dir, "doom_rail_mmc5.nes"))


if __name__ == "__main__":
    main()
