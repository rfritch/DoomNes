"""
Generates side-by-side PC vs. MMC3 (Mass-Producible Cart) vs. MMC5 (Oblo ExGrafix)
comparisons, hardware stats, and animated GIFs from real DOOM1.WAD E1M1 rail keyframes.
Also exports compiled binary data for the bootable .nes ROM builder.
"""

from __future__ import annotations

import os
import pickle
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from nes_compiler import (
    NES_PALETTE,
    CompiledSequence,
    compile_mmc3_sequence,
    compile_mmc5_sequence,
    reconstruct_frame_rgb,
)
from wad_renderer import DoomMap, DoomSoftwareRenderer, WadFile, generate_e1m1_rail_keyframes


def build_doom_hud_image(wad: WadFile) -> np.ndarray:
    """
    Creates an authentic, high-contrast 256x64 NES Doom Status Bar using real DOOM1.WAD lumps
    (STBAR + STFST01 marine face), designed to stay 100% crisp under Palettes 0, 1, 2
    (so HUD colors never shift when Palette 3 swaps between Blue Carpet and Red Rooms!).
    """
    hud = Image.new("RGB", (256, 64), (16, 16, 16))
    stbar = wad.decode_patch("STBAR")
    if stbar is not None:
        pw, ph, _, _, pimg = stbar
        rgb = np.zeros((ph, pw, 3), dtype=np.uint8)
        mask = pimg >= 0
        rgb[mask] = wad.palette[pimg[mask]]
        bar_img = Image.fromarray(rgb).resize((256, 44), Image.Resampling.NEAREST)
        hud.paste(bar_img, (0, 12))

    d = ImageDraw.Draw(hud)
    # Clean dark recessed boxes behind numbers so digits read razor-sharp on NES!
    d.rectangle([0, 0, 255, 11], fill=(0, 0, 0))
    d.line([(0, 11), (255, 11)], fill=(173, 173, 173))
    d.rectangle([0, 56, 255, 63], fill=(0, 0, 0))
    d.text((8, 1), "E1M1 HANGAR   RAIL + ZAPPER", fill=(153, 78, 0))

    # Recessed dark readouts with bright green NES-safe digits (leaving STBAR's AMMO/HEALTH/ARMOR labels clean!)
    for bx0, bx1, val in [
        (6, 44, " 50"),
        (50, 102, "100%"),
        (154, 206, "100%"),
    ]:
        d.rectangle([bx0, 16, bx1, 36], fill=(0, 0, 0), outline=(102, 102, 102))
        d.text((bx0 + 6, 21), val, fill=(92, 228, 48))

    # Overlay iconic Doomguy face from WAD (STFST01) framed cleanly at center
    d.rectangle([111, 14, 145, 52], fill=(0, 0, 0), outline=(102, 102, 102))
    face = wad.decode_patch("STFST01")
    if face is not None:
        fw, fh, _, _, fimg = face
        frgb = np.zeros((fh, fw, 4), dtype=np.uint8)
        fmask = fimg >= 0
        frgb[fmask, :3] = wad.palette[fimg[fmask]]
        frgb[fmask, 3] = 255
        face_img = Image.fromarray(frgb, "RGBA").resize((28, 34), Image.Resampling.NEAREST)
        hud.paste(face_img, (114, 16), face_img)

    return np.array(hud, dtype=np.uint8)


def overlay_shotgun_and_crosshair(
    wad: WadFile,
    frame_rgb: np.ndarray,
    frame_idx: int,
    nes_quantize_sprite: bool = True,
) -> np.ndarray:
    """
    Overlays the authentic DOOM1.WAD shotgun sprite (SHTGA0) + Zapper crosshair onto
    a 256x160 viewport (simulating NES OAM sprites on top of the 3D background).
    """
    out = frame_rgb.copy()
    patch = wad.decode_patch("SHTGA0")
    if patch is not None:
        pw, ph, _, _, pimg = patch
        # Subtle walk bob matching rail motion
        bob_x = int(round(np.sin(frame_idx * 0.9) * 3))
        bob_y = int(round(abs(np.cos(frame_idx * 0.9)) * 3))
        scale = 0.85
        nw, nh = int(pw * scale), int(ph * scale)
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        m = pimg >= 0
        rgba[m, :3] = wad.palette[pimg[m]]
        rgba[m, 3] = 255
        sp = Image.fromarray(rgba, "RGBA").resize((nw, nh), Image.Resampling.NEAREST)
        sp_arr = np.array(sp)

        if nes_quantize_sprite:
            # Strictly quantize shotgun sprite to 1 NES 3-color OAM sprite palette (black/grey/brown/tan)!
            sp_pal = NES_PALETTE[[0x0F, 0x00, 0x17, 0x20]].astype(np.float32)
            vis = sp_arr[:, :, 3] > 128
            pix = sp_arr[vis, :3].astype(np.float32)
            dists = np.sum((pix[:, None, :] - sp_pal[None, :, :]) ** 2, axis=2)
            nearest = np.argmin(dists, axis=1)
            sp_arr[vis, :3] = sp_pal[nearest].astype(np.uint8)

        x0 = 128 - nw // 2 + bob_x
        y0 = 160 - nh + 4 + bob_y
        for sy in range(nh):
            dy = y0 + sy
            if 0 <= dy < 160:
                for sx in range(nw):
                    dx = x0 + sx
                    if 0 <= dx < 256 and sp_arr[sy, sx, 3] > 128:
                        out[dy, dx] = sp_arr[sy, sx, :3]

    # Subtle NES Zapper target reticle
    cx = 128 + int(round(np.sin(frame_idx * 0.6) * 26))
    cy = 74 + int(round(np.cos(frame_idx * 0.8) * 10))
    ret_col = NES_PALETTE[0x16] if nes_quantize_sprite else np.array([255, 60, 60], dtype=np.uint8)
    for d_off in (-5, -4, -3, 3, 4, 5):
        if 0 <= cx + d_off < 256:
            out[cy, cx + d_off] = ret_col
        if 0 <= cy + d_off < 160:
            out[cy + d_off, cx] = ret_col
    return out


def main():
    import argparse
    from build_playable_data import resolve_wad_path

    p = argparse.ArgumentParser(description="Generate PC vs. NES MMC3 vs. NES MMC5 comparison images and GIFs.")
    p.add_argument("--wad", default=None, help="Path to user-supplied doom1.wad")
    p.add_argument("--out", default="output", help="Output directory (default: ./output)")
    args = p.parse_args()

    wad_path = resolve_wad_path(args.wad)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    wad = WadFile(wad_path)
    dmap = DoomMap(wad, "E1M1")
    renderer = DoomSoftwareRenderer(wad, dmap, width=256, height=160, fov_deg=86.0)

    # 15 keyframes for MMC3 (exact 256KB standard cart), 30 smooth keyframes for MMC5 (2x smoother Oblo glide!)
    num_frames_mmc3 = 15
    num_frames_mmc5 = 30
    kfs_3 = generate_e1m1_rail_keyframes(num_frames_mmc3)
    kfs_5 = generate_e1m1_rail_keyframes(num_frames_mmc5)

    pc_frames_3: List[np.ndarray] = []
    print(f"Rendering {num_frames_mmc3} E1M1 frames for MMC3...")
    for x, y, ang in kfs_3:
        rgb, _ = renderer.render_frame(x, y, ang, render_things=True)
        pc_frames_3.append(rgb)

    pc_frames_5: List[np.ndarray] = []
    print(f"Rendering {num_frames_mmc5} smooth E1M1 frames for MMC5...")
    for x, y, ang in kfs_5:
        rgb, _ = renderer.render_frame(x, y, ang, render_things=True)
        pc_frames_5.append(rgb)

    print("Compiling MMC3 Scanline-Split sequence (Mapper 4 — mass-producible cart)...")
    seq_mmc3 = compile_mmc3_sequence(pc_frames_3, band_rows=5)
    print("  MMC3 stats:", seq_mmc3.stats)

    print("Compiling MMC5 ExGrafix sequence (Mapper 5 — 30-frame smooth Oblo BX3D tech)...")
    seq_mmc5 = compile_mmc5_sequence(pc_frames_5, max_tiles=14000, merge_thresh=4)
    print("  MMC5 stats:", seq_mmc5.stats)

    with open(os.path.join(out_dir, "compiled_sequences.pkl"), "wb") as f:
        pickle.dump({"mmc3": seq_mmc3, "mmc5": seq_mmc5}, f)

    hud_rgb = build_doom_hud_image(wad)

    mmc3_recon = [reconstruct_frame_rgb(seq_mmc3, i) for i in range(num_frames_mmc3)]
    mmc5_recon = [reconstruct_frame_rgb(seq_mmc5, i) for i in range(num_frames_mmc5)]

    # 1. Build 1:1 Mesen-Calibrated 3x3 Showcase Comparison PNG
    key_pairs = [(0, 0), (8, 17), (14, 29)]  # (mmc3_idx, mmc5_idx): Spawn, Computer Room, Nukage Bridge
    scene_titles = [
        "Scene 1: E1M1 Spawn (Blue Carpet & Pillars)",
        "Scene 2: Computer Room (Monitors & Zombiemen)",
        "Scene 3: Green Nukage Zigzag Bridge & Imps",
    ]
    col_titles = [
        "Original PC E1M1 (256x160)",
        f"NES MMC3 Cart (Mesen-Calibrated, 16x16 pal)",
        f"NES MMC5 Oblo ({seq_mmc5.stats['chr_rom_kb']:.0f}KB CHR / 30 frames, 8x8 pal)",
    ]

    pad = 12
    header_h = 34
    row_label_h = 20
    tile_w, tile_h = 256, 160
    sheet_w = pad + 3 * (tile_w + pad)
    sheet_h = header_h + 3 * (row_label_h + tile_h + pad) + 10
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for c, title in enumerate(col_titles):
        cx = pad + c * (tile_w + pad)
        draw.text((cx + 4, 10), title, fill=(240, 220, 120) if c > 0 else (200, 200, 210))

    for r, (i3, i5) in enumerate(key_pairs):
        ry = header_h + r * (row_label_h + tile_h + pad)
        draw.text((pad + 4, ry + 2), scene_titles[r], fill=(160, 220, 255))
        imgs = [pc_frames_3[i3], mmc3_recon[i3], mmc5_recon[i5]]
        for c, arr in enumerate(imgs):
            cx = pad + c * (tile_w + pad)
            sheet.paste(Image.fromarray(arr), (cx, ry + row_label_h))

    comp_path = os.path.join(out_dir, "comparison_pc_vs_mmc3_vs_mmc5.png")
    sheet.save(comp_path)
    print(f"Saved showcase comparison: {comp_path}")

    # 2. Build Animated GIFs (with Doom HUD + Shotgun OAM sprite overlay, 2x crisp pixel scale!)
    def make_gif(frames_list: List[np.ndarray], path: str, nes_sprite: bool, dur_ms: int = 120):
        n = len(frames_list)
        gif_frames = []
        play_order = list(range(n)) + [n - 1] * 6 + list(range(n - 2, 0, -1))
        for fi in play_order:
            vp = overlay_shotgun_and_crosshair(wad, frames_list[fi], fi, nes_quantize_sprite=nes_sprite)
            full = np.vstack([vp, hud_rgb])
            img2x = Image.fromarray(full).resize((512, 448), Image.Resampling.NEAREST)
            gif_frames.append(img2x.quantize(colors=64, method=Image.Quantize.FASTOCTREE))
        gif_frames[0].save(
            path, save_all=True, append_images=gif_frames[1:], duration=dur_ms, loop=0, optimize=True
        )
        print(f"Saved animated GIF: {path}")

    make_gif(mmc3_recon, os.path.join(out_dir, "preview_nes_mmc3_cart.gif"), nes_sprite=True, dur_ms=140)
    make_gif(mmc5_recon, os.path.join(out_dir, "preview_nes_mmc5_oblo.gif"), nes_sprite=True, dur_ms=85)

    # 3. Side-by-side MMC3 vs MMC5 animated GIF!
    sbs_frames = []
    play_order = list(range(num_frames_mmc3)) + [num_frames_mmc3 - 1] * 5
    for fi in play_order:
        fi5 = min(num_frames_mmc5 - 1, fi * 2)
        v3 = np.vstack([overlay_shotgun_and_crosshair(wad, mmc3_recon[fi], fi, True), hud_rgb])
        v5 = np.vstack([overlay_shotgun_and_crosshair(wad, mmc5_recon[fi5], fi5, True), hud_rgb])
        canvas = Image.new("RGB", (512 + 12, 224 + 24), (16, 16, 20))
        d = ImageDraw.Draw(canvas)
        d.text((8, 5), "MMC3 Cart (15f, 16x16 pal, $15 PCB)", fill=(255, 210, 100))
        d.text((268, 5), "MMC5 Oblo (30f, 8x8 pal, ExGrafix)", fill=(120, 255, 160))
        canvas.paste(Image.fromarray(v3), (0, 24))
        canvas.paste(Image.fromarray(v5), (264, 24))
        sbs_frames.append(canvas.quantize(colors=64, method=Image.Quantize.FASTOCTREE))
    sbs_path = os.path.join(out_dir, "comparison_mmc3_vs_mmc5.gif")
    sbs_frames[0].save(sbs_path, save_all=True, append_images=sbs_frames[1:], duration=140, loop=0, optimize=True)
    print(f"Saved side-by-side GIF: {sbs_path}")


if __name__ == "__main__":
    main()
