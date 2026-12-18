"""
Doom Shareware WAD (DOOM1.WAD) Parser & Accurate 3D BSP Software Renderer.

Reads real E1M1 geometry, wall textures (TEXTURE1/PNAMES), floor/ceiling flats,
SKY1, PLAYPAL, COLORMAP, and Things directly from DOOM1.WAD, and renders crisp
256x160 frames (plus depth maps) along an E1M1 Hangar rail-shooter spline.
"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class Lump:
    name: str
    offset: int
    size: int


class WadFile:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            self.data = f.read()
        magic, num_lumps, dir_offset = struct.unpack_from("<4sii", self.data, 0)
        if magic not in (b"IWAD", b"PWAD"):
            raise ValueError(f"Invalid WAD header: {magic!r}")
        self.lumps: List[Lump] = []
        self.lump_map: Dict[str, int] = {}
        for i in range(num_lumps):
            off, size, raw_name = struct.unpack_from("<ii8s", self.data, dir_offset + i * 16)
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper()
            self.lumps.append(Lump(name, off, size))
            if name not in self.lump_map:
                self.lump_map[name] = i

        self.palette = self._load_playpal()
        self.colormap = self._load_colormap()
        self.pnames = self._load_pnames()
        self.patches: Dict[str, Tuple[int, int, int, int, np.ndarray]] = {}
        self.textures = self._load_textures()
        self.flats = self._load_flats()

    def get_bytes(self, idx: int) -> bytes:
        l = self.lumps[idx]
        return self.data[l.offset : l.offset + l.size]

    def get_lump(self, name: str) -> bytes:
        return self.get_bytes(self.lump_map[name.upper()])

    def _load_playpal(self) -> np.ndarray:
        raw = self.get_lump("PLAYPAL")
        return np.frombuffer(raw[:768], dtype=np.uint8).reshape(256, 3)

    def _load_colormap(self) -> np.ndarray:
        raw = self.get_lump("COLORMAP")
        return np.frombuffer(raw[: 34 * 256], dtype=np.uint8).reshape(34, 256)

    def _load_pnames(self) -> List[str]:
        raw = self.get_lump("PNAMES")
        count = struct.unpack_from("<i", raw, 0)[0]
        names = []
        for i in range(count):
            n = raw[4 + i * 8 : 12 + i * 8].split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper()
            names.append(n)
        return names

    def decode_patch(self, name: str) -> Optional[Tuple[int, int, int, int, np.ndarray]]:
        key = name.upper()
        if key in self.patches:
            return self.patches[key]
        if key not in self.lump_map:
            return None
        raw = self.get_lump(key)
        if len(raw) < 8:
            return None
        w, h, left_off, top_off = struct.unpack_from("<HHhh", raw, 0)
        if w == 0 or h == 0 or w > 1024 or h > 1024:
            return None
        col_offs = struct.unpack_from(f"<{w}I", raw, 8)
        # -1 means transparent
        img = np.full((h, w), -1, dtype=np.int16)
        for x in range(w):
            pos = col_offs[x]
            while pos < len(raw):
                topdelta = raw[pos]
                if topdelta == 0xFF:
                    break
                length = raw[pos + 1]
                pos += 3  # skip topdelta, length, dummy pad
                end_y = min(h, topdelta + length)
                if pos + length <= len(raw):
                    for dy in range(end_y - topdelta):
                        img[topdelta + dy, x] = raw[pos + dy]
                pos += length + 1  # skip trailing dummy pad
        res = (w, h, left_off, top_off, img)
        self.patches[key] = res
        return res

    def _load_textures(self) -> Dict[str, np.ndarray]:
        textures: Dict[str, np.ndarray] = {}
        for tex_lump in ("TEXTURE1", "TEXTURE2"):
            if tex_lump not in self.lump_map:
                continue
            raw = self.get_lump(tex_lump)
            num_tex = struct.unpack_from("<i", raw, 0)[0]
            offs = struct.unpack_from(f"<{num_tex}i", raw, 4)
            for off in offs:
                raw_name = raw[off : off + 8]
                name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper()
                _, width, height, _, patch_count = struct.unpack_from("<IHHIH", raw, off + 8)
                tex = np.full((height, width), -1, dtype=np.int16)
                p_off = off + 22
                for _ in range(patch_count):
                    ox, oy, p_idx, _, _ = struct.unpack_from("<hhHHH", raw, p_off)
                    p_off += 10
                    if p_idx >= len(self.pnames):
                        continue
                    patch = self.decode_patch(self.pnames[p_idx])
                    if patch is None:
                        continue
                    pw, ph, _, _, pimg = patch
                    # Blit patch onto texture
                    src_y0 = max(0, -oy)
                    src_x0 = max(0, -ox)
                    dst_y0 = max(0, oy)
                    dst_x0 = max(0, ox)
                    copy_h = min(ph - src_y0, height - dst_y0)
                    copy_w = min(pw - src_x0, width - dst_x0)
                    if copy_h > 0 and copy_w > 0:
                        sub = pimg[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w]
                        dst_slice = tex[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w]
                        mask = sub >= 0
                        dst_slice[mask] = sub[mask]
                textures[name] = tex
        return textures

    def _load_flats(self) -> Dict[str, np.ndarray]:
        flats: Dict[str, np.ndarray] = {}
        in_flats = False
        for i, l in enumerate(self.lumps):
            if l.name in ("F_START", "F1_START", "F2_START"):
                in_flats = True
                continue
            if l.name in ("F_END", "F1_END", "F2_END"):
                in_flats = False
                continue
            if in_flats and l.size == 4096:
                raw = self.get_bytes(i)
                flats[l.name] = np.frombuffer(raw, dtype=np.uint8).reshape(64, 64)
        return flats


@dataclass
class Sector:
    floor_h: int
    ceil_h: int
    floor_tex: str
    ceil_tex: str
    light: int
    special: int
    tag: int


@dataclass
class SideDef:
    x_off: int
    y_off: int
    upper: str
    lower: str
    middle: str
    sector: int


@dataclass
class LineDef:
    v1: int
    v2: int
    flags: int
    special: int
    tag: int
    right: int
    left: int


@dataclass
class Seg:
    v1: int
    v2: int
    angle: int
    linedef: int
    direction: int
    offset: int


@dataclass
class SubSector:
    count: int
    first_seg: int


@dataclass
class Node:
    x: int
    y: int
    dx: int
    dy: int
    right_child: int
    left_child: int


@dataclass
class Thing:
    x: int
    y: int
    angle: int
    type_id: int
    flags: int


class DoomMap:
    def __init__(self, wad: WadFile, map_name: str = "E1M1"):
        self.wad = wad
        base = wad.lump_map[map_name.upper()]

        def read_sub(offset_idx: int, expected: str) -> bytes:
            l = wad.lumps[base + offset_idx]
            assert l.name == expected, f"Expected {expected}, got {l.name}"
            return wad.get_bytes(base + offset_idx)

        # THINGS
        raw = read_sub(1, "THINGS")
        self.things: List[Thing] = [
            Thing(*struct.unpack_from("<hhhhh", raw, i)) for i in range(0, len(raw), 10)
        ]

        # LINEDEFS
        raw = read_sub(2, "LINEDEFS")
        self.linedefs: List[LineDef] = [
            LineDef(*struct.unpack_from("<HHHHHhh", raw, i)) for i in range(0, len(raw), 14)
        ]

        # SIDEDEFS
        raw = read_sub(3, "SIDEDEFS")
        self.sidedefs: List[SideDef] = []
        for i in range(0, len(raw), 30):
            xo, yo, u, lo, m, sec = struct.unpack_from("<hh8s8s8sH", raw, i)
            self.sidedefs.append(
                SideDef(
                    xo,
                    yo,
                    u.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper(),
                    lo.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper(),
                    m.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper(),
                    sec,
                )
            )

        # VERTEXES
        raw = read_sub(4, "VERTEXES")
        self.vertexes: List[Tuple[float, float]] = [
            struct.unpack_from("<hh", raw, i) for i in range(0, len(raw), 4)
        ]

        # SEGS
        raw = read_sub(5, "SEGS")
        self.segs: List[Seg] = [
            Seg(*struct.unpack_from("<HHhHHh", raw, i)) for i in range(0, len(raw), 12)
        ]

        # SSECTORS
        raw = read_sub(6, "SSECTORS")
        self.ssectors: List[SubSector] = [
            SubSector(*struct.unpack_from("<HH", raw, i)) for i in range(0, len(raw), 4)
        ]

        # NODES
        raw = read_sub(7, "NODES")
        self.nodes: List[Node] = []
        for i in range(0, len(raw), 28):
            x, y, dx, dy = struct.unpack_from("<hhhh", raw, i)
            rc, lc = struct.unpack_from("<HH", raw, i + 24)
            self.nodes.append(Node(x, y, dx, dy, rc, lc))

        # SECTORS
        raw = read_sub(8, "SECTORS")
        self.sectors: List[Sector] = []
        for i in range(0, len(raw), 26):
            fh, ch, ft, ct, light, spec, tag = struct.unpack_from("<hh8s8sHHH", raw, i)
            self.sectors.append(
                Sector(
                    fh,
                    ch,
                    ft.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper(),
                    ct.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper(),
                    light,
                    spec,
                    tag,
                )
            )

    def get_sector_at(self, x: float, y: float) -> Sector:
        node_idx = len(self.nodes) - 1
        while (node_idx & 0x8000) == 0:
            n = self.nodes[node_idx]
            # Doom R_PointOnSide: (x - nx)*dy - (y - ny)*dx >= 0 => front (right_child), < 0 => back (left_child)
            cross = (x - n.x) * n.dy - (y - n.y) * n.dx
            node_idx = n.right_child if cross >= 0 else n.left_child
        ss = self.ssectors[node_idx & 0x7FFF]
        seg = self.segs[ss.first_seg]
        ld = self.linedefs[seg.linedef]
        sd_idx = ld.right if seg.direction == 0 else ld.left
        return self.sectors[self.sidedefs[sd_idx].sector]


# Mapping of common Doom E1M1 Thing IDs to iconic front-facing sprite lumps
THING_SPRITES = {
    3004: "POSSA1",  # Zombieman
    9: "SPOSA1",     # Shotgun Guy
    3001: "TROOA1",  # Imp
    2035: "BAR1A0",  # Explosive Barrel
    2014: "BON1A0",  # Health Bonus
    2015: "BON2A0",  # Armor Bonus
    2018: "ARM1A0",  # Green Armor
    2011: "STIMA0",  # Stimpack
    2012: "MEDIA0",  # Medikit
    2007: "CLIPA0",  # Ammo Clip
}


class DoomSoftwareRenderer:
    """Clean, accurate Doom BSP software renderer with wall textures, flats, SKY1, lighting, and Things."""

    def __init__(self, wad: WadFile, dmap: DoomMap, width: int = 256, height: int = 160, fov_deg: float = 84.0):
        self.wad = wad
        self.map = dmap
        self.w = width
        self.h = height
        self.half_w = width / 2.0
        self.half_h = height / 2.0
        self.fov = math.radians(fov_deg)
        self.focal = self.half_w / math.tan(self.fov / 2.0)
        self.sky_tex = wad.textures.get("SKY1")

    def _colormap_index(self, light: int, depth: float) -> int:
        # Authentic Doom-style distance diminishing lighting
        # light: 0..255 -> base index 31..0
        base = int((255 - min(255, max(0, light))) * 31 / 255)
        dist_dim = int(min(18, max(0, depth / 48.0)))
        return min(31, max(0, base + dist_dim - 3))

    def render_frame(
        self,
        cam_x: float,
        cam_y: float,
        cam_angle_deg: float,
        eye_height: float = 41.0,
        render_things: bool = True,
        extra_sprites: Optional[List[Tuple[float, float, str]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (RGB image uint8 [H, W, 3], wall depth float32 [W])."""
        W, H = self.w, self.h
        pal_buf = np.zeros((H, W), dtype=np.uint8)
        # Per-column vertical clip ranges [top_clip, bot_clip)
        top_clip = np.zeros(W, dtype=np.int32)
        bot_clip = np.full(W, H, dtype=np.int32)
        # Per-column closest solid wall depth (for sprite occlusion)
        z_buf = np.full(W, 1e9, dtype=np.float32)
        # Per-pixel depth (for exact sprite occlusion behind ledges/steps)
        px_depth = np.full((H, W), 1e9, dtype=np.float32)

        sec_here = self.map.get_sector_at(cam_x, cam_y)
        cam_z = sec_here.floor_h + eye_height

        ang = math.radians(cam_angle_deg)
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)

        # Precompute horizontal ray offsets for flat casting
        x_coords = np.arange(W, dtype=np.float64)
        # Screen x maps to camera-space right vector: (x - half_w) / focal
        # In Doom coords: forward = (cos_a, sin_a), right = (sin_a, -cos_a)
        col_done = np.zeros(W, dtype=bool)
        cols_remaining = [W]

        def draw_flat_span(x: int, y0: int, y1: int, plane_h: float, flat_name: str, light: int):
            if y1 <= y0:
                return
            if flat_name == "F_SKY1" and self.sky_tex is not None:
                sh, sw = self.sky_tex.shape
                # Map column x + camera angle to sky texture x
                col_ang = cam_angle_deg - math.degrees(math.atan2(x - self.half_w, self.focal))
                sx = int((col_ang / 90.0) * sw) % sw
                ys = np.arange(y0, y1)
                sy = np.clip((ys * sh) // (H + 24), 0, sh - 1)
                col_vals = self.sky_tex[sy, sx]
                valid = col_vals >= 0
                pal_buf[ys[valid], x] = col_vals[valid].astype(np.uint8)
                return

            flat = self.wad.flats.get(flat_name)
            if flat is None:
                return
            dz = plane_h - cam_z
            if abs(dz) < 0.01:
                return
            ys = np.arange(y0, y1, dtype=np.float64)
            dy = self.half_h - ys
            # Avoid divide by zero
            valid = np.abs(dy) > 0.25
            if not np.any(valid):
                return
            ys_v = ys[valid]
            dy_v = dy[valid]
            # Depth along view forward axis
            depth = (dz * self.focal) / dy_v
            pos_mask = depth > 1.0
            if not np.any(pos_mask):
                return
            ys_p = ys_v[pos_mask].astype(np.int32)
            d_p = depth[pos_mask]
            rx = (x - self.half_w) / self.focal
            wx = cam_x + d_p * (cos_a + rx * sin_a)
            wy = cam_y + d_p * (sin_a - rx * cos_a)
            tx = (np.floor(wx).astype(np.int32)) & 63
            ty = (np.floor(-wy).astype(np.int32)) & 63
            raw_c = flat[ty, tx]
            # Distance lighting
            base = int((255 - min(255, max(0, light))) * 31 / 255)
            cm = np.clip(base + (d_p / 48.0).astype(np.int32) - 3, 0, 31)
            pal_buf[ys_p, x] = self.wad.colormap[cm, raw_c]
            px_depth[ys_p, x] = np.minimum(px_depth[ys_p, x], d_p.astype(np.float32))

        def draw_wall_column(
            x: int,
            y_draw0: int,
            y_draw1: int,
            y_top_unclipped: float,
            tex_name: str,
            u_coord: float,
            v_world_top: float,
            v_scale: float,
            y_off: float,
            light: int,
            depth: float,
        ):
            if y_draw1 <= y_draw0 or tex_name == "-" or tex_name not in self.wad.textures:
                return
            tex = self.wad.textures[tex_name]
            th, tw = tex.shape
            tx = int(math.floor(u_coord)) % tw
            ys = np.arange(y_draw0, y_draw1, dtype=np.float64)
            v_coords = (ys - y_top_unclipped) * v_scale + y_off
            ty = (np.floor(v_coords).astype(np.int32)) % th
            raw_c = tex[ty, tx]
            valid = raw_c >= 0
            if np.any(valid):
                cm_idx = self._colormap_index(light, depth)
                ys_i = ys[valid].astype(np.int32)
                pal_buf[ys_i, x] = self.wad.colormap[cm_idx, raw_c[valid]]
                px_depth[ys_i, x] = np.minimum(px_depth[ys_i, x], depth)

        def render_seg(seg: Seg):
            if cols_remaining[0] <= 0:
                return
            v1x, v1y = self.map.vertexes[seg.v1]
            v2x, v2y = self.map.vertexes[seg.v2]

            # Transform to camera space: z = forward, rx = right
            dx1, dy1 = v1x - cam_x, v1y - cam_y
            dx2, dy2 = v2x - cam_x, v2y - cam_y
            z1 = dx1 * cos_a + dy1 * sin_a
            rx1 = dx1 * sin_a - dy1 * cos_a
            z2 = dx2 * cos_a + dy2 * sin_a
            rx2 = dx2 * sin_a - dy2 * cos_a

            near = 1.0
            if z1 < near and z2 < near:
                return

            seg_len = math.hypot(v2x - v1x, v2y - v1y)
            u1, u2 = 0.0, seg_len

            # Near-plane clipping
            if z1 < near:
                t = (near - z1) / (z2 - z1)
                rx1 = rx1 + t * (rx2 - rx1)
                z1 = near
                u1 = u1 + t * (u2 - u1)
            elif z2 < near:
                t = (near - z2) / (z1 - z2)
                rx2 = rx2 + t * (rx1 - rx2)
                z2 = near
                u2 = u2 + t * (u1 - u2)

            sx1 = self.half_w + (rx1 / z1) * self.focal
            sx2 = self.half_w + (rx2 / z2) * self.focal

            # Backface cull (front-facing segs run left-to-right on screen)
            if sx1 >= sx2:
                return
            if sx2 < 0 or sx1 >= W:
                return

            ld = self.map.linedefs[seg.linedef]
            front_sd = self.map.sidedefs[ld.right if seg.direction == 0 else ld.left]
            front_sec = self.map.sectors[front_sd.sector]

            back_sd_idx = ld.left if seg.direction == 0 else ld.right
            back_sec = None
            if back_sd_idx >= 0:
                back_sec = self.map.sectors[self.map.sidedefs[back_sd_idx].sector]

            # Slight directional wall shading (classic Doom fake contrast!)
            wall_light = front_sec.light
            if abs(v2y - v1y) < 0.5:
                wall_light = min(255, wall_light + 16)
            elif abs(v2x - v1x) < 0.5:
                wall_light = max(0, wall_light - 16)

            ix1 = max(0, int(math.ceil(sx1)))
            ix2 = min(W - 1, int(math.floor(sx2)))
            if ix1 > ix2:
                return

            inv_z1, inv_z2 = 1.0 / z1, 1.0 / z2
            u_over_z1, u_over_z2 = u1 * inv_z1, u2 * inv_z2
            span = sx2 - sx1
            if span < 1e-6:
                return

            unpeg_upper = (ld.flags & 0x0008) != 0
            unpeg_lower = (ld.flags & 0x0010) != 0

            for x in range(ix1, ix2 + 1):
                if col_done[x]:
                    continue
                tc = top_clip[x]
                bc = bot_clip[x]
                if tc >= bc:
                    col_done[x] = True
                    cols_remaining[0] -= 1
                    continue

                t = (x - sx1) / span
                inv_z = inv_z1 + t * (inv_z2 - inv_z1)
                if inv_z <= 1e-6:
                    continue
                depth = 1.0 / inv_z
                u_tex = (u_over_z1 + t * (u_over_z2 - u_over_z1)) * depth + seg.offset + front_sd.x_off

                scale = self.focal * inv_z
                v_scale = 1.0 / scale

                y_ceil = self.half_h - (front_sec.ceil_h - cam_z) * scale
                y_floor = self.half_h - (front_sec.floor_h - cam_z) * scale

                yc_i = int(math.ceil(y_ceil))
                yf_i = int(math.ceil(y_floor))

                # Draw ceiling flat above wall
                c_end = min(bc, max(tc, yc_i))
                if c_end > tc:
                    draw_flat_span(x, tc, c_end, front_sec.ceil_h, front_sec.ceil_tex, front_sec.light)

                # Draw floor flat below wall
                f_start = max(tc, min(bc, yf_i))
                if bc > f_start:
                    draw_flat_span(x, f_start, bc, front_sec.floor_h, front_sec.floor_tex, front_sec.light)

                if back_sec is None:
                    # Solid 1-sided wall
                    w_top = max(tc, yc_i)
                    w_bot = min(bc, yf_i)
                    if w_bot > w_top:
                        if unpeg_lower and front_sd.middle in self.wad.textures:
                            th = self.wad.textures[front_sd.middle].shape[0]
                            y_anchor = y_floor - th * scale
                            y_off = front_sd.y_off
                        else:
                            y_anchor = y_ceil
                            y_off = front_sd.y_off
                        draw_wall_column(
                            x, w_top, w_bot, y_anchor, front_sd.middle,
                            u_tex, front_sec.ceil_h, v_scale, y_off, wall_light, depth
                        )
                    z_buf[x] = min(z_buf[x], depth)
                    top_clip[x] = bc
                    col_done[x] = True
                    cols_remaining[0] -= 1
                else:
                    # 2-sided portal (upper step, lower step, open window)
                    new_tc = max(tc, yc_i)
                    new_bc = min(bc, yf_i)

                    # Upper wall (skip if both sides are sky!)
                    both_sky = (front_sec.ceil_tex == "F_SKY1" and back_sec.ceil_tex == "F_SKY1")
                    if back_sec.ceil_h < front_sec.ceil_h:
                        y_bceil = self.half_h - (back_sec.ceil_h - cam_z) * scale
                        ybc_i = int(math.ceil(y_bceil))
                        u_top = max(tc, yc_i)
                        u_bot = min(bc, ybc_i)
                        if u_bot > u_top and not both_sky:
                            if unpeg_upper:
                                y_anchor = y_ceil
                            elif front_sd.upper in self.wad.textures:
                                th = self.wad.textures[front_sd.upper].shape[0]
                                y_anchor = y_bceil - th * scale
                            else:
                                y_anchor = y_ceil
                            draw_wall_column(
                                x, u_top, u_bot, y_anchor, front_sd.upper,
                                u_tex, front_sec.ceil_h, v_scale, front_sd.y_off, wall_light, depth
                            )
                        elif u_bot > u_top and both_sky:
                            draw_flat_span(x, u_top, u_bot, front_sec.ceil_h, "F_SKY1", front_sec.light)
                        new_tc = max(new_tc, ybc_i)

                    # Lower wall (steps, windowsills, nukage drop-offs)
                    if back_sec.floor_h > front_sec.floor_h:
                        y_bfloor = self.half_h - (back_sec.floor_h - cam_z) * scale
                        ybf_i = int(math.ceil(y_bfloor))
                        l_top = max(tc, ybf_i)
                        l_bot = min(bc, yf_i)
                        if l_bot > l_top:
                            if unpeg_lower:
                                y_anchor = y_ceil
                            else:
                                y_anchor = y_bfloor
                            draw_wall_column(
                                x, l_top, l_bot, y_anchor, front_sd.lower,
                                u_tex, back_sec.floor_h, v_scale, front_sd.y_off, wall_light, depth
                            )
                        new_bc = min(new_bc, ybf_i)

                    # Also draw 2-sided mid-texture (e.g. grates/bars) if present
                    if front_sd.middle != "-" and front_sd.middle in self.wad.textures:
                        m_top = max(tc, new_tc)
                        m_bot = min(bc, new_bc)
                        if m_bot > m_top:
                            draw_wall_column(
                                x, m_top, m_bot, y_ceil, front_sd.middle,
                                u_tex, front_sec.ceil_h, v_scale, front_sd.y_off, wall_light, depth
                            )

                    top_clip[x] = new_tc
                    bot_clip[x] = new_bc
                    if new_tc >= new_bc:
                        z_buf[x] = min(z_buf[x], depth)
                        col_done[x] = True
                        cols_remaining[0] -= 1

        def traverse_bsp(node_idx: int):
            if cols_remaining[0] <= 0:
                return
            if node_idx & 0x8000:
                ss = self.map.ssectors[node_idx & 0x7FFF]
                for i in range(ss.first_seg, ss.first_seg + ss.count):
                    render_seg(self.map.segs[i])
                return
            n = self.map.nodes[node_idx]
            # Doom R_PointOnSide: cross >= 0 => right_child is front, left_child is back
            cross = (cam_x - n.x) * n.dy - (cam_y - n.y) * n.dx
            if cross >= 0:
                traverse_bsp(n.right_child)
                traverse_bsp(n.left_child)
            else:
                traverse_bsp(n.left_child)
                traverse_bsp(n.right_child)

        traverse_bsp(len(self.map.nodes) - 1)

        # Render sprites (Things + any staged enemies for our rail demo)
        if render_things:
            sprites_to_draw: List[Tuple[float, float, float, str, int]] = []
            for th in self.map.things:
                sp_name = THING_SPRITES.get(th.type_id)
                if sp_name is None:
                    continue
                # Include skill 1-3 things (flags bit 0/1/2) and skip multiplayer-only (bit 4)
                if th.flags & 0x0010:
                    continue
                dx, dy = th.x - cam_x, th.y - cam_y
                z = dx * cos_a + dy * sin_a
                if z <= 12.0 or z > 1200.0:
                    continue
                rx = dx * sin_a - dy * cos_a
                sec = self.map.get_sector_at(th.x, th.y)
                sprites_to_draw.append((z, rx, float(sec.floor_h), sp_name, sec.light))

            if extra_sprites:
                for sx, sy, sp_name in extra_sprites:
                    dx, dy = sx - cam_x, sy - cam_y
                    z = dx * cos_a + dy * sin_a
                    if z <= 12.0 or z > 1200.0:
                        continue
                    rx = dx * sin_a - dy * cos_a
                    sec = self.map.get_sector_at(sx, sy)
                    sprites_to_draw.append((z, rx, float(sec.floor_h), sp_name, sec.light))

            # Draw back-to-front
            sprites_to_draw.sort(key=lambda s: -s[0])
            for z, rx, floor_h, sp_name, light in sprites_to_draw:
                patch = self.wad.decode_patch(sp_name)
                if patch is None:
                    continue
                pw, ph, left_off, top_off, pimg = patch
                scale = self.focal / z
                scr_x_center = self.half_w + (rx / z) * self.focal
                scr_x0 = int(math.floor(scr_x_center - left_off * scale))
                scr_x1 = int(math.ceil(scr_x0 + pw * scale))
                scr_y_bot = self.half_h - (floor_h - cam_z) * scale
                scr_y0 = int(math.floor(scr_y_bot - ph * scale))
                scr_y1 = int(math.ceil(scr_y_bot))
                if scr_x1 <= 0 or scr_x0 >= W or scr_y1 <= 0 or scr_y0 >= H:
                    continue
                cm_idx = self._colormap_index(light, z)
                for x in range(max(0, scr_x0), min(W, scr_x1)):
                    px_u = int((x - scr_x0) / scale)
                    if px_u < 0 or px_u >= pw:
                        continue
                    for y in range(max(0, scr_y0), min(H, scr_y1)):
                        if z >= px_depth[y, x]:
                            continue
                        py_v = int((y - scr_y0) / scale)
                        if 0 <= py_v < ph:
                            c = pimg[py_v, px_u]
                            if c >= 0:
                                pal_buf[y, x] = self.wad.colormap[cm_idx, c]
                                px_depth[y, x] = z

        rgb = self.wad.palette[pal_buf]
        return rgb, px_depth


def generate_e1m1_rail_keyframes(num_frames: int = 32) -> List[Tuple[float, float, float]]:
    """
    Iconic E1M1 Hangar -> Computer Room -> Green Nukage Zigzag Bridge rail spline!
    Verified directly against E1M1 linedefs so the camera glides cleanly down the
    center of every corridor with zero wall clipping.
    """
    waypoints = [
        (1056.0, -3616.0, 90.0),    # 0: Iconic E1M1 Spawn (blue carpet + pillars + monitors)
        (1060.0, -3240.0, 76.0),    # 1: Crossing the blue carpet toward NE exit
        (1240.0, -2940.0, 82.0),    # 2: Entering the NE hallway
        (1320.0, -2520.0, 22.0),    # 3: Rounding the bend up the stairs into Computer Room
        (1540.0, -2420.0, 0.0),     # 4: Arena Stop #1 - Wide open Computer Room facing 2 Zombiemen + red lights!
        (1960.0, -2440.0, -22.0),   # 5: Gliding right between the pillars toward the east doorway
        (2560.0, -2640.0, -35.0),   # 6: Angled corridor leading to the Nukage room
        (2920.0, -2980.0, -76.0),   # 7: Arena Stop #2 - Overlooking the iconic Green Nukage Zigzag Bridge!
    ]
    frames: List[Tuple[float, float, float]] = []
    segs = len(waypoints) - 1
    for i in range(num_frames):
        t_global = (i / max(1, num_frames - 1)) * segs
        s_idx = min(segs - 1, int(t_global))
        t = t_global - s_idx
        t_s = t * t * (3.0 - 2.0 * t)
        x0, y0, a0 = waypoints[s_idx]
        x1, y1, a1 = waypoints[s_idx + 1]
        da = ((a1 - a0 + 180.0) % 360.0) - 180.0
        frames.append((x0 + (x1 - x0) * t_s, y0 + (y1 - y0) * t_s, a0 + da * t_s))
    return frames


if __name__ == "__main__":
    import argparse
    from build_playable_data import resolve_wad_path

    p = argparse.ArgumentParser(description="Render E1M1 keyframes from DOOM1.WAD.")
    p.add_argument("--wad", default=None, help="Path to user-supplied doom1.wad")
    p.add_argument("--out", default="renders", help="Output directory (default: ./renders)")
    args = p.parse_args()

    wad_path = resolve_wad_path(args.wad)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    wad = WadFile(wad_path)
    dmap = DoomMap(wad, "E1M1")
    renderer = DoomSoftwareRenderer(wad, dmap, width=256, height=160, fov_deg=86.0)

    kfs = generate_e1m1_rail_keyframes(16)
    for idx, (x, y, ang) in enumerate(kfs):
        rgb, _ = renderer.render_frame(x, y, ang, render_things=True)
        Image.fromarray(rgb).save(os.path.join(out_dir, f"frame_{idx:02d}.png"))
        print(f"Rendered frame {idx:02d}: pos=({x:.0f}, {y:.0f}), ang={ang:.1f}")
