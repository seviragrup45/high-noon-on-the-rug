#!/usr/bin/env python3
"""
High Noon on the Rug
Wordless Standoff: Robot Vacuum vs. One Stubborn Sock

Pure Python 3 standard-library procedural rasterizer and PNG encoder.
Renders a deterministic 2048x2048 supersampled scene, box-downscales to
1024x1024, writes a valid PNG (<= 1 MiB), and validates the result.
"""

from __future__ import annotations

import math
import os
import random
import struct
import sys
import zlib


FINAL_SIZE = 1024
SCALE = 2
CANVAS_SIZE = FINAL_SIZE * SCALE  # 2048x2048 supersampled canvas
MAX_PNG_BYTES = 1024 * 1024       # 1 MiB hard limit
DEFAULT_OUTPUT = "/output/entry.png"
SEED = 1866


# ---------------------------------------------------------------------------
# Color and math helpers
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def clamp255(x: float) -> int:
    if x <= 0.0:
        return 0
    if x >= 255.0:
        return 255
    return int(x + 0.5)


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 == e0:
        return 0.0
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c0: tuple[float, float, float],
             c1: tuple[float, float, float],
             t: float) -> tuple[float, float, float]:
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    )


def hash2d(ix: int, iy: int) -> float:
    n = (ix * 374761393 + iy * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def value_noise(x: float, y: float) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = hash2d(ix, iy)
    b = hash2d(ix + 1, iy)
    c = hash2d(ix, iy + 1)
    d = hash2d(ix + 1, iy + 1)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def cubic_bezier(p0, p1, p2, p3, t: float) -> tuple[float, float]:
    mt = 1.0 - t
    mt2 = mt * mt
    t2 = t * t
    return (
        mt2 * mt * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t2 * t * p3[0],
        mt2 * mt * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t2 * t * p3[1],
    )


def catmull_rom_closed(ctrl: list[tuple[float, float]], samples_per_seg: int = 8) -> list[tuple[float, float]]:
    """Smooth closed spline through control points to eliminate faceted edges."""
    n = len(ctrl)
    out: list[tuple[float, float]] = []
    for i in range(n):
        p0 = ctrl[(i - 1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        p3 = ctrl[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    return out


def rot_pt(px: float, py: float, cx: float, cy: float, angle: float) -> tuple[float, float]:
    ca = math.cos(angle)
    sa = math.sin(angle)
    dx = px - cx
    dy = py - cy
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def _edge_signed_dists(poly: list[tuple[float, float]]) -> list[tuple[float, float, float, float]]:
    """Precompute inward unit normals for a convex polygon (clockwise or CCW)."""
    n = len(poly)
    # Determine orientation via signed area
    area2 = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    sign = 1.0 if area2 > 0.0 else -1.0
    edges = []
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx = bx - ax
        dy = by - ay
        ln = max(1e-8, math.hypot(dx, dy))
        nx = -dy * sign / ln
        ny = dx * sign / ln
        edges.append((ax, ay, nx, ny))
    return edges


# ---------------------------------------------------------------------------
# Fast RGB Bytearray Canvas
# ---------------------------------------------------------------------------

class Canvas:
    __slots__ = ("w", "h", "stride", "buf")

    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.stride = width * 3
        self.buf = bytearray(width * height * 3)

    def fill_vgrad_rect(self, x0: int, y0: int, x1: int, y1: int,
                        c_top: tuple[float, float, float],
                        c_bot: tuple[float, float, float],
                        alpha: float = 1.0) -> None:
        x0c = max(0, x0)
        y0c = max(0, y0)
        x1c = min(self.w, x1)
        y1c = min(self.h, y1)
        if x0c >= x1c or y0c >= y1c:
            return
        span_y = max(1, y1 - y0 - 1)
        width = x1c - x0c
        byte_span = width * 3
        buf = self.buf
        stride = self.stride
        if alpha >= 0.998:
            for y in range(y0c, y1c):
                t = clamp((y - y0) / span_y)
                c = lerp_rgb(c_top, c_bot, t)
                row_bytes = bytes((clamp255(c[0]), clamp255(c[1]), clamp255(c[2]))) * width
                i = y * stride + x0c * 3
                buf[i:i + byte_span] = row_bytes
        else:
            ia = 1.0 - alpha
            for y in range(y0c, y1c):
                t = clamp((y - y0) / span_y)
                r, g, b = lerp_rgb(c_top, c_bot, t)
                ra, ga, ba = r * alpha, g * alpha, b * alpha
                i = y * stride + x0c * 3
                for _ in range(width):
                    buf[i] = clamp255(buf[i] * ia + ra)
                    buf[i + 1] = clamp255(buf[i + 1] * ia + ga)
                    buf[i + 2] = clamp255(buf[i + 2] * ia + ba)
                    i += 3

    def fill_ellipse(self, cx: float, cy: float, rx: float, ry: float,
                     color: tuple[float, float, float],
                     alpha: float = 1.0,
                     angle: float = 0.0,
                     feather: float = 1.8,
                     additive: bool = False) -> None:
        if rx <= 0.1 or ry <= 0.1 or alpha <= 0.002:
            return
        ca = math.cos(-angle)
        sa = math.sin(-angle)
        pad = feather + 2.0
        bx = abs(rx * ca) + abs(ry * sa) + pad
        by = abs(rx * sa) + abs(ry * ca) + pad
        x0 = max(0, int(cx - bx))
        x1 = min(self.w, int(cx + bx) + 1)
        y0 = max(0, int(cy - by))
        y1 = min(self.h, int(cy + by) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        inv_rx = 1.0 / rx
        inv_ry = 1.0 / ry
        r, g, b = color
        buf = self.buf
        stride = self.stride
        min_r = max(1.0, min(rx, ry))
        edge_w = max(0.001, feather / min_r)
        hi_t = 1.0 + edge_w
        lo_t = 1.0 - edge_w
        hi_t2 = hi_t * hi_t
        lo_t2 = max(0.0, lo_t) * max(0.0, lo_t)
        span_t = max(1e-6, hi_t - lo_t)

        for y in range(y0, y1):
            dy = y + 0.5 - cy
            row_i = y * stride + x0 * 3
            for x in range(x0, x1):
                dx = x + 0.5 - cx
                lx = (dx * ca - dy * sa) * inv_rx
                ly = (dx * sa + dy * ca) * inv_ry
                d2 = lx * lx + ly * ly
                if d2 < hi_t2:
                    if d2 <= lo_t2:
                        a = alpha
                    else:
                        u = (hi_t - math.sqrt(d2)) / span_t
                        a = (u * u * (3.0 - 2.0 * u)) * alpha
                    if a > 0.002:
                        if additive:
                            buf[row_i] = clamp255(buf[row_i] + r * a)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] + g * a)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] + b * a)
                        elif a >= 0.998:
                            buf[row_i] = clamp255(r)
                            buf[row_i + 1] = clamp255(g)
                            buf[row_i + 2] = clamp255(b)
                        else:
                            ia = 1.0 - a
                            buf[row_i] = clamp255(buf[row_i] * ia + r * a)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + g * a)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + b * a)
                row_i += 3

    def fill_radial_glow(self, cx: float, cy: float, rx: float, ry: float,
                         color: tuple[float, float, float],
                         alpha: float = 1.0,
                         power: float = 2.0,
                         angle: float = 0.0,
                         additive: bool = False) -> None:
        if rx <= 0.5 or ry <= 0.5 or alpha <= 0.002:
            return
        ca = math.cos(-angle)
        sa = math.sin(-angle)
        bx = abs(rx * ca) + abs(ry * sa) + 2.0
        by = abs(rx * sa) + abs(ry * ca) + 2.0
        x0 = max(0, int(cx - bx))
        x1 = min(self.w, int(cx + bx) + 1)
        y0 = max(0, int(cy - by))
        y1 = min(self.h, int(cy + by) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        inv_rx = 1.0 / rx
        inv_ry = 1.0 / ry
        r, g, b = color
        buf = self.buf
        stride = self.stride
        for y in range(y0, y1):
            dy = y + 0.5 - cy
            row_i = y * stride + x0 * 3
            for x in range(x0, x1):
                dx = x + 0.5 - cx
                lx = (dx * ca - dy * sa) * inv_rx
                ly = (dx * sa + dy * ca) * inv_ry
                d2 = lx * lx + ly * ly
                if d2 < 1.0:
                    fall = (1.0 - math.sqrt(d2)) ** power
                    a = fall * alpha
                    if a > 0.002:
                        if additive:
                            buf[row_i] = clamp255(buf[row_i] + r * a)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] + g * a)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] + b * a)
                        else:
                            ia = 1.0 - a
                            buf[row_i] = clamp255(buf[row_i] * ia + r * a)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + g * a)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + b * a)
                row_i += 3

    def fill_feathered_convex_quad(self, poly: list[tuple[float, float]],
                                   color: tuple[float, float, float],
                                   alpha: float = 1.0,
                                   feather: float = 36.0,
                                   additive: bool = False) -> None:
        """Fast analytical feathered convex quad — orders of magnitude faster than general polygon SDF."""
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        pad = int(math.ceil(feather)) + 2
        x0 = max(0, int(math.floor(min(xs))) - pad)
        x1 = min(self.w, int(math.ceil(max(xs))) + pad)
        y0 = max(0, int(math.floor(min(ys))) - pad)
        y1 = min(self.h, int(math.ceil(max(ys))) + pad)
        if x0 >= x1 or y0 >= y1:
            return
        edges = _edge_signed_dists(poly)
        inv_2f = 1.0 / (2.0 * max(1.0, feather))
        cr, cg, cb = color
        buf = self.buf
        stride = self.stride
        # Scanline clip using edge inequalities (x range per row!)
        for y in range(y0, y1):
            py = y + 0.5
            lx = x0
            rx = x1
            skip = False
            for ax, ay, nx, ny in edges:
                # We need (px - ax)*nx + (py - ay)*ny >= -feather
                rhs = -feather - (py - ay) * ny
                if abs(nx) < 1e-6:
                    if rhs > 0.0:
                        skip = True
                        break
                elif nx > 0.0:
                    bound = ax + rhs / nx
                    if bound > lx:
                        lx = bound
                else:
                    bound = ax + rhs / nx
                    if bound < rx:
                        rx = bound
            if skip:
                continue
            sx0 = max(x0, int(math.floor(lx)))
            sx1 = min(x1, int(math.ceil(rx)))
            if sx0 >= sx1:
                continue
            row_i = y * stride + sx0 * 3
            e0, e1, e2, e3 = edges
            for x in range(sx0, sx1):
                px = x + 0.5
                d = min(
                    (px - e0[0]) * e0[2] + (py - e0[1]) * e0[3],
                    (px - e1[0]) * e1[2] + (py - e1[1]) * e1[3],
                    (px - e2[0]) * e2[2] + (py - e2[1]) * e2[3],
                    (px - e3[0]) * e3[2] + (py - e3[1]) * e3[3],
                )
                if d <= -feather:
                    row_i += 3
                    continue
                if d >= feather:
                    a = alpha
                else:
                    u = (d + feather) * inv_2f
                    a = (u * u * (3.0 - 2.0 * u)) * alpha
                if additive:
                    buf[row_i] = clamp255(buf[row_i] + cr * a)
                    buf[row_i + 1] = clamp255(buf[row_i + 1] + cg * a)
                    buf[row_i + 2] = clamp255(buf[row_i + 2] + cb * a)
                else:
                    ia = 1.0 - a
                    buf[row_i] = clamp255(buf[row_i] * ia + cr * a)
                    buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + cg * a)
                    buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + cb * a)
                row_i += 3

    def fill_poly(self, poly: list[tuple[float, float]],
                  color: tuple[float, float, float],
                  alpha: float = 1.0,
                  additive: bool = False,
                  shader=None) -> None:
        """Crisp scanline polygon fill (supersampled 2048x2048 -> clean AA after 2x2 downscale)."""
        n = len(poly)
        if n < 3 or alpha <= 0.002:
            return
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0 = max(0, int(math.floor(min(xs))))
        x1 = min(self.w, int(math.ceil(max(xs))))
        y0 = max(0, int(math.floor(min(ys))))
        y1 = min(self.h, int(math.ceil(max(ys))))
        if x0 >= x1 or y0 >= y1:
            return

        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        use_fast = (shader is None and not additive)
        solid_bytes = bytes((clamp255(cr), clamp255(cg), clamp255(cb))) if use_fast and alpha >= 0.998 else b""
        ia = 1.0 - alpha
        ra, ga, ba = cr * alpha, cg * alpha, cb * alpha

        for y in range(y0, y1):
            py = y + 0.5
            ints: list[float] = []
            j = n - 1
            for i in range(n):
                xi, yi = poly[i]
                xj, yj = poly[j]
                if (yi <= py < yj) or (yj <= py < yi):
                    ints.append(xi + (py - yi) / (yj - yi) * (xj - xi))
                j = i
            if len(ints) < 2:
                continue
            if len(ints) > 2:
                ints.sort()
            elif ints[0] > ints[1]:
                ints[0], ints[1] = ints[1], ints[0]
            for k in range(0, len(ints) - 1, 2):
                sx0 = max(x0, int(math.floor(ints[k])))
                sx1 = min(x1, int(math.ceil(ints[k + 1])))
                if sx0 >= sx1:
                    continue
                row_i = y * stride + sx0 * 3
                if use_fast:
                    if solid_bytes:
                        w = sx1 - sx0
                        buf[row_i:row_i + w * 3] = solid_bytes * w
                    else:
                        for _ in range(sx0, sx1):
                            buf[row_i] = clamp255(buf[row_i] * ia + ra)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + ga)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + ba)
                            row_i += 3
                else:
                    for x in range(sx0, sx1):
                        r, g, b = shader(x + 0.5, py) if shader else (cr, cg, cb)
                        if additive:
                            buf[row_i] = clamp255(buf[row_i] + r * alpha)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] + g * alpha)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] + b * alpha)
                        elif alpha >= 0.998:
                            buf[row_i] = clamp255(r)
                            buf[row_i + 1] = clamp255(g)
                            buf[row_i + 2] = clamp255(b)
                        else:
                            buf[row_i] = clamp255(buf[row_i] * ia + r * alpha)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + g * alpha)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + b * alpha)
                        row_i += 3

    def fill_soft_poly(self, poly: list[tuple[float, float]],
                       color: tuple[float, float, float],
                       alpha: float = 1.0,
                       layers: int = 5,
                       spread: float = 14.0,
                       cx_offset: float = 0.0,
                       cy_offset: float = 0.0) -> None:
        """Fast multi-pass feathered shadow polygon using concentric scaled scanline passes."""
        if not poly or alpha <= 0.002:
            return
        n = len(poly)
        pcx = sum(p[0] for p in poly) / n + cx_offset
        pcy = sum(p[1] for p in poly) / n + cy_offset
        per_layer_a = 1.0 - (1.0 - alpha) ** (1.0 / max(1, layers))
        for k in range(layers):
            t = k / max(1, layers - 1) if layers > 1 else 0.0
            pad = lerp(spread, 0.0, t)
            scaled = []
            for px, py in poly:
                dx = px - pcx
                dy = py - pcy
                ln = max(1.0, math.hypot(dx, dy))
                scaled.append((px + dx / ln * pad, py + dy / ln * pad))
            self.fill_poly(scaled, color, alpha=per_layer_a * lerp(0.55, 1.35, t))

    def draw_capsule(self, ax: float, ay: float, bx: float, by: float,
                     r0: float, r1: float,
                     color: tuple[float, float, float],
                     alpha: float = 1.0,
                     feather: float = 1.2) -> None:
        rmax = max(r0, r1) + feather + 2.0
        x0 = max(0, int(min(ax, bx) - rmax))
        x1 = min(self.w, int(max(ax, bx) + rmax) + 1)
        y0 = max(0, int(min(ay, by) - rmax))
        y1 = min(self.h, int(max(ay, by) + rmax) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        dx = bx - ax
        dy = by - ay
        denom = dx * dx + dy * dy
        inv_denom = 1.0 / denom if denom > 1e-8 else 0.0
        cr, cg, cb = color
        buf = self.buf
        stride = self.stride
        dr = r1 - r0
        for y in range(y0, y1):
            py = y + 0.5
            row_i = y * stride + x0 * 3
            for x in range(x0, x1):
                px = x + 0.5
                t = ((px - ax) * dx + (py - ay) * dy) * inv_denom
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                rad = r0 + dr * t
                ex = px - (ax + dx * t)
                ey = py - (ay + dy * t)
                lim = rad + feather
                d2 = ex * ex + ey * ey
                if d2 < lim * lim:
                    d = math.sqrt(d2)
                    cov = 1.0 if d <= rad - feather else smoothstep(lim, rad - feather, d)
                    a = cov * alpha
                    if a > 0.002:
                        if a >= 0.998:
                            buf[row_i] = clamp255(cr)
                            buf[row_i + 1] = clamp255(cg)
                            buf[row_i + 2] = clamp255(cb)
                        else:
                            ia = 1.0 - a
                            buf[row_i] = clamp255(buf[row_i] * ia + cr * a)
                            buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + cg * a)
                            buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + cb * a)
                row_i += 3

    def draw_polyline(self, pts: list[tuple[float, float]],
                      r0: float, r1: float,
                      color: tuple[float, float, float],
                      alpha: float = 1.0,
                      feather: float = 1.1) -> None:
        n = len(pts) - 1
        if n < 1:
            return
        for i in range(n):
            ra = lerp(r0, r1, i / n)
            rb = lerp(r0, r1, (i + 1) / n)
            self.draw_capsule(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                              ra, rb, color, alpha=alpha, feather=feather)

    def draw_bezier(self, p0, p1, p2, p3, r0: float, r1: float,
                    color: tuple[float, float, float],
                    alpha: float = 1.0, steps: int = 16, feather: float = 1.1) -> None:
        pts = [cubic_bezier(p0, p1, p2, p3, i / steps) for i in range(steps + 1)]
        self.draw_polyline(pts, r0, r1, color, alpha=alpha, feather=feather)


# ---------------------------------------------------------------------------
# Scene geometry & layers
# ---------------------------------------------------------------------------

def draw_background_and_room(cv: Canvas) -> None:
    W, H = cv.w, cv.h
    horizon_y = int(H * 0.340)   # Low western camera! Rug fills lower ~66%

    # 1. Warm muted cream wall (dimmer on left so rivals POP, warm window wash upper right)
    buf = cv.buf
    stride = cv.stride
    # Precompute small smooth x-curve so per-pixel math stays brisk
    x_sun = [smoothstep(0.20, 0.96, x / W) for x in range(W)]
    for y in range(horizon_y):
        vy = y / horizon_y
        vy_term = lerp(10.0, -14.0, vy)
        vy_atten = 1.0 - 0.36 * vy
        row_i = y * stride
        for x in range(W):
            sun = x_sun[x] * vy_atten
            # Gentle plaster texture (sampled smoothly every few pixels via trig mix)
            plaster = math.sin(x * 0.017 + y * 0.008) * math.cos(x * 0.009 - y * 0.019) * 3.5
            buf[row_i] = clamp255(lerp(76.0, 166.0, sun) + vy_term + plaster)
            buf[row_i + 1] = clamp255(lerp(60.0, 134.0, sun) + vy_term + plaster * 0.85)
            buf[row_i + 2] = clamp255(lerp(50.0, 96.0, sun) + vy_term * 0.9 + plaster * 0.7)
            row_i += 3

    # Subtle slanted sunlit window patch on upper-right wall
    wall_sun_poly = [
        (W * 0.56, -10),
        (W * 0.98, -10),
        (W * 0.86, horizon_y + 10),
        (W * 0.36, horizon_y + 10),
    ]
    cv.fill_feathered_convex_quad(wall_sun_poly, (255, 222, 160), alpha=0.20, feather=44.0, additive=True)

    # Window pane mullion bar softly separating two panes
    mullion_shadow = [
        (W * 0.74, -10),
        (W * 0.77, -10),
        (W * 0.61, horizon_y + 10),
        (W * 0.58, horizon_y + 10),
    ]
    cv.fill_feathered_convex_quad(mullion_shadow, (62, 46, 38), alpha=0.24, feather=16.0)

    # Clean baseboard molding
    bb_top = horizon_y - int(H * 0.044)
    cv.fill_vgrad_rect(0, bb_top, W, bb_top + 10, (98, 76, 60), (66, 50, 40))
    cv.fill_vgrad_rect(0, bb_top + 10, W, horizon_y, (60, 45, 36), (34, 24, 20))
    cv.fill_vgrad_rect(int(W * 0.44), bb_top, W, horizon_y, (198, 160, 110), (124, 94, 68), alpha=0.18)

    # 2. Dark simple sofa silhouette on left-center background (quiet & grounded)
    sofa_dark = (34, 26, 25)
    sofa_mid = (48, 37, 36)
    sofa_rim = (118, 92, 74)

    # Soft wall AO behind sofa
    cv.fill_radial_glow(W * 0.25, horizon_y - 14, W * 0.34, H * 0.14, (16, 12, 12), alpha=0.48, power=1.6)

    # Sofa legs
    for lx in (W * 0.04, W * 0.48):
        cv.fill_poly([(lx, horizon_y - 36), (lx + 24, horizon_y - 36),
                      (lx + 19, horizon_y + 8), (lx + 4, horizon_y + 8)], (24, 18, 15))

    # Smooth sofa backrest contour
    back_ctrl = [
        (-30, H * 0.165),
        (W * 0.05, H * 0.140),
        (W * 0.22, H * 0.136),
        (W * 0.40, H * 0.140),
        (W * 0.495, H * 0.156),
        (W * 0.515, H * 0.240),
        (W * 0.515, H * 0.295),
        (-30, H * 0.295),
    ]
    back_poly = catmull_rom_closed(back_ctrl, samples_per_seg=6)
    cv.fill_poly(back_poly, sofa_dark)

    # Sofa cushions (softly modeled, understated)
    cv.fill_ellipse(W * 0.115, H * 0.214, W * 0.115, H * 0.066, sofa_mid, alpha=0.84, feather=12.0)
    cv.fill_ellipse(W * 0.335, H * 0.212, W * 0.125, H * 0.068, sofa_mid, alpha=0.88, feather=12.0)
    cv.draw_capsule(W * 0.228, H * 0.146, W * 0.228, H * 0.275, 4.0, 4.5, (22, 16, 16), alpha=0.72, feather=4.0)

    # Warm rim light tightly hugging the right upper shoulder of the backrest (zero floating arc!)
    cv.draw_bezier(
        (W * 0.34, H * 0.142),
        (W * 0.42, H * 0.144),
        (W * 0.478, H * 0.152),
        (W * 0.502, H * 0.192),
        4.0, 2.5, sofa_rim, alpha=0.40, feather=3.5
    )

    # Sofa seat & right armrest
    cv.fill_poly([
        (-20, H * 0.270),
        (W * 0.520, H * 0.270),
        (W * 0.548, H * 0.338),
        (-20, H * 0.342),
    ], (30, 23, 22))
    arm_ctrl = [
        (W * 0.484, H * 0.214),
        (W * 0.538, H * 0.212),
        (W * 0.556, H * 0.236),
        (W * 0.550, H * 0.340),
        (W * 0.480, H * 0.340),
    ]
    cv.fill_poly(catmull_rom_closed(arm_ctrl, samples_per_seg=5), (42, 32, 30))
    cv.draw_capsule(W * 0.496, H * 0.215, W * 0.540, H * 0.220, 3.5, 2.8, sofa_rim, alpha=0.35, feather=3.0)

    # Subtle window frame edge off far top-right
    win_frame = [
        (W * 0.905, -10),
        (W + 10, -10),
        (W + 10, H * 0.255),
        (W * 0.918, H * 0.235),
    ]
    cv.fill_feathered_convex_quad(win_frame, (192, 156, 114), alpha=0.24, feather=6.0)
    cv.draw_capsule(W * 0.915, 0, W * 0.924, H * 0.225, 4.5, 4.5, (255, 232, 182), alpha=0.52, feather=3.5)


def draw_floor_and_rug(cv: Canvas) -> dict:
    """
    Hardwood floor planks + perspective western-kilim living room rug.
    Stage 2 refinement: toasted warm linen-cream field (never blows out behind
    the cream sock & tumbleweed!), properly centered border beads (zero clipped
    half-triangles!), and slightly fuller organic knotted fringe.
    """
    W, H = cv.w, cv.h
    y_top = int(H * 0.338)
    rug_top_y = H * 0.378
    rug_bot_y = H * 0.922
    cx = W * 0.50

    vp_y = H * 0.045
    rug_w_top = W * 0.338
    rug_w_bot = W * 0.474
    z0 = rug_top_y - vp_y
    z1 = rug_bot_y - vp_y
    inv_span = (1.0 / z0) - (1.0 / z1)

    buf = cv.buf
    stride = cv.stride

    # Richer, warmer tones so rivals & tumbleweed leap off the rug immediately
    floor_dark = (48, 29, 18)
    floor_light = (118, 76, 46)
    cream_base = (196, 168, 128)   # Toasted linen-cream: warm contrast against bright cream sock!
    cream_hi = (224, 194, 148)
    red_deep = (116, 26, 28)
    red_bright = (148, 40, 36)
    ochre_gold = (176, 128, 66)
    charcoal_ink = (42, 30, 26)

    for y in range(y_top, H):
        py = y + 0.5
        vy_room = (py - y_top) / (H - y_top)
        row_i = y * stride

        z = max(8.0, py - vp_y)
        v_raw = ((1.0 / z0) - (1.0 / z)) / inv_span
        in_rug_y = (py >= rug_top_y) and (py <= rug_bot_y)
        half_w = lerp(rug_w_top, rug_w_bot, v_raw)
        inv_2hw = 1.0 / max(1.0, 2.0 * half_w)
        rug_left = cx - half_w
        far_ao = lerp(0.54, 1.0, smoothstep(0.0, 0.24, v_raw)) if in_rug_y else lerp(0.52, 1.0, smoothstep(0.0, 0.16, vy_room))
        plank_scale = 1.0 / max(18.0, z * 0.16)
        plank_v = v_raw * 7.5
        sin_v_weave = math.sin(v_raw * 240.0) * 0.25 + 0.25

        # Slight edge border metrics in v
        dv = min(v_raw, 1.0 - v_raw)
        v_outer_trim = dv < 0.020
        v_red_band = dv < 0.114
        v_bead_zone = 0.044 < dv < 0.088
        v_cream_pin = dv < 0.132
        v_red_pin = dv < 0.152
        v_ochre_pin = dv < 0.164
        fv = (v_raw - 0.164) / (1.0 - 0.328)
        gv = (fv * 3.0) % 1.0 - 0.5
        agv = abs(gv)

        for x in range(W):
            px = x + 0.5
            ux = px / W

            # Dramatic high-noon sunlit pool angled from upper right across the duel corridor
            beam_dist = (ux - 0.56) * 0.85 + (vy_room - 0.44) * 0.52
            sun_floor = smoothstep(0.56, -0.14, abs(beam_dist - 0.14)) * smoothstep(-0.10, 0.52, ux)
            sun_floor = clamp(sun_floor * 1.08 + smoothstep(0.34, 0.96, ux) * (1.0 - 0.48 * vy_room) * 0.40)

            dx_rug = abs(px - cx) - half_w
            if in_rug_y and dx_rug <= 0.0:
                u = (px - rug_left) * inv_2hw
                du = min(u, 1.0 - u)

                # Woven fiber grain
                weave = (math.sin(u * 400.0) * 0.25 + 0.25) + sin_v_weave
                grain_n = math.sin(u * 130.0 + v_raw * 67.0) * 0.04 + (hash2d(int(u * 180), int(v_raw * 120)) - 0.5) * 0.06

                # Clean symmetric borders with properly centered diamond beads (no clipped half-triangles!)
                if du < 0.014 or v_outer_trim:
                    col = charcoal_ink
                elif du < 0.082 or v_red_band:
                    col = red_deep
                    # Top/bottom horizontal border beads (only in clear interior away from corners!)
                    if v_bead_zone and 0.095 < u < 0.905:
                        bu = ((u - 0.095) / 0.810 * 14.0) % 1.0 - 0.5
                        bv = (dv - 0.066) / 0.022
                        bm = abs(bu) + abs(bv) * 0.52
                        if bm < 0.26:
                            col = ochre_gold
                        elif bm < 0.36:
                            col = cream_base
                    # Left/right vertical border beads (only strictly between corner blocks!)
                    elif (0.030 < du < 0.066) and 0.125 < v_raw < 0.875:
                        bu = (du - 0.048) / 0.018
                        bv = ((v_raw - 0.125) / 0.750 * 10.0) % 1.0 - 0.5
                        bm = abs(bu) * 0.56 + abs(bv)
                        if bm < 0.28:
                            col = ochre_gold
                        elif bm < 0.38:
                            col = cream_base
                    # Crisp gold square corner rosettes
                    elif (0.028 < du < 0.068) and (0.040 < dv < 0.092):
                        col = ochre_gold
                        if (0.038 < du < 0.058) and (0.054 < dv < 0.078):
                            col = red_bright
                elif du < 0.096 or v_cream_pin:
                    col = cream_base
                elif du < 0.110 or v_red_pin:
                    col = red_bright
                elif du < 0.119 or v_ochre_pin:
                    col = ochre_gold
                else:
                    # Subtle softened western kilim diamond trellis inside toasted cream field
                    fu = (u - 0.119) / (1.0 - 0.238)
                    gu = (fu * 5.0) % 1.0 - 0.5
                    md = abs(gu) + agv
                    if 0.375 < md < 0.43:
                        col = (134, 48, 44)  # slightly softened so rivals stay #1 focal!
                    elif 0.16 < md < 0.21:
                        col = ochre_gold
                    elif md < 0.09:
                        col = (158, 56, 48)
                    elif abs(abs(gu) - 0.5) < 0.032 and abs(agv - 0.5) < 0.032:
                        col = (66, 48, 40)
                    else:
                        col = cream_base

                tex_mod = 0.90 + 0.10 * weave + grain_n
                lit = lerp(0.56, 1.08, sun_floor) * far_ao * tex_mod
                rr = col[0] * lit + sun_floor * 12.0
                rg = col[1] * lit + sun_floor * 6.0
                rb = col[2] * lit - sun_floor * 3.0

                if sun_floor > 0.45:
                    lift = (sun_floor - 0.45) * 0.14
                    rr = lerp(rr, cream_hi[0], lift)
                    rg = lerp(rg, cream_hi[1], lift)
                    rb = lerp(rb, cream_hi[2], lift)

                buf[row_i] = clamp255(rr)
                buf[row_i + 1] = clamp255(rg)
                buf[row_i + 2] = clamp255(rb)
            else:
                # Hardwood floor planks around rug edges
                plank_u = (px - cx) * plank_scale
                p_idx = math.floor(plank_u)
                p_frac = plank_u - p_idx
                seam = (p_frac < 0.032) or (p_frac > 0.968)
                cross_v = (plank_v + (p_idx * 0.37) % 1.0) % 1.0
                cross_seam = abs(cross_v) < 0.018
                plank_tone = 0.85 + 0.28 * hash2d(int(p_idx) + 11, int(math.floor(plank_v + p_idx * 0.37)) + 5)
                grain = math.sin(plank_u * 42.0 + math.sin(plank_v * 6.0)) * 0.07
                floor_lit = lerp_rgb(floor_dark, floor_light, clamp(0.24 + 0.62 * sun_floor))
                fr = floor_lit[0] * (plank_tone + grain)
                fg = floor_lit[1] * (plank_tone + grain)
                fb = floor_lit[2] * (plank_tone + grain)
                if seam or cross_seam:
                    fr *= 0.42
                    fg *= 0.38
                    fb *= 0.35

                sh = far_ao
                if in_rug_y and 0.0 < dx_rug < 24.0:
                    sh *= lerp(0.46, 1.0, dx_rug / 24.0)
                elif py > rug_bot_y and py < rug_bot_y + 28.0 and dx_rug < 28.0:
                    sh *= lerp(0.42, 1.0, (py - rug_bot_y) / 28.0)
                buf[row_i] = clamp255(fr * sh)
                buf[row_i + 1] = clamp255(fg * sh)
                buf[row_i + 2] = clamp255(fb * sh)
            row_i += 3

    # 3. Rug fringe with knotted woven edge & natural organic grouping
    rng = random.Random(SEED + 101)
    num_tassels = 58
    for i in range(num_tassels):
        u = (i + 0.5) / num_tassels
        x_base = cx - rug_w_bot + u * 2.0 * rug_w_bot
        fan = (u - 0.5) * 32.0
        length = rng.uniform(50.0, 74.0)
        sway = rng.uniform(-11.0, 11.0) + fan
        thick = rng.uniform(5.2, 6.8)
        ux = x_base / W
        sun = clamp(smoothstep(0.18, 0.85, ux))
        shade = rng.uniform(0.86, 1.08) * lerp(0.58, 1.02, sun)
        col_main = (clamp(204 * shade, 0, 255), clamp(178 * shade, 0, 255), clamp(136 * shade, 0, 255))
        col_hi = (clamp(236 * shade, 0, 255), clamp(210 * shade, 0, 255), clamp(164 * shade, 0, 255))
        # Drop shadow under tassel
        cv.draw_capsule(x_base + 3, rug_bot_y + 5, x_base + sway + 6, rug_bot_y + length + 4,
                        thick * 0.92, thick * 0.65, (22, 14, 10), alpha=0.46, feather=2.4)
        # Small woven knot at base
        cv.fill_ellipse(x_base, rug_bot_y + 3, thick * 1.15, 7.0,
                        (clamp(168 * shade, 0, 255), clamp(144 * shade, 0, 255), clamp(106 * shade, 0, 255)),
                        alpha=0.95, feather=1.0)
        # Slightly curved organic tassel body
        cv.draw_bezier(
            (x_base, rug_bot_y),
            (x_base + sway * 0.35 + rng.uniform(-4, 4), rug_bot_y + length * 0.38),
            (x_base + sway * 0.68 + rng.uniform(-5, 5), rug_bot_y + length * 0.72),
            (x_base + sway, rug_bot_y + length),
            thick, thick * 0.68, col_main, alpha=0.98, steps=7, feather=1.0
        )
        cv.draw_capsule(x_base + 1.5, rug_bot_y + 2, x_base + sway * 0.8 + 1.5, rug_bot_y + length * 0.82,
                        thick * 0.30, thick * 0.20, col_hi, alpha=0.52, feather=0.9)

    return {
        "rug_top_y": rug_top_y,
        "rug_bot_y": rug_bot_y,
        "rug_w_top": rug_w_top,
        "rug_w_bot": rug_w_bot,
    }


def draw_duel_shadows(cv: Canvas, vac_cx: float, vac_base_y: float,
                      sock_cx: float, sock_base_y: float,
                      tb_cx: float, tb_base_y: float) -> None:
    """
    STAGE 2 UPGRADE: Bold, crisp, tense western shadows stretching straight toward
    each other along the duel line — vacuum + cowboy-hat brim shadow from the left,
    stubborn upright sock + bandana tail shadow from the right — almost kissing right
    underneath the rolling dust-bunny tumbleweed!
    """
    # LEFT: Bold elongated vacuum + cowboy hat shadow reaching tightly toward tumbleweed!
    vac_sh_ctrl = [
        (vac_cx - 320, vac_base_y - 26),
        (vac_cx + 120, vac_base_y - 54),
        (tb_cx - 108, tb_base_y - 16),
        (tb_cx - 56, tb_base_y + 20),     # Hat-brim shadow tip reaching toward rival!
        (tb_cx - 72, tb_base_y + 52),
        (vac_cx + 185, vac_base_y + 92),
        (vac_cx - 265, vac_base_y + 72),
    ]
    cv.fill_soft_poly(catmull_rom_closed(vac_sh_ctrl, 5), (28, 16, 14), alpha=0.52, layers=6, spread=18.0)

    # Dark heavy grounded AO directly beneath vacuum body
    cv.fill_ellipse(vac_cx - 16, vac_base_y + 20, 345, 96, (18, 12, 10), alpha=0.66, feather=22.0)
    cv.fill_ellipse(vac_cx + 10, vac_base_y + 10, 280, 62, (14, 9, 8), alpha=0.54, feather=14.0)

    # RIGHT: Crisp long stubborn-sock shadow silhouette stretching dramatically LEFT toward vacuum!
    # Clearly reads as a slanted sock leg + tiny bandana tail tip almost touching vacuum shadow!
    sock_sh_poly = [
        (sock_cx + 76, sock_base_y + 12),
        (sock_cx - 12, sock_base_y - 18),
        (tb_cx + 118, tb_base_y - 10),    # Top cuff shadow angle
        (tb_cx - 14, tb_base_y + 14),     # Nearly kissing tip!
        (tb_cx - 24, tb_base_y + 38),
        (tb_cx + 76, tb_base_y + 52),
        (sock_cx + 38, sock_base_y + 40),
    ]
    cv.fill_soft_poly(sock_sh_poly, (26, 14, 12), alpha=0.58, layers=6, spread=14.0)

    # Dark grounded contact shadow under sock heel & planted sole
    cv.fill_ellipse(sock_cx + 4, sock_base_y + 12, 126, 32, (16, 10, 9), alpha=0.68, feather=14.0)
    cv.fill_ellipse(sock_cx - 58, sock_base_y + 10, 88, 22, (14, 9, 8), alpha=0.56, feather=10.0)

    # Dust-bunny tumbleweed grounded shadow bridging the electric gap between the rivals!
    cv.fill_ellipse(tb_cx - 18, tb_base_y + 32, 92, 24, (22, 12, 10), alpha=0.54, feather=14.0)


def draw_dust_puff(cv: Canvas, cx: float, cy: float, radius: float,
                   rng: random.Random, count: int = 8,
                   alpha_scale: float = 1.0) -> None:
    """Soft volumetric dust puff cluster with warm sunlit upper-right rim and umber base."""
    for _ in range(count):
        ang = rng.uniform(0.0, math.tau)
        dist = rng.uniform(0.0, radius * 0.72)
        px = cx + math.cos(ang) * dist * 1.4
        py = cy + math.sin(ang) * dist * 0.62
        rr = radius * rng.uniform(0.32, 0.64)
        cv.fill_radial_glow(px - rr * 0.14, py + rr * 0.14, rr * 1.18, rr * 0.88,
                            (112, 86, 66), alpha=0.38 * alpha_scale, power=1.7)
        cv.fill_radial_glow(px + rr * 0.16, py - rr * 0.14, rr, rr * 0.78,
                            (236, 212, 174), alpha=0.42 * alpha_scale, power=1.6)


def draw_robot_vacuum(cv: Canvas, cx: float, cy: float) -> dict:
    """
    LEFT rival: BIG round robot vacuum seen three-quarter front (~41% frame width).
    Stage 2 improvements:
    - Amber squinting eye moved cleanly INSIDE the dark recessed bumper visor slot!
    - Cowboy hat dropped lower & rounded with stronger brim shadow over the brow!
    - Side brush repositioned as a poised, arched gunslinger hand hovering near the holster!
    """
    rx = 414.0
    ry = 154.0
    body_h = 158.0
    lean_angle = 0.068  # Aggressive slight lean forward toward the sock!

    top_cy = cy - body_h * 0.56
    bot_cy = cy + body_h * 0.44

    # 1. Rear rubber wheels slightly visible under chassis for grounded heft
    cv.fill_ellipse(cx - 220, bot_cy + 16, 62, 30, (20, 20, 22), alpha=0.96, angle=0.14, feather=2.0)
    cv.fill_ellipse(cx + 158, bot_cy + 24, 66, 28, (18, 18, 20), alpha=0.96, angle=0.06, feather=2.0)

    # 2. Glossy cylindrical side wall & dark recessed front bumper
    x0 = max(0, int(cx - rx - 20))
    x1 = min(cv.w, int(cx + rx + 20))
    y0 = max(0, int(top_cy - ry - 20))
    y1 = min(cv.h, int(bot_cy + ry + 38))
    buf = cv.buf
    stride = cv.stride
    ca_l = math.cos(-lean_angle)
    sa_l = math.sin(-lean_angle)

    for y in range(y0, y1):
        py = y + 0.5
        row_i = y * stride + x0 * 3
        for x in range(x0, x1):
            px = x + 0.5
            dx = px - cx
            dy = py - cy
            lx = dx * ca_l - dy * sa_l
            ly = dx * sa_l + dy * ca_l
            u = lx / rx
            if abs(u) > 1.01:
                row_i += 3
                continue
            curve_y = ry * math.sqrt(max(0.0, 1.0 - u * u))
            y_curve_bot = body_h * 0.44 + curve_y
            y_curve_top = -body_h * 0.56 + curve_y

            if y_curve_top - 4.0 <= ly <= y_curve_bot + 2.0:
                edge_a = smoothstep(y_curve_bot + 2.0, y_curve_bot - 2.0, ly)
                nx = clamp(u, -1.0, 1.0)
                nz = math.sqrt(max(0.0, 1.0 - nx * nx))
                v_wall = clamp((ly - y_curve_top) / max(1.0, y_curve_bot - y_curve_top))

                ndotl = clamp(nx * 0.70 + nz * 0.50 + (1.0 - v_wall) * 0.25)
                rim = smoothstep(0.32, 0.94, nx) * (1.0 - 0.48 * v_wall)
                spec = math.exp(-((nx - 0.46) / 0.13) ** 2) * (0.35 + 0.65 * (1.0 - v_wall))
                spec2 = math.exp(-((nx + 0.60) / 0.18) ** 2) * 0.20

                if v_wall < 0.24:
                    col = lerp_rgb((18.0, 96.0, 106.0), (74.0, 198.0, 198.0), ndotl * 0.85)
                    r = col[0] + spec * 112.0 + rim * 44.0 + spec2 * 38.0
                    g = col[1] + spec * 144.0 + rim * 68.0 + spec2 * 56.0
                    b = col[2] + spec * 144.0 + rim * 66.0 + spec2 * 60.0
                elif v_wall < 0.30:
                    seam_t = smoothstep(0.24, 0.27, v_wall) * smoothstep(0.30, 0.27, v_wall)
                    r = lerp(20.0, 5.0, seam_t)
                    g = lerp(28.0, 7.0, seam_t)
                    b = lerp(30.0, 9.0, seam_t)
                else:
                    bumper_t = (v_wall - 0.30) / 0.70
                    rug_bounce = smoothstep(0.55, 1.0, bumper_t) * (0.35 + 0.65 * ndotl)
                    col = lerp_rgb((18.0, 22.0, 26.0), (64.0, 76.0, 82.0), ndotl * 0.78)
                    r = col[0] + spec * 82.0 + rug_bounce * 56.0 + rim * 34.0
                    g = col[1] + spec * 96.0 + rug_bounce * 44.0 + rim * 42.0
                    b = col[2] + spec * 102.0 + rug_bounce * 28.0 + rim * 42.0

                    # Wide glossy dark sensor visor wrapping the front-right bumper!
                    if 0.10 < bumper_t < 0.68 and -0.18 < nx < 0.92:
                        vs = smoothstep(0.10, 0.18, bumper_t) * smoothstep(0.68, 0.60, bumper_t)
                        vs *= smoothstep(-0.18, -0.02, nx) * smoothstep(0.92, 0.80, nx)
                        r = lerp(r, 9.0, vs * 0.88)
                        g = lerp(g, 11.0, vs * 0.88)
                        b = lerp(b, 15.0, vs * 0.88)
                        glint = math.exp(-((bumper_t - 0.20) / 0.04) ** 2) * smoothstep(0.12, 0.82, nx)
                        r += glint * 62.0
                        g += glint * 76.0
                        b += glint * 76.0

                    if bumper_t > 0.86:
                        rt = smoothstep(0.86, 0.96, bumper_t)
                        r = lerp(r, 18.0, rt * 0.68)
                        g = lerp(g, 16.0, rt * 0.68)
                        b = lerp(b, 16.0, rt * 0.68)

                edge_ao = lerp(0.54, 1.0, smoothstep(0.98, 0.62, abs(nx)))
                r *= edge_ao
                g *= edge_ao
                b *= edge_ao

                if edge_a >= 0.998:
                    buf[row_i] = clamp255(r)
                    buf[row_i + 1] = clamp255(g)
                    buf[row_i + 2] = clamp255(b)
                else:
                    ia = 1.0 - edge_a
                    buf[row_i] = clamp255(buf[row_i] * ia + r * edge_a)
                    buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + g * edge_a)
                    buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + b * edge_a)
            row_i += 3

    # 3. Glossy beveled teal top plate with lighter satin inner deck
    for y in range(max(0, int(top_cy - ry - 26)), min(cv.h, int(top_cy + ry + 26))):
        py = y + 0.5
        row_i = y * stride + x0 * 3
        for x in range(x0, x1):
            px = x + 0.5
            dx = px - cx
            dy = py - cy
            lx = dx * ca_l - dy * sa_l
            ly = (dx * sa_l + dy * ca_l) + body_h * 0.56
            ex = lx / rx
            ey = ly / ry
            d2 = ex * ex + ey * ey
            if d2 < 1.03:
                d = math.sqrt(d2)
                cov = smoothstep(1.015, 0.985, d)
                is_inner = smoothstep(0.90, 0.85, d)
                light = clamp(0.45 + ex * 0.45 - ey * 0.26)
                outer_col = lerp_rgb((18.0, 82.0, 92.0), (84.0, 204.0, 204.0), light)
                inner_col = lerp_rgb((56.0, 158.0, 162.0), (156.0, 226.0, 218.0), light * 0.88)
                r, g, b = lerp_rgb(outer_col, inner_col, is_inner)

                seam = math.exp(-((d - 0.88) / 0.015) ** 2)
                r = lerp(r, 14.0, seam * 0.75)
                g = lerp(g, 38.0, seam * 0.75)
                b = lerp(b, 42.0, seam * 0.75)

                sheen = math.exp(-((ex * 0.72 - ey * 0.65 - 0.34) / 0.20) ** 2) * is_inner
                r += sheen * 52.0
                g += sheen * 60.0
                b += sheen * 46.0

                # Deep cast shadow from low-pulled cowboy hat across deck
                hdx = (ex + 0.08) / 0.64
                hdy = (ey + 0.04) / 0.56
                hsh = math.exp(-(hdx * hdx + hdy * hdy) * 1.38) * 0.58
                r *= (1.0 - hsh)
                g *= (1.0 - hsh)
                b *= (1.0 - hsh)

                if 0.91 < d < 0.97 and ex > -0.3 and ey > 0.25:
                    rim_hi = smoothstep(-0.3, 0.7, ex) * 0.58
                    r += rim_hi * 78.0
                    g += rim_hi * 104.0
                    b += rim_hi * 94.0

                if cov >= 0.998:
                    buf[row_i] = clamp255(r)
                    buf[row_i + 1] = clamp255(g)
                    buf[row_i + 2] = clamp255(b)
                else:
                    ia = 1.0 - cov
                    buf[row_i] = clamp255(buf[row_i] * ia + r * cov)
                    buf[row_i + 1] = clamp255(buf[row_i + 1] * ia + g * cov)
                    buf[row_i + 2] = clamp255(buf[row_i + 2] * ia + b * cov)
            row_i += 3

    # Subtle non-text geometric power button on deck
    btn_x, btn_y = rot_pt(cx + 150, top_cy + 58, cx, cy, lean_angle)
    cv.fill_ellipse(btn_x, btn_y, 26, 13, (22, 42, 46), alpha=0.86, angle=lean_angle, feather=1.5)
    cv.fill_ellipse(btn_x, btn_y - 2, 20, 9.5, (50, 122, 126), alpha=0.90, angle=lean_angle, feather=1.5)
    cv.fill_ellipse(btn_x, btn_y - 2, 8, 4, (242, 224, 170), alpha=0.65, angle=lean_angle, feather=1.5)

    # 4. STAGE 2 FIX: Glowing AMBER sensor eye set cleanly INSIDE the dark recessed bumper visor!
    eye_local_x = 242.0
    u_eye = eye_local_x / rx
    y_eye_curve = ry * math.sqrt(max(0.0, 1.0 - u_eye * u_eye))
    y_eye_local = lerp(-body_h * 0.56 + y_eye_curve, body_h * 0.44 + y_eye_curve, 0.56)
    eye_x, eye_y = rot_pt(cx + eye_local_x, cy + y_eye_local, cx, cy, lean_angle)

    cv.fill_radial_glow(eye_x, eye_y, 155, 86, (255, 118, 16), alpha=0.42, power=2.0, additive=True)
    cv.fill_radial_glow(eye_x, eye_y, 76, 44, (255, 184, 52), alpha=0.68, power=1.7, additive=True)
    cv.fill_ellipse(eye_x, eye_y, 48, 30, (8, 10, 14), alpha=0.98, angle=lean_angle - 0.14, feather=2.0)
    cv.fill_ellipse(eye_x + 4, eye_y + 1, 36, 22, (238, 108, 14), alpha=0.98, angle=lean_angle - 0.14, feather=1.8)
    cv.fill_ellipse(eye_x + 8, eye_y, 24, 13, (255, 206, 78), alpha=0.98, angle=lean_angle - 0.14, feather=1.6)
    cv.fill_ellipse(eye_x + 12, eye_y - 2, 11, 6.5, (255, 248, 212), alpha=0.96, angle=lean_angle - 0.14, feather=1.2)
    # Sharper angry western squint brow angled right at the sock!
    eyelid_poly = [
        (eye_x - 52, eye_y - 34),
        (eye_x + 54, eye_y - 12),
        (eye_x + 50, eye_y + 1),
        (eye_x - 46, eye_y - 16),
    ]
    cv.fill_poly(eyelid_poly, (9, 12, 16), alpha=0.96)

    # Secondary tiny amber rangefinder reflection on front visor
    gl_x, gl_y = rot_pt(cx + 88, cy + y_eye_local + 18, cx, cy, lean_angle)
    cv.fill_ellipse(gl_x, gl_y, 16, 8, (255, 138, 36), alpha=0.68, feather=2.2, additive=True)

    # 5. Raised LiDAR turret bump directly underneath low-tilted cowboy hat
    tur_cx, tur_cy = rot_pt(cx - 24, top_cy - 10, cx, cy, lean_angle)
    tur_rx, tur_ry = 144.0, 58.0
    tur_h = 64.0
    cv.fill_ellipse(tur_cx, tur_cy + 14, tur_rx + 22, tur_ry + 14, (14, 34, 38), alpha=0.58, feather=10.0)
    tx0 = max(0, int(tur_cx - tur_rx - 8))
    tx1 = min(cv.w, int(tur_cx + tur_rx + 8))
    ty0 = max(0, int(tur_cy - tur_h - tur_ry - 8))
    ty1 = min(cv.h, int(tur_cy + tur_ry + 12))
    for y in range(ty0, ty1):
        py = y + 0.5
        row_i = y * stride + tx0 * 3
        for x in range(tx0, tx1):
            px = x + 0.5
            u = (px - tur_cx) / tur_rx
            if abs(u) > 1.0:
                row_i += 3
                continue
            curve = tur_ry * math.sqrt(1.0 - u * u)
            y_bot = tur_cy + curve
            y_top = tur_cy - tur_h + curve
            if y_top <= py <= y_bot:
                nx = clamp(u, -1.0, 1.0)
                vt = clamp((py - y_top) / max(1.0, y_bot - y_top))
                nd = clamp(nx * 0.72 + 0.45)
                col = lerp_rgb((20.0, 26.0, 30.0), (76.0, 92.0, 96.0), nd)
                if 0.30 < vt < 0.70:
                    col = lerp_rgb((8.0, 10.0, 14.0), (22.0, 26.0, 30.0), nd * 0.6)
                    if nx > 0.06:
                        glow = smoothstep(0.06, 0.76, nx) * math.exp(-((vt - 0.50) / 0.14) ** 2)
                        col = (col[0] + glow * 238.0, col[1] + glow * 132.0, col[2] + glow * 28.0)
                buf[row_i] = clamp255(col[0])
                buf[row_i + 1] = clamp255(col[1])
                buf[row_i + 2] = clamp255(col[2])
            row_i += 3

    cv.fill_ellipse(tur_cx, tur_cy - tur_h, tur_rx, tur_ry, (38, 112, 116), alpha=1.0, angle=lean_angle, feather=2.0)

    # 6. STAGE 2 UPGRADE: ONE SIDE BRUSH poised low like a gunslinger's tense twitching hand!
    # Positioned clearly below the amber visor eye so the menacing glare stays 100% unobstructed,
    # hovering inches off the rug beside the holster edge.
    hub_x, hub_y = rot_pt(cx + 292, bot_cy + 114, cx, cy, lean_angle)
    cv.fill_ellipse(hub_x + 42, hub_y + 26, 148, 30, (16, 10, 8), alpha=0.50, feather=12.0)

    brush_arms = [
        # Upper tense reaching "index finger" bristle arm pointing low toward sock
        ((hub_x + 48, hub_y - 24), (hub_x + 126, hub_y - 28), (hub_x + 194, hub_y + 4)),
        # Middle curled poised arm hovering just above rug
        ((hub_x + 52, hub_y + 12), (hub_x + 114, hub_y + 34), (hub_x + 162, hub_y + 62)),
        # Lower counter-balance rear "thumb" curved inward low
        ((hub_x - 30, hub_y + 24), (hub_x - 76, hub_y + 38), (hub_x - 118, hub_y + 32)),
    ]
    for p1, p2, p3 in brush_arms:
        cv.draw_bezier((hub_x, hub_y), p1, p2, p3, 14.5, 4.8, (22, 28, 32), alpha=0.96, steps=18, feather=1.1)
        dx = p3[0] - p2[0]
        dy = p3[1] - p2[1]
        norm = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / norm, dy / norm
        nx, ny = -uy, ux
        for spread in (-19.0, -9.5, 0.0, 9.5, 19.0):
            s_col = (198, 232, 224) if abs(spread) < 11 else (86, 180, 178)
            tip_x = p3[0] + ux * 40.0 + nx * spread
            tip_y = p3[1] + uy * 40.0 + ny * spread
            cv.draw_bezier(
                (hub_x, hub_y),
                (p1[0] + nx * spread * 0.22, p1[1] + ny * spread * 0.22),
                (p2[0] + nx * spread * 0.65, p2[1] + ny * spread * 0.65),
                (tip_x, tip_y),
                4.4, 1.9, s_col, alpha=0.94, steps=16, feather=0.9
            )

    # Spinning hub disc
    cv.fill_ellipse(hub_x, hub_y, 34, 18, (14, 18, 22), alpha=0.98, feather=1.5)
    cv.fill_ellipse(hub_x, hub_y - 3, 22, 11, (72, 182, 182), alpha=0.98, feather=1.4)
    cv.fill_ellipse(hub_x, hub_y - 4, 8.5, 4.5, (232, 244, 240), alpha=0.88, feather=1.0)

    # 7. BROWN COWBOY HAT pulled lower over the turret with smooth rounded curves!
    draw_cowboy_hat(cv, tur_cx + 4, tur_cy - tur_h + 6, scale=1.12, tilt=0.16)

    return {"hub": (hub_x, hub_y), "eye": (eye_x, eye_y), "base_y": bot_cy + ry}


def draw_cowboy_hat(cv: Canvas, cx: float, cy: float, scale: float = 1.0, tilt: float = 0.16) -> None:
    """Smooth sculpted brown felt cowboy hat with pinched cattleman crown, rolled brim & leather band."""
    def pt(x: float, y: float) -> tuple[float, float]:
        return rot_pt(cx + x * scale, cy + y * scale, cx, cy, tilt)

    # Deep brim cast shadow onto turret/lid
    sh_pts = catmull_rom_closed([pt(x, y) for x, y in [
        (-232, 26), (-150, 56), (0, 72), (150, 60), (226, 22), (150, 8), (0, 14), (-150, 8),
    ]], 5)
    cv.fill_soft_poly(sh_pts, (14, 9, 8), alpha=0.62, layers=4, spread=10.0)

    # Curled rear brim underside
    back_brim = catmull_rom_closed([pt(x, y) for x, y in [
        (-258, -28), (-195, -58), (-85, -36), (0, -24), (95, -34),
        (206, -54), (266, -18), (222, 24), (0, 42), (-220, 22),
    ]], 5)
    cv.fill_poly(back_brim, (58, 31, 18))

    # Front rolled brim dipping sharply low across brow
    brim_poly = catmull_rom_closed([pt(x, y) for x, y in [
        (-262, -32), (-240, 14), (-150, 48), (-14, 64), (120, 54),
        (224, 20), (266, -24), (242, -40), (186, -8), (94, 16),
        (0, 24), (-102, 14), (-202, -12), (-248, -42),
    ]], 5)
    def brim_shader(px: float, py: float) -> tuple[float, float, float]:
        dx, dy = rot_pt(px, py, cx, cy, -tilt)
        u = (dx - cx) / (264.0 * scale)
        v = (dy - cy) / (64.0 * scale)
        felt = math.sin(u * 38.0) * math.cos(v * 20.0) * 5.0
        sun = clamp(0.42 + 0.58 * u - 0.28 * v)
        col = lerp_rgb((62.0, 34.0, 19.0), (156.0, 94.0, 48.0), sun)
        return (col[0] + felt, col[1] + felt * 0.7, col[2] + felt * 0.5)
    cv.fill_poly(brim_poly, (112, 66, 36), shader=brim_shader)

    # Crisp warm sunlit edge bevel along front brim lip
    b0, b1, b2, b3 = [pt(x, y) for x, y in [(-228, 12), (-106, 50), (62, 54), (236, -6)]]
    cv.draw_bezier(b0, b1, b2, b3, 5.5 * scale, 4.5 * scale, (202, 134, 76), alpha=0.72, feather=1.4)

    # Smooth cattleman crown with pinched sides
    crown_poly = catmull_rom_closed([pt(x, y) for x, y in [
        (-134, 14), (-120, -68), (-96, -128), (-54, -148), (-8, -126),
        (30, -128), (74, -144), (104, -118), (118, -66), (132, 14),
        (80, 30), (0, 38), (-82, 28),
    ]], 6)
    def crown_shader(px: float, py: float) -> tuple[float, float, float]:
        dx, dy = rot_pt(px, py, cx, cy, -tilt)
        u = (dx - cx) / (134.0 * scale)
        v = (dy - (cy - 55.0 * scale)) / (95.0 * scale)
        felt = math.sin(u * 29.0 + v * 17.0) * 5.0
        pinch_l = math.exp(-((u + 0.36) / 0.22) ** 2) * smoothstep(0.25, -0.75, v) * 0.44
        pinch_r = math.exp(-((u - 0.28) / 0.20) ** 2) * smoothstep(0.25, -0.75, v) * 0.35
        center_crease = math.exp(-(u / 0.26) ** 2) * smoothstep(-0.35, -0.95, v) * 0.38
        sun = clamp(0.42 + u * 0.66 - v * 0.28 - pinch_l - pinch_r - center_crease)
        col = lerp_rgb((52.0, 28.0, 16.0), (168.0, 100.0, 52.0), sun)
        rim = smoothstep(0.54, 0.96, u) * smoothstep(0.35, -0.7, v)
        return (col[0] + felt + rim * 44.0, col[1] + felt * 0.7 + rim * 30.0, col[2] + felt * 0.5 + rim * 16.0)
    cv.fill_poly(crown_poly, (108, 62, 34), shader=crown_shader)

    # Dark leather hatband & geometric brass buckle
    band_poly = [pt(x, y) for x, y in [
        (-131, -8), (-128, -28), (-42, -16), (48, -16), (128, -28),
        (132, -6), (52, 8), (-42, 8),
    ]]
    cv.fill_poly(band_poly, (32, 18, 12))
    l0, l1, l2, l3 = [pt(x, y) for x, y in [(-110, -20), (-20, -10), (62, -10), (122, -22)]]
    cv.draw_bezier(l0, l1, l2, l3, 2.6 * scale, 2.6 * scale, (118, 76, 48), alpha=0.58, feather=1.0)

    bk_cx, bk_cy = pt(62, -10)
    cv.fill_ellipse(bk_cx, bk_cy, 15.5 * scale, 10.5 * scale, (224, 178, 78), alpha=0.98, angle=tilt, feather=1.2)
    cv.fill_ellipse(bk_cx, bk_cy, 9.2 * scale, 5.6 * scale, (32, 18, 12), alpha=0.98, angle=tilt, feather=1.0)
    cv.fill_ellipse(bk_cx + 3 * scale, bk_cy - 2 * scale, 4.2 * scale, 2.3 * scale, (255, 236, 170), alpha=0.92, angle=tilt, feather=0.8)


def draw_stubborn_sock(cv: Canvas, heel_x: float, heel_y: float) -> dict:
    """
    RIGHT rival: ONE lone stubborn sock standing upright on its chunky heel (~34.5% frame height).
    Stage 2 improvements:
    - Smooth Catmull-Rom lumpy organic wool silhouette (zero stiff polygon corners!).
    - Stronger figure-ground separation against the rug: crisp warm-shadow left rim
      shading + deeper red stripes/toe/heel + darker inner ribbed cuff hollow.
    - Toe cocked stubbornly slightly upward pointing dead at the robot vacuum like a boot!
    - Cleaner lower-slung crimson cowboy bandana knot with fluttering windswept tails.
    """
    ctrl = [
        (52, 0),
        (88, -28),
        (108, -82),
        (110, -148),
        (128, -214),    # stubborn lumpy wool bulge
        (122, -288),
        (134, -356),    # slight fabric sag above bandana
        (120, -424),    # bandana cinch!
        (142, -498),    # slouching thick ankle roll
        (158, -572),
        (170, -642),    # defiant lean backward
        (154, -692),    # soft rounded ribbed cuff top-right
        (102, -708),
        (36, -702),
        (-22, -684),    # cuff top-left
        (-34, -638),
        (-18, -578),
        (-30, -508),
        (-12, -430),    # bandana cinch front!
        (-30, -360),
        (-16, -282),    # lumpy front shin
        (-42, -216),
        (-38, -156),
        (-68, -112),    # instep bending into stubborn foot
        (-130, -98),
        (-202, -94),
        (-266, -76),    # cocked-up stubborn toe pointing at vacuum!
        (-278, -42),
        (-248, -14),
        (-182, -2),
        (-102, 2),
        (-28, 12),
        (22, 12),
    ]
    poly = catmull_rom_closed([(heel_x + x, heel_y + y) for x, y in ctrl], samples_per_seg=6)

    def sock_spine(y_rel: float) -> tuple[float, float]:
        t = clamp(-y_rel / 700.0)
        cx_off = lerp(22.0, 74.0, t ** 1.15) + math.sin(t * 9.5) * 7.0
        hw = lerp(84.0, 96.0, t) + math.sin(t * 14.0) * 6.0
        return (cx_off, hw)

    def sock_shader(px: float, py: float) -> tuple[float, float, float]:
        lx = px - heel_x
        ly = py - heel_y
        t_h = clamp(-ly / 708.0)
        spine_x, hw = sock_spine(ly)

        if ly < -126.0:
            nx = clamp((lx - spine_x) / max(32.0, hw), -1.0, 1.0)
            ny = 0.0
        else:
            nx = clamp((lx + 96.0) / 186.0, -1.0, 1.0)
            ny = clamp((ly + 52.0) / 60.0, -1.0, 1.0)

        curve_bend = 16.0 * (1.0 - nx * nx)
        s_y = -ly + (lx - spine_x) * 0.14 - curve_bend

        is_cuff = t_h > 0.80
        is_stripe_red = (
            (586.0 < s_y < 626.0) or
            (516.0 < s_y < 554.0) or
            (456.0 < s_y < 480.0)
        )
        is_toe_red = (lx < -194.0 - 14.0 * math.sin(ly * 0.045))
        is_heel_red = (lx > 18.0 and ly > -96.0)

        if is_stripe_red or is_toe_red or is_heel_red:
            base = (156.0, 26.0, 30.0)
            lit = (224.0, 58.0, 50.0)
            shd = (72.0, 12.0, 18.0)
        else:
            # Crisp bright warm ivory wool contrasting strongly against toasted rug + dark wall!
            base = (232.0, 214.0, 184.0)
            lit = (255.0, 242.0, 216.0)
            shd = (118.0, 94.0, 74.0)

        rib_freq = 0.23 if is_cuff else 0.18
        rib = math.sin((lx - spine_x) * rib_freq) * 0.5 + 0.5
        stitch_v = math.sin((ly * 0.34 + abs(math.sin((lx - spine_x) * 0.17)) * 4.0)) * 0.5 + 0.5
        lumpy = (value_noise(lx * 0.024, ly * 0.024) - 0.5) * 0.34
        knit_mod = (0.85 + 0.17 * rib + 0.09 * stitch_v) if is_cuff else (0.90 + 0.10 * rib + 0.08 * stitch_v)

        wrinkle = (
            math.exp(-((ly + 205.0) / 24.0) ** 2) * (-0.22) +
            math.exp(-((ly + 336.0) / 20.0) ** 2) * (-0.24) +
            math.exp(-((ly + 520.0) / 22.0) ** 2) * (-0.18) +
            math.exp(-((ly + 112.0) / 18.0) ** 2) * (-0.24)
        )
        # Stronger 3D shadow-side on left facing the rug so sock never merges with background!
        ndotl = clamp(0.34 + nx * 0.64 - ny * 0.20 + lumpy + wrinkle)
        if ndotl > 0.44:
            col = lerp_rgb(base, lit, (ndotl - 0.44) / 0.56)
        else:
            col = lerp_rgb(shd, base, ndotl / 0.44)

        # Dark crisp silhouette edge wrap on the left edge (strong separation vs cream rug!)
        edge_wrap = lerp(0.76, 1.0, smoothstep(-1.0, -0.58, nx)) if ly < -118.0 else 1.0
        floor_ao = lerp(0.64, 1.0, smoothstep(0.0, 56.0, -ly))
        r = col[0] * knit_mod * floor_ao * edge_wrap
        g = col[1] * knit_mod * floor_ao * edge_wrap
        b = col[2] * knit_mod * floor_ao * edge_wrap

        if is_cuff and nx > 0.32:
            hi = smoothstep(0.32, 0.90, nx) * 0.24
            r += hi * 95.0
            g += hi * 75.0
            b += hi * 42.0

        # Shadow directly under the red bandana wrap
        b_sh = math.exp(-((ly + 365.0) / 30.0) ** 2) * 0.38
        r *= (1.0 - b_sh)
        g *= (1.0 - b_sh)
        b *= (1.0 - b_sh)

        return (r, g, b)

    cv.fill_poly(poly, (228, 210, 180), shader=sock_shader)

    # Dark rounded hollow opening inside top ribbed cuff
    cuff_open = catmull_rom_closed([
        (heel_x - 16, heel_y - 680),
        (heel_x + 42, heel_y - 702),
        (heel_x + 114, heel_y - 704),
        (heel_x + 158, heel_y - 686),
        (heel_x + 132, heel_y - 664),
        (heel_x + 56, heel_y - 660),
        (heel_x - 2, heel_y - 664),
    ], 5)
    cv.fill_poly(cuff_open, (68, 44, 38), alpha=0.92)
    cv.fill_ellipse(heel_x + 72, heel_y - 678, 56, 12, (36, 22, 18), alpha=0.90, angle=-0.06, feather=4.0)

    # Soft wool fuzz wisps around contour
    rng = random.Random(SEED + 202)
    for i in range(0, len(ctrl), 2):
        ox, oy = ctrl[i]
        ang = rng.uniform(0.0, math.tau)
        ln = rng.uniform(7.0, 15.0)
        cv.draw_capsule(heel_x + ox, heel_y + oy,
                        heel_x + ox + math.cos(ang) * ln,
                        heel_y + oy + math.sin(ang) * ln,
                        1.8, 0.7, (238, 222, 192), alpha=0.45, feather=0.8)

    # 2. Bold CRIMSON COWBOY BANDANA tied tightly around the sock neck with windswept tails!
    by = heel_y - 418.0
    bx = heel_x + 54.0

    tail2 = catmull_rom_closed([
        (bx + 76, by + 16),
        (bx + 156, by + 60),
        (bx + 196, by + 124),
        (bx + 154, by + 136),
        (bx + 118, by + 84),
        (bx + 66, by + 32),
    ], 4)
    tail1 = catmull_rom_closed([
        (bx + 76, by + 4),
        (bx + 166, by + 20),
        (bx + 236, by + 54),
        (bx + 206, by + 86),
        (bx + 144, by + 50),
        (bx + 70, by + 24),
    ], 4)
    cv.fill_poly(tail2, (118, 18, 20))
    cv.fill_poly(tail1, (182, 30, 28))
    cv.draw_bezier((bx + 84, by + 10), (bx + 144, by + 26), (bx + 192, by + 44), (bx + 224, by + 56),
                   3.2, 2.0, (242, 102, 78), alpha=0.70, feather=1.0)

    band_poly = catmull_rom_closed([
        (bx - 76, by - 22),
        (bx + 8, by - 32),
        (bx + 92, by - 12),
        (bx + 94, by + 28),
        (bx + 10, by + 48),   # crisp pointed cowboy neckerchief V!
        (bx - 48, by + 76),
        (bx - 82, by + 16),
    ], 5)
    def bandana_shader(px: float, py: float) -> tuple[float, float, float]:
        u = (px - bx) / 90.0
        v = (py - by) / 50.0
        fold = math.sin(v * 6.5 + u * 2.2) * 0.16
        sun = clamp(0.42 + u * 0.54 - v * 0.25 + fold)
        col = lerp_rgb((108.0, 14.0, 18.0), (218.0, 44.0, 38.0), sun)
        # Subtle vintage western geometric diamond dots (cleaner than busy polka dots!)
        du = ((px - bx) * 0.068) % 1.0 - 0.5
        dv = ((py - by) * 0.068) % 1.0 - 0.5
        if abs(du) + abs(dv) < 0.14:
            col = lerp_rgb(col, (246, 224, 194), 0.55)
        return col
    cv.fill_poly(band_poly, (168, 28, 28), shader=bandana_shader)

    # Thick cinched knot
    cv.fill_ellipse(bx + 82, by + 10, 26, 22, (132, 20, 22), alpha=0.98, angle=0.35, feather=1.8)
    cv.fill_ellipse(bx + 86, by + 6, 17, 13, (226, 54, 46), alpha=0.96, angle=0.35, feather=2.0)

    return {"heel": (heel_x, heel_y), "toe": (heel_x - 274, heel_y - 42)}


def draw_dust_bunny_tumbleweed(cv: Canvas, cx: float, cy: float, radius: float) -> None:
    """
    STAGE 2 UPGRADE: Richer dark taupe/dust-grey tangled tumbleweed core so it POPS
    dramatically mid-roll right against the warm rug between the nearly-touching shadows!
    """
    rng = random.Random(SEED + 303)

    # Trailing wind/roll lines behind tumbleweed
    for k in range(5):
        wy = cy + (k - 2) * 20.0 + rng.uniform(-6.0, 6.0)
        wx0 = cx + radius * 0.85 + rng.uniform(10.0, 30.0)
        wx1 = wx0 + rng.uniform(55.0, 118.0)
        cv.draw_capsule(wx0, wy, wx1, wy + rng.uniform(-8.0, 8.0),
                        3.2, 0.9, (112, 88, 66), alpha=0.34, feather=1.2)
        cv.draw_capsule(wx0, wy - 2.0, wx1 * 0.99, wy - 2.0,
                        1.8, 0.6, (242, 226, 194), alpha=0.45, feather=1.0)

    # Dense warm-umber inner lint mass for strong silhouette legibility!
    cv.fill_radial_glow(cx, cy + 4, radius * 1.18, radius * 1.05, (92, 74, 58), alpha=0.72, power=1.5)
    cv.fill_radial_glow(cx + radius * 0.24, cy - radius * 0.22, radius * 0.86, radius * 0.78,
                        (182, 160, 134), alpha=0.58, power=1.4)
    for _ in range(18):
        a = rng.uniform(0.0, math.tau)
        d = rng.uniform(0.14, 0.80) * radius
        pr = radius * rng.uniform(0.22, 0.44)
        col = lerp_rgb((82, 66, 54), (196, 174, 146), clamp(0.45 + math.cos(a - 0.8) * 0.55))
        cv.fill_radial_glow(cx + math.cos(a) * d, cy + math.sin(a) * d, pr, pr * 0.86,
                            col, alpha=0.55, power=1.7)

    # Crisp dark + sunlit tangled lint/hair filaments curling wildly like a tumbleweed!
    for i in range(52):
        a0 = rng.uniform(0.0, math.tau)
        r0 = rng.uniform(0.15, 0.94) * radius
        a1 = a0 + rng.uniform(0.7, 2.3) * (1.0 if i % 2 == 0 else -1.0)
        r1 = rng.uniform(0.25, 1.12) * radius
        p0 = (cx + math.cos(a0) * r0, cy + math.sin(a0) * r0)
        p3 = (cx + math.cos(a1) * r1, cy + math.sin(a1) * r1)
        am = (a0 + a1) * 0.5 + rng.uniform(-0.5, 0.5)
        rm = rng.uniform(0.68, 1.28) * radius
        p1 = (cx + math.cos(am - 0.3) * rm, cy + math.sin(am - 0.3) * rm)
        p2 = (cx + math.cos(am + 0.3) * rm, cy + math.sin(am + 0.3) * rm)
        tone = rng.uniform(0.0, 1.0)
        col = lerp_rgb((60, 48, 38), (232, 212, 178), tone)
        cv.draw_bezier(p0, p1, p2, p3,
                       rng.uniform(1.8, 3.6), rng.uniform(1.0, 2.4),
                       col, alpha=rng.uniform(0.55, 0.90), steps=14, feather=0.9)


def draw_light_shaft_and_motes(cv: Canvas) -> None:
    """Fast analytical warm high-noon window light shaft + floating golden dust motes."""
    W, H = cv.w, cv.h
    beam1 = [
        (W * 0.64, -20),
        (W * 1.04, -20),
        (W * 0.68, H * 0.88),
        (W * 0.22, H * 0.78),
    ]
    cv.fill_feathered_convex_quad(beam1, (255, 220, 144), alpha=0.12, feather=68.0, additive=True)

    beam2 = [
        (W * 0.76, -20),
        (W * 0.96, -20),
        (W * 0.60, H * 0.76),
        (W * 0.36, H * 0.72),
    ]
    cv.fill_feathered_convex_quad(beam2, (255, 232, 172), alpha=0.09, feather=48.0, additive=True)

    rng = random.Random(SEED + 404)
    for _ in range(54):
        t = rng.uniform(0.04, 0.92)
        mx = lerp(W * 0.88, W * 0.44, t) + rng.uniform(-W * 0.24, W * 0.20)
        my = lerp(H * 0.04, H * 0.76, t) + rng.uniform(-40.0, 40.0)
        if mx < 80 or mx > W - 40:
            continue
        mr = rng.uniform(2.2, 6.0)
        alpha = rng.uniform(0.32, 0.85)
        cv.fill_radial_glow(mx, my, mr * 3.8, mr * 3.8, (255, 220, 140), alpha=alpha * 0.34, power=2.0, additive=True)
        cv.fill_ellipse(mx, my, mr, mr, (255, 246, 214), alpha=alpha * 0.92, feather=1.0, additive=True)


def apply_cinematic_grade(cv: Canvas) -> None:
    """Fast LUT-assisted vignette pulling focus strongly onto the duel corridor."""
    W, H = cv.w, cv.h
    buf = cv.buf
    stride = cv.stride
    # Precompute 2D squared distance parts
    nx2 = [(((x / W - 0.50) * 2.0) ** 2) * 0.76 for x in range(W)]
    for y in range(H):
        ny2 = (((y / H - 0.56) * 2.0) ** 2) * 0.92
        row_i = y * stride
        for x in range(W):
            d2 = nx2[x] + ny2
            if d2 <= 0.52:
                row_i += 3
                continue
            vig = 1.0 - smoothstep(0.52, 1.50, d2) * 0.48
            buf[row_i] = int(buf[row_i] * vig)
            buf[row_i + 1] = int(buf[row_i + 1] * vig)
            buf[row_i + 2] = int(buf[row_i + 2] * vig * 0.97)
            row_i += 3


# ---------------------------------------------------------------------------
# Box downscale (2048x2048 -> 1024x1024) & Pure-Stdlib PNG Encoder
# ---------------------------------------------------------------------------

def box_downscale_2x(src: Canvas) -> tuple[int, int, bytes]:
    sw, sh = src.w, src.h
    dw, dh = sw // 2, sh // 2
    sbuf = src.buf
    sstride = src.stride
    out = bytearray(dw * dh * 3)
    oi = 0
    for dy in range(dh):
        y0 = dy * 2 * sstride
        y1 = y0 + sstride
        row0 = sbuf[y0:y0 + sstride]
        row1 = sbuf[y1:y1 + sstride]
        r0a, g0a, b0a = row0[0::6], row0[1::6], row0[2::6]
        r0b, g0b, b0b = row0[3::6], row0[4::6], row0[5::6]
        r1a, g1a, b1a = row1[0::6], row1[1::6], row1[2::6]
        r1b, g1b, b1b = row1[3::6], row1[4::6], row1[5::6]
        for a, b, c, d, e, f, g, h, i, j, k, l in zip(
            r0a, r0b, r1a, r1b,
            g0a, g0b, g1a, g1b,
            b0a, b0b, b1a, b1b,
        ):
            out[oi] = (a + b + c + d + 2) >> 2
            out[oi + 1] = (e + f + g + h + 2) >> 2
            out[oi + 2] = (i + j + k + l + 2) >> 2
            oi += 3
    return dw, dh, bytes(out)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgb(width: int, height: int, rgb: bytes) -> bytes:
    row_bytes = width * 3
    raw = bytearray((row_bytes + 1) * height)
    dst = 0
    for y in range(height):
        src = y * row_bytes
        raw[dst] = 1  # Sub filter
        dst += 1
        row = rgb[src:src + row_bytes]
        raw[dst] = row[0]
        raw[dst + 1] = row[1]
        raw[dst + 2] = row[2]
        raw[dst + 3:dst + row_bytes] = bytes(
            ((cur - prev) & 0xFF) for cur, prev in zip(row[3:], row[:-3])
        )
        dst += row_bytes

    compressed = zlib.compress(bytes(raw), level=9)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def validate_png_file(path: str) -> tuple[int, int, int]:
    size = os.path.getsize(path)
    if size <= 0 or size > MAX_PNG_BYTES:
        raise ValueError(f"PNG byte size out of bounds: {size} bytes (max {MAX_PNG_BYTES})")
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    pos = 8
    width = height = 0
    saw_ihdr = False
    saw_iend = False
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        stored_crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        calc_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            raise ValueError(f"CRC mismatch in PNG chunk {ctype!r}")
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
            if (width, height) != (FINAL_SIZE, FINAL_SIZE):
                raise ValueError(f"Unexpected dimensions: {width}x{height} (expected {FINAL_SIZE}x{FINAL_SIZE})")
            if bit_depth != 8 or color_type != 2:
                raise ValueError(f"Unexpected format: bit_depth={bit_depth}, color_type={color_type}")
            saw_ihdr = True
        elif ctype == b"IEND":
            saw_iend = True
            break
        pos += 12 + length
    if not (saw_ihdr and saw_iend):
        raise ValueError("Incomplete PNG structure")
    return width, height, size


# ---------------------------------------------------------------------------
# Main scene assembly
# ---------------------------------------------------------------------------

def render_scene() -> bytes:
    cv = Canvas(CANVAS_SIZE, CANVAS_SIZE)

    # Layer 1: Low-camera living room wall, baseboard, grounded dark sofa silhouette
    draw_background_and_room(cv)

    # Layer 2: Hardwood floor + warm perspective diamond-motif rug + knotted fringe
    draw_floor_and_rug(cv)

    # Tighter, higher-tension Stage 2 standoff staging (2048x2048 canvas)
    vac_cx, vac_cy = 588.0, 1264.0             # LEFT rival: closer, bigger (~41% width)
    sock_heel_x, sock_heel_y = 1528.0, 1372.0  # RIGHT rival: closer, chunkier (~34.5% height)
    tb_cx, tb_cy = 1094.0, 1352.0              # Center dust-bunny tumbleweed mid-roll

    # Layer 3: Long dramatic opposing western shadows nearly touching!
    draw_duel_shadows(cv, vac_cx, vac_cy + 154.0, sock_heel_x - 36.0, sock_heel_y + 4.0, tb_cx, tb_cy + 34.0)

    # Layer 4: Dust puffs kicked up behind vacuum edge & scuffing sock heel
    rng_d = random.Random(SEED + 505)
    draw_dust_puff(cv, vac_cx - 320.0, vac_cy + 214.0, 82.0, rng_d, count=9, alpha_scale=0.95)
    draw_dust_puff(cv, vac_cx + 356.0, vac_cy + 220.0, 56.0, rng_d, count=6, alpha_scale=0.80)
    draw_dust_puff(cv, sock_heel_x - 10.0, sock_heel_y + 20.0, 68.0, rng_d, count=8, alpha_scale=0.92)
    draw_dust_puff(cv, sock_heel_x - 220.0, sock_heel_y + 12.0, 40.0, rng_d, count=5, alpha_scale=0.72)

    # Layer 5: LEFT rival — glossy teal-and-charcoal robot vacuum + cowboy hat
    draw_robot_vacuum(cv, vac_cx, vac_cy)

    # Layer 6: RIGHT rival — lone stubborn smooth-knit striped sock + red bandana
    draw_stubborn_sock(cv, sock_heel_x, sock_heel_y)

    # Layer 7: Center dust-bunny tumbleweed caught mid-roll
    draw_dust_bunny_tumbleweed(cv, tb_cx, tb_cy, 74.0)

    # Layer 8: Volumetric high-noon window light shaft & floating dust motes
    draw_light_shaft_and_motes(cv)

    # Layer 9: Warm-corner vignette locking eye focus on the standoff
    apply_cinematic_grade(cv)

    dw, dh, rgb = box_downscale_2x(cv)
    return encode_png_rgb(dw, dh, rgb)


def main(argv: list[str]) -> int:
    out_path = argv[1] if len(argv) > 1 else DEFAULT_OUTPUT
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    png_bytes = render_scene()
    with open(out_path, "wb") as f:
        f.write(png_bytes)

    w, h, size = validate_png_file(out_path)
    print(f"Wrote {out_path}: {w}x{h} PNG, {size} bytes ({size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
