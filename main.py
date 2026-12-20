#!/usr/bin/env python3
"""Wordless Christmas Eve gag, drawn from scratch with the standard library.

Santa's reindeer has flopped onto the snow and fallen fast asleep with its
harness half on -- collar twisted, straps dangling, reins slack in the snow --
while Santa stands by the loaded sleigh, arms crossed, tapping one boot and
checking his pocket watch. No words anywhere; sleep is shown with rising
bubbles and a glowing red nose.

Rendering: a small scanline rasteriser (filled polygons / ellipses / thick
polylines with alpha) drawn at 2x and box-downsampled for antialiasing, then
encoded as PNG by hand (zlib + struct). No third-party imports.
"""

import math
import os
import random
import struct
import sys
import zlib

OUT_W = 1024
OUT_H = 1024
SS = 2  # supersampling factor


# --------------------------------------------------------------------------
# Canvas
# --------------------------------------------------------------------------
class Canvas:
    def __init__(self, w, h, ss=SS):
        self.w, self.h, self.ss = w, h, ss
        self.W, self.H = w * ss, h * ss
        self.buf = bytearray(self.W * self.H * 3)

    def _span(self, y, x0, x1, color):
        """Fill horizontal span [x0, x1] on internal row y with (r,g,b,a)."""
        if y < 0 or y >= self.H:
            return
        x0 = max(0, x0)
        x1 = min(self.W - 1, x1)
        if x1 < x0:
            return
        r, g, b, a = color
        base = y * self.W * 3
        if a >= 255:
            seg = bytes((r, g, b)) * (x1 - x0 + 1)
            self.buf[base + x0 * 3: base + (x1 + 1) * 3] = seg
        elif a > 0:
            ia = 255 - a
            buf = self.buf
            for x in range(x0, x1 + 1):
                i = base + x * 3
                buf[i] = (r * a + buf[i] * ia) // 255
                buf[i + 1] = (g * a + buf[i + 1] * ia) // 255
                buf[i + 2] = (b * a + buf[i + 2] * ia) // 255

    def rect(self, x, y, w, h, color):
        s = self.ss
        x0, x1 = int(x * s), int((x + w) * s) - 1
        for yy in range(int(y * s), int((y + h) * s)):
            self._span(yy, x0, x1, color)

    def polygon(self, pts, color):
        """Scanline fill of a polygon given in output coordinates."""
        s = self.ss
        P = [(x * s, y * s) for x, y in pts]
        ys = [p[1] for p in P]
        y0, y1 = max(0, int(min(ys))), min(self.H - 1, int(max(ys)))
        n = len(P)
        for y in range(y0, y1 + 1):
            yc = y + 0.5
            nodes = []
            for i in range(n):
                x1, yy1 = P[i]
                x2, yy2 = P[(i + 1) % n]
                if (yy1 <= yc < yy2) or (yy2 <= yc < yy1):
                    nodes.append(x1 + (yc - yy1) * (x2 - x1) / (yy2 - yy1))
            nodes.sort()
            for i in range(0, len(nodes) - 1, 2):
                self._span(y, int(math.ceil(nodes[i] - 0.5)),
                           int(math.floor(nodes[i + 1] - 0.5)), color)

    def ellipse(self, cx, cy, rx, ry, color, rot=0.0):
        self.polygon(ellipse_pts(cx, cy, rx, ry, rot), color)

    def circle(self, cx, cy, r, color):
        self.ellipse(cx, cy, r, r, color)

    def line(self, p1, p2, width, color):
        """Thick segment: stamp circles along it (round caps/joins)."""
        s = self.ss
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(1, int(dist * s / max(1.0, width * s * 0.35)))
        r = width / 2.0
        for i in range(steps + 1):
            t = i / steps
            self.circle(p1[0] + (p2[0] - p1[0]) * t,
                        p1[1] + (p2[1] - p1[1]) * t, r, color)

    def polyline(self, pts, width, color, closed=False):
        seq = list(pts) + ([pts[0]] if closed else [])
        for a, b in zip(seq, seq[1:]):
            self.line(a, b, width, color)

    def curve(self, pts, width, color):
        """Smooth curve through control points (Catmull-Rom sampling)."""
        if len(pts) < 3:
            self.polyline(pts, width, color)
            return
        ext = [pts[0]] + list(pts) + [pts[-1]]
        sampled = []
        for i in range(len(ext) - 3):
            p0, p1, p2, p3 = ext[i:i + 4]
            for j in range(16):
                t = j / 16.0
                t2, t3 = t * t, t * t * t
                sampled.append(tuple(
                    0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
                           (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
                           (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                    for k in (0, 1)))
        sampled.append(pts[-1])
        self.polyline(sampled, width, color)

    def shape(self, pts, color, outline=None, ow=5):
        self.polygon(pts, color)
        if outline:
            self.polyline(pts, ow, outline, closed=True)

    def blob(self, cx, cy, rx, ry, color, rot=0.0, outline=None, ow=5):
        pts = ellipse_pts(cx, cy, rx, ry, rot)
        self.shape(pts, color, outline, ow)

    def downsample(self):
        """Box-average SSxSS blocks -> rows of RGB bytes at output size."""
        s, W = self.ss, self.W
        buf = self.buf
        rows = []
        area = s * s
        for y in range(self.h):
            row = bytearray(self.w * 3)
            for x in range(self.w):
                r = g = b = 0
                for dy in range(s):
                    base = ((y * s + dy) * W + x * s) * 3
                    for dx in range(s):
                        i = base + dx * 3
                        r += buf[i]
                        g += buf[i + 1]
                        b += buf[i + 2]
                o = x * 3
                row[o] = r // area
                row[o + 1] = g // area
                row[o + 2] = b // area
            rows.append(bytes(row))
        return rows


def ellipse_pts(cx, cy, rx, ry, rot=0.0, n=72):
    cr, sr = math.cos(rot), math.sin(rot)
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + ex * cr - ey * sr, cy + ex * sr + ey * cr))
    return pts


def arc_pts(cx, cy, rx, ry, a0, a1, n=40):
    return [(cx + rx * math.cos(a0 + (a1 - a0) * i / n),
             cy + ry * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def write_png(path, rows, w, h):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + row for row in rows)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)
    return len(png)


# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
def C(r, g, b, a=255):
    return (r, g, b, a)


INK = C(38, 30, 52)            # soft dark outline
SKY_TOP = (16, 22, 64)
SKY_BOT = (64, 74, 138)
SNOW = C(238, 244, 255)
SNOW_SH = C(196, 212, 242)
SNOW_DK = C(160, 184, 228)
PINE = C(24, 74, 66)
PINE_DK = C(16, 54, 52)
BROWN = C(146, 96, 58)         # reindeer coat
BROWN_DK = C(112, 70, 40)
BROWN_LT = C(196, 146, 96)
CREAM = C(244, 222, 188)
ANTLER = C(214, 184, 140)
RED = C(198, 40, 48)
RED_DK = C(150, 26, 38)
GOLD = C(240, 184, 64)
GOLD_DK = C(198, 140, 36)
GREEN = C(46, 130, 84)
SKIN = C(250, 198, 160)
WHITE = C(252, 252, 250)
BLACK = C(34, 30, 40)


# --------------------------------------------------------------------------
# Scene pieces
# --------------------------------------------------------------------------
def pine(cv, x, base, h, color=PINE):
    w = h * 0.34
    cv.rect(x - h * 0.03, base - h * 0.12, h * 0.06, h * 0.12, C(90, 60, 40))
    for i, (fy, fw) in enumerate(((0.08, 1.0), (0.38, 0.78), (0.64, 0.52))):
        yb = base - h * fy
        yt = base - h * (fy + 0.42)
        cv.polygon([(x - w * fw, yb), (x + w * fw, yb), (x, yt)], color)
        # snow dusting on the left slope
        cv.polyline([(x - w * fw * 0.92, yb - h * 0.02),
                     (x - w * fw * 0.35, yb - h * 0.20)], h * 0.028,
                    C(220, 232, 250, 200))


def gift(cv, cx, cy, w, h, rot, box, ribbon):
    cr, sr = math.cos(rot), math.sin(rot)

    def tr(dx, dy):
        return (cx + dx * cr - dy * sr, cy + dx * sr + dy * cr)

    corners = [tr(-w / 2, -h / 2), tr(w / 2, -h / 2),
               tr(w / 2, h / 2), tr(-w / 2, h / 2)]
    cv.shape(corners, box, INK, 4)
    cv.line(tr(0, -h / 2), tr(0, h / 2), w * 0.16, ribbon)
    cv.line(tr(-w / 2, 0), tr(w / 2, 0), h * 0.16, ribbon)
    cv.blob(*tr(-w * 0.13, -h / 2 - 4), w * 0.14, h * 0.13, ribbon, -0.6)
    cv.blob(*tr(w * 0.13, -h / 2 - 4), w * 0.14, h * 0.13, ribbon, 0.6)


def bell(cv, x, y, r=11):
    cv.circle(x, y, r, GOLD)
    cv.polyline(arc_pts(x, y, r, r, 0, 2 * math.pi), 3, GOLD_DK)
    cv.line((x - r * 0.7, y + r * 0.35), (x + r * 0.7, y + r * 0.35), 3, GOLD_DK)
    cv.circle(x, y + r * 0.62, r * 0.22, GOLD_DK)
    cv.circle(x - r * 0.35, y - r * 0.4, r * 0.28, C(255, 240, 190))


def sleigh(cv):
    # warm glow behind
    cv.ellipse(855, 560, 210, 170, C(255, 190, 90, 46))
    # gift sack bulging behind the seat
    sack = [(790, 545), (770, 450), (800, 385), (855, 355), (920, 375),
            (955, 440), (950, 545)]
    cv.shape(sack, C(150, 104, 62), INK, 6)
    cv.blob(872, 470, 34, 28, C(178, 132, 84), 0.3)
    cv.polyline(arc_pts(872, 470, 34, 28, 0, 2 * math.pi), 4, C(110, 74, 42))
    cv.curve([(800, 430), (860, 405), (930, 435)], 7, C(96, 64, 38))
    gift(cv, 828, 372, 74, 62, -0.18, GREEN, GOLD)
    gift(cv, 905, 360, 64, 56, 0.22, C(64, 110, 200), WHITE)
    gift(cv, 866, 318, 52, 46, 0.05, RED, GOLD)
    # candy cane poking out
    cv.curve([(945, 420), (962, 350), (950, 305), (922, 300)], 15, WHITE)
    for t in range(5):
        y = 405 - t * 26
        cv.line((938 + t * 4, y), (958 + t * 3, y - 12), 8, RED)
    # sleigh body: swooping red hull
    hull = [(712, 520), (760, 560), (880, 575), (962, 548), (978, 500),
            (952, 470), (905, 505), (800, 512), (735, 492)]
    cv.shape(hull, RED, INK, 6)
    cv.curve([(730, 528), (830, 560), (955, 525)], 9, GOLD)
    # seat back + cushion
    cv.shape([(918, 505), (928, 420), (968, 408), (978, 500), (952, 522)],
             RED_DK, INK, 6)
    cv.blob(948, 452, 24, 40, GREEN, 0.1, INK, 4)
    # gold runner with curled front
    cv.curve([(700, 668), (820, 682), (960, 668), (992, 640)], 11, GOLD_DK)
    cv.curve([(700, 668), (672, 650), (668, 618), (692, 600), (712, 612),
              (706, 634)], 11, GOLD_DK)
    cv.line((770, 575), (762, 668), 10, GOLD_DK)
    cv.line((905, 565), (912, 664), 10, GOLD_DK)
    # holly sprig on the hull
    for dx, dy, rot in ((-16, 0, -0.7), (16, 0, 0.7), (0, -12, 0.0)):
        cv.blob(845 + dx, 532 + dy, 20, 9, GREEN, rot)
    for dx, dy in ((-6, 6), (7, 4), (0, 13)):
        cv.circle(845 + dx, 532 + dy, 7, RED)


def santa(cv):
    # legs: one planted, one toe-tapping (heel up, motion arcs)
    cv.line((648, 600), (642, 688), 40, RED_DK)          # planted leg
    cv.shape([(618, 684), (668, 684), (674, 706), (612, 706)], BLACK, INK, 4)
    cv.line((692, 600), (738, 660), 40, RED_DK)          # tapping leg
    cv.shape([(722, 646), (778, 628), (788, 650), (736, 674)], BLACK, INK, 4)
    for r in (26, 42):
        cv.polyline(arc_pts(752, 686, r, r * 0.45, -0.4, 1.15), 5,
                    C(120, 140, 190, 170))
    # coat: round belly
    cv.blob(664, 520, 74, 104, RED, 0.0, INK, 6)
    cv.polyline(arc_pts(664, 520, 74, 104, -1.25, 1.25), 16, WHITE)  # fur front
    cv.rect(596, 548, 136, 30, BLACK)                    # belt
    cv.shape([(646, 550), (686, 550), (686, 576), (646, 576)], GOLD, INK, 4)
    cv.rect(656, 558, 20, 12, BLACK)
    cv.polyline(arc_pts(664, 612, 66, 26, 0.15, math.pi - 0.15), 15, WHITE)
    # arms crossed, impatient
    cv.curve([(606, 470), (646, 532), (712, 528)], 38, RED_DK)
    cv.curve([(722, 470), (684, 524), (618, 544)], 38, RED)
    cv.circle(714, 528, 20, WHITE)                       # cuffs / mittens
    cv.circle(616, 546, 20, WHITE)
    cv.circle(720, 524, 14, GREEN)
    cv.circle(610, 550, 14, GREEN)
    # pocket watch dangling from one hand on its chain
    cv.curve([(720, 538), (740, 584), (734, 618)], 4, GOLD_DK)
    cv.circle(734, 638, 22, GOLD)
    cv.circle(734, 638, 16, WHITE)
    cv.line((734, 638), (734, 627), 4, INK)
    cv.line((734, 638), (744, 642), 4, INK)
    cv.circle(734, 638, 3, INK)
    # head
    cv.circle(664, 392, 52, SKIN)
    cv.polyline(arc_pts(664, 392, 52, 52, 0, 2 * math.pi), 5, INK)
    # beard: big white blob over the lower face
    beard = [(618, 398), (626, 452), (648, 492), (668, 500), (694, 486),
             (708, 448), (710, 398), (690, 424), (664, 430), (638, 424)]
    cv.shape(beard, WHITE, C(198, 205, 224), 4)
    cv.blob(664, 420, 34, 15, WHITE, 0.0)                # moustache
    cv.circle(650, 406, 11, C(244, 150, 140))            # rosy cheek / nose
    cv.circle(664, 402, 10, C(238, 128, 116))
    # eyes glancing down-left at the reindeer, brows raised
    for ex in (640, 680):
        cv.circle(ex, 384, 8, WHITE)
        cv.circle(ex - 3, 387, 4, INK)
        cv.curve([(ex - 13, 366), (ex, 359), (ex + 13, 366)], 6, WHITE)
    # hat flopped sideways
    cv.shape([(616, 362), (640, 300), (700, 282), (748, 318), (724, 352),
              (664, 338)], RED, INK, 6)
    cv.blob(664, 356, 56, 17, WHITE, -0.04, C(198, 205, 224), 4)
    cv.circle(746, 326, 19, WHITE)
    cv.polyline(arc_pts(746, 326, 19, 19, 0, 2 * math.pi), 4, C(198, 205, 224))


def reindeer(cv):
    # soft shadow + flattened snow nest
    cv.ellipse(365, 792, 300, 52, SNOW_SH)
    cv.ellipse(365, 782, 272, 44, C(226, 236, 252))

    # far legs splayed in the snow
    cv.curve([(470, 720), (560, 756), (640, 748)], 34, BROWN_DK)
    cv.blob(652, 746, 26, 17, BLACK, 0.15)
    cv.curve([(255, 735), (180, 775), (105, 780)], 34, BROWN_DK)
    cv.blob(92, 780, 26, 17, BLACK, -0.1)

    # body sprawled on its side, belly toward viewer
    cv.blob(372, 672, 252, 118, BROWN, -0.07, INK, 7)
    cv.blob(392, 706, 178, 82, CREAM, -0.07)             # pale belly
    cv.blob(300, 618, 120, 52, BROWN_LT, -0.12)          # back highlight
    # spots
    for sx, sy, sr in ((470, 640, 15), (520, 678, 12), (430, 612, 11),
                       (250, 640, 12)):
        cv.ellipse(sx, sy, sr, sr * 0.7, C(226, 196, 152, 190), -0.3)
    # tail puff at the rear
    cv.circle(610, 606, 23, CREAM)
    cv.polyline(arc_pts(610, 606, 23, 23, -0.6, 2.4), 5, INK)

    # near hind leg kicked up in the air, bent, hoof flopped
    cv.curve([(512, 652), (566, 580), (548, 492)], 40, BROWN)
    cv.blob(546, 476, 24, 30, BLACK, 0.25, INK, 4)
    cv.curve([(512, 652), (566, 580), (548, 492)], 7, BROWN_DK)
    # near front leg stretched out, hoof under chin pillow
    cv.curve([(250, 716), (185, 762), (120, 758)], 38, BROWN)
    cv.blob(106, 756, 27, 18, BLACK, -0.08, INK, 4)
    # second front leg flopped out below it, and a hind leg stretched right
    cv.curve([(280, 752), (210, 806), (132, 814)], 36, BROWN)
    cv.blob(114, 814, 28, 18, BLACK, 0.05, INK, 4)
    cv.curve([(520, 744), (606, 786), (682, 778)], 38, BROWN)
    cv.blob(700, 776, 28, 18, BLACK, -0.12, INK, 4)

    # ---- harness, half on ----
    # chest strap twisted diagonally across the body
    cv.curve([(238, 590), (330, 672), (420, 758)], 30, RED)
    cv.curve([(238, 590), (330, 672), (420, 758)], 6, RED_DK)
    for bx, by in ((282, 634), (330, 680), (378, 724)):
        bell(cv, bx, by, 13)
    # loose strap dangling from the belly, curling in the snow, buckle open
    cv.curve([(430, 758), (452, 820), (520, 846), (592, 826), (612, 786)],
             20, RED)
    cv.curve([(430, 758), (452, 820), (520, 846), (592, 826), (612, 786)],
             5, RED_DK)
    cv.shape([(600, 762), (638, 774), (630, 806), (594, 794)], GOLD, INK, 4)
    cv.shape([(608, 776), (626, 781), (622, 794), (605, 789)], SNOW)
    bell(cv, 520, 852, 12)
    bell(cv, 462, 832, 11)
    # one front leg poked through a loose harness loop
    cv.polyline(arc_pts(196, 742, 44, 34, 0, 2 * math.pi), 13, RED_DK)

    # neck + head resting sideways on a little snow pillow
    cv.ellipse(150, 726, 108, 34, SNOW)
    cv.ellipse(150, 718, 92, 28, WHITE)
    cv.curve([(240, 640), (196, 626), (162, 632)], 74, BROWN)
    cv.blob(150, 622, 96, 72, BROWN, 0.28, INK, 7)       # head
    cv.blob(92, 664, 58, 42, CREAM, 0.35)                # muzzle
    # ear flopped over
    cv.blob(212, 566, 42, 20, BROWN_DK, -0.7, INK, 5)
    cv.blob(212, 566, 26, 11, C(232, 168, 160), -0.7)
    # antlers, one squashed into the snow, one up
    cv.curve([(196, 560), (238, 486), (262, 412)], 15, ANTLER)
    cv.curve([(228, 500), (282, 472), (316, 478)], 11, ANTLER)
    cv.curve([(248, 448), (300, 408), (332, 412)], 10, ANTLER)
    cv.curve([(258, 420), (262, 366), (286, 332)], 9, ANTLER)
    cv.curve([(150, 552), (112, 492), (66, 466)], 14, ANTLER)
    cv.curve([(112, 494), (66, 500), (34, 528)], 10, ANTLER)
    cv.curve([(88, 474), (58, 434), (30, 428)], 9, ANTLER)
    # closed eye: a happy downward curve with lashes
    cv.curve([(128, 612), (152, 626), (178, 612)], 7, INK)
    cv.line((140, 621), (134, 634), 5, INK)
    cv.line((164, 621), (168, 634), 5, INK)
    # contented smile + rosy cheek
    cv.curve([(66, 688), (92, 700), (116, 690)], 6, INK)
    cv.ellipse(150, 664, 24, 15, C(240, 150, 140, 170), 0.3)
    # glowing red nose
    cv.circle(48, 648, 44, C(255, 90, 70, 70))
    cv.circle(48, 648, 30, C(255, 110, 80, 90))
    cv.circle(48, 648, 21, C(226, 36, 44))
    cv.polyline(arc_pts(48, 648, 21, 21, 0, 2 * math.pi), 4, RED_DK)
    cv.circle(41, 640, 6, C(255, 200, 190))

    # twisted collar, half slipped off the neck, bells askew
    cv.curve([(238, 572), (214, 640), (238, 712)], 30, RED)
    cv.curve([(238, 572), (214, 640), (238, 712)], 6, GOLD)
    bell(cv, 222, 606, 13)
    bell(cv, 220, 656, 13)
    bell(cv, 240, 706, 12)

    # slack reins trailing through the snow to the sleigh
    cv.curve([(252, 700), (400, 812), (580, 826), (700, 742), (726, 640)],
             9, C(96, 60, 36))
    cv.curve([(252, 716), (410, 838), (590, 848), (706, 760)], 7,
             C(120, 78, 46))

    # sleep bubbles rising from the nose (no letters, just bubbles + stars)
    for bx, by, br in ((96, 560, 14), (138, 498, 20), (196, 424, 27),
                       (268, 338, 35)):
        cv.circle(bx, by, br, C(200, 226, 255, 70))
        cv.polyline(arc_pts(bx, by, br, br, 0, 2 * math.pi), 5,
                    C(214, 236, 255, 220))
        cv.circle(bx - br * 0.35, by - br * 0.4, br * 0.22,
                  C(255, 255, 255, 230))
    # tiny crescent moon inside the biggest bubble: dreaming of night
    cv.circle(268, 338, 17, GOLD)
    cv.circle(278, 330, 15, C(52, 62, 122))


def draw():
    cv = Canvas(OUT_W, OUT_H)
    rng = random.Random(20261224)

    # sky gradient
    for y in range(OUT_H):
        t = y / OUT_H
        col = tuple(int(SKY_TOP[i] + (SKY_BOT[i] - SKY_TOP[i]) * t)
                    for i in range(3))
        cv.rect(0, y, OUT_W, 1, C(*col))
    # aurora ribbons
    for off, col in ((0, C(90, 230, 180, 30)), (34, C(120, 170, 255, 24)),
                     (68, C(190, 130, 255, 18))):
        pts = [(x, 86 + off + 40 * math.sin(x / 190.0 + off / 40.0))
               for x in range(-20, 1060, 40)]
        cv.curve(pts, 26, col)
    # stars
    for _ in range(210):
        x, y = rng.uniform(0, OUT_W), rng.uniform(0, 560)
        r = rng.uniform(1.2, 3.4)
        cv.circle(x, y, r, C(255, 250, 225, rng.randint(120, 255)))
    for _ in range(16):  # sparkle crosses
        x, y = rng.uniform(30, 994), rng.uniform(30, 430)
        s = rng.uniform(7, 13)
        cv.line((x - s, y), (x + s, y), 3, C(255, 246, 210, 210))
        cv.line((x, y - s), (x, y + s), 3, C(255, 246, 210, 210))
    # moon with sleepy face, top right
    cv.circle(896, 128, 86, C(255, 238, 180, 60))
    cv.circle(896, 128, 62, C(252, 240, 198))
    cv.polyline(arc_pts(896, 128, 62, 62, 0, 2 * math.pi), 5, C(224, 200, 140))
    for mx, my, mr in ((872, 104, 10), (922, 150, 13), (884, 162, 8)):
        cv.circle(mx, my, mr, C(238, 222, 168))
    cv.curve([(866, 126), (880, 136), (894, 126)], 5, C(150, 128, 84))
    cv.curve([(902, 126), (916, 136), (930, 126)], 5, C(150, 128, 84))
    cv.curve([(886, 152), (898, 158), (910, 152)], 5, C(150, 128, 84))

    # distant hills + pine forest silhouette
    cv.polygon([(0, 640), (0, 520), (180, 468), (380, 528), (560, 478),
                (760, 536), (1024, 492), (1024, 640)], C(52, 66, 118))
    cv.polygon([(0, 660), (0, 576), (240, 530), (480, 584), (720, 544),
                (1024, 588), (1024, 660)], C(74, 92, 148))
    for x, h in ((36, 190), (96, 140), (968, 210), (1010, 150), (430, 110),
                 (520, 92)):
        pine(cv, x, 648, h, PINE_DK)
    # snowy ground
    ground = [(0, 1024), (0, 700), (200, 664), (460, 688), (720, 664),
              (1024, 696), (1024, 1024)]
    cv.polygon(ground, SNOW)
    cv.curve([(0, 700), (200, 664), (460, 688), (720, 664), (1024, 696)],
             10, WHITE)
    for _ in range(26):  # drifts
        x, y = rng.uniform(0, OUT_W), rng.uniform(740, 1000)
        cv.ellipse(x, y, rng.uniform(40, 110), rng.uniform(8, 16),
                    C(214, 228, 250, 130))
    # footprints trailing in from the sleigh, stopping at the reindeer
    for i in range(6):
        x = 700 - i * 34
        y = 856 + (i % 2) * 22 - i * 4
        cv.ellipse(x, y, 15, 8, SNOW_DK, 0.4 if i % 2 else -0.2)

    sleigh(cv)
    santa(cv)
    reindeer(cv)

    # lantern on the snow by Santa's boot, warm pool of light
    cv.ellipse(600, 742, 96, 30, C(255, 196, 96, 90))
    cv.shape([(582, 700), (618, 700), (624, 748), (576, 748)], BLACK, INK, 4)
    cv.rect(588, 708, 24, 32, C(255, 214, 120))
    cv.circle(600, 724, 9, C(255, 244, 200))
    cv.polyline(arc_pts(600, 700, 15, 15, math.pi, 2 * math.pi), 5, BLACK)

    # a dropped gift + knocked-over alarm clock (hands, no numerals)
    gift(cv, 330, 918, 84, 66, 0.12, C(64, 110, 200), GOLD)
    cv.circle(492, 916, 40, WHITE)
    cv.polyline(arc_pts(492, 916, 40, 40, 0, 2 * math.pi), 9, RED)
    cv.line((492, 916), (492, 890), 6, INK)
    cv.line((492, 916), (514, 928), 6, INK)
    cv.circle(492, 916, 5, INK)
    cv.circle(462, 880, 15, GOLD)
    cv.circle(522, 880, 15, GOLD)
    cv.line((468, 950), (456, 972), 7, GOLD_DK)
    cv.line((516, 950), (528, 972), 7, GOLD_DK)

    # foreground pines framing the corners, strung with lights
    pine(cv, 26, 1024, 330)
    pine(cv, 1002, 1024, 360)
    for base_x, base_y, flip in ((26, 1024, 1), (1002, 1024, -1)):
        for i in range(9):
            t = i / 8
            x = base_x + flip * (86 - 62 * t) * math.sin(t * 9.0)
            y = base_y - 40 - t * 250
            col = [RED, GOLD, C(90, 200, 255), C(120, 255, 160)][i % 4]
            cv.circle(x, y, 11, C(col[0], col[1], col[2], 80))
            cv.circle(x, y, 6, col)

    # falling snow, a few big soft flakes in front
    for _ in range(150):
        x, y = rng.uniform(0, OUT_W), rng.uniform(0, OUT_H)
        cv.circle(x, y, rng.uniform(2, 5), C(255, 255, 255, rng.randint(110, 230)))
    for _ in range(14):
        x, y = rng.uniform(0, OUT_W), rng.uniform(0, OUT_H)
        s = rng.uniform(9, 15)
        for a in (0, math.pi / 3, 2 * math.pi / 3):
            cv.line((x - s * math.cos(a), y - s * math.sin(a)),
                    (x + s * math.cos(a), y + s * math.sin(a)), 3,
                    C(255, 255, 255, 200))

    # gentle vignette
    for i in range(26):
        a = int(70 * (1 - i / 26))
        cv.rect(0, i * 2, OUT_W, 2, C(10, 12, 40, a // 2))
        cv.rect(0, OUT_H - 2 - i * 2, OUT_W, 2, C(10, 12, 40, a // 2))
        cv.rect(i * 2, 0, 2, OUT_H, C(10, 12, 40, a // 2))
        cv.rect(OUT_W - 2 - i * 2, 0, 2, OUT_H, C(10, 12, 40, a // 2))
    return cv


def main():
    out = os.environ.get("ENTRY_OUT") or (sys.argv[1] if len(sys.argv) > 1
                                          else "/output/entry.png")
    parent = os.path.dirname(os.path.abspath(out))
    os.makedirs(parent, exist_ok=True)
    cv = draw()
    size = write_png(out, cv.downsample(), OUT_W, OUT_H)
    print(f"wrote {out} ({OUT_W}x{OUT_H}, {size} bytes)")


if __name__ == "__main__":
    main()
