#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAMO DE FLORES EN NUBE DE PUNTOS  ·  estilo "diamond painting"
================================================================
Replica la animación del vídeo:
  1. Polvo de puntos que se ensambla: primero el papel de envolver (de abajo
     hacia arriba), luego el lazo, luego rosas, lirios y hojas.
  2. El ramo gira lentamente mientras una mariposa azul revolotea.
  3. La cámara hace zoom hacia un lirio y vuelve a alejarse.
  4. Todo se dibuja en una cuadrícula de celdas ("cuentas") con borde.

Dependencias:
    pip install numpy pygame pillow

Uso:
    python ramo_puntos.py                      # ventana en tiempo real
    python ramo_puntos.py --png frame.png --t 9.5
    python ramo_puntos.py --video ramo.mp4      # mp4 1080x1920 a 60 fps (requiere ffmpeg)
    python ramo_puntos.py --save frames/       # 15 s a 60 fps en PNG
        luego:  ffmpeg -framerate 60 -i frames/f_%04d.png -pix_fmt yuv420p ramo.mp4

Teclas (ventana):  ESPACIO pausa · R reinicia · ESC sale
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import time

import numpy as np

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
CELLS_W = 180          # celdas de ancho de la cuadrícula
CELLS_H = 320          # celdas de alto (9:16)
CELL = 2               # píxeles por celda
FPS = 244
DURATION = 15.0        # duración del ciclo (s)
BUILD_TIME = 3.0       # tiempo en el que se ensambla todo el ramo (s)
FOCAL = 440.0          # distancia focal (en celdas)
SEED = 7

PAPER_DARK = (176, 96, 122)
PAPER_LIGHT = (246, 188, 204)
BACKGROUND = (4, 4, 7)

CENTER = np.array([0.0, 1.8, 0.0], np.float32)       # punto al que mira la cámara
DOME_C = np.array([0.0, 2.0, 0.0], np.float32)       # centro de la cúpula de flores
DOME_R = np.array([1.22, 0.95, 1.22], np.float32)    # radios de la cúpula
LIGHT = np.array([-0.35, 0.55, 0.75], np.float32)
LIGHT /= np.linalg.norm(LIGHT)

ROSE_PALETTES = [
    ((150, 55, 78), (214, 108, 128)),     # rosa profundo
    ((190, 150, 112), (240, 222, 190)),   # beige / crema
    ((176, 78, 96), (232, 140, 150)),     # rosa empolvado
    ((120, 48, 70), (190, 90, 112)),      # burdeos
]


# ----------------------------------------------------------------------------
# Utilidades matemáticas
# ----------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float32) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    t = np.asarray(t, np.float32)
    if t.ndim >= 1:
        t = t[..., None]
    return a + (b - a) * t


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def basis(axis):
    """Dos vectores perpendiculares a `axis`."""
    helper = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = normalize(np.cross(axis, helper))
    e2 = np.cross(axis, e1)
    return e1, e2


def surface(fn, u, v, eps=1e-3):
    """Posiciones y normales (por diferencias finitas) de una superficie paramétrica."""
    p = fn(u, v)
    du = fn(u + eps, v) - p
    dv = fn(u, v + eps) - p
    return p, normalize(np.cross(du, dv))


def fib_dome(m, extra=1.12):
    """m direcciones repartidas (espiral de Fibonacci) sobre una media esfera."""
    i = np.arange(m) + 0.5
    phi = np.arccos(1.0 - i / m * extra)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)], -1)


class Cloud:
    """Acumula puntos: posición, normal, color y orden de aparición (0..1)."""

    def __init__(self):
        self._p, self._n, self._c, self._o = [], [], [], []

    def add(self, pos, nrm, col, order):
        pos = np.asarray(pos, np.float32)
        n = len(pos)
        nrm = np.array(np.broadcast_to(np.asarray(nrm, np.float32), (n, 3)))
        col = np.array(np.broadcast_to(np.asarray(col, np.float32), (n, 3)))
        order = np.array(np.broadcast_to(np.asarray(order, np.float32), (n,)))
        self._p.append(pos)
        self._n.append(nrm)
        self._c.append(col)
        self._o.append(order)

    def freeze(self):
        return tuple(np.concatenate(x).astype(np.float32) for x in (self._p, self._n, self._c, self._o))


# ----------------------------------------------------------------------------
# Geometría: papel, lazo, núcleo
# ----------------------------------------------------------------------------
def paper_fn(q, a):
    qm = 1.0 + 0.07 * np.sin(4 * a + 0.6) + 0.04 * np.sin(9 * a + 1.0)   # borde ondulado
    qq = q * qm
    fold = np.sin(7 * a + 2.5 * qq)
    r = (0.15 + 1.12 * qq ** 0.9) * (1 + 0.06 * fold * qq)
    y = 0.36 + 1.62 * qq
    return np.stack([r * np.sin(a), y, r * np.cos(a)], -1)


def build_paper(cloud, rng, k):
    n = int(80000 * k)
    a = rng.random(n) * 2 * np.pi
    q = rng.random(n) ** 0.65
    pos, nrm = surface(paper_fn, q, a)
    fold = np.sin(7 * a + 2.5 * q)
    tone = (0.62 + 0.10 * fold + 0.22 * smoothstep(0.35, 1.0, q)
            - 0.45 * np.exp(-(((q - 0.14) / 0.06) ** 2)))
    col = mix(PAPER_DARK, PAPER_LIGHT, np.clip(tone, 0, 1))
    col = mix(col, (255, 226, 232), 0.75 * smoothstep(0.975, 0.99, q))
    cloud.add(pos, nrm, col, 0.03 + 0.40 * q)

    # cola de papel por debajo del lazo (borde dentado)
    n2 = int(7000 * k)
    a2 = rng.random(n2) * 2 * np.pi
    u = rng.random(n2)
    ymin = 0.02 + 0.08 * np.abs(np.sin(3.5 * a2)) + 0.03 * np.sin(11 * a2)
    y = ymin + (0.38 - ymin) * u
    r = 0.09 + 0.17 * (1 - u) ** 1.5
    pos = np.stack([r * np.sin(a2), y, r * np.cos(a2)], -1)
    nrm = normalize(np.stack([np.sin(a2), 0.25 * np.ones(n2), np.cos(a2)], -1))
    tone = 0.58 + 0.12 * np.sin(6 * a2) + 0.15 * u
    col = mix(PAPER_DARK, PAPER_LIGHT, np.clip(tone, 0, 1))
    cloud.add(pos, nrm, col, 0.02 + 0.05 * u)


def build_bow(cloud, rng, k):
    ribbon_a, ribbon_b = (214, 206, 212), (250, 246, 248)
    o = 0.40

    # anillo que ata el papel
    n = int(2600 * k)
    th, ph = rng.random(n) * 2 * np.pi, rng.random(n) * 2 * np.pi
    R, rr = 0.20, 0.045
    pos = np.stack([(R + rr * np.cos(ph)) * np.sin(th) + 0.0,
                    0.37 + rr * np.sin(ph),
                    (R + rr * np.cos(ph)) * np.cos(th)], -1)
    nrm = np.stack([np.cos(ph) * np.sin(th), np.sin(ph), np.cos(ph) * np.cos(th)], -1)
    cloud.add(pos, nrm, mix(ribbon_a, ribbon_b, rng.random(n)), o + 0.06 * rng.random(n))

    # dos lazadas
    for sgn in (-1.0, 1.0):
        n = int(1800 * k)
        th, ph = rng.random(n) * 2 * np.pi, rng.random(n) * 2 * np.pi
        ce = np.array([sgn * 0.30, 0.47, 0.20])
        pu = np.stack([0.24 * np.cos(th), 0.15 * np.sin(th), np.zeros(n)], -1)
        nv = normalize(np.stack([0.15 * np.cos(th), 0.24 * np.sin(th), np.zeros(n)], -1))
        zz = np.array([0.0, 0.0, 1.0])
        pos = ce + pu + 0.04 * (np.cos(ph)[:, None] * nv + np.sin(ph)[:, None] * zz)
        nrm = np.cos(ph)[:, None] * nv + np.sin(ph)[:, None] * zz
        cloud.add(pos, nrm, mix(ribbon_a, ribbon_b, rng.random(n)), o + 0.06 * rng.random(n))

        # colas colgando
        n = int(900 * k)
        s, w = rng.random(n), rng.uniform(-1, 1, n)

        def tail(s, w, sgn=sgn):
            return np.stack([sgn * (0.06 + 0.13 * s) + w * 0.045,
                             0.34 - 0.36 * s,
                             0.20 + 0.04 * s + 0.0 * w], -1)

        pos, nrm = surface(tail, s, w)
        cloud.add(pos, nrm, mix(ribbon_a, ribbon_b, rng.random(n)), o + 0.06 * rng.random(n))


def build_core(cloud, rng, k):
    """Relleno oscuro bajo las flores para que no se vea el hueco."""
    n = int(16000 * k)
    u = normalize(rng.normal(size=(n, 3)))
    u[:, 1] = np.abs(u[:, 1])
    pos = DOME_C + u * (DOME_R * np.array([1.0, 0.86, 1.0]))
    col = mix((88, 34, 50), (46, 70, 44), rng.random(n))
    cloud.add(pos, u, col, 0.42 + 0.08 * rng.random(n))


# ----------------------------------------------------------------------------
# Geometría: flores
# ----------------------------------------------------------------------------
def build_rose(cloud, rng, c, n, R, pal, o0, k):
    e1, e2 = basis(n)
    npts = int(1800 * k)
    rn = rng.random(npts) ** 0.5
    al = rng.random(npts) * 2 * np.pi
    ph = rng.uniform(0, 6.28)

    def fn(rn, al):
        rip = np.sin(2 * al + 16 * rn + ph)
        rho = R * rn * (1 + 0.05 * rip)
        h = R * 0.85 * (1 - rn ** 1.7) + 0.045 * R * rip * rn
        return (c + (rho * np.cos(al))[:, None] * e1 + (rho * np.sin(al))[:, None] * e2
                + h[:, None] * n)

    pos, nrm = surface(fn, rn, al)
    rip = np.sin(2 * al + 16 * rn + ph)
    tone = 0.30 + 0.55 * rn ** 1.2 + 0.10 * rip
    col = mix(pal[0], pal[1], np.clip(tone, 0, 1))
    col = mix(col, np.array(pal[1]) * 1.08, 0.35 * smoothstep(0.82, 1.0, rn))
    col = col * (1 - 0.35 * smoothstep(0.7, 1.0, -rip))[:, None]      # sombra entre pétalos
    cloud.add(pos, nrm, np.clip(col, 0, 255), o0 + 0.05 * rng.random(npts))


def build_lily(cloud, rng, c, n, L, o0, k):
    e1, e2 = basis(n)
    roll = rng.uniform(0, 2 * np.pi)
    npet = int(900 * k)

    for j in range(6):
        beta = roll + j * np.pi / 3 + rng.uniform(-0.06, 0.06)
        outer = (j % 2 == 0)
        Wm = L * (0.30 if outer else 0.37)
        tilt = rng.uniform(0.9, 1.15)
        d = np.cos(beta) * e1 + np.sin(beta) * e2
        side = np.cross(n, d)

        def fn(s, w, d=d, side=side, Wm=Wm, tilt=tilt, j=j):
            along = L * s * 0.95
            lift = L * (0.50 * s - 0.62 * s * s) * tilt
            width = Wm * np.sin(np.pi * np.clip(s, 0, 1) ** 0.85)
            cup = 0.16 * L * w * w * np.clip(s * 3, 0, 1)
            ruf = 0.03 * L * np.sin(11 * s + 2 * j) * np.abs(w)
            return (c + d * along[:, None] + side * (w * width)[:, None]
                    + n * (lift + cup + ruf)[:, None])

        s = rng.random(npet) ** 0.85
        w = rng.uniform(-1, 1, npet)
        pos, nrm = surface(fn, s, w)

        body = mix((232, 70, 150), (250, 170, 205),
                   np.clip(smoothstep(0.1, 0.9, s) * 0.8 + 0.2 * np.abs(w) ** 1.5, 0, 1))
        rib = np.exp(-((w / 0.12) ** 2))
        body = mix(body, (205, 30, 110), 0.45 * rib * (1 - s * 0.5))
        body = mix(body, (252, 232, 240), 0.8 * smoothstep(0.72, 0.96, np.abs(w)))
        body = mix(body, (236, 238, 170), 0.9 * (1 - smoothstep(0.0, 0.30, s)))
        prob = 0.10 * (1 - smoothstep(0.2, 0.8, s)) * (1 - np.abs(w) ** 2)
        spots = (rng.random(npet) < prob) & (s > 0.15)
        body[spots] = (150, 18, 80)
        cloud.add(pos, nrm, np.clip(body, 0, 255), o0 + 0.05 * rng.random(npet))

    # estambres con anteras naranjas
    for kk in range(7):
        beta = roll + kk * np.pi / 3.5 + 0.3
        d = np.cos(beta) * e1 + np.sin(beta) * e2
        length = L * (0.65 if kk == 6 else rng.uniform(0.42, 0.52))
        u = rng.random(int(140 * k))

        def stamen(u, d=d, length=length):
            return c + d * (length * 0.9 * u)[:, None] + n * (L * (0.25 * u - 0.10 * u * u))[:, None]

        p = stamen(u)
        cloud.add(p, n, mix((205, 220, 170), (236, 240, 214), rng.random(len(u))), o0 + 0.05 * rng.random(len(u)))
        tip = stamen(np.array([1.0]))[0]
        m = int(80 * k)
        blob = tip + rng.normal(size=(m, 3)) * np.array([0.03, 0.03, 0.03]) * L
        colr = (200, 230, 160) if kk == 6 else (214, 96, 22)
        cloud.add(blob, normalize(rng.normal(size=(m, 3))),
                  mix(colr, (240, 150, 60), rng.random(m) * 0.5), o0 + 0.05 * rng.random(m))


def build_leaf(cloud, rng, c, n, Lf, o0, k):
    e1, e2 = basis(n)
    beta = rng.uniform(0, 2 * np.pi)
    d = np.cos(beta) * e1 + np.sin(beta) * e2
    side = np.cross(n, d)
    npts = int(900 * k)

    def fn(s, w):
        along = Lf * s
        width = 0.28 * Lf * np.sin(np.pi * np.clip(s, 0, 1) ** 0.8)
        lift = 0.30 * Lf * s - 0.35 * Lf * s * s + 0.05 * Lf * np.abs(w)
        return c + d * along[:, None] + side * (w * width)[:, None] + n * lift[:, None]

    s, w = rng.random(npts), rng.uniform(-1, 1, npts)
    pos, nrm = surface(fn, s, w)
    col = mix((24, 72, 44), (70, 140, 76), np.clip(0.3 + 0.7 * s * rng.random(npts), 0, 1))
    col = mix(col, (110, 170, 100), 0.5 * np.exp(-((w / 0.1) ** 2)))
    cloud.add(pos, nrm, col, o0 + 0.05 * rng.random(npts))


# ----------------------------------------------------------------------------
# Mariposa (se dibuja en espacio de cámara para que siempre mire a pantalla)
# ----------------------------------------------------------------------------
def build_butterfly(rng, k):
    X, Y, S, C = [], [], [], []

    def wing(n, th0, th1, Rfun, hind):
        th = rng.uniform(th0, th1, n)
        rr = np.sqrt(rng.random(n))
        r = Rfun(th) * rr
        x, y = r * np.cos(th), 0.05 + r * np.sin(th)
        tone = np.clip(smoothstep(0.05, 0.9, rr) * 0.8 + 0.2 * rng.random(n), 0, 1)
        dark, light = ((30, 70, 215), (95, 190, 255)) if hind else ((22, 80, 225), (105, 205, 255))
        col = mix(dark, light, tone)
        col = np.where((np.sin(th * 16) > 0.94)[:, None], col * 0.55, col)          # venas
        col = mix(col, (14, 18, 40), smoothstep(0.85, 0.93, rr))                    # borde oscuro
        dots = (rr > 0.93) & (rr < 0.985) & (rng.random(n) < 0.22)
        col[dots] = (235, 240, 255)                                                 # puntos blancos
        for sgn in (1.0, -1.0):
            X.append(x); Y.append(y); S.append(np.full(n, sgn)); C.append(col)

    n = int(1500 * k)
    wing(n, 0.10, 1.70, lambda t: 0.55 * (0.8 + 0.2 * np.sin(2 * t)), False)   # ala delantera
    wing(n, -1.40, 0.05, lambda t: 0.40 * (1 + 0.2 * np.cos(3 * t)), True)     # ala trasera

    nb = 220
    X.append(rng.normal(size=nb) * 0.012)
    Y.append(rng.uniform(-0.30, 0.32, nb))
    S.append(np.ones(nb))
    C.append(np.tile(np.array([[50, 52, 66]], np.float32), (nb, 1)))
    return (np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32),
            np.concatenate(S).astype(np.float32), np.concatenate(C).astype(np.float32))


# ----------------------------------------------------------------------------
# Escena y render
# ----------------------------------------------------------------------------
class Scene:
    def __init__(self, quality=1.0, seed=SEED):
        rng = np.random.default_rng(seed)
        k = quality
        cloud = Cloud()
        build_paper(cloud, rng, k)
        build_bow(cloud, rng, k)
        build_core(cloud, rng, k)

        # --- flores sobre la cúpula ---
        m = 56
        dirs = fib_dome(m)
        key = dirs[:, 1] * 0.6 + rng.random(m) * 0.7
        rank = np.argsort(np.argsort(key))
        lily_ids = set(range(2, m, 6))
        lilies = []
        for i in range(m):
            u = dirs[i]
            n = normalize(u / DOME_R)
            o0 = 0.46 + 0.50 * rank[i] / m
            if i in lily_ids:
                c = DOME_C + u * DOME_R * 1.07
                L = rng.uniform(0.50, 0.62)
                build_lily(cloud, rng, c, n, L, o0, k)
                lilies.append((c, n))
            else:
                c = DOME_C + u * DOME_R * rng.uniform(0.94, 1.0)
                pal = ROSE_PALETTES[rng.integers(len(ROSE_PALETTES))]
                build_rose(cloud, rng, c, n, rng.uniform(0.27, 0.36), pal, o0, k)

        # --- hojas entre las flores ---
        dl = fib_dome(20, 1.0)
        for i in range(20):
            u = normalize(dl[i] + rng.normal(size=3) * 0.12)
            n = normalize(u / DOME_R + rng.normal(size=3) * 0.25)
            build_leaf(cloud, rng, DOME_C + u * DOME_R * 1.03, n, rng.uniform(0.4, 0.6),
                       0.50 + 0.45 * rng.random(), k)

        self.P, self.N, self.C, self.O = cloud.freeze()
        cnt = len(self.P)
        self.S = (rng.normal(size=(cnt, 3)) * np.array([1.3, 1.0, 1.3])).astype(np.float32)
        self.dust = rng.random(cnt) < 0.035

        # lirio al que hace zoom la cámara: el más cercano a 45° de elevación
        best = min(lilies, key=lambda cn: abs(cn[1][1] - 0.70))
        self.lily_pos = best[0].astype(np.float32)
        self.lily_az = math.atan2(best[1][0], best[1][2])
        self.lily_elev = math.asin(float(np.clip(best[1][1], -1, 1)))

        self.bX, self.bY, self.bS, self.bC = build_butterfly(rng, k)
        self.bg = np.array(BACKGROUND, np.uint8)

        # máscara de "cuenta" de diamond painting
        tile = np.full((CELL, CELL), 128, np.uint16)          # 128 = brillo 1.0
        tile[0, :] = tile[:, 0] = 90
        tile[1, 1:-1] = tile[1:-1, 1] = 143
        self.tile = np.tile(tile, (CELLS_H, CELLS_W))[..., None]

    # --- cámara ---
    def camera(self, t):
        base = 0.55 * t + 0.4
        z = float(smoothstep(7.4, 9.0, t) - smoothstep(10.6, 12.6, t))
        face = -self.lily_az
        face += 2 * math.pi * round((base - face) / (2 * math.pi))
        yaw = base + (face - base) * z
        pitch = 0.18 + (self.lily_elev - 0.18) * z
        pivot = CENTER + (self.lily_pos - CENTER) * z
        dist = 8.4 + (2.2 - 8.4) * z
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
        return pivot, dist, Rx @ Ry

    @staticmethod
    def butterfly_world(t):
        k = float(smoothstep(0.0, 5.0, t))
        start = np.array([-2.6, 0.2, 0.8])
        hover = np.array([0.45 * math.sin(0.9 * t), 3.30 + 0.18 * math.sin(2.1 * t), 0.9 * math.cos(0.9 * t)])
        return (start + (hover - start) * k + np.array([0, 0.05 * math.sin(9 * t), 0])).astype(np.float32)

    # --- un fotograma ---
    def frame(self, t):
        pivot, dist, Rm = self.camera(t)

        # 1) ensamblado desde el polvo
        if t < BUILD_TIME + 1.4:
            e = smoothstep(0, 1, (t - self.O * BUILD_TIME) / 1.1)
            idx = np.nonzero((e > 0) | self.dust)[0]
            ev = e[idx]
            Pv = self.P[idx] + self.S[idx] * (1 - ev)[:, None]
            Cv = mix((170, 170, 190), self.C[idx], ev ** 0.5)
            fade = 0.35 + 0.65 * ev
            Nv = self.N[idx]
        else:
            Pv, Nv, Cv, fade = self.P, self.N, self.C, 1.0

        Pc = (Pv - pivot) @ Rm.T
        Nc = Nv @ Rm.T
        lam = np.abs(Nc @ LIGHT)
        inten = (0.38 + 0.80 * lam) * fade
        col = Cv * inten[:, None]

        # 2) mariposa
        ang = (0.15 + 0.85 * (0.5 + 0.5 * math.sin(2 * math.pi * 2.6 * t))) * 1.1
        sc = 0.75
        bc = (self.butterfly_world(t) - pivot) @ Rm.T
        bP = np.stack([bc[0] + self.bS * self.bX * math.cos(ang) * sc,
                       bc[1] + self.bY * sc,
                       bc[2] + np.abs(self.bX) * math.sin(ang) * 0.9 * sc], -1)
        Pc = np.concatenate([Pc, bP])
        col = np.concatenate([col, self.bC])

        # 3) proyección
        depth = dist - Pc[:, 2]
        ok = depth > 0.25
        dsafe = np.where(ok, depth, 1.0)
        sx = FOCAL * Pc[:, 0] / dsafe + CELLS_W / 2
        sy = CELLS_H / 2 - FOCAL * Pc[:, 1] / dsafe
        ix, iy = np.round(sx).astype(np.int32), np.round(sy).astype(np.int32)

        kk = int(0.9 * FOCAL * 0.013 / dist)          # tamaño del "splat" según el zoom
        ok &= (ix >= -kk) & (ix < CELLS_W + kk) & (iy >= -kk) & (iy < CELLS_H + kk)
        sel = np.nonzero(ok)[0]
        sel = sel[np.argsort(-depth[sel])]                    # de lejos a cerca (algoritmo del pintor)

        offs = np.array([(dx, dy) for dx in range(-kk, kk + 1) for dy in range(-kk, kk + 1)
                         if dx * dx + dy * dy <= kk * kk + 1], np.int32)
        xs = (ix[sel][:, None] + offs[None, :, 0]).ravel()
        ys = (iy[sel][:, None] + offs[None, :, 1]).ravel()
        cs = np.repeat(np.clip(col[sel], 0, 255).astype(np.uint8), len(offs), axis=0)
        m = (xs >= 0) & (xs < CELLS_W) & (ys >= 0) & (ys < CELLS_H)

        buf = np.empty((CELLS_H, CELLS_W, 3), np.uint8)
        buf[:] = self.bg
        buf[ys[m], xs[m]] = cs[m]

        # 4) efecto "cuentas"
        up = np.repeat(np.repeat(buf, CELL, 0), CELL, 1).astype(np.uint16) * self.tile
        return np.minimum(up >> 7, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Modos de ejecución
# ----------------------------------------------------------------------------
def save_png(img, path):
    from PIL import Image
    Image.fromarray(img).save(path)


def run_window(scene, fps=FPS):
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((CELLS_W * CELL, CELLS_H * CELL),
                                     pygame.SCALED | pygame.RESIZABLE)   # se ajusta a tu pantalla
    pygame.display.set_caption("Ramo de puntos")
    clock = pygame.time.Clock()
    t_off, paused, t_pause = time.perf_counter(), False, 0.0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                paused = not paused
                if paused:
                    t_pause = time.perf_counter() - t_off
                else:
                    t_off = time.perf_counter() - t_pause
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                t_off, paused = time.perf_counter(), False
        t = (t_pause if paused else time.perf_counter() - t_off) % DURATION
        img = scene.frame(t)
        surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(fps)
    pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="Ramo de flores en nube de puntos (estilo diamond painting)")
    ap.add_argument("--png", help="guarda un solo fotograma en este archivo")
    ap.add_argument("--t", type=float, default=12.0, help="segundo del fotograma para --png")
    ap.add_argument("--save", help="carpeta donde guardar todos los fotogramas")
    ap.add_argument("--fps", type=int, default=FPS, help="fotogramas por segundo (por defecto 60)")
    ap.add_argument("--video", help="exporta directamente un mp4 (necesita ffmpeg instalado)")
    ap.add_argument("--seconds", type=float, default=DURATION, help="segundos a exportar con --save / --video")
    ap.add_argument("--quality", type=float, default=1.0, help="multiplicador de puntos (0.4 = más rápido)")
    args = ap.parse_args()
    fps = args.fps

    print("Generando flores...")
    scene = Scene(quality=args.quality)
    print(f"{len(scene.P):,} puntos")

    if args.png:
        save_png(scene.frame(args.t), args.png)
        print("Guardado", args.png)
    elif args.video:
        total = int(args.seconds * fps)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{CELLS_W * CELL}x{CELLS_H * CELL}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
               "-pix_fmt", "yuv420p", args.video]
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(total):
            ff.stdin.write(scene.frame(i / fps).tobytes())
            print(f"\r{i + 1}/{total}", end="", flush=True)
        ff.stdin.close()
        ff.wait()
        print("\nListo:", args.video)
    elif args.save:
        os.makedirs(args.save, exist_ok=True)
        total = int(args.seconds * fps)
        for i in range(total):
            save_png(scene.frame(i / fps), os.path.join(args.save, f"f_{i:04d}.png"))
            print(f"\r{i + 1}/{total}", end="", flush=True)
        print("\nListo. Para crear el vídeo:\n  ffmpeg -framerate %d -i %s/f_%%04d.png -pix_fmt yuv420p ramo.mp4" % (fps, args.save))
    else:
        run_window(scene, fps)


if __name__ == "__main__":
    main()
