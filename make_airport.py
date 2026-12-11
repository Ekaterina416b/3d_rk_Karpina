"""Генерация ландшафта «аэропорт»: airport.obj + airport.mtl.

Оси: X - вдоль ВПП, Y - на север, Z - вверх. Единицы - те же, что у diamond.obj.
Это «ответ нейросети» (данные); изображения этот скрипт не строит.
"""
import numpy as np, pathlib

OUT = pathlib.Path(__file__).resolve().parent
MATS = {  # Kd, Ks, Ns
    "grass":    ((0.27, 0.42, 0.20), 0.02, 8),
    "asphalt":  ((0.17, 0.17, 0.19), 0.06, 20),
    "apron":    ((0.30, 0.30, 0.32), 0.05, 20),
    "paint":    ((0.92, 0.92, 0.90), 0.05, 10),
    "yellow":   ((0.90, 0.75, 0.15), 0.05, 10),
    "wall":     ((0.80, 0.78, 0.72), 0.10, 20),
    "glass":    ((0.10, 0.20, 0.32), 0.60, 90),
    "roof":     ((0.35, 0.18, 0.15), 0.05, 10),
    "metal":    ((0.55, 0.58, 0.62), 0.30, 40),
    "tower":    ((0.88, 0.88, 0.86), 0.10, 20),
    "leaf":     ((0.10, 0.32, 0.12), 0.02, 8),
    "trunk":    ((0.30, 0.20, 0.12), 0.02, 8),
}
V, F = [], []  # F: (mat, (i,j,k))


def vtx(p):
    V.append(p)
    return len(V)


def quad(mat, a, b, c, d):
    ia, ib, ic, id_ = map(vtx, (a, b, c, d))
    F.append((mat, (ia, ib, ic)))
    F.append((mat, (ia, ic, id_)))


def rect(mat, x0, x1, y0, y1, z):
    quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def box(mat, x0, x1, y0, y1, z0, z1, bottom=False):
    quad(mat, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))      # верх
    quad(mat, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))      # юг
    quad(mat, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))      # восток
    quad(mat, (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))      # север
    quad(mat, (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))      # запад
    if bottom:
        quad(mat, (x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))


def gable(mat_roof, mat_wall, x0, x1, y0, y1, z0, z1, ridge):
    """Ангар: коробка высоты z1 + двускатная крыша с коньком вдоль X на высоте ridge."""
    box(mat_wall, x0, x1, y0, y1, z0, z1)
    ym = 0.5 * (y0 + y1)
    quad(mat_roof, (x0, y0, z1), (x1, y0, z1), (x1, ym, ridge), (x0, ym, ridge))
    quad(mat_roof, (x1, y1, z1), (x0, y1, z1), (x0, ym, ridge), (x1, ym, ridge))
    for x in (x0, x1):
        a, b, c = map(vtx, ((x, y0, z1), (x, y1, z1), (x, ym, ridge)))
        F.append((mat_wall, (a, b, c)))


def cone(mat, cx, cy, z0, r, h, n=7):
    top = vtx((cx, cy, z0 + h))
    ring = [vtx((cx + r * np.cos(2 * np.pi * i / n), cy + r * np.sin(2 * np.pi * i / n), z0))
            for i in range(n)]
    for i in range(n):
        F.append((mat, (ring[i], ring[(i + 1) % n], top)))


# --- земля и покрытия (слои по Z, чтобы не было z-fighting) -----------------
rect("grass", -20000, 20000, -20000, 20000, 0.0)
rect("asphalt", -1000, 1000, -50, 50, 0.6)                 # ВПП 2000 x 100
rect("asphalt", -700, 700, -280, -240, 0.6)                # рулёжная дорожка
for xc in (-600, 0, 600):                                  # соединения ВПП - РД
    rect("asphalt", xc - 20, xc + 20, -240, -50, 0.6)
rect("apron", -520, 520, -540, -280, 0.6)                  # перрон
# разметка
for i in range(25):                                        # осевая пунктирная
    x = -940 + i * 78
    rect("paint", x, x + 40, -2.5, 2.5, 1.2)
for sgn in (-1, 1):                                        # боковые линии
    rect("paint", -1000, 1000, sgn * 46, sgn * 46 + 2, 1.2)
for sgn in (-1, 1):                                        # «зебра» порогов
    xs = sgn * 985
    for j in range(-4, 4):
        y = (j + 0.5) * 11
        rect("paint", min(xs, xs - sgn * 45), max(xs, xs - sgn * 45), y - 3, y + 3, 1.2)
rect("yellow", -700, 700, -261, -259, 1.2)                 # ось РД
for xc in (-600, 0, 600):
    rect("yellow", xc - 1, xc + 1, -240, -50, 1.2)
for xc in range(-420, 421, 140):                           # стоянки на перроне
    rect("paint", xc - 1.5, xc + 1.5, -520, -300, 1.2)

# --- здания -------------------------------------------------------------------
box("wall", -350, 350, -720, -600, 0, 60)                  # терминал
box("roof", -360, 360, -730, -590, 60, 66)
quad("glass", (-330, -599.6, 14), (330, -599.6, 14), (330, -599.6, 44), (-330, -599.6, 44))
box("wall", -45, 45, -600, -380, 0, 36)                    # пирс
box("roof", -50, 50, -600, -375, 36, 41)
for xc in (-200, 200):
    box("wall", xc - 30, xc + 30, -600, -430, 0, 30)
    box("roof", xc - 34, xc + 34, -600, -425, 30, 34)
# диспетчерская вышка
box("tower", 440, 470, -680, -650, 0, 125)
box("glass", 425, 485, -695, -635, 125, 152)
box("roof", 420, 490, -700, -630, 152, 160)
box("metal", 453, 457, -667, -663, 160, 185)
# ангары
gable("roof", "metal", -950, -760, -520, -400, 0, 42, 70)
gable("roof", "metal", -950, -760, -380, -300, 0, 36, 60)
gable("roof", "metal", 620, 880, -520, -400, 0, 45, 75)

# --- деревья (детерминированно) -------------------------------------------------
rng = np.random.default_rng(7)
placed = 0
while placed < 45:
    x, y = rng.uniform(-1500, 1500), rng.uniform(-1200, 1300)
    if abs(y) < 120 or (-320 < y < -230 and abs(x) < 760):       # не на ВПП/РД
        continue
    if -1000 < x < 1000 and -800 < y < -260:                     # не на перроне/зданиях
        continue
    if abs(x) > 960 and abs(y) < 300:                            # не на торцах
        continue
    h = rng.uniform(25, 48)
    box("trunk", x - 2, x + 2, y - 2, y + 2, 0, 9)
    cone("leaf", x, y, 6, 0.38 * h, h)
    placed += 1

# --- запись ---------------------------------------------------------------------
with open(OUT / "airport.mtl", "w") as fh:
    for k, (kd, ks, ns) in MATS.items():
        fh.write(f"newmtl {k}\nKd {kd[0]} {kd[1]} {kd[2]}\nKs {ks} {ks} {ks}\nNs {ns}\n\n")
with open(OUT / "airport.obj", "w") as fh:
    fh.write("# airport landscape, generated by NN (see README)\nmtllib airport.mtl\n")
    for p in V:
        fh.write("v %.3f %.3f %.3f\n" % tuple(p))
    cur = None
    for m, t in F:
        if m != cur:
            fh.write(f"usemtl {m}\n")
            cur = m
        fh.write("f %d %d %d\n" % t)
print(len(V), "vertices,", len(F), "triangles")
