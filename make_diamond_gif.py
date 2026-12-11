"""Анимация: алмаз (diamond.obj) летает над аэропортом (airport.obj).

Нейросеть выдала только данные: airport.obj/.mtl (ландшафт) и trajectory.json
(временная сетка: центр фигуры, 3 угла ориентации, положение источника света,
положение наблюдателя и 3 угла взгляда для каждого отсчёта). Всё остальное -
собственный код ниже: чтение OBJ, преобразования, перспективная проекция,
отсечение, z-буфер, освещение по Блинну-Фонгу, карта теней, сборка GIF.

Запуск:  python make_diamond_gif.py
"""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import argparse, json, os, time
import numpy as np
from PIL import Image, ImageDraw


# ============================ преобразования ==================================
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_to_matrix(yaw, pitch, roll):
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll); углы в ГРАДУСАХ.

    Столбцы R - оси связанной системы в мировых координатах:
    R[:,0] - "вперёд", R[:,1] - "влево", R[:,2] - "вверх".
    Положительный pitch наклоняет ось "вперёд" ВНИЗ.
    """
    y, p, r = np.radians([yaw, pitch, roll])
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def look_angles(eye, target, roll=0.0):
    """Углы (yaw, pitch, roll) в градусах для взгляда из eye в target."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    yaw = np.degrees(np.arctan2(f[1], f[0]))
    pitch = -np.degrees(np.arcsin(np.clip(f[2], -1, 1)))
    return float(yaw), float(pitch), float(roll)


def look_matrix(eye, target, up=(0, 0, 1)):
    """Матрица ориентации камеры (столбцы: вперёд, влево, вверх) - для источника света."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross(up, f)
    left /= np.linalg.norm(left)
    u = np.cross(f, left)
    return np.stack([f, left, u], axis=1)


# ============================ OBJ / MTL =======================================
DEFAULT_MAT = {"kd": (0.7, 0.7, 0.7), "ks": 0.0, "ns": 10.0}


@dataclass
class Mesh:
    vertices: np.ndarray                 # (V,3)
    faces: np.ndarray                    # (F,3) - только треугольники
    face_mat: list                       # (F,) имя материала
    materials: dict = field(default_factory=dict)

    def triangles(self):
        return self.vertices[self.faces]  # (F,3,3)


def _load_mtl(path):
    mats, cur = {}, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            if p[0] == "newmtl":
                cur = p[1]
                mats[cur] = dict(DEFAULT_MAT)
            elif cur and p[0] == "Kd":
                mats[cur]["kd"] = tuple(map(float, p[1:4]))
            elif cur and p[0] == "Ks":
                mats[cur]["ks"] = float(np.mean(list(map(float, p[1:4]))))
            elif cur and p[0] == "Ns":
                mats[cur]["ns"] = float(p[1])
    return mats


def load_obj(path):
    """Читает v / f (форматы v, v/vt, v/vt/vn, отрицательные индексы),
    usemtl / mtllib. Многоугольники триангулируются веером."""
    verts, faces, fmat, mats = [], [], [], {}
    cur = "default"
    base = os.path.dirname(path)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            if p[0] == "v":
                verts.append([float(x) for x in p[1:4]])
            elif p[0] == "mtllib":
                mp = os.path.join(base, p[1])
                if os.path.exists(mp):
                    mats.update(_load_mtl(mp))
            elif p[0] == "usemtl":
                cur = p[1]
            elif p[0] == "f":
                idx = []
                for tok in p[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
                    fmat.append(cur)
    mats.setdefault("default", dict(DEFAULT_MAT))
    return Mesh(np.array(verts, float), np.array(faces, int), fmat, mats)


def _edge_count(faces):
    cnt = Counter()
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            cnt[frozenset(e)] += 1
    return cnt


def check_mesh(mesh):
    """Возвращает (число рёбер, ребёр с !=2 гранями) - замкнутая 2-многообразная сетка даёт 0."""
    cnt = _edge_count(mesh.faces)
    return len(cnt), sum(1 for v in cnt.values() if v != 2)


def repair_convex(mesh, eps=1e-6):
    """Лечение ВЫПУКЛОЙ сетки.

    1) удаляем внутренние грани: у грани выпуклого тела все вершины лежат
       по одну сторону от её плоскости ("опорная плоскость");
    2) заклеиваем дыры, образованные треугольными циклами граничных рёбер.
    """
    V, F = mesh.vertices, mesh.faces
    keep = []
    for i, (a, b, c) in enumerate(F):
        n = np.cross(V[b] - V[a], V[c] - V[a])
        if np.linalg.norm(n) < eps:
            continue
        d = (V - V[a]) @ n
        if d.max() <= eps or d.min() >= -eps:
            keep.append(i)
    removed = [i for i in range(len(F)) if i not in keep]
    faces = [tuple(F[i]) for i in keep]
    mats = [mesh.face_mat[i] for i in keep]

    cnt = _edge_count(faces)
    nxt = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if cnt[frozenset((u, v))] == 1:
                nxt[v] = u                      # обратное направление
    added = []
    for start in list(nxt):
        loop, cur = [start], nxt.get(start)
        while cur is not None and cur != start and len(loop) < 4:
            loop.append(cur)
            cur = nxt.get(cur)
        if cur == start and len(loop) == 3 and tuple(sorted(loop)) not in {tuple(sorted(f)) for f in faces}:
            faces.append(tuple(loop))
            mats.append(mats[0] if mats else "default")
            added.append(tuple(loop))
    return Mesh(V, np.array(faces, int), mats, mesh.materials), removed, added


# ============================ растеризатор ====================================
def clip_near(tris, ids, near):
    """Отсечение треугольников по плоскости x = near (Сазерленд-Ходжман)."""
    inside = tris[:, :, 0] >= near
    n_in = inside.sum(1)
    full = n_in == 3
    out, oid = [tris[full]], [ids[full]]
    extra, eid = [], []
    for i in np.nonzero((n_in > 0) & (n_in < 3))[0]:
        t = tris[i]
        poly = []
        for a in range(3):
            P, Q = t[a], t[(a + 1) % 3]
            pin, qin = P[0] >= near, Q[0] >= near
            if pin:
                poly.append(P)
            if pin != qin:
                poly.append(P + (near - P[0]) / (Q[0] - P[0]) * (Q - P))
        for k in range(1, len(poly) - 1):
            extra.append([poly[0], poly[k], poly[k + 1]])
            eid.append(ids[i])
    if extra:
        out.append(np.array(extra))
        oid.append(np.array(eid, dtype=ids.dtype))
    return np.concatenate(out), np.concatenate(oid)


def rasterize(tris, ids, f, cx, cy, W, H, chunk=160):
    """Растеризует треугольники (в системе камеры). Возвращает
    (depth[H,W] - глубина x в системе камеры, idbuf[H,W] - индекс исходного треугольника)."""
    depth = np.full((H, W), np.inf)
    idb = np.full((H, W), -1, np.int32)
    if len(tris) == 0:
        return depth, idb
    x = tris[:, :, 0]
    sx = cx - f * tris[:, :, 1] / x
    sy = cy - f * tris[:, :, 2] / x
    A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(B - A, C - A)
    k = (n * A).sum(1)
    x0s = np.clip(np.floor(sx.min(1)), 0, W).astype(int)
    x1s = np.clip(np.ceil(sx.max(1)), 0, W).astype(int)
    y0s = np.clip(np.floor(sy.min(1)), 0, H).astype(int)
    y1s = np.clip(np.ceil(sy.max(1)), 0, H).astype(int)

    for i in range(len(tris)):
        x0, x1, y0, y1 = x0s[i], x1s[i], y0s[i], y1s[i]
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = sx[i], sy[i]
        area = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
        if abs(area) < 1e-9:
            continue
        sg = 1.0 if area > 0 else -1.0
        # рёберные функции E = a*x + b*y + c
        ea = [-(Y[(j + 1) % 3] - Y[j]) * sg for j in range(3)]
        eb = [(X[(j + 1) % 3] - X[j]) * sg for j in range(3)]
        ec = [(-(X[(j + 1) % 3] - X[j]) * Y[j] + (Y[(j + 1) % 3] - Y[j]) * X[j]) * sg
              for j in range(3)]
        n0, n1, n2 = n[i]
        xs = np.arange(x0, x1) + 0.5
        dy = -(xs - cx) / f
        den_x = n0 + n1 * dy
        for ys0 in range(y0, y1, chunk):
            ys1 = min(ys0 + chunk, y1)
            ys = np.arange(ys0, ys1) + 0.5
            dz = -(ys - cy) / f
            ins = None
            for j in range(3):
                e = ea[j] * xs[None, :] + (eb[j] * ys + ec[j])[:, None]
                ins = (e >= 0) if ins is None else (ins & (e >= 0))
            if not ins.any():
                continue
            den = den_x[None, :] + (n2 * dz)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = k[i] / den
            dv = depth[ys0:ys1, x0:x1]
            m = ins & (t > 0) & (t < dv)
            if m.any():
                dv[m] = t[m]
                idb[ys0:ys1, x0:x1][m] = ids[i]
    return depth, idb


# ============================ рендер кадра ====================================
SKY_H = np.array([0.78, 0.86, 0.95])      # цвет неба у горизонта (он же цвет тумана)
SKY_Z = np.array([0.30, 0.52, 0.85])      # цвет неба в зените
LIGHT_COL = np.array([1.0, 0.95, 0.86])
LIGHT_I, FOG_K, GAMMA = 3.0, 1.0 / 9000.0, 2.2
NEAR = 1.0


def srgb2lin(c):
    return np.power(c, GAMMA)


class Scene:
    def __init__(self, paths, traj):
        meta = traj["meta"]
        self.meta, self.frames = meta, traj["frames"]
        land = load_obj(paths["airport"])
        self.land_tris = land.triangles()
        self.land_kd = np.array([land.materials[m]["kd"] for m in land.face_mat])
        self.land_ks = np.array([land.materials[m]["ks"] for m in land.face_mat])
        self.land_ns = np.array([land.materials[m]["ns"] for m in land.face_mat])

        dia = load_obj(paths["diamond"])
        e0, bad0 = check_mesh(dia)
        dia, removed, added = repair_convex(dia)      # в diamond.obj есть дефектные грани
        self.repair_info = (bad0, removed, added, check_mesh(dia))
        self.dia_v = dia.vertices * meta["object"]["scale"]
        self.dia_f = dia.faces
        mt = meta["object"]["material"]
        nd = len(self.dia_f)
        self.dia_kd = np.tile(mt["kd"], (nd, 1))
        self.dia_ks = np.full(nd, mt["ks"])
        self.dia_ns = np.full(nd, mt["ns"])

        self.kd = srgb2lin(np.vstack([self.land_kd, self.dia_kd]))
        self.ks = np.r_[self.land_ks, self.dia_ks]
        self.ns = np.r_[self.land_ns, self.dia_ns]


_S = None


def _init(paths):
    global _S
    _S = Scene(paths, json.load(open(paths["trajectory"], encoding="utf-8")))


def render_frame(args):
    k, W, H, SS, SM = args
    S = _S
    fr = S.frames[k]
    fov = np.radians(S.meta["fov_deg"])
    Wr, Hr = W * SS, H * SS
    f = (Wr / 2) / np.tan(fov / 2)
    cx, cy = Wr / 2, Hr / 2

    # --- 1. мировые координаты треугольников (преобразование модели) ----------
    o = fr["object"]
    Ro = euler_to_matrix(**o["angles_deg"])
    dv = S.dia_v @ Ro.T + np.array(o["center"])
    tris_w = np.concatenate([S.land_tris, dv[S.dia_f]])
    T = len(tris_w)
    ids = np.arange(T)
    nrm = np.cross(tris_w[:, 1] - tris_w[:, 0], tris_w[:, 2] - tris_w[:, 0])
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(nl, 1e-12)

    # --- 2. вид из камеры наблюдателя ------------------------------------------
    eye = np.array(fr["camera"]["position"])
    Rc = euler_to_matrix(**fr["camera"]["angles_deg"])
    tc = (tris_w - eye) @ Rc
    ct, ci = clip_near(tc, ids, NEAR)
    depth, idb = rasterize(ct, ci, f, cx, cy, Wr, Hr)

    # --- 3. карта теней из точки источника света ---------------------------------
    Lp = np.array(fr["light"]["position"])
    RL = look_matrix(Lp, (0, 0, 0))
    fl = (SM / 2) / np.tan(np.radians(50))
    tl = (tris_w - Lp) @ RL
    lt, li = clip_near(tl, ids, NEAR)
    smap, _ = rasterize(lt, li, fl, SM / 2, SM / 2, SM, SM)

    # --- 4. отложенное затенение -------------------------------------------------
    jj, ii = np.meshgrid(np.arange(Wr) + 0.5, np.arange(Hr) + 0.5)
    dcam = np.stack([np.ones_like(jj), -(jj - cx) / f, -(ii - cy) / f], -1)   # лучи
    dw = dcam @ Rc.T
    dw /= np.linalg.norm(dw, axis=-1, keepdims=True)

    # небо (+ диск источника света)
    elev = np.clip(dw[..., 2], 0, 1)
    img = SKY_H + (SKY_Z - SKY_H) * np.power(elev, 0.6)[..., None]
    toL = (Lp - eye) / np.linalg.norm(Lp - eye)
    glare = np.clip((dw @ toL - 0.9985) / 0.0015, 0, 1)[..., None]
    img = img + glare * (np.array([1.0, 0.98, 0.9]) - img)
    img = srgb2lin(img)

    m = idb >= 0
    t = depth[m]
    tid = idb[m]
    pc = dcam[m] * t[:, None]
    P = eye + pc @ Rc.T
    N = nrm[tid]
    V = eye - P
    dist = np.linalg.norm(V, axis=1)
    V /= dist[:, None]
    N = np.where(((N * V).sum(1) < 0)[:, None], -N, N)        # двусторонняя поверхность
    Lv = Lp - P
    Ld = np.linalg.norm(Lv, axis=1)
    L = Lv / Ld[:, None]
    ndl = np.clip((N * L).sum(1), 0, 1)

    # тени: нормальное смещение + PCF 3x3
    Ps = P + N * (2.5 + 0.0015 * Ld)[:, None]
    q = (Ps - Lp) @ RL
    ok = q[:, 0] > NEAR
    qx = np.where(ok, q[:, 0], 1.0)
    u = np.floor(SM / 2 - fl * q[:, 1] / qx).astype(int)
    v = np.floor(SM / 2 - fl * q[:, 2] / qx).astype(int)
    inside = ok & (u >= 1) & (u < SM - 1) & (v >= 1) & (v < SM - 1)
    lit = np.ones(len(P))
    idx = np.nonzero(inside)[0]
    acc = np.zeros(len(idx))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            acc += (q[idx, 0] - 1.5 <= smap[v[idx] + dy, u[idx] + dx])
    lit[idx] = acc / 9.0

    kd, ks, ns = S.kd[tid], S.ks[tid], S.ns[tid]
    Hh = L + V
    Hh /= np.linalg.norm(Hh, axis=1, keepdims=True)
    spec = ks * np.power(np.clip((N * Hh).sum(1), 0, 1), ns) * (ndl > 0)
    hemi = 0.5 + 0.5 * N[:, 2]
    amb = (srgb2lin(np.array([0.30, 0.34, 0.28])) * (1 - hemi)[:, None]
           + srgb2lin(SKY_Z * 0.9) * hemi[:, None]) * 0.42
    col = kd * (amb + LIGHT_I * (ndl * lit)[:, None] * LIGHT_COL) \
        + LIGHT_I * (spec * lit)[:, None] * LIGHT_COL
    fog = np.exp(-dist * FOG_K)[:, None]
    col = col * fog + srgb2lin(SKY_H) * (1 - fog)
    img[m] = col

    img = 1.0 - np.exp(-1.1 * img)                              # тональное отображение
    img = np.power(np.clip(img, 0, 1), 1 / GAMMA)
    img = img.reshape(H, SS, W, SS, 3).mean((1, 3))              # SSAA
    return (img * 255 + 0.5).astype(np.uint8)


def build_gif(frames, path, dt, hud_times):
    imgs = []
    for a, tt in zip(frames, hud_times):
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        d.rectangle([4, 4, 96, 18], fill=(0, 0, 0))
        d.text((8, 6), f"t = {tt:4.1f} s", fill=(255, 255, 255))
        imgs.append(im)
    # единая палитра по нескольким кадрам - без мерцания цветов
    sample = imgs[:: max(1, len(imgs) // 8)]
    wd, ht = imgs[0].size
    mont = Image.new("RGB", (wd, ht * len(sample)))
    for i, s in enumerate(sample):
        mont.paste(s, (0, i * ht))
    pal = mont.quantize(256, method=Image.MEDIANCUT, dither=Image.NONE)
    q = [im.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for im in imgs]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(dt * 1000), loop=0,
              optimize=False, disposal=1)


def main():
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Алмаз над аэропортом: собственный 3D-рендер -> GIF")
    ap.add_argument("--diamond", default=str(base / "diamond.obj"), help="Путь к diamond.obj")
    ap.add_argument("--airport", default=str(base / "airport.obj"), help="Путь к airport.obj (рядом airport.mtl)")
    ap.add_argument("--trajectory", default=str(base / "trajectory.json"), help="Временная сетка (JSON)")
    ap.add_argument("--output", default="diamond_in_airport.gif")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--ssaa", type=int, default=2, help="Сглаживание: n x n подпикселей")
    ap.add_argument("--shadow-res", type=int, default=1536, help="Разрешение карты теней")
    ap.add_argument("--frames", default="", help="Номера отсчётов, например 0,30,60 (по умолчанию все)")
    ap.add_argument("--png-dir", default="", help="Дополнительно сохранить кадры в PNG")
    ap.add_argument("--workers", type=int, default=1, help="Число процессов")
    a = ap.parse_args()

    out_path = Path(a.output)
    if not out_path.is_absolute():
        out_path = base / out_path
    paths = {"diamond": a.diamond, "airport": a.airport, "trajectory": a.trajectory}
    for p in paths.values():
        if not Path(p).exists():
            raise FileNotFoundError(f"Не найден файл: {p}")

    traj = json.load(open(a.trajectory, encoding="utf-8"))
    _init(paths)
    bad0, removed, added, (_, bad1) = _S.repair_info
    print(f"diamond.obj: рёбер с != 2 гранями: {bad0} -> {bad1}; удалены внутренние грани "
          f"{[r + 1 for r in removed]}, добавлены {[tuple(int(x) + 1 for x in t) for t in added]}")
    ks = [int(x) for x in a.frames.split(",")] if a.frames else list(range(len(traj["frames"])))
    jobs = [(k, a.width, a.height, a.ssaa, a.shadow_res) for k in ks]
    t0 = time.time()
    out = []
    if a.workers > 1:
        import multiprocessing as mp
        with mp.Pool(a.workers, initializer=_init, initargs=(paths,)) as pool:
            for i, r in enumerate(pool.imap(render_frame, jobs)):
                out.append(r)
                if (i + 1) % 4 == 0 or i == len(jobs) - 1:
                    print(f"Обработано кадров: {i + 1}/{len(jobs)}")
    else:
        for i, j in enumerate(jobs):
            out.append(render_frame(j))
            if (i + 1) % 4 == 0 or i == len(jobs) - 1:
                print(f"Обработано кадров: {i + 1}/{len(jobs)}")
    if a.png_dir:
        os.makedirs(a.png_dir, exist_ok=True)
        for k, im in zip(ks, out):
            Image.fromarray(im).save(os.path.join(a.png_dir, f"frame_{k:03d}.png"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    build_gif(out, str(out_path), traj["meta"]["dt"], [traj["frames"][k]["t"] for k in ks])
    print(f"GIF сохранён: {out_path} ({os.path.getsize(out_path) / 1e6:.1f} МБ, {time.time() - t0:.0f} с)")


if __name__ == "__main__":
    main()
