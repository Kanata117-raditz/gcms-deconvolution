"""デコンボリューション。Stein (1999) JASMS 10:770 の考え方に基づく独自実装。

1. ノイズ係数を推定  2. 各m/zの極大と鋭さを求める  3. 同時に極大になるイオン群を成分とみなす
4. 鋭いイオンからモデルピークを作る  5. 隣接成分と直線ベースラインを含む最小二乗で純スペクトルを得る
"""
from dataclasses import dataclass

import numpy as np

from .data import DataError

# 山の高さがノイズの標準偏差の何倍あれば極大とみなすか
SENS = {"low": 10.0, "medium": 6.5, "high": 5.0}
RES = {"low": 2.0, "medium": 1.2, "high": 0.8}


@dataclass
class Component:
    scan: float
    rt: float
    mz: np.ndarray
    inten: np.ndarray
    area: float
    purity: float
    sn: float
    width: float           # 半値幅（スキャン）
    models: list
    start: int
    shape: np.ndarray
    manual: str = ""       # 手動減算の条件（自動検出なら空）
    raw: np.ndarray = None
    base: np.ndarray = None


def noise_factor(D):
    n = len(D) // 13
    if n == 0:
        return 1.0
    b = D[:n * 13].reshape(n, 13, -1)
    mean = b.mean(axis=1)
    dev = b - mean[:, None]
    cross = (np.signbit(dev[:, 1:]) != np.signbit(dev[:, :-1])).sum(axis=1)
    ok = (b.min(axis=1) > 0) & (cross >= 6)
    if ok.sum() < 10:
        return 1.0
    v = np.median(np.abs(dev), axis=1)[ok] / np.sqrt(mean[ok])
    return float(max(np.median(v) * 1.4826, 1e-3))   # 標準偏差に換算


def deskew(D, direction):
    """1スキャン内の測定時刻のずれを補正。down=高m/z→低m/z の順に走査。"""
    if direction == "none":
        return D
    n, w = D.shape
    f = np.linspace(-0.5, 0.5, w) * (1 if direction == "up" else -1)
    k = np.sign(f).astype(int)
    a = np.abs(f)
    fwd = np.vstack([D[1:], D[-1:]])
    back = np.vstack([D[:1], D[:-1]])
    # 時刻 i の値を、実測時刻 i+f の系列から線形補間
    return np.where(k > 0, D * (1 - a) + back * a, D * (1 - a) + fwd * a)


def find_maxima(D, nf, thr, W):
    n = len(D)
    c = np.zeros(D.shape, bool)
    c[1:-1] = (D[1:-1] > D[:-2]) & (D[1:-1] >= D[2:])
    s, m = np.nonzero(c)
    h = D[s, m]
    noise = nf * np.sqrt(h)
    keep = h > thr * noise
    s, m, h, noise = s[keep], m[keep], h[keep], noise[keep]
    sharp, good = np.zeros(len(s)), np.ones(len(s), bool)
    for side in (-1, 1):
        alive, drop, rate = np.ones(len(s), bool), np.zeros(len(s)), np.zeros(len(s))
        for k in range(1, W + 1):
            j = s + side * k
            alive &= (j >= 0) & (j < n)
            v = D[np.clip(j, 0, n - 1), m]
            alive &= v <= h
            d = np.where(alive, h - v, 0)
            drop = np.maximum(drop, d)
            rate = np.maximum(rate, d / (k * noise))
        good &= drop > thr * noise
        sharp += rate / 2
    s, m, h, sharp = s[good], m[good], h[good], sharp[good]
    l, r = D[s - 1, m], D[s + 1, m]
    den = l - 2 * h + r
    x = s + np.where(den < 0, 0.5 * (l - r) / np.where(den < 0, den, 1), 0)
    return x, m, sharp


def _density(x, sharp, n):
    g = np.bincount(np.clip(np.round(x * 10).astype(int), 0, n * 10 - 1), weights=sharp, minlength=n * 10)
    return np.convolve(g, np.bartlett(13), "same")


def model_peak(D, ions, apex, W):
    y = D[:, ions].sum(axis=1)
    c = int(round(apex))
    lo0, hi0 = max(0, c - 1), min(len(y) - 1, c + 1)
    c = lo0 + int(np.argmax(y[lo0:hi0 + 1]))

    def walk(step):
        best = i = c
        for _ in range(2 * W):
            i += step
            if not 0 <= i < len(y):
                break
            if y[i] < y[best]:
                best = i
            elif y[i] > y[best] + 0.05 * y[c]:
                break
            if y[i] <= 0.01 * y[c]:
                break
        return best
    a, b = walk(-1), walk(1)
    if b - a < 3:
        return None
    seg = y[a:b + 1] - np.linspace(y[a], y[b], b - a + 1)
    seg = np.clip(seg, 0, None)
    if seg.max() <= 0:
        return None
    return a, seg / seg.max()


def _fwhm(s):
    p = int(np.argmax(s))
    l = next((i for i in range(p, -1, -1) if s[i] < 0.5), None)
    r = next((i for i in range(p, len(s)) if s[i] < 0.5), None)
    left = p - (l + (0.5 - s[l]) / (s[l + 1] - s[l])) if l is not None else p
    right = (r - (0.5 - s[r]) / (s[r - 1] - s[r])) - p if r is not None else len(s) - 1 - p
    return float(left + right)


def subtract(run, top, tails, nf=None):
    """手動のバックグラウンド減算。top と tails は (開始分, 終了分)。範囲はスキャン平均。

    裾がピークの両側にあればm/zごとに直線で結んだ値を、片側だけならその平均を引く。
    """
    t = run.times

    def scans(r):
        a, b = sorted(map(float, r))
        if not (np.isfinite(a) and np.isfinite(b)) or b < t[0] or a > t[-1]:
            raise DataError("選んだ位置が測定範囲の外です。")
        i, j = np.searchsorted(t, a), np.searchsorted(t, b, "right")
        if j <= i:
            i = int(np.argmin(np.abs(t - (a + b) / 2)))
            j = i + 1
        return int(i), int(j)

    if not 1 <= len(tails) <= 2:
        raise DataError("裾は1か所か2か所を選んでください。")
    p, q = scans(top)
    zones = sorted(scans(r) for r in tails)
    if any(a < q and p < b for a, b in zones):
        raise DataError("ピークトップと裾が重なっています。離れた位置を選んでください。")
    D = run.matrix
    mid = lambda z: (z[0] + z[1] - 1) / 2
    c = mid((p, q))
    peak = D[p:q].mean(axis=0)
    level = [D[a:b].mean(axis=0) for a, b in zones]
    both = len(zones) == 2 and mid(zones[0]) < c < mid(zones[1])
    if both:
        x0, x1 = mid(zones[0]), mid(zones[1])
        w = (c - x0) / (x1 - x0)
        base = level[0] * (1 - w) + level[1] * w
        lo, hi = int(round(x0)), int(round(x1))
        line = np.interp(np.arange(lo, hi + 1), [x0, x1], [v.sum() for v in level])
    else:
        base = np.mean(level, axis=0)
        far = max(abs(mid(z) - c) for z in zones)
        lo, hi = max(0, int(round(c - far))), min(len(t) - 1, int(round(c + far)))
        line = np.full(hi - lo + 1, base.sum())
    diff = peak - base
    nf = noise_factor(D) if nf is None else nf
    noise = nf * np.sqrt(np.maximum(peak, 1) / (q - p) + base / sum(b - a for a, b in zones))
    keep = (diff > 2 * noise) & (diff > 0.001 * max(diff.max(), 0))
    if not keep.any() or (diff[keep] / noise[keep]).max() < 4:
        raise DataError("減算すると何も残りませんでした。ピークトップと裾の位置を選び直してください。")
    h = diff[keep]
    shape = np.clip(run.tic[lo:hi + 1] - line, 0, None)
    step = np.median(np.diff(t)) * 60
    span = lambda z: f"{t[z[0]]:.3f}" + (f"-{t[z[1] - 1]:.3f}" if z[1] - z[0] > 1 else "")
    return Component(c, float(np.interp(c, np.arange(len(t)), t)), np.nonzero(keep)[0] + run.mz0, h / h.max() * 999,
                     float(shape.sum() * step) if both else None, float(min(1, h.sum() / max(peak.sum(), 1))),
                     float((h / noise[keep]).max()), _fwhm(shape / shape.max()) if both and shape.max() > 0 else None,
                     [], lo, shape, f"トップ {span((p, q))} / 裾 " + ", ".join(map(span, zones)), peak, line)


def deconvolve(run, sensitivity="medium", resolution="medium", width=12, min_ions=2,
               direction="auto", exclude=()):
    raw = run.matrix.copy()
    for e in exclude:
        if 0 <= e - run.mz0 < raw.shape[1]:
            raw[:, e - run.mz0] = 0
    n, W, thr = len(raw), int(width), SENS[sensitivity]
    nf = noise_factor(raw)
    best = None
    for d in (("none", "down", "up") if direction == "auto" else (direction,)):
        D = deskew(raw, d)
        x, m, sharp = find_maxima(D, nf, thr, W)
        dens = _density(x, sharp, n)
        q = float((dens ** 2).sum())
        # わずかな差では補正しない
        if best is None or q > best[0] * 1.05:
            best = (q, d, D, x, m, sharp, dens)
    _, used, D, x, m, sharp, dens = best
    info = {"noise_factor": nf, "direction": used}
    if len(x) == 0:
        return [], info

    pk = np.nonzero((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:]))[0] + 1
    order, chosen = np.argsort(x), []
    xs = x[order]
    for p in pk[np.argsort(-dens[pk])]:
        t = p / 10
        # 強い成分のすぐ近くの弱い山は、その成分の揺らぎとみなす
        if any(abs(t - c) < RES[resolution] or (abs(t - c) < 3 and dens[p] < 0.08 * dc) for c, dc in chosen):
            continue
        sel = order[np.searchsorted(xs, t - 0.6):np.searchsorted(xs, t + 0.6, "right")]
        if len(np.unique(m[sel])) >= min_ions:
            chosen.append((t, dens[p]))

    comps = []
    for t, _ in sorted(chosen):
        sel = order[np.searchsorted(xs, t - 0.6):np.searchsorted(xs, t + 0.6, "right")]
        core = sel[np.abs(x[sel] - t) <= 0.35]
        core = core if len(core) else sel
        top = core[sharp[core] >= 0.75 * sharp[core].max()]
        mp = model_peak(D, np.unique(m[top]), t, W)
        if mp and _fwhm(mp[1]) >= 2:     # 1スキャン幅のスパイクは除く
            comps.append((t, mp[0], mp[1], np.unique(m[top])))

    out = []
    for i, (t, a, shape, ions) in enumerate(comps):
        lo, hi = max(0, a - 2), min(n, a + len(shape) + 2)
        cols = [np.linspace(1, 0, hi - lo), np.linspace(0, 1, hi - lo)]

        def place(a2, s2):
            v = np.zeros(hi - lo)
            u0, u1 = max(lo, a2), min(hi, a2 + len(s2))
            if u1 > u0:
                v[u0 - lo:u1 - lo] = s2[u0 - a2:u1 - a2]
            return v
        cols.append(place(a, shape))
        for j, (_, a2, s2, _) in enumerate(comps):
            if j != i and a2 < hi and a2 + len(s2) > lo:
                v = place(a2, s2)
                if v.max() > 0.05:
                    cols.append(v)
        X, Y = np.array(cols).T, D[lo:hi]
        coef = np.linalg.lstsq(X, Y, rcond=None)[0]
        # 負になった隣接成分・ベースラインを外して解き直す
        for _ in range(4):
            neg = coef < -1e-9
            neg[2] = False
            todo = neg.any(axis=0)
            if not todo.any():
                break
            active = ~(neg | (coef == 0))
            active[2] = True
            keys = np.packbits(active[:, todo], axis=0).T
            idx = np.nonzero(todo)[0]
            uniq, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = np.ravel(inv)
            for g in range(len(uniq)):
                ii = idx[inv == g]
                act = active[:, ii[0]]
                coef[:, ii] = 0
                coef[np.ix_(act, ii)] = np.linalg.lstsq(X[:, act], Y[:, ii], rcond=None)[0]
        c = coef[2]
        apex = a + int(np.argmax(shape))
        noise = nf * np.sqrt(np.maximum(D[apex], 1))
        keep = (c > noise) & (c > 0.001 * c.max())
        if keep.sum() < min_ions:
            continue
        mz, h = np.nonzero(keep)[0] + run.mz0, c[keep]
        rt = float(np.interp(t, np.arange(n), run.times))
        step = np.median(np.diff(run.times)) * 60
        out.append(Component(t, rt, mz, h / h.max() * 999, float(h.sum() * shape.sum() * step),
                             float(min(1, h.sum() / max(D[apex].sum(), 1))),
                             float((h / noise[keep]).max()), _fwhm(shape), [int(v + run.mz0) for v in ions],
                             a, shape * h.sum()))
    return out, info
