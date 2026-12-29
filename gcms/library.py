"""MSL / MSP ライブラリの読み込みとスペクトル検索"""
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .data import DataError, nominal

NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
MAXMZ = 2000


@dataclass
class Entry:
    name: str
    mz: np.ndarray
    inten: np.ndarray      # 最大=999
    cas: str = ""
    formula: str = ""
    ri: float = None
    rt: float = None
    comment: str = ""
    source: str = ""
    smiles: str = ""
    mw: float = None
    key: str = ""          # 同じ化合物をまとめるためのキー


def read_text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _number(s):
    m = re.search(r"SemiStdNP=(" + NUM + ")", s) or re.search(NUM, s)
    if not m:
        return None
    x = float(m.group(1) if m.lastindex else m.group(0))
    return x if x > 0 else None


def _peaks(line):
    if "(" in line and re.search(r"\(\s*" + NUM, line):
        return [(float(a), float(b)) for a, b in re.findall(rf"\(\s*({NUM})[\s,]+({NUM})", line)]
    line = re.sub(r'"[^"]*"', " ", line)
    out = []
    for seg in line.split(";"):
        tok = seg.replace(",", " ").split()
        nums = []
        for t in tok:
            if not re.fullmatch(NUM, t):
                break
            nums.append(float(t))
        if len(nums) == len(tok) and len(nums) % 2 == 0:
            out += list(zip(nums[::2], nums[1::2]))
        elif len(nums) >= 2:
            out.append((nums[0], nums[1]))
    return out


def clean(pairs):
    acc = {}
    for m, i in pairs:
        n = int(nominal(m))
        if i > 0 and 0 < n < MAXMZ:
            acc[n] = acc.get(n, 0) + i
    if not acc:
        return None
    mz = np.array(sorted(acc))
    a = np.array([acc[m] for m in mz], float)
    return mz, a / a.max() * 999


def is_ei(cur):
    """EI以外（ESI, APCI, CI, FIなど）やMS/MSのスペクトルを除く。記載がなければEIとみなす。"""
    t = set(re.split(r"[^A-Z]+", cur.get("itype", "").upper()))
    if t & {"ESI", "APCI", "APPI", "CI", "FI", "FD", "FAB", "MALDI", "LC", "CE"}:
        return False
    return not re.match(r"MS([2-9]|N)", cur.get("stype", "").upper())


def read_library(path):
    source, entries, skipped = Path(path).name, [], 0
    cur, pk, reading = {}, [], False

    def flush():
        nonlocal skipped
        if not is_ei(cur):
            skipped += 1
            return
        c = clean(pk)
        if cur.get("name") and c:
            entries.append(Entry(cur["name"], c[0], c[1], cur.get("cas", ""), cur.get("formula", ""),
                                 cur.get("ri"), cur.get("rt"), cur.get("comment", ""), source,
                                 cur.get("smiles", ""), cur.get("mw"), cur.get("key") or cur["name"].lower()))

    for line in read_text(path).splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"([A-Za-z][\w #/.\-]*?)\s*:\s*(.*)$", s)
        if m:
            k, v = re.sub(r"[^a-z]", "", m.group(1).lower()), m.group(2).strip()
            if k == "name":
                flush()
                cur, pk, reading = {"name": v}, [], False
            elif k in ("numpeaks", "numpeak"):
                reading = True
            elif k in ("cas", "casno", "casnumber"):
                cur["cas"] = v
            elif k in ("form", "formula"):
                cur["formula"] = v
            elif k in ("ri", "retentionindex"):
                x = _number(v)
                # アルカン基準でない指標（Fiehnの脂肪酸メチル基準は数十万）は比較できない
                cur["ri"] = x if x and 100 <= x <= 6000 else None
            elif k == "inchikey" and len(v) >= 14:
                cur["key"] = v[:14]        # 立体異性体はEIでは区別できないため骨格部分だけ使う
            elif k == "smiles":
                cur["smiles"] = v
            elif k == "mw":
                cur["mw"] = _number(v)
            elif k == "instrumenttype":
                cur["itype"] = v
            elif k == "spectrumtype":
                cur["stype"] = v
            elif k in ("rt", "retentiontime"):
                cur["rt"] = _number(v)
            elif k in ("comment", "comments"):
                cur["comment"] = v[:500]
                m = re.search(r'"(?:computed )?SMILES=([^"]+)"', v)
                if m and not cur.get("smiles"):
                    cur["smiles"] = m.group(1)
                m = re.search(r'"cas=([\d-]+)"', v)
                if m and not cur.get("cas"):
                    cur["cas"] = m.group(1)
            continue
        if reading:
            pk += _peaks(s)
    flush()
    if not entries and skipped:
        raise DataError(f"{source} にはGC-MS（EI）のスペクトルがありません。")
    if not entries:
        raise DataError(f"{source} からスペクトルを読み取れませんでした。MSLまたはMSP形式か確認してください。")
    return entries


def read_calibration(path):
    """各行の最初の2つの数値を 保持時間(分), RI として読む（AMDISの.calもこの並び）。"""
    pts = {}
    for line in read_text(path).splitlines():
        m = re.match(rf"\s*({NUM})[\s,;]+({NUM})", line)
        if m:
            pts[float(m.group(1))] = float(m.group(2))
    p = sorted(pts.items())
    if len(p) < 2 or any(b[1] <= a[1] for a, b in zip(p, p[1:])):
        raise DataError("RI較正ファイルは「保持時間, RI」を2行以上、どちらも増加する順で書いてください。")
    return p


def to_ri(rt, cal):
    """線形補間。較正範囲の外はNone（外挿しない）。"""
    if not cal or not cal[0][0] <= rt <= cal[-1][0]:
        return None
    i = min(bisect_right([c[0] for c in cal], rt), len(cal) - 1)
    (t0, r0), (t1, r1) = cal[i - 1], cal[i]
    return r0 + (rt - t0) / (t1 - t0) * (r1 - r0)


def beyond_mw(e):
    """構造の分子量より重いピークが目立つか（TMSなどの誘導体を測った可能性）。"""
    return bool(e.mw and (e.inten[e.mz > e.mw + 4] > 20).any())


class Library:
    def __init__(self, entries):
        self.entries = entries
        rows = np.repeat(np.arange(len(entries)), [len(e.mz) for e in entries])
        mz = np.concatenate([e.mz for e in entries])
        w = np.concatenate([np.sqrt(e.inten) * e.mz for e in entries])
        shape = (len(entries), MAXMZ)
        self.w = sparse.csr_matrix((w, (rows, mz)), shape)
        self.w2, self.has = self.w.multiply(self.w).tocsr(), (self.w > 0).astype(float)
        self._sq = {}
        # 主要ピークだけの文献値（Commentsに [peak-index]）。載っていないピークは
        # 「最も弱い掲載ピーク以下」としか言えないので、それより弱い未掲載ピークは減点しない
        self.partial = [(i, e.mz, e.inten.min()) for i, e in enumerate(entries) if "[peak-index]" in e.comment]

    def search(self, mz, inten, ri=None, top=10, scan_range=None, ri_window=30, ri_weight=True):
        """正方向一致度・逆方向一致度(0-999)と、RIのずれを減点した総合スコアを返す。"""
        u = np.zeros(MAXMZ)
        ok = (mz > 0) & (mz < MAXMZ)
        u[mz[ok]] = np.sqrt(inten[ok]) * mz[ok]
        key = scan_range or (0, MAXMZ)
        if key not in self._sq:    # 測定していないm/zは比較に使わない
            mask = np.zeros(MAXMZ)
            mask[max(key[0], 0):key[1] + 1] = 1
            self._sq[key] = self.w2 @ mask
            # 基準ピークが測定範囲外、または範囲内のピークが3本未満の物質は、偶然の一致を避けるため候補にしない
            self._sq[key][[mask[e.mz[np.argmax(e.inten)]] == 0 or mask[e.mz].sum() < 3 for e in self.entries]] = np.inf
        sq = self._sq[key]
        dot = self.w @ u
        hit = self.has @ (u * u)
        uu = np.full(len(self.entries), u @ u)
        count = np.full(len(self.entries), int((u > 0).sum()))
        level = np.zeros(MAXMZ)
        level[mz[ok]] = inten[ok] / inten.max() * 999
        for i, listed, floor in self.partial:
            m = level > floor
            m[listed] = u[listed] > 0
            uu[i], count[i] = (u[m] ** 2).sum(), m.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd = np.nan_to_num(dot ** 2 / (sq * uu))
            rev = np.nan_to_num(dot ** 2 / (sq * hit))
        cand = np.argsort(-(0.7 * fwd + 0.3 * rev))[:max(200, top * 20)]
        out = []
        for i in cand:
            if np.isinf(sq[i]):    # 上で除外した物質
                continue
            e = self.entries[i]
            common = [(u[m] ** 2 / m ** 2, a) for m, a in zip(e.mz, e.inten) if u[m] > 0]
            if not common:
                continue
            f, r, nc = fwd[i], rev[i], len(common)
            if nc > 1:             # 隣り合う共通ピークの強度比の一致度
                x = np.array(common)
                q = (x[1:, 0] / x[:-1, 0]) * (x[:-1, 1] / x[1:, 1])
                ratio = np.minimum(q, 1 / q).mean()
                nu = int(count[i])
                f = (nu * f + nc * ratio) / (nu + nc)
                r = (len(e.mz) * r + nc * ratio) / (len(e.mz) + nc)
            net = 0.7 * f + 0.3 * r
            dri = None
            if ri is not None and e.ri:
                dri = ri - e.ri
                if ri_weight:
                    net -= min(0.4, max(0, abs(dri) - ri_window) / ri_window * 0.05)
            out.append({"id": int(i), "name": e.name, "cas": e.cas, "formula": e.formula, "source": e.source,
                        "lib_ri": e.ri, "dri": dri, "match": round(999 * f), "reverse": round(999 * r),
                        "score": max(0, round(999 * net))})
        out.sort(key=lambda h: -h["score"])
        best = {}                  # 同じ化合物は最もスコアの高い1件だけ残す
        for h in out:
            best.setdefault(self.entries[h["id"]].key, h)
        return list(best.values())[:top]
