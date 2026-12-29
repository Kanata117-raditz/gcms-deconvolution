"""動作確認用の人工データを作る。実在の化合物・測定値ではない。
使い方: python3 tests/make_demo.py 出力フォルダ
"""
import struct
import sys
from pathlib import Path

import numpy as np

# 名前, 頂点スキャン, 高さ, {m/z: 強度}   Demo B/C と D/E は重なったピーク
DEMO = [
    ("Demo A", 150.0, 60000, {55: 40, 74: 100, 87: 65, 143: 15, 270: 12}),
    ("Demo B", 300.0, 80000, {51: 20, 77: 60, 105: 100, 182: 45}),
    ("Demo C", 303.5, 50000, {43: 70, 57: 100, 71: 60, 85: 40, 113: 10}),
    ("Demo D", 450.0, 90000, {57: 50, 91: 100, 119: 35, 134: 25}),
    ("Demo E", 453.0, 9000, {57: 60, 149: 100, 167: 30, 279: 12}),
    ("Demo F", 600.0, 4000, {60: 80, 73: 100, 129: 40, 213: 20, 256: 30}),
]


def matrix(n=800, seed=1, lo=40, hi=300, sigma=2.5):
    rng = np.random.default_rng(seed)
    t, D = np.arange(n), np.zeros((n, hi - lo + 1))
    for m, a in {73: 900, 207: 1500, 44: 700, 281: 500}.items():
        D[:, m - lo] += a * (1 + t / n)
    D += 60
    for _, c, h, sp in DEMO:
        for m, i in sp.items():
            D[:, m - lo] += h * i / 100 * np.exp(-0.5 * ((t - c) / sigma) ** 2)
    return np.clip(D + rng.normal(size=D.shape) * 3 * np.sqrt(D), 0, None)


def encode(v):
    e = 0
    while v > 16383 and e < 3:
        v, e = v / 8, e + 1
    return (e << 14) | min(int(round(v)), 16383)


def write_d(folder, D, lo=40, t0=180000, dt=500):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    h = bytearray(0x1000)
    h[:4] = b"\x01\x32\x00\x00"
    for off, s in ((4, "GC / MS Data File"), (0x18, "SYNTHETIC DEMO"), (0xB2, "synthetic"), (0xE4, "DEMO.M")):
        h[off:off + 1 + len(s)] = bytes([len(s)]) + s.encode()
    body, index = bytearray(), bytearray()
    for i, row in enumerate(D):
        t = t0 + i * dt
        pk = [(m, encode(v)) for m, v in enumerate(row) if v >= 1]
        index += struct.pack(">III", (len(h) + len(body) + 2) // 2, t, int(row.sum()))
        body += struct.pack(">HI6sH4s", (28 + 4 * len(pk)) // 2, t, b"\0\0\0\1\0\0", len(pk), b"\0" * 4)
        for m, w in pk:
            body += struct.pack(">HH", (m + lo) * 20, w)
        body += struct.pack(">6sI", b"\0" * 6, int(row.sum()))
    struct.pack_into(">H", h, 0x10A, (len(h) + 2) // 2)
    struct.pack_into(">I", h, 0x104, (len(h) + len(body) + 2) // 2)
    struct.pack_into("<H", h, 0x142, len(D))
    (folder / "data.ms").write_bytes(bytes(h + body + index))


def write_libs(folder):
    msl, msp = "", ""
    for k, (name, c, _, sp) in enumerate(DEMO):
        ri = 1000 + c
        msl += (f"NAME:{name}\nFORM:\nCASNO:0-00-{k}\nRI:{ri:.1f}\nNUM PEAKS:{len(sp)}\n"
                + "".join(f"({m:4d} {i * 9.99:4.0f}) " for m, i in sp.items()) + "\n\n")
        msp += (f"Name: {name}\nRetention_index: SemiStdNP={ri:.0f}/2/3\nNum Peaks: {len(sp)}\n"
                + "\n".join(f'{m + .05:.4f}\t{i}\t"C{k}H2"' for m, i in sp.items()) + "\n\n")
    (Path(folder) / "demo.MSL").write_text(msl)
    (Path(folder) / "demo.msp").write_text(msp)
    # RI = 1000 + スキャン番号
    (Path(folder) / "demo_ri.csv").write_text("RT_min,RI\n3.0,1000\n6.0,1360\n9.6583333,1799\n")


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo")
    write_d(out / "DEMO.D", matrix())
    write_libs(out)
    print("作成:", out)
