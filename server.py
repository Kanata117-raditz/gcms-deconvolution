"""このMacの中だけで動くGC-MS解析アプリ。 python3 server.py [ポート] [--no-browser]"""
import csv
import http.client
import io
import json
import re
import subprocess
import sys
import threading
import traceback
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from gcms.data import DataError, read_run
from gcms.deconv import RES, SENS, deconvolve, noise_factor, subtract
from gcms.library import Library, beyond_mw, read_calibration, read_library, to_ri

STATIC = Path(__file__).parent / "gcms" / "static"
S = {"run": None, "comps": [], "info": {}, "lib": None, "libs": [], "cal": None, "cal_name": "", "hits": {}, "nf": None,
     "pos": 0, "others": []}        # others: 重ねた試料。SLOTの項目を試料ごとに持つ
SLOT = ("run", "comps", "info", "nf", "pos")
LOCK = threading.RLock()
PORT = 8765


def lst(a, d=3):
    return np.round(np.asarray(a, float), d).tolist()


def samples():
    """読み込んである全試料を、追加した順に返す。"""
    return sorted(([{k: S[k] for k in SLOT}] if S["run"] else []) + S["others"], key=lambda s: s["pos"])


def hits(c, top=10, run=None):
    if not S["lib"]:
        return []
    i = id(c)
    if i not in S["hits"] or S["hits"][i][0] is not c:
        r = run or S["run"]
        S["hits"][i] = (c, S["lib"].search(c.mz, c.inten, to_ri(c.rt, S["cal"]), 10,
                                           (r.mz0, r.mz0 + r.matrix.shape[1] - 1)))
    return S["hits"][i][1][:top]


def table(slot=None):
    slot, out = slot or S, []
    for i, c in enumerate(slot["comps"]):
        h = hits(c, 1, slot["run"])
        ri = to_ri(c.rt, S["cal"])
        out.append({"i": i, "rt": round(c.rt, 4), "ri": ri and round(ri, 1), "area": None if c.area is None else round(c.area), "manual": c.manual,
                    "sn": round(c.sn, 1), "purity": round(c.purity * 100), "width": c.width and round(c.width, 1),
                    "base": int(c.mz[np.argmax(c.inten)]), "hit": h[0] if h else None})
    return out


def state(_=None):
    r = S["run"]
    return {"run": r and {"name": r.name, "path": r.path, "meta": r.meta, "warnings": r.warnings,
                          "times": lst(r.times, 5), "tic": lst(r.tic, 0), "mz0": r.mz0,
                          "mz1": r.mz0 + r.matrix.shape[1] - 1,
                          "pos": S["pos"], "n": len(S["comps"]), "analyzed": bool(S["info"])},
            "others": [{"name": o["run"].name, "path": o["run"].path, "times": lst(o["run"].times, 5),
                        "tic": lst(o["run"].tic, 0), "pos": o["pos"], "n": len(o["comps"]), "rts": [round(c.rt, 4) for c in o["comps"]],
                        "analyzed": bool(o["info"])} for o in S["others"]],
            "components": table(), "info": S["info"], "libs": S["libs"], "cal": S["cal_name"]}


def open_run(b):
    r = read_run(b["path"])
    S.update(run=r, comps=[], info={}, hits={}, nf=None)
    S["others"] = [o for o in S["others"] if not same(o["run"].path, r.path)]
    return state()


def same(a, b):
    return Path(a).resolve() == Path(b).resolve()


def add_others(b):
    """比較のために重ねる試料を追加する。"""
    main, new = need_run(), []
    for p in b["paths"]:
        if same(p, main.path):
            raise DataError(f"{main.name} は、すでに表示しています。別の試料を選んでください。")
        if not any(same(p, o.path) for o in [x["run"] for x in S["others"]] + new):
            new.append(read_run(p))
    if len(S["others"]) + len(new) > 7:
        raise DataError("重ねられるのは、はじめの試料のほかに7つまでです。")
    for r in new:
        used = {s["pos"] for s in samples()}
        S["others"] = S["others"] + [{"run": r, "comps": [], "info": {}, "nf": None,
                                      "pos": min(set(range(9)) - used)}]
    return state()


def switch(b):
    """結果を表示・操作する試料を切り替える。それぞれの解析結果は残す。"""
    need_run()
    new = next((o for o in S["others"] if o["run"].path == b.get("path")), None)
    if new:
        old = {k: S[k] for k in SLOT}
        S["others"] = [old if o is new else o for o in S["others"]]
        S.update(new)
    elif S["run"].path != b.get("path"):
        raise DataError("試料が見つかりません。画面を読み込み直してください。")
    return state()


def remove_other(b):
    S["others"] = [o for o in S["others"] if o["run"].path != b["path"]]
    return state()


def open_library(b):
    new = read_library(b["path"])
    name = Path(b["path"]).name
    old = [e for e in (S["lib"].entries if S["lib"] else []) if e.source != name]
    S["lib"], S["hits"] = Library(old + new), {}
    S["libs"] = [l for l in S["libs"] if l["name"] != name] + [{"name": name, "n": len(new)}]
    return state()


def clear_library(_):
    S.update(lib=None, libs=[], hits={})
    return state()


def open_cal(b):
    S["cal"], S["cal_name"], S["hits"] = read_calibration(b["path"]), Path(b["path"]).name, {}
    return state()


def need_run():
    if not S["run"]:
        raise DataError("先にデータを開いてください。")
    return S["run"]


def analyze(b):
    """全試料を同じ設定で解析する。missing があればまだ解析していない試料だけ。"""
    need_run()
    if b.get("sensitivity") not in SENS or b.get("resolution") not in RES:
        raise DataError("設定値が不正です。")
    if b.get("direction") not in ("auto", "none", "up", "down"):
        raise DataError("走査方向の設定が不正です。")
    try:
        exclude = [int(x) for x in str(b.get("exclude", "")).replace(",", " ").split()]
        width = min(60, max(4, int(b.get("width", 12))))
    except ValueError:
        raise DataError("ピーク幅と除外m/zは数字で入力してください。")
    done = []
    for s in [S] + S["others"]:
        if b.get("missing") and s["info"]:
            continue
        comps, info = deconvolve(s["run"], b["sensitivity"], b["resolution"], width,
                                 direction=b["direction"], exclude=exclude)
        done.append((s, comps + [c for c in s["comps"] if c.manual], info))     # 手動で追加した成分は残す
    for s, comps, info in done:
        s["comps"], s["info"] = sorted(comps, key=lambda c: c.rt), info
    S["hits"] = {}
    return state()


def manual_component(b):
    r = need_run()
    if S["nf"] is None:
        S["nf"] = noise_factor(r.matrix)
    try:
        return subtract(r, b["top"], b["tails"], S["nf"])
    except (KeyError, TypeError, ValueError):
        raise DataError("ピークトップと裾を選んでください。")


def preview(b):
    c = manual_component(b)
    out = view(c)
    S["hits"].pop(id(c), None)
    return out


def add_manual(b):
    c = manual_component(b)
    S["comps"] = sorted([x for x in S["comps"] if x.manual != c.manual] + [c], key=lambda x: x.rt)
    S["hits"].pop(id(c), None)
    return dict(state(), added=next(i for i, x in enumerate(S["comps"]) if x is c))


def remove_manual(b):
    c = pick_component(b)
    if not c.manual:
        raise DataError("削除できるのは手動で追加した成分だけです。")
    S["comps"] = [x for x in S["comps"] if x is not c]
    S["hits"].pop(id(c), None)
    return state()


def pick_component(b):
    need_run()
    i = int(b["i"])
    if not 0 <= i < len(S["comps"]):
        raise DataError("成分が見つかりません。画面を読み込み直してください。")
    return S["comps"][i]


def component(b):
    return view(pick_component(b))


def view(c):
    r = S["run"]
    pad = max(10, int((c.width or 5) * 2))
    lo, hi = max(0, c.start - pad), min(len(r.times), c.start + len(c.shape) + pad)
    shape = np.zeros(hi - lo)
    shape[c.start - lo:c.start - lo + len(c.shape)] = c.shape
    top = c.mz[np.argsort(-c.inten)[:5]]
    hs = [dict(h, mz=S["lib"].entries[h["id"]].mz.tolist(), inten=lst(S["lib"].entries[h["id"]].inten, 1),
               comment=S["lib"].entries[h["id"]].comment, smiles=S["lib"].entries[h["id"]].smiles,
               derivative=beyond_mw(S["lib"].entries[h["id"]])) for h in hits(c)]
    raw = r.matrix[int(round(c.scan))] if c.raw is None else c.raw
    base = None
    if c.base is not None:
        base = [None] * (c.start - lo) + lst(c.base, 0) + [None] * (hi - c.start - len(c.base))
    nz = np.nonzero(raw)[0]
    return {"mz": c.mz.tolist(), "inten": lst(c.inten, 1), "times": lst(r.times[lo:hi], 5),
            "tic": lst(r.tic[lo:hi], 0), "shape": lst(shape, 0),
            "ions": [{"mz": int(m), "y": lst(r.matrix[lo:hi, m - r.mz0], 0)} for m in top],
            "models": c.models, "hits": hs, "base": base, "manual": c.manual, "rt": c.rt,
            "area": None if c.area is None else round(c.area),
            "raw": {"mz": (nz + r.mz0).tolist(), "inten": lst(raw[nz] / max(raw.max(), 1) * 999, 1)}}


def eic(b):
    r, out = need_run(), []
    try:
        ions = [int(x) for x in re.split(r"[,、，;\s]+", str(b["mz"])) if x]
        ions = list(dict.fromkeys(ions))
    except ValueError:
        raise DataError("m/zは数字で入力してください（例: 55, 74）。")
    if len(ions) > 8:
        raise DataError("EICは8つまで表示できます。")
    for m in ions:
        if not 0 <= m - r.mz0 < r.matrix.shape[1]:
            raise DataError(f"m/z {m} は測定範囲外です。")
        out.append({"mz": m, "y": lst(r.matrix[:, m - r.mz0], 0),
                    "others": [lst(o.matrix[:, m - o.mz0], 0) if 0 <= m - o.mz0 < o.matrix.shape[1] else None
                               for o in (x["run"] for x in S["others"])]})
    return {"ions": out}


def pick(b):
    kind = b.get("kind")
    prompts = {"d": 'choose folder with prompt "Agilent .D フォルダを選択"',
               "file": 'choose file with prompt "mzML または netCDF (.cdf) を選択"',
               "lib": 'choose file with prompt "ライブラリ (.MSL / .msp) を選択"',
               "cal": 'choose file with prompt "RI較正ファイル (保持時間, RI) を選択"'}
    if kind not in prompts:
        raise DataError("不明な種類です。")
    many = " with multiple selections allowed" if b.get("many") else ""
    script = ["activate", f"set picked to ({prompts[kind]}{many}) as list", 'set out to ""', "repeat with f in picked",
              "set out to out & POSIX path of f & linefeed", "end repeat", "return out"]
    p = subprocess.run(["osascript"] + [x for line in script for x in ("-e", line)],
                       capture_output=True, text=True)
    if p.returncode:
        if "-128" in p.stderr:
            return {"path": None}
        raise DataError("選択画面を開けませんでした: " + p.stderr.strip())
    paths = [x for x in p.stdout.split("\n") if x]
    return {"path": paths[0] if paths else None, "paths": paths}


def safe(v):
    """表計算ソフトで数式として実行されないようにする。"""
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@" and v[:1] else v


def export_csv():
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["No", "RT(min)", "RI", "化合物候補", "CAS", "スコア", "一致度", "逆一致度", "RI差", "面積",
                "S/N", "純度(%)", "半値幅(スキャン)", "基準m/z", "ライブラリ", "手動減算の条件(分)", "試料"])
    for name, t in [(s["run"].name, t) for s in samples() for t in table(s)]:
        h = t["hit"] or {}
        d = h.get("dri")
        w.writerow([t["i"] + 1, t["rt"], t["ri"], safe(h.get("name", "")), h.get("cas", ""), h.get("score"),
                    h.get("match"), h.get("reverse"), None if d is None else round(d, 1), t["area"], t["sn"],
                    t["purity"], t["width"], t["base"], safe(h.get("source", "")), t["manual"], safe(name)])
    return "\ufeff" + f.getvalue()


def export_msp():
    out = []
    for i, c, name in [(i, c, s["run"].name) for s in samples() for i, c in enumerate(s["comps"])]:
        ri = to_ri(c.rt, S["cal"])
        out.append(f"Name: Component {i + 1} RT {c.rt:.3f} {name}\nRT: {c.rt:.4f}\n"
                   + (f"Comments: manual background subtraction, {c.manual}\n" if c.manual else "")
                   + (f"RI: {ri:.1f}\n" if ri else "") + f"Num Peaks: {len(c.mz)}\n"
                   + "\n".join(f"{m} {round(v, 1)}" for m, v in zip(c.mz, c.inten)) + "\n")
    return "\n".join(out)


API = {"/api/state": state, "/api/pick": pick, "/api/open": open_run, "/api/library": open_library,
       "/api/library/clear": clear_library, "/api/cal": open_cal, "/api/analyze": analyze,
       "/api/component": component, "/api/eic": eic,
       "/api/others/add": add_others, "/api/others/remove": remove_other, "/api/switch": switch,
       "/api/subtract": preview, "/api/manual/add": add_manual, "/api/manual/remove": remove_manual}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype, extra=()):
        body = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))),
                     ("Cache-Control", "no-store"), ("X-App", "gcms"), *extra):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        ok = self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
        if not ok:
            self.send(403, "forbidden", "text/plain")
        return ok

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            return self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/openchemlib.js":
            return self.send(200, (STATIC / "vendor" / "openchemlib.js").read_bytes(), "text/javascript; charset=utf-8")
        if self.path in ("/export.csv", "/export.msp"):
            with LOCK:
                if not any(s["comps"] for s in samples()):
                    return self.send(400, "先に解析してください。", "text/plain; charset=utf-8")
                body = export_csv() if self.path.endswith("csv") else export_msp()
            return self.send(200, body, "text/plain; charset=utf-8",
                             [("Content-Disposition", f'attachment; filename="result{self.path[-4:]}"')])
        self.send(404, "not found", "text/plain")

    def do_POST(self):
        if not self.local():
            return
        # 独自ヘッダーを必須にして、他のWebサイトからの操作を防ぐ
        fn = API.get(self.path)
        if not fn or self.headers.get("X-App") != "gcms":
            return self.send(403, "forbidden", "text/plain")
        try:
            b = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
            if fn is pick:
                res = pick(b)
            else:
                with LOCK:
                    res = fn(b)
            code = 200
        except (DataError, OSError) as e:
            res, code = {"error": str(e)}, 400
        except Exception as e:
            traceback.print_exc()
            res, code = {"error": f"内部エラー: {type(e).__name__}: {e}"}, 500
        self.send(code, json.dumps(res, ensure_ascii=False), "application/json; charset=utf-8")


def is_ours(url):
    """そのポートを使っているのがこのアプリ自身かどうか。"""
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.headers.get("X-App") == "gcms"
    except (OSError, ValueError, http.client.HTTPException):
        return False


if __name__ == "__main__":
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    PORT = int(nums[0]) if nums else PORT
    srv = None
    for PORT in range(PORT, PORT + 30):
        url = f"http://127.0.0.1:{PORT}/"
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
            break
        except OSError:
            if is_ours(url):
                print("すでに起動しています:", url)
                if "--no-browser" not in sys.argv:
                    webbrowser.open(url)
                sys.exit(0)
    if srv is None:
        sys.exit("空いているポートが見つかりませんでした。")
    print("起動しました:", url, "\n終了するには Control+C", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
