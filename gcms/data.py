"""GC-MSデータの読み込み: Agilent ChemStation .D (data.ms)、mzML、ANDI/netCDF (.cdf)"""
import base64
import binascii
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class DataError(Exception):
    pass


@dataclass
class Run:
    name: str
    path: str
    times: np.ndarray          # 分
    matrix: np.ndarray         # スキャン × 整数m/z
    mz0: int                   # matrixの0列目のm/z
    tic: np.ndarray
    meta: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def nominal(mz):
    """整数m/zへの丸め。-0.3〜+0.7 の範囲を同じ整数とみなす。"""
    return np.floor(np.asarray(mz, dtype=float) + 0.3).astype(int)


def _build(name, path, times, scan_idx, mz, inten, meta, warnings):
    if len(times) < 5 or len(mz) == 0:
        raise DataError("スキャンデータが入っていません。")
    n = nominal(mz)
    mz0, mz1 = int(n.min()), int(n.max())
    if mz1 - mz0 > 4000:
        raise DataError("m/zの範囲が異常です。ファイル形式が想定と違う可能性があります。")
    w = mz1 - mz0 + 1
    flat = np.bincount(scan_idx * w + (n - mz0), weights=inten, minlength=len(times) * w)
    m = flat.reshape(len(times), w)
    return Run(name, str(path), np.asarray(times, float), m, mz0, m.sum(axis=1), meta, warnings)


def _pstr(b, off):
    n = b[off]
    raw = b[off + 1:off + 1 + n].split(b"\0")[0]
    try:
        return raw.decode("cp932").strip()          # 日本語Windowsで入力した試料名
    except UnicodeDecodeError:
        return raw.decode("latin-1").strip()


def read_ms(path):
    path = Path(path)
    b = path.read_bytes()
    if len(b) < 0x150 or b[:4] != b"\x01\x32\x00\x00":
        raise DataError(f"{path.name} はAgilent ChemStation形式のMSファイルではありません。")
    is_gc = _pstr(b, 4).upper().startswith("GC")
    footer = struct.unpack_from(">I", b, 0x104)[0]
    pos = struct.unpack_from(">H", b, 0x10A)[0] * 2 - 2
    count = struct.unpack_from("<H", b, 0x142)[0] if is_gc else struct.unpack_from(">I", b, 0x116)[0]
    end = footer * 2 - 2 if footer else len(b)
    warnings = []
    if end > len(b) or end <= pos:
        end = len(b)
    times, idx, words, last = [], [], [], -1
    while pos + 18 <= end:
        t = struct.unpack_from(">I", b, pos + 2)[0]
        npk = struct.unpack_from(">H", b, pos + 12)[0]
        stop = pos + 18 + 4 * npk + 10
        if stop > len(b) or t <= last:
            break
        words.append(np.frombuffer(b, ">u2", 2 * npk, pos + 18).reshape(-1, 2))
        idx.append(np.full(npk, len(times)))
        times.append(t / 60000)
        last, pos = t, stop
        if not footer and count and len(times) == count:
            break
    if count and len(times) != count:
        warnings.append(f"ヘッダーのスキャン数({count})と読み取れた数({len(times)})が一致しません。")
    if not times:
        raise DataError("スキャンを読み取れませんでした。")
    a = np.concatenate(words).astype(np.int64)
    inten = (a[:, 1] & 0x3FFF) * np.power(8, a[:, 1] >> 14)
    meta = {"sample": _pstr(b, 0x18), "date": _pstr(b, 0xB2), "method": _pstr(b, 0xE4)}
    folder = path.parent if path.parent.suffix.lower() == ".d" else path
    return _build(folder.name, folder, times, np.concatenate(idx), a[:, 0] / 20, inten, meta, warnings)


def read_cdf(path):
    from scipy.io import netcdf_file
    path = Path(path)
    try:
        with netcdf_file(str(path), "r", mmap=False) as f:
            v = f.variables
            def get(k):
                x = v[k]
                return np.array(x[:], float) * float(getattr(x, "scale_factor", 1.0))
            times = get("scan_acquisition_time") / 60
            pc = get("point_count").astype(int)
            mz, inten = get("mass_values"), get("intensity_values")
            sample = getattr(f, "experiment_title", b"")
    except (KeyError, TypeError, ValueError) as e:
        raise DataError(f"GC-MSのnetCDFとして読めません: {e}")
    pc = np.maximum(pc, 0)
    n = int(pc.sum())
    if n > len(mz):
        raise DataError("netCDFの点数が一致しません。")
    sample = sample.decode("latin-1") if isinstance(sample, bytes) else str(sample)
    return _build(path.name, path, times, np.repeat(np.arange(len(pc)), pc), mz[:n], inten[:n],
                  {"sample": sample}, [])


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def read_mzml(path):
    """MS1スキャンだけを読む。"""
    path = Path(path)
    dtypes = {"MS:1000521": "<f4", "MS:1000523": "<f8", "MS:1000519": "<i4", "MS:1000522": "<i8"}
    groups, scans, sample, skipped, profile = {}, [], "", 0, False

    def params(el):
        """要素直下のcvParamを {accession: 要素} で返す（参照グループも展開）。"""
        out = {}
        for c in el:
            t = _local(c.tag)
            if t == "cvParam":
                out[c.get("accession")] = c
            elif t == "referenceableParamGroupRef":
                out.update(groups.get(c.get("ref"), {}))
        return out

    try:
        for _, el in ET.iterparse(str(path), events=("end",)):
            tag = _local(el.tag)
            if tag == "referenceableParamGroup":
                groups[el.get("id")] = params(el)
            elif tag == "sourceFile" and not sample:
                sample = el.get("name") or ""
            elif tag == "chromatogram":
                el.clear()
            elif tag == "spectrum":
                p = params(el)
                level = p.get("MS:1000511")
                if level is not None and level.get("value") not in ("", "1"):
                    skipped += 1
                    el.clear()
                    continue
                profile |= "MS:1000128" in p
                t, arr = None, {}
                for sub in el.iter():
                    st = _local(sub.tag)
                    if st == "scan" and t is None:
                        x = params(sub).get("MS:1000016")
                        if x is not None:
                            t = float(x.get("value"))
                            if x.get("unitAccession") == "UO:0000010" or x.get("unitName") == "second":
                                t /= 60
                    elif st == "binaryDataArray":
                        q = params(sub)
                        kind = "mz" if "MS:1000514" in q else "int" if "MS:1000515" in q else None
                        if kind is None:
                            continue
                        dt = next((v for k, v in dtypes.items() if k in q), None)
                        if dt is None or not ({"MS:1000574", "MS:1000576"} & set(q)):
                            raise DataError("このmzMLの圧縮形式には対応していません（無圧縮かzlibで保存してください）。")
                        text = next((c.text for c in sub if _local(c.tag) == "binary"), None)
                        raw = base64.b64decode(text or "")
                        if raw and "MS:1000574" in q:
                            raw = zlib.decompress(raw)
                        arr[kind] = np.frombuffer(raw, dt).astype(float)
                el.clear()
                if t is None:
                    raise DataError("mzMLに保持時間が記録されていません。")
                mz, it = arr.get("mz", np.empty(0)), arr.get("int", np.empty(0))
                if len(mz) != len(it):
                    raise DataError("mzMLのm/zと強度の数が一致しません。")
                scans.append((t, mz, it))
    except (ET.ParseError, zlib.error, binascii.Error, ValueError) as e:
        raise DataError(f"mzMLとして読めません: {e}")
    if not scans:
        raise DataError("mzMLにMS1スキャンがありません。")
    scans.sort(key=lambda s: s[0])
    warnings = [f"MS/MSスキャン{skipped}件は除きました。"] if skipped else []
    if profile:
        warnings.append("プロファイルデータです。セントロイド化してから変換したものを推奨します。")
    return _build(path.name, path, [s[0] for s in scans],
                  np.repeat(np.arange(len(scans)), [len(s[1]) for s in scans]),
                  np.concatenate([s[1] for s in scans]), np.concatenate([s[2] for s in scans]),
                  {"sample": sample}, warnings)


def read_run(path):
    p = Path(path)
    if not p.exists():
        raise DataError(f"見つかりません: {p}")
    if p.is_dir():
        files = {f.name.lower(): f for f in p.iterdir()}
        for n in ("data.ms", "datasim.ms"):
            if n in files:
                return read_ms(files[n])
        if "acqdata" in files:
            raise DataError("MassHunter形式の.Dです（data.msがありません）。現在はChemStation形式のみ対応です。"
                            "MassHunterからChemStation形式またはnetCDF(.cdf)に変換して開いてください。")
        raise DataError("フォルダの中に data.ms がありません。")
    if p.suffix.lower() == ".ms":
        return read_ms(p)
    if p.suffix.lower() in (".cdf", ".nc"):
        return read_cdf(p)
    if p.suffix.lower() == ".mzml":
        return read_mzml(p)
    raise DataError("対応形式は Agilent .D、.mzML、.cdf です。")
