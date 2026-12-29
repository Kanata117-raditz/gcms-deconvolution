import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
import make_demo as demo
from gcms.data import DataError, read_run
from gcms.deconv import deconvolve, subtract
from gcms.library import Library, read_calibration, read_library, to_ri


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.D = demo.matrix()
        demo.write_d(cls.dir / "DEMO.D", cls.D)
        demo.write_libs(cls.dir)
        cls.run_ = read_run(cls.dir / "DEMO.D")
        cls.comps, cls.info = deconvolve(cls.run_)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reader(self):
        r = self.run_
        self.assertEqual((r.matrix.shape, r.mz0, r.warnings), (self.D.shape, 40, []))
        self.assertAlmostEqual(r.times[0], 3.0)
        np.testing.assert_allclose(r.matrix, self.D, rtol=1e-3, atol=1.01)

    def test_libraries(self):
        for f in ("demo.MSL", "demo.msp"):
            e = read_library(self.dir / f)
            self.assertEqual([x.name for x in e], [d[0] for d in demo.DEMO])
            self.assertEqual(list(e[0].mz), [55, 74, 87, 143, 270])
            self.assertEqual(e[0].ri, 1150)

    def test_deconvolution_and_search(self):
        lib = Library(read_library(self.dir / "demo.MSL"))
        cal = read_calibration(self.dir / "demo_ri.csv")
        for name, scan, _, _ in demo.DEMO:
            c = min(self.comps, key=lambda c: abs(c.scan - scan))
            self.assertLess(abs(c.scan - scan), 0.6, name)
            h = lib.search(c.mz, c.inten, to_ri(c.rt, cal), scan_range=(40, 300))[0]
            self.assertEqual(h["name"], name)
            self.assertGreater(h["score"], 800, name)
        self.assertLessEqual(len(self.comps), len(demo.DEMO) + 1)

    def test_shared_ion_is_split(self):
        # m/z 57 は D(50%) と E(60%) の両方にある
        for scan, expect in ((450, 500), (453, 600)):
            c = min(self.comps, key=lambda c: abs(c.scan - scan))
            self.assertAlmostEqual(float(c.inten[c.mz == 57][0]), expect, delta=120)

    def test_manual_subtraction(self):
        r = self.run_
        t = lambda s: [r.times[s]] * 2
        lib = Library(read_library(self.dir / "demo.MSL"))
        for tails in ([t(130)], [t(170)], [t(130), t(170)]):
            c = subtract(r, t(150), tails)
            h = lib.search(c.mz, c.inten, scan_range=(40, 300))[0]
            self.assertEqual(h["name"], "Demo A")
            self.assertGreater(h["score"], 900)
            self.assertNotIn(207, c.mz)          # カラムブリード由来のイオンは消える
            self.assertEqual(c.area is not None, len(tails) == 2)
        true = 60000 * 2.32 * 2.5 * np.sqrt(2 * np.pi) * 0.5   # 高さ×強度の和×ガウス面積×秒
        self.assertAlmostEqual(c.area / true, 1, delta=0.05)
        # 範囲平均、両側の直線補間
        flat = type(r)("x", "", r.times, r.matrix * 0 + np.arange(800)[:, None] + 100.0, 40, r.tic)
        flat.matrix[400, 10] += 5000
        flat.tic = flat.matrix.sum(axis=1)
        c = subtract(flat, t(400), [t(380), [r.times[418], r.times[422]]], nf=1)
        self.assertEqual(list(c.mz), [50])
        with self.assertRaisesRegex(DataError, "重なって"):
            subtract(r, t(150), [t(150)])
        with self.assertRaisesRegex(DataError, "何も残り"):
            subtract(r, t(130), [t(150)])
        with self.assertRaises(DataError):
            subtract(r, [99, 99], [t(150)])

    def test_overlay_samples(self):
        import shutil
        import server
        keep = dict(server.S)
        try:
            a = self.run_.path
            with tempfile.TemporaryDirectory() as d:
                b = str(Path(d) / "copy.D")
                shutil.copytree(a, b)
                server.open_run({"path": a})
                s = server.add_others({"paths": [b, b]})
                self.assertEqual([o["name"] for o in s["others"]], ["copy.D"])
                self.assertEqual(s["run"]["path"], a)
                e = server.eic({"mz": "73"})["ions"][0]
                self.assertEqual(e["y"], e["others"][0])
                with self.assertRaises(DataError):
                    server.add_others({"paths": [a]})
                cfg = dict(sensitivity="medium", resolution="medium", width="12", direction="auto", exclude="")
                s = server.analyze(cfg)
                self.assertEqual(s["run"]["n"], s["others"][0]["n"])
                self.assertGreater(s["run"]["n"], 0)
                server.add_manual({"top": [self.run_.times[150]] * 2, "tails": [[self.run_.times[130]] * 2]})
                n = s["run"]["n"]
                s = server.switch({"path": b})
                self.assertEqual((s["run"]["path"], s["run"]["pos"], s["run"]["n"]), (b, 1, n))
                self.assertEqual((s["others"][0]["path"], s["others"][0]["pos"], s["others"][0]["n"]), (a, 0, n + 1))
                rows = list(__import__("csv").reader(server.export_csv().splitlines()))
                self.assertEqual([r[-1] for r in rows[1:]], ["DEMO.D"] * (n + 1) + ["copy.D"] * n)
                self.assertEqual(server.analyze(cfg)["others"][0]["n"], n + 1)     # 手動の成分は残る
                server.switch({"path": a})
                self.assertEqual(len(server.state()["others"][0]["rts"]), n)
                c = server.S["comps"]
                server.analyze({**cfg, "missing": True})
                self.assertIs(server.S["comps"], c)     # 解析済みの試料はやり直さない
                self.assertEqual(server.open_run({"path": b})["others"], [])
                server.add_others({"paths": [a]})
                self.assertEqual(server.remove_other({"path": a})["others"], [])
        finally:
            server.S.clear()
            server.S.update(keep)

    def test_japanese_sample_name(self):
        from gcms.data import _pstr
        raw = "日本語名".encode("cp932")
        self.assertEqual(_pstr(bytes([len(raw)]) + raw + b"zz", 0), "日本語名")
        self.assertEqual(_pstr(b"\x04caf\xe9", 0), "café")

    def test_noise_only(self):
        r = self.run_
        rng = np.random.default_rng(3)
        r2 = type(r)("n", "", r.times, 500 + rng.normal(size=r.matrix.shape) * 40, 40, r.tic)
        self.assertLessEqual(len(deconvolve(r2)[0]), 1)

    def test_non_ei_is_skipped(self):
        f = self.dir / "mix.msp"
        f.write_text("".join(f"Name: {n}\nSpectrum_type: {s}\nInstrument_type: {t}\nRetention_index: {r}\n"
                             "Num Peaks: 2\n50 10\n60 99\n\n" for n, s, t, r in (
            ("esi", "MS2", "LC-ESI-QTOF", 1), ("ci", "MS1", "CI-B", 1), ("ei", "MS1", "EI-B", 1200),
            ("fiehn", "MS1", "GC-EI-TOF", 381020))))
        self.assertEqual([(e.name, e.ri) for e in read_library(f)], [("ei", 1200), ("fiehn", None)])

    def partial_library(self):
        """主要ピークだけの文献値を模した人工ライブラリ。実在の化合物ではない。"""
        f = self.dir / "partial.msp"
        f.write_text("Name: Partial A\nComments: synthetic; [peak-index]\nNum Peaks: 5\n"
                     "60 100\n73 70\n87 50\n101 40\n116 30\n\n"
                     "Name: Partial B\nComments: synthetic; [peak-index]\nNum Peaks: 3\n28 40\n29 100\n30 80\n\n")
        return read_library(f)

    def test_partial_library(self):
        e = self.partial_library()
        lib = Library(e)
        self.assertEqual(len(lib.partial), 2)
        a = e[0]
        # 掲載されていない弱いピークは減点されず、強いピークは減点される
        weak = lib.search(np.append(a.mz, 144), np.append(a.inten, 20), top=1)[0]
        strong = lib.search(np.append(a.mz, 144), np.append(a.inten, 600), top=1)[0]
        self.assertEqual((weak["name"], weak["match"]), ("Partial A", 999))
        self.assertLess(strong["match"], weak["match"] - 200)

    def test_too_few_peaks_in_range(self):
        lib = Library(self.partial_library())
        mz, i = np.array([30, 44, 45]), np.array([999.0, 100, 50])
        names = lambda **k: [h["name"] for h in lib.search(mz, i, **k) if h["score"] > 0]
        self.assertIn("Partial B", names())
        self.assertNotIn("Partial B", names(scan_range=(30, 550)))

    def test_excluded_entry_never_listed(self):
        # 範囲外に基準ピークがある物質と、範囲内のピークが3本未満の物質は、共通ピークが2本あっても候補にしない
        f = self.dir / "narrow.msp"
        f.write_text("Name: Base outside\nNum Peaks: 4\n28 100\n31 40\n45 60\n46 30\n\n"
                     "Name: Two inside\nNum Peaks: 3\n29 50\n31 40\n45 100\n\n"
                     "Name: Valid\nNum Peaks: 3\n31 40\n45 100\n46 30\n\n")
        lib = Library(read_library(f))
        mz, i = np.array([31, 45, 46]), np.array([400.0, 999, 300])
        self.assertEqual([h["name"] for h in lib.search(mz, i, scan_range=(30, 550))], ["Valid"])
        self.assertEqual(len(lib.search(mz, i)), 3)

    def test_cdf(self):
        from scipy.io import netcdf_file
        s, m = np.nonzero(self.D >= 1)
        with netcdf_file(str(self.dir / "x.cdf"), "w") as f:
            for name, a in (("scan_acquisition_time", self.run_.times * 60), ("mass_values", m + 40.1),
                            ("intensity_values", self.D[s, m])):
                f.createDimension(name, len(a))
                f.createVariable(name, "d", (name,))[:] = a
            pc = np.bincount(s, minlength=len(self.D))
            f.createVariable("point_count", "i", ("scan_acquisition_time",))[:] = pc
        r = read_run(self.dir / "x.cdf")
        self.assertEqual(r.matrix.shape, self.D.shape)
        np.testing.assert_allclose(r.matrix, self.D, atol=1)

    def test_mzml(self):
        import base64
        import zlib
        def cv(a, v="", u=""):
            return f'<cvParam cvRef="MS" accession="{a}" value="{v}" {u}/>'
        def binary(a, kind, dt, z):
            raw = a.astype(dt).tobytes()
            return (f"<binaryDataArray>{cv(kind)}{cv('MS:1000521' if dt == '<f4' else 'MS:1000523')}"
                    f"{cv('MS:1000574' if z else 'MS:1000576')}<binary>"
                    f"{base64.b64encode(zlib.compress(raw) if z else raw).decode()}</binary></binaryDataArray>")
        for z, sec in ((True, True), (False, False)):
            x = '<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList>'
            for t, row in zip(self.run_.times, self.D):
                m = np.nonzero(row)[0]
                u = 'unitAccession="UO:0000010"' if sec else 'unitAccession="UO:0000031"'
                x += (f"<spectrum>{cv('MS:1000511', 1)}<scanList><scan>{cv('MS:1000016', t * (60 if sec else 1), u)}"
                      f"</scan></scanList><binaryDataArrayList>{binary(m + 40.1, 'MS:1000514', '<f8', z)}"
                      f"{binary(row[m], 'MS:1000515', '<f4', z)}</binaryDataArrayList></spectrum>")
            f = self.dir / "x.mzML"
            f.write_text(x + "</spectrumList></run></mzML>")
            r = read_run(f)
            np.testing.assert_allclose(r.times, self.run_.times)
            np.testing.assert_allclose(r.matrix, self.D, rtol=1e-5)

    def test_errors(self):
        (self.dir / "MH.D" / "AcqData").mkdir(parents=True)
        with self.assertRaisesRegex(DataError, "MassHunter"):
            read_run(self.dir / "MH.D")
        self.assertIsNone(to_ri(1, [(3, 1000), (6, 1360)]))


if __name__ == "__main__":
    unittest.main()
