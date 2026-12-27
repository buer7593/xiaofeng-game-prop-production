"""仅在临时目录构造盲评样本，不使用项目资产。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "xiaofeng-game-prop-production" / "scripts"))
import blind_review as blind


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


class BlindReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = b = Path(tmp.name)
        self.private, self.visual, self.tech = b / "private", b / "look", b / "check"
        self.output = b / "out.json"
        versions = {}
        for i in range(3):
            name = f"私有版本{i}"
            png, jpg = name + ".png", name + ".jpg"
            image = Image.new("RGBA", (7, 5), (i * 70, 50, 180, 101))
            text = PngImagePlugin.PngInfo()
            text.add_text("Author", name)
            image.save(b / png, pnginfo=text, dpi=(100, 100))
            exif = Image.Exif()
            exif[315] = "secret"
            image.convert("RGB").save(b / jpg, exif=exif, comment=b"secret")
            versions[name] = {"visual": {"正面": png, "侧面": jpg}, "technical": {"网格": png}}
        self.plan = {"author": "Maker", "versions": versions,
                     "rubric": {"visual": {"造型": 3, "配色": 1}}}
        self.spec = save(b / "plan.json", self.plan)

    def prepare(self):
        return blind.prepare(self.spec, self.private, self.visual)

    def submit(self, package):
        sheet = load(package / "scores.json")
        sheet["reviewer"] = "审阅者"
        for i, row in enumerate(sheet["items"].values()):
            row["comment"] = f"人工意见 {i}"
            row["scores"] = {key: i + j for j, key in enumerate(row["scores"])}
        return save(self.base / (package.name + ".json"), sheet)

    def finish(self):
        self.prepare()
        first = self.submit(self.visual)
        blind.seal_visual(self.private, first, self.tech)
        second = self.submit(self.tech)
        digest = blind.seal_technical(self.private, second)
        return first, second, digest


    def test_technical_numbers_do_not_reveal_order_or_appear_in_visual(self):
        values = {name: {"覆盖率": i + 70.5} for i, name in enumerate(self.plan["versions"])}
        self.plan["metrics"] = values
        save(self.spec, self.plan)
        self.prepare()
        self.assertNotIn("metrics", load(self.visual / "images.json"))
        blind.seal_visual(self.private, self.submit(self.visual), self.tech)
        packet = load(self.tech / "images.json")
        self.assertEqual(list(packet["metrics"]), sorted(packet["images"]))
        self.assertNotIn("私有版本", str(packet))
        mapping = load(self.private / "mapping.json")["codes"]["technical"]
        for name, code in mapping.items():
            self.assertEqual(packet["metrics"][code], values[name])

    def test_inconsistent_metrics(self):
        values = {name: {"覆盖率": 0.5} for name in self.plan["versions"]}
        values[next(iter(values))] = {"留边": 4}
        self.plan["metrics"] = values
        save(self.spec, self.plan)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_three_versions_real_cli_and_anonymity(self):
        def cli(*args):
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                blind.main(list(map(str, args)))
            self.assertRegex(stream.getvalue().strip(), r"^[a-f0-9]{64}$")

        originals = {p: p.read_bytes() for p in self.base.iterdir()}
        cli("prepare", self.spec, self.private, self.visual)
        self.assertFalse(self.tech.exists())
        first = self.submit(self.visual)
        cli("seal-visual", self.private, first, self.tech)
        second = self.submit(self.tech)
        cli("seal-technical", self.private, second)
        cli("reveal", self.private, self.output)
        report = load(self.output)
        self.assertEqual(set(report["versions"]), set(self.plan["versions"]))
        self.assertEqual(report["seal_sha256"], (self.private / "technical.sha256").read_text())
        self.assertEqual(originals, {p: p.read_bytes() for p in originals})
        ids = set()
        mapping = load(self.private / "mapping.json")
        for stage, package, review in (("visual", self.visual, first), ("technical", self.tech, second)):
            manifest = load(package / "images.json")
            self.assertEqual(manifest["stage"], stage)
            self.assertEqual(set(manifest), {"stage", "images", "rubric"})
            for item in package.iterdir():
                self.assertRegex(item.name, r"^([0-9]+_[0-9]+\.png|images\.json|scores\.json)$")
                if item.suffix == ".json":
                    self.assertNotIn("私有", item.read_text(encoding="utf-8"))
                    for digest in mapping["sources"].values():
                        self.assertNotIn(digest.encode(), item.read_bytes())
            for version, result in report["versions"].items():
                row = result[stage]
                code = row["code"]
                self.assertNotIn(code, ids)
                ids.add(code)
                submitted = load(review)["items"][code]
                self.assertEqual(row["comment"], submitted["comment"])
                self.assertEqual(row["scores"], submitted["scores"])
                self.assertEqual(row["reviewer"], "审阅者")
                if stage == "visual":
                    self.assertAlmostEqual(row["weighted_mean"], row["scores"]["造型"] + 0.25)
                else:
                    self.assertNotIn("weighted_mean", row)
                    self.assertEqual(set(row["scores"]), {"总评"})
                for role, src in self.plan["versions"][version][stage].items():
                    file = package / manifest["images"][code][role]
                    with Image.open(self.base / src) as source, Image.open(file) as anon:
                        self.assertEqual(anon.format, "PNG")
                        self.assertEqual(anon.size, source.size)
                        self.assertFalse(anon.info)
                        self.assertFalse(anon.getexif())
                        self.assertEqual(anon.tobytes(), source.convert("RGBA").tobytes())

    def test_two_versions_and_no_rubric(self):
        self.plan["versions"].popitem()
        del self.plan["rubric"]
        save(self.spec, self.plan)
        self.finish()
        blind.reveal(self.private, self.output)
        self.assertEqual(len(load(self.output)["versions"]), 2)

    def test_large_finite_weights(self):
        self.plan["rubric"]["visual"] = {"造型": 1e308, "配色": 1e308}
        save(self.spec, self.plan)
        self.finish()
        blind.reveal(self.private, self.output)
        for result in load(self.output)["versions"].values():
            row = result["visual"]
            self.assertAlmostEqual(row["weighted_mean"], row["scores"]["造型"] + 0.5)

    def test_invalid_groups_and_dimensions(self):
        for stage in blind.STAGES:
            for wrong in (None, {}, {"别的角色": "x.png"}, {"../泄露": "x.png"}):
                plan = load(self.spec)
                plan["versions"]["私有版本0"][stage] = wrong
                with self.subTest(stage=stage, wrong=wrong), self.assertRaises(ValueError):
                    blind.prepare(save(self.base / "bad.json", plan), self.private, self.visual)
        for dims in ([], ["a", "A"], {"a": -1}, {"a": True}, {"a": float("inf")}):
            self.plan["rubric"]["visual"] = dims
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                blind.prepare(save(self.base / "bad.json", self.plan), self.private, self.visual)
        self.plan["versions"] = {"one": next(iter(self.plan["versions"].values()))}
        with self.assertRaises(ValueError):
            blind.prepare(save(self.base / "bad.json", self.plan), self.private, self.visual)
        self.assertFalse(self.private.exists())

    def test_paths_and_new_output_only(self):
        for src in ("../x.png", r"..\x.png", str(self.spec), "x:abc", "a.png:stream",
                    "CON.png", "//example.invalid/share/x.png", "a./b.png", ""):
            self.plan["versions"]["私有版本0"]["visual"]["正面"] = src
            with self.subTest(src=src), self.assertRaises(ValueError):
                blind.prepare(save(self.base / "bad.json", self.plan), self.private, self.visual)
        with self.assertRaises(ValueError):
            blind.prepare(self.spec, self.private, self.private)
        with self.assertRaises(ValueError):
            blind.prepare(self.spec, self.private, self.spec)
        self.prepare()
        score = self.submit(self.visual)
        for dest in (self.private / "leak", self.visual / "leak", self.spec):
            with self.assertRaises(ValueError):
                blind.seal_visual(self.private, score, dest)
        self.assertFalse((self.private / "visual.json").exists())
        with self.assertRaises(ValueError):
            self.prepare()

    def test_invalid_scores_never_release_technical(self):
        self.prepare()
        score = self.submit(self.visual)
        invalid = self.base / "bad.json"
        for bad in (None, True, "5", 10**400, float("nan"), float("inf"), -float("inf")):
            sheet = load(score)
            next(iter(sheet["items"].values()))["scores"]["造型"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                blind.seal_visual(self.private, save(invalid, sheet), self.tech)
        for error in ("reviewer", "id", "missing", "extra", "comment", "duplicate"):
            sheet = load(score)
            row = next(iter(sheet["items"].values()))
            if error == "reviewer":
                sheet["reviewer"] = "maker"
            elif error == "id":
                sheet["items"].popitem()
            elif error == "missing":
                row["scores"].popitem()
            elif error == "extra":
                row["scores"]["额外"] = 1
            elif error == "comment":
                row["comment"] = " "
            save(invalid, sheet)
            if error == "duplicate":
                invalid.write_text('{"reviewer":"x",' + invalid.read_text(encoding="utf8")[1:], encoding="utf8")
            with self.subTest(error=error), self.assertRaises(ValueError):
                blind.seal_visual(self.private, invalid, self.tech)
        self.assertFalse(self.tech.exists())
        self.assertFalse((self.private / "visual.json").exists())

    def test_changed_snapshot_or_source_blocks_release(self):
        self.prepare()
        first = self.submit(self.visual)
        for path in (next(self.visual.glob("*.png")), next(self.base.glob("*.png")),
                     next((self.private / "technical").glob("*.png"))):
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                blind.seal_visual(self.private, first, self.tech)
            self.assertFalse(self.tech.exists())
            self.assertFalse((self.private / "visual.json").exists())
            path.write_bytes(original)
        blind.seal_visual(self.private, first, self.tech)
        first.write_bytes(first.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            blind.seal_technical(self.private, self.submit(self.tech))
        self.assertFalse((self.private / "technical.json").exists())

    def test_link_to_source_is_rejected(self):
        link = self.base / "alias.png"
        try:
            link.symlink_to(next(self.base.glob("*.png")))
        except OSError as error:
            self.skipTest(f"无法创建测试链接 {error.errno}")
        self.plan["versions"]["私有版本0"]["visual"]["正面"] = link.name
        save(self.spec, self.plan)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.visual.exists())

    def test_no_silent_downconversion_or_rotation(self):
        exif = Image.Exif()
        exif[274] = 6
        for mode, options in (("I;16", {}), ("RGB", {"exif": exif})):
            data = io.BytesIO()
            Image.new(mode, (3, 4)).save(data, format="PNG", **options)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                blind._png(data.getvalue())

    def test_order_and_replay(self):
        self.prepare()
        first = self.submit(self.visual)
        with self.assertRaises((OSError, ValueError)):
            blind.seal_technical(self.private, first)
        blind.seal_visual(self.private, first, self.tech)
        with self.assertRaises((OSError, ValueError)):
            blind.seal_visual(self.private, first, self.base / "other")
        with self.assertRaises(ValueError):
            blind.seal_technical(self.private, first)
        with self.assertRaises((OSError, ValueError)):
            blind.reveal(self.private, self.output)
        self.assertFalse(self.output.exists())
        blind.seal_technical(self.private, self.submit(self.tech))
        with self.assertRaises(ValueError):
            blind.reveal(self.private, self.visual / "leak.json")
        blind.reveal(self.private, self.output)
        with self.assertRaises(ValueError):
            blind.reveal(self.private, self.output)

    def test_tampering_and_extra_files(self):
        first, second, _ = self.finish()
        for path in (first, second, self.spec, next(self.base.glob("*.jpg")),
                     next(self.visual.glob("*.png")), next(self.tech.glob("*.png")),
                     self.visual / "images.json", self.tech / "scores.json",
                     self.private / "mapping.json", self.private / "visual.json",
                     self.private / "technical.json", self.private / "technical.sha256"):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                blind.reveal(self.private, self.output)
            path.write_bytes(original)
        save(self.tech / "extra.json", {})
        with self.assertRaises(ValueError):
            blind.reveal(self.private, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
