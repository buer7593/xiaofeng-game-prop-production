"""Exercise backend selection and case registration with a stubbed exporter."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

scripts=next((Path(__file__).resolve().parents[1]/'.agents/skills').glob('xiaofeng-*'))/'scripts'
spec=importlib.util.spec_from_file_location("test_cli_tools",scripts/'prop_tools.py')
tools=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)


class BackendLocation(unittest.TestCase):
    def test_direct_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            runner = root / "backend/run_blender_task.py"
            runner.parent.mkdir()
            runner.touch()
            self.assertEqual(tools.backend_root(root), root)

    def test_missing_or_ambiguous_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                tools.backend_root(root)
            for name in ("Blender-One", "Blender-Two"):
                runner = root / "Unity" / name / "backend/run_blender_task.py"
                runner.parent.mkdir(parents=True)
                runner.touch()
            with self.assertRaises(ValueError):
                tools.backend_root(root)
            self.assertEqual(tools.backend_root(runner.parent.parent), runner.parent.parent)


class NoRecord(unittest.TestCase):
    def test_export_and_repair_can_skip_the_case_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            db=root/'library'
            stub=root/'Unity/Blender-Example/backend/run_blender_task.py'
            stub.parent.mkdir(parents=True)
            stub.touch()
            src=root/'input.glb'
            src.write_bytes(b'fixture')
            def fake(*args):
                d=Path(args[-1]['output_dir'])
                d.mkdir()
                for n in ('model.fbx','model.blend'):
                    (d/n).write_bytes(b'fixture')
                manifest=dict(textures=[],objects=[],triangles=24,fbx_sha256=tools.digest(d/'model.fbx'))
                (d/'export.json').write_text(json.dumps(manifest),encoding='utf8')
                (d/'repair.json').write_text('{"uv_pairs":0,"max_abs_delta_255":0}',encoding='utf8')
            with patch.dict(os.environ,{"XF_PROP_CASE_HOME":str(db)}),patch.object(tools,"validate"), \
                 patch.object(tools,"backend",side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
                for i,(action,skip) in enumerate([("export",True),("repair",True),("export",False)]):
                    args=['test',action,str(src),str(root/str(i)),'--toolbox',str(root)]
                    with patch.object(sys,'argv',args+(['--no-record'] if skip else [])):
                        tools.main()
                    self.assertEqual((db/"cases.sqlite3").exists(),not skip)
