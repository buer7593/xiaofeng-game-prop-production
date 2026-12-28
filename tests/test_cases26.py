"""Offline case fixtures. Never connect to a user's library."""
import tempfile
import unittest
from unittest.mock import patch
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'scripts').is_dir():
    ROOT=next((ROOT/'.agents/skills').glob('xiaofeng-*'))
spec=importlib.util.spec_from_file_location("casebook",ROOT/'scripts/asset_cases.py')
cb=importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)


class CaseTests(unittest.TestCase):
    def setUp(self):
        sandbox=tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root=Path(sandbox.name)
        self.db=self.root/'db'
        self.assets=self.root/'assets'
        self.assets.mkdir()
        for f in ('a.fbx','b.fbx','c.blend','a.png','b.png','albedo.png','normal.png'):
            (self.assets/f).write_bytes(f.encode())

    def add(self,**extra):
        data=dict(project=str(self.assets),asset="柜子",file="a.fbx",actual=200,tech="通过",
                  evidence="几何回读",review="抽屉并入柜体，需核对用途")
        data.update(extra)
        return cb.record([data],self.db)[0]['id']

    def one(self,query=''):
        return cb.find(query,self.db,check=True)[0]

    def test_blank_search_skips_index_text_but_keeps_case_metadata(self):
        key = self.add(asset="Lamp 灯具")
        cb.feedback(key, "认可", "局部检查", self.db, scopes=["材质"])
        with patch.object(cb, "encode", side_effect=AssertionError("unexpected search encoding")):
            expected = cb.find("", self.db)
            self.assertEqual(cb.find(" \t\u3000", self.db), expected)
            self.assertEqual(cb.summary(self.db)["cases"], 1)
        self.assertEqual(expected[0]["matches"], [])
        self.assertEqual(expected[0]["feedback"]["note"], "局部检查")
        self.assertEqual(cb.find("lAMP 局部检查", self.db)[0]["id"], key)
        self.assertIn("feedback", cb.find('"decision"', self.db)[0]["matches"])
        self.assertEqual(cb.find("not-present", self.db), [])

    def test_issue_search_and_partial_approval(self):
        item=self.add()
        cb.feedback(item,'认可','仅认可颜色',self.db,scopes=['材质'])
        self.assertEqual(self.one("抽屉并入柜体")["id"],item)
        self.assertEqual(self.one("柜子 仅认可颜色")["id"],item)
        self.assertFalse(self.one()["benchmark"])
        cb.feedback(item,'需修改','间隙不足',self.db,scopes=['功能'])
        self.assertEqual(self.one('需修改')['aspects']['材质']['decision'],'认可')
        self.assertEqual(self.one('间隙不足')['aspects']['功能']['decision'],'需修改')
        self.assertFalse(cb.find('',self.db,approved=True))

    def test_no_inference_from_note(self):
        item=self.add()
        cb.feedback(item,'认可','只认可颜色',self.db)
        self.assertFalse(self.one()["benchmark"])
        cb.feedback(item,'需修改','',self.db)
        self.assertEqual(self.one()['feedback']['note'],'')

    def test_exclusion_reversible_by_id(self):
        item=self.add()
        cb.feedback(item,'认可','',self.db,scopes=['整体'])
        self.assertTrue(self.one()['benchmark'])
        cb.usage(item,True,'更正误勾',self.db)
        row=self.one()
        self.assertTrue(row['excluded'])
        self.assertEqual(row['feedback']['decision'],'认可')
        self.assertFalse(row['benchmark'])
        self.assertEqual(row['tech'],'通过')
        self.assertFalse(cb.find('',self.db,approved=True))
        self.assertEqual(cb.summary(self.db)['raw']['认可'],1)
        self.assertEqual(cb.summary(self.db)['eligible'].get('认可',0),0)
        cb.usage(item,False,'确认可用',self.db)
        self.assertTrue(self.one()['benchmark'])

    def test_no_ranking_or_unscoped_correction(self):
        a=self.add()
        cb.feedback(a,'认可','完整',self.db,scopes=['整体'])
        b=self.add(file='b.fbx',asset='同名印象')
        self.assertEqual([r['id'] for r in cb.find('',self.db)],[b,a])
        cb.usage(a,True,'只排除此件',self.db)
        self.assertFalse(self.one()['excluded'])
        with self.assertRaises(ValueError):
            cb.usage("not-an-id",True,'任意',self.db)

    def test_new_scope_or_reference_requires_fresh_evidence(self):
        key=self.add(reference='a.png')
        cb.feedback(key,'认可','',self.db,scopes=['整体'])
        self.add(reference='b.png',scope='带陈设')
        self.assertEqual(self.one()['tech'],'待验')
        self.assertEqual(self.one()['feedback']['decision'],'待确认')
        self.add()
        self.assertFalse(self.one()['benchmark'])
        self.assertEqual(self.one()['tech'],'待验')
        self.add(rechecked=True)
        self.assertEqual(self.one()['tech'],'通过')
        self.assertFalse(self.one()['benchmark'])

    def test_auto_replay_and_attachment_change(self):
        self.add(textures='normal.png')
        data=dict(project=str(self.assets),asset='柜子',file='a.fbx',textures='normal.png',tech='待验')
        self.assertEqual(cb.record([data],self.db,True)[0]['action'],'unchanged')
        (self.assets/'normal.png').write_bytes(b'replaced')
        self.assertEqual(cb.record([data],self.db,True)[0]['action'],'review')
        self.assertEqual(self.one()['tech'],'待验')
        self.assertEqual(self.one()['actual'],200)
        self.assertEqual(self.one()['feedback']['decision'],'待确认')
        self.assertEqual(cb.record([data],self.db,True)[0]['action'],'unchanged')

    def test_sp_maps_follow_signed_receipt(self):
        maps={x:dict(file=x+'.png',sha256=cb.sha(self.assets/(x+'.png'))) for x in ('normal','albedo')}
        data=dict(delivery=dict(maps=maps,files=[str(self.assets/m['file']) for m in maps.values()]))
        receipt=self.assets/'result.json'
        receipt.write_text(json.dumps(data),encoding='utf8')
        key=self.add(evidence_files='result.json')
        cb.feedback(key,'认可','',self.db,scopes=['整体'])
        self.assertEqual(len(self.one()['verified_maps']),2)
        (self.assets/'normal.png').write_bytes(b'replaced')
        row=self.one()
        self.assertFalse(row['benchmark'])
        self.assertTrue(any('normal' in f for f in row['changed']))
        receipt.write_text('{}',encoding='utf8')
        self.assertEqual(self.one()['changed'],['result.json'])

    def test_sp_receipt_does_not_follow_foreign_files(self):
        (self.root/'foreign.png').write_bytes(b'x')
        data=dict(delivery=dict(maps={'A':dict(file='foreign.png',sha256=cb.sha(self.root/'foreign.png'))},
                                files=[str(self.root/'foreign.png')]))
        (self.assets/'result.json').write_text(json.dumps(data),encoding='utf8')
        self.add(evidence_files='result.json')
        self.assertTrue(self.one()['changed'])
        self.assertEqual(self.one()['verified_maps'],[])

    def test_budget_initial_survives_revision(self):
        self.add(minimum=120,maximum=180,recommended=150)
        self.add(recommended=200,maximum=210)
        row=cb.calibrate('',self.db)[0]
        self.assertEqual((row['delta'],row['band'],row['estimate']),(50,'偏高',150))
        self.assertEqual(row['percent'],33.33)
        self.add(file='b.fbx')
        self.add(file='b.fbx',recommended=180)
        self.assertIsNone(cb.calibrate('',self.db)[0]['delta'])

    def test_linked_scene_and_unique_cost(self):
        key=self.add(geometry_id='mesh-v1')
        self.add(file='b.fbx',geometry_id='mesh-v1')
        scene=self.add(file='c.blend',kind='场景',related=[key],instances=4,device='目标机',
                       camera='背面',lighting='背光',actual=800,performance='仅估算')
        self.assertEqual(self.one('背面 目标机')['related'],[key])
        self.assertEqual(len(cb.find(key,self.db)),2)
        self.assertEqual(self.one('背光')['instances'],4)
        self.assertEqual(len({x['geometry'] for x in cb.calibrate('',self.db)}),2)
        with self.assertRaises(ValueError):
            self.add(related=[scene])
        with self.assertRaises(ValueError):
            self.add(related=['unknown'])
        self.assertEqual(len(cb.find('',self.db)),3)

    def test_live_parent_correction_is_local_to_linked_shot(self):
        key=self.add()
        cb.feedback(key,'认可','',self.db,scopes=['整体'])
        self.add(file='c.blend',kind='场景',shot='近景',related=[key])
        self.add(file='b.fbx',kind='场景',shot='远景')
        self.assertFalse(self.one('近景')['related_changes'])
        cb.usage(key,True,'暂排',self.db)
        self.assertEqual(self.one('近景')['related_changes'],[key])
        self.assertFalse(self.one('远景')['related_changes'])
        self.add(file='c.blend',kind='场景',shot='近景')
        self.assertEqual(self.one('近景')['related_changes'],[key])
        self.add(file='c.blend',kind='场景',shot='近景',related=[key],rechecked=True)
        self.assertFalse(self.one('近景')['related_changes'])
        (self.assets/'a.fbx').write_bytes(b'new')
        self.assertEqual(self.one('近景')['related_changes'],[key])

    def test_ceiling_and_missing_actual(self):
        with self.assertRaises(ValueError):
            self.add(limit=180,recommended=230,tech="待验")
        self.add(actual=None,recommended=115,minimum=110,maximum=175,tech="待验")
        self.add(actual=130,recommended=125)
        row=cb.calibrate('',self.db)[0]
        self.assertEqual(row['delta'],15)
        self.assertEqual(row['initial']['timing'],'事前')

    def test_snapshot_and_interaction_scope(self):
        key=self.add(interaction="静态")
        cb.feedback(key,'认可','',self.db,scopes=['整体'])
        self.assertTrue(self.one('静态')['feedback_at'])
        self.assertEqual(cb.summary(self.db)['revision'],2)
        self.add(interaction="独立开合")
        self.assertIn('interaction',self.one('独立开合')['pending'])
        self.assertGreater(cb.summary(self.db)['revision'],2)
