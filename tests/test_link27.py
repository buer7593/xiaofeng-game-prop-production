"""Offline review and dependency checks. No host or user data required."""
import sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
root=Path(__file__).resolve().parents[1]
if not (root/'scripts').exists():
    root=next((root/'.agents/skills').glob('xiaofeng-*'))
sys.path.insert(0,str(root/'scripts'))
import asset_review as rev
import artwork as art
import asset_cases as cases


class Review27(unittest.TestCase):
    def test_mixed_winding_with_no_degenerate_faces(self):
        self.assertTrue(rev.triangle_quality([.06,-.003])['fold'])
        self.assertFalse(rev.triangle_quality([.04,.09])['fold'])
        self.assertTrue(rev.triangle_quality([0,.01])['degenerate'])

    def test_budget_does_not_subtract_shared_instances_from_draw_cost(self):
        rows=[dict(name=n,mesh=m,source=c,evaluated=c,layer="x",signature=m)
              for n,m,c in [('body','b',160),('twin','b',160),('floor','p',80)]]
        costs=rev.budget(rows,{"car":["body","twin"],"stage":["floor"]},["stage"])
        self.assertEqual((costs["delivery"],costs["unique_source"],costs["auxiliary"]),(320,160,80))
        with self.assertRaises(ValueError):
            rev.budget(rows,{},["bad"])

    def test_animation_fingerprint(self):
        pt=NS(co=[17,-.33],handle_left=[16,-.33],handle_right=[18,-.33],interpolation='BEZIER')
        fc=NS(data_path='location',array_index=0,keyframe_points=[pt])
        obj=NS(name='door',animation_data=NS(action=NS(fcurves=[fc])))
        a=rev.action_signals([obj])
        pt.co[1]+=.12
        self.assertNotEqual(a,rev.action_signals([obj]))
        self.assertFalse(rev.action_signals([NS(name='static')]))

    def test_frame_intent(self):
        boxes=[(1,[10,10,50,75]),(3,[80,40,110,80]),(5,None)]
        a=rev.framing(boxes,[100,100],'keep')
        b=rev.framing(boxes,[100,100],'exit')
        self.assertEqual(a['review_frames'],[3,5])
        self.assertEqual(b['review_frames'],[])
        self.assertEqual(b['clipped'],[3])
        self.assertEqual(b['outside'],[5])
        self.assertEqual(rev.framing([(1,[10,5,60,30])],[100,100],'exit')['outside'],[])

    def test_project_discovery_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            top=Path(tmp)
            self.assertFalse(cases.project_roots(top))
            root=top/'制作过程'/'项目案例'
            root.mkdir(parents=True)
            (root/'cases.sqlite3').touch()
            self.assertEqual(cases.project_roots(top),[root.resolve()])
            self.assertFalse(cases.project_roots(top/'制作过程'/'项目案例'))
            self.assertFalse((top/'项目案例').exists())

    def test_initial_timestamp_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/'asset.fbx').write_bytes(b'fixture')
            item=dict(file='asset.fbx',asset='car',project=str(path),actual=120,recommended=110,
                      estimated_at="2026-01-04T05:06:07+08:00")
            cases.record([item],path/'db')
            cases.record([dict(item,recommended=115)],path/'db')
            row=cases.calibrate('',path/'db')[0]
            self.assertEqual(row['initial']['estimated_at'],item['estimated_at'])
            self.assertEqual(row['delta'],10)
            with self.assertRaises(ValueError):
                cases.record([dict(item,estimated_at='yesterday')],path/'db')

    def setUp(self):
        self.state=art.empty()
        self.labels={'car/geometry':'1','stage/geometry':'1','stage/placement':'1','camera/S':'a','camera/T':'b','light/A':'1'}
        self.link("model",parts=self.labels,uses=[])

    def link(self,key,**kw):
        art.register_link(self.state,dict(op="link",key=key,artifact='v1',**kw))

    def test_watch_inventory_includes_new_removed_and_unknown(self):
        self.link('shot',uses=['model'],watch={'model':['car/geometry']})
        for key in ('new/geometry','@unclassified','@file'):
            self.link('model',parts={**self.labels,key:'x'})
            self.assertIn('shot',art.impact(self.state))
        self.link('model',parts={k:v for k,v in self.labels.items() if k!='camera/T'})
        self.assertIn('shot',art.impact(self.state))
        self.link('model',parts={**self.labels,'light/A':'3'})
        self.assertFalse(art.impact(self.state))

    def test_camera_and_asset_scope(self):
        self.link('hero',uses=['model'],watch={'model':{'camera':'S'}})
        self.link('stage',uses=['model'],watch={'model':{'asset':True,'auxiliary':['stage']}})
        self.link('model',parts={**self.labels,'camera/T':'d'})
        self.assertFalse(art.impact(self.state))
        self.link('model',parts={**self.labels,'stage/placement':'2'})
        self.assertEqual(set(art.impact(self.state)),{'hero'})
        self.link('model',parts={**self.labels,'car/geometry':'3'})
        self.assertEqual(set(art.impact(self.state)),{'hero','stage'})
        with self.assertRaises(ValueError):
            self.link('oops',uses=['model'],watch={'model':{'camera':'absent'}})

    def test_legacy_watch_migration(self):
        self.link('one',uses=['model'],watch={'model':['car/geometry']})
        self.state['links']['one'].pop('inventory',None)
        self.assertFalse(art.impact(self.state))
        self.link('model',parts={**self.labels,'new':'a'})
        self.assertIn('one',art.impact(self.state))

    def test_animation_respects_roles_without_hiding_new_parts(self):
        groups={'stage':['desk'],'car':['door']}
        objs=[NS(name=name,type=t,data=None) for name,t in
              [('S','CAMERA'),('T','CAMERA'),('L','LIGHT'),('desk','MESH'),('door','MESH')]]
        parts={'car/geometry':'1','stage/geometry':'2','stage/placement':'3','car/placement':'4'}
        signals={'camera/S':'1','camera/T':'1','light/L':'1'}
        changes={'action/T':'changed','action/desk':'changed','action/L':'changed'}
        rev.merge_actions(signals,parts,groups,objs,changes)
        self.assertEqual(signals['camera/S'],'1')
        self.assertNotEqual(signals['camera/T'],'1')
        self.assertNotEqual(parts['stage/placement'],'3')
        self.assertEqual(parts['car/placement'],'4')
        initial={'camera/S':'1','camera/T':'1','light/L':'1','car/geometry':'1',
                 'stage/geometry':'2','stage/placement':'3','car/placement':'4'}
        self.link('model',parts=initial)
        self.link('main',uses=['model'],watch={'model':dict(asset=True,auxiliary=['stage'])})
        self.link('model',parts={**signals,**parts})
        self.assertFalse(art.impact(self.state))
        self.link('model',parts={**signals,**parts,'latch/geometry':'x'})
        self.assertEqual(art.impact(self.state)['main']['model'],['latch/geometry'])
