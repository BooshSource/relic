
import hashlib
import json
import struct
import math
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import knacked_character as backend
from job import Job
from relic_motion import RelicMotion, ASSETS
from PIL import Image

class NativeTests(unittest.TestCase):
    def test_default_output_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);app=root/'ReKnacked';app.mkdir();game=root/'game';game.mkdir();src=game/'player.cdata';src.touch()
            with patch.object(backend,'HERE',app):
                out=backend.output_path(src)
                self.assertEqual(out,root/'Output')
                self.assertFalse(out.exists())
                out.mkdir();(out/'existing.txt').touch()
                with self.assertRaises(ValueError):backend.output_path(src)
                explicit=root/'custom'
                self.assertEqual(backend.output_path(src,explicit),explicit)
                explicit.mkdir();(explicit/'existing.txt').touch()
                with self.assertRaises(ValueError):backend.output_path(src,explicit)

    def test_clean_output_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'player.cdata';src.touch();out=root/'Output'
            def worker(src,out,relics,workers,timeline,log,progress,cancel,report,save_report):
                self.assertEqual({p.name for p in out.iterdir()}, {'ExportReport.json'})
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td);model=work/'model.glb';model.write_bytes(b'model bytes');(work/'raw.bin').write_bytes(b'raw');(work/'noise.json').write_text('{}')
                    report['stage']='Model export';progress(1,2)
                    self.assertEqual(json.loads((out/'ExportReport.json').read_text())['progress'],50)
                    relative=Path('Characters/Original/model.glb')
                    backend.publish_models(src,out,[(model,relative)],lambda: None,out/'ExportReport.json')
                    report['models']=[{'file':relative.as_posix()}];report['character_count']=1
                    return out
            with patch.object(backend,'_extract',worker):
                self.assertEqual(backend.extract(src,out,workers=1),out)
            self.assertEqual({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}, {'Characters/Original/model.glb','ExportReport.json'})
            report=json.loads((out/'ExportReport.json').read_text());self.assertEqual(report['status'],'complete');self.assertEqual(report['progress'],100);self.assertEqual(report['character_count'],1);self.assertNotIn(str(root),json.dumps(report))
            with self.assertRaises(ValueError):backend.extract(src,out,workers=1)

    def test_cancel_retains_published_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'player.cdata';src.touch();out=root/'Output'
            def worker(src,out,relics,workers,timeline,log,progress,cancel,report,save_report):
                model=root/'model.glb';model.write_bytes(b'model bytes')
                def stop():
                    if (out/'Characters/Original/model.glb').exists():raise backend.ExtractionCancelled('cancel')
                backend.publish_models(src,out,[(model,Path('Characters/Original/model.glb'))],stop,out/'ExportReport.json')
            with patch.object(backend,'_extract',worker):
                with self.assertRaises(backend.ExtractionCancelled):backend.extract(src,out,workers=1)
            self.assertEqual((out/'Characters/Original/model.glb').read_bytes(), b'model bytes')
            self.assertEqual(json.loads((out/'ExportReport.json').read_text())['status'],'cancelled')

    def test_report_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'player.cdata';src.touch();out=root/'Output'
            with patch.object(backend,'_extract',side_effect=RuntimeError(str(root))):
                with self.assertRaises(RuntimeError):backend.extract(src,out,workers=1)
            report=json.loads((out/'ExportReport.json').read_text());self.assertEqual(report['status'],'failed');self.assertNotIn(str(root),json.dumps(report))
            self.assertEqual({p.name for p in out.iterdir()},{'ExportReport.json'})

    def test_protect_game_and_app_directories(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);app=root/'ReKnacked';app.mkdir();game=root/'game';data=game/'data'/'cdata';data.mkdir(parents=True);src=data/'player.cdata';src.write_bytes(b'important game data')
            with patch.object(backend,'HERE',app):
                for dest in (root,app,app/'new',game,game/'data',data,data/'new',src):
                    with self.subTest(dest=dest):
                        with self.assertRaises(ValueError):backend.output_path(src,dest)
            self.assertEqual(src.read_bytes(),b'important game data')

    def test_existing_output_is_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'player.cdata';src.write_bytes(b'game');out=root/'Output';out.mkdir();sentinel=out/'important.txt';sentinel.write_bytes(b'keep')
            with self.assertRaises(ValueError):backend.extract(src,out,workers=1)
            self.assertEqual(sentinel.read_bytes(),b'keep');self.assertEqual(src.read_bytes(),b'game')
            self.assertEqual(list(out.iterdir()),[sentinel])

    def test_output_link_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'player.cdata';src.touch();target=root/'important';target.mkdir();sentinel=target/'keep';sentinel.write_bytes(b'keep');link=root/'Output'
            try:link.symlink_to(target,target_is_directory=True)
            except OSError:self.skipTest('Symlink creation unavailable')
            with self.assertRaises(ValueError):backend.output_path(src,link)
            with self.assertRaises(ValueError):backend.output_path(src,link/'nested')
            self.assertEqual(sentinel.read_bytes(),b'keep')

    def test_private_workspace_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);sentinel=root/'important';sentinel.write_bytes(b'keep');messages=[]
            with patch.object(backend.tempfile,'gettempdir',return_value=str(root)):
                with backend.private_workspace(messages.append) as work:
                    (work/'nested').mkdir();(work/'nested'/'raw').write_bytes(b'data')
                self.assertFalse(work.exists());self.assertEqual(sentinel.read_bytes(),b'keep');self.assertFalse(messages)
                with self.assertRaises(RuntimeError):
                    with backend.private_workspace(messages.append) as work:
                        (work/'raw').touch();raise RuntimeError('test failure')
                self.assertFalse(work.exists());self.assertEqual(sentinel.read_bytes(),b'keep')

    def test_workspace_link_is_not_followed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);target=root/'important';target.mkdir();sentinel=target/'keep';sentinel.write_bytes(b'keep');messages=[]
            with patch.object(backend.tempfile,'gettempdir',return_value=str(root)):
                with backend.private_workspace(messages.append) as work:
                    try:(work/'link').symlink_to(target,target_is_directory=True)
                    except OSError:self.skipTest('Symlink creation unavailable')
                self.assertTrue(work.exists());self.assertTrue(messages);self.assertEqual(sentinel.read_bytes(),b'keep')

    def test_workspace_hardlink_is_not_touched(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);sentinel=root/'important';sentinel.write_bytes(b'keep');messages=[]
            with patch.object(backend.tempfile,'gettempdir',return_value=str(root)):
                with backend.private_workspace(messages.append) as work:
                    try:os.link(sentinel,work/'link')
                    except OSError:self.skipTest('Hardlink creation unavailable')
                self.assertTrue(work.exists());self.assertTrue(messages);self.assertEqual(sentinel.read_bytes(),b'keep')

    def test_workspace_replaced_root_not_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);messages=[]
            with patch.object(backend.tempfile,'gettempdir',return_value=str(root)):
                with backend.private_workspace(messages.append) as work:
                    moved=root/'original';work.rename(moved);work.mkdir();(work/'important').write_bytes(b'keep')
                self.assertEqual((work/'important').read_bytes(),b'keep');self.assertTrue(moved.exists());self.assertTrue(messages)

    def test_publication_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'player.cdata';src.write_bytes(b'game');model=root/'model.glb';model.write_bytes(b'model');out=root/'Output';out.mkdir();report=out/'ExportReport.json';report.write_text('{}')
            with self.assertRaises(ValueError):backend.publish_models(src,out,[(model,Path('Characters/Original/../../../player.cdata'))],lambda:None,report)
            self.assertEqual(src.read_bytes(),b'game');self.assertEqual(list(out.iterdir()),[report])

    def test_publication_refuses_inserted_file(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'player.cdata';src.touch();model=root/'model.glb';model.write_bytes(b'model');out=root/'Output';out.mkdir();report=out/'ExportReport.json';report.write_text('{}');sentinel=out/'Characters'/'Original'/'second.glb'
            def published(relative):sentinel.write_bytes(b'important')
            with self.assertRaises(FileExistsError):backend.publish_models(src,out,[(model,Path('Characters/Original/first.glb')),(model,Path('Characters/Original/second.glb'))],lambda:None,report,published)
            self.assertEqual(sentinel.read_bytes(),b'important');self.assertEqual((sentinel.parent/'first.glb').read_bytes(),b'model')

    def test_report_replaced_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'player.cdata';src.touch();out=root/'Output'
            def worker(src,out,relics,workers,timeline,log,progress,cancel,report,save_report):
                original=out/'ExportReport.json';moved=out/'moved.json'
                try:original.rename(moved)
                except PermissionError:self.skipTest('Open report cannot be renamed on this system')
                original.write_bytes(b'important');save_report()
            with patch.object(backend,'_extract',worker):
                with self.assertRaises(RuntimeError):backend.extract(src,out,workers=1)
            self.assertEqual((out/'ExportReport.json').read_bytes(),b'important')

    def test_icons(self):
        for name in ('knacked.ico','window_relic.ico'):
            with Image.open(ASSETS/name) as icon:
                self.assertTrue({(16,16),(32,32),(48,48),(256,256)}.issubset(icon.ico.sizes()))

    def test_integrity(self):
        self.assertTrue(backend.get_tools().is_dir())
        self.assertEqual(len(backend.BLOBS),13)

    def test_motion(self):
        m=RelicMotion();self.assertEqual(len(m.parts),114)
        with Image.open(ASSETS/'relic_atlas.png') as atlas:
            for p in m.parts:
                self.assertTrue(p.sx>=0 and p.sy>=0 and p.sx+p.w<=atlas.width and p.sy+p.h<=atlas.height)
        for _ in range(7200):
            m.step(1/120)
            self.assertGreaterEqual(m.parts[61].x-m.parts[60].x,51-1e-9)
            self.assertTrue(all(math.isfinite(p.x+p.y+p.a) and math.hypot(p.x-p.ax,p.y-p.ay)<18 for p in m.parts))
        self.assertTrue(any(abs(p.x-p.ax)>.1 for p in m.parts))

    def test_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'player.cdata';src.touch();out=root/'output'
            job=Job()
            def worker(src,dest,relics,workers,log,progress,cancel):
                dest.mkdir();log('actual worker message');progress(1,2);(dest/'model.glb').touch();return dest
            with patch.object(backend,'extract',worker):
                job.start(dict(source=str(src),output=str(out),workers=1,relics=True));job.thread.join(5)
            state=job.snapshot(0,0);self.assertEqual(state['status'],'complete');self.assertEqual(state['progress'],100);self.assertTrue(state['can_open']);self.assertTrue(any(e['message']=='actual worker message' for e in state['events']))

    def test_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'player.cdata';src.touch();job=Job()
            entered=threading.Event()
            def worker(src,dest,relics,workers,log,progress,cancel):
                entered.set();cancel.wait(5)
                if cancel.is_set():raise backend.ExtractionCancelled('cancelled')
                raise RuntimeError('cancel timeout')
            with patch.object(backend,'extract',worker):
                job.start(dict(source=str(src),output=str(root/'output'),workers=1,relics=False));self.assertTrue(entered.wait(5));job.stop();job.thread.join(5)
            self.assertEqual(job.snapshot(0,0)['status'],'cancelled');self.assertFalse(job.snapshot(0,0)['can_open'])

    def test_invalid_source(self):
        job=Job()
        with self.assertRaises(ValueError):job.start(dict(source='',output='',workers=1,relics=False))
        self.assertEqual(job.status,'idle')

    def test_worker_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'player.cdata';src.touch();job=Job()
            with patch.object(backend,'extract',side_effect=RuntimeError('test failure')):
                job.start(dict(source=str(src),output=str(root/'output'),workers=1,relics=False));job.thread.join(5)
            state=job.snapshot(0,0);self.assertEqual(state['status'],'failed');self.assertTrue(any(e['kind']=='ERROR' and e['message']=='test failure' for e in state['events']))

if __name__=='__main__':unittest.main()
