

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import time
import struct
import subprocess
import sys
import tempfile
import stat
import re
from contextlib import contextmanager
import threading

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REV = 'd2dc18b03098f65e41c46bde2ebfbd074bcfc3de'
BLOBS = {
    'knack_animation_export': '4cfaeb282d2f1192b4b7891e5f8f458569fc0257',
    'knack_animations': '9deb1ffb6a1bf11ba4f7f9f758d64d6d8794f00f',
    'knack_assembly': '90fd99b0d19d08583fbbb95f29f293e3047fa4d4',
    'knack_cdata_scan': 'cf1079e7a15ecfdd255f992d81addcf31fd5ab7a',
    'knack_collect_face_textures': '00a47782ac55e308d1551bccb4d7ee2286a8e403',
    'knack_export_custom': '34252456b936067888e7556d1c44e15fc3652e70',
    'knack_face_integrate': '050f93c2ccd5130f27e9be459f7a9fd83801fa7e',
    'knack_non_special_parallel': '6c5a6b5b6b0f14da4a45ddf5460df8ff929243b5',
    'knack_remaining_research': '7da6c9291ffbb352da4d51fe9d745f640ab75c82',
    'knack_rig': '5ef3550cc0a18745108a8109ee290d2ae5a39287',
    'knack_skn': '80be9553524499b63366a59ce65a18e0d835a0fe',
    'knack_texture_completion': '1651f9ecb4e88bbe95158635e7e95627aa743822',
    'knack_texture_materials': '9b00350477b6c172b4fb2c10ef8fd2da6c2c3470',
}
SPECIAL = ('Brittle', 'Dark', 'Diamond', 'Massive', 'Sunstone', 'Vampire')
STANDARD = ('Original', 'Glass', 'Wood', 'Ice', 'Metal', 'Giant', 'Robo')
ROBO_LAYOUTS = {'2p_60_300': 'chunk_model_60_2p', '2p_300': 'chunk_model_300_2p'}
ROBO_CLIPS = 544
ROBO_PARTS = 25
FORMS = STANDARD + SPECIAL
SPECIAL_LAYOUTS = ('60_300', '300_1200', '1200_5000', '5000')
FACE_CODE = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import knack_non_special_parallel as k
from knack_remaining_research import face
src, out = Path(sys.argv[2]), Path(sys.argv[3])
data = k.load_itro(src)
meshes, models = k.parse(data)
for name, start, end in models:
    stem = Path(name).stem
    if stem in ('face_cor_h', 'face_gls_a'):
        face(data[start:end], meshes, data, stem, out)
'''



def locate_source(value):
    p = Path(value).expanduser().resolve()
    if p.is_file():
        if p.suffix.lower() != '.cdata':
            raise ValueError('Select an unpacked player.cdata, not a PKG or executable.')
        return p
    for rel in ('CUSA00068/data/cdata/player.cdata', 'data/cdata/player.cdata', 'player.cdata'):
        f = p / rel
        if f.is_file():
            return f.resolve()
    raise FileNotFoundError('player.cdata not found. Select the unpacked game folder or the archive itself.')


def game_root(src):
    if src.parent.name.lower() == 'cdata' and src.parent.parent.name.lower() == 'data':
        base = src.parent.parent.parent
        return base.parent if base.name.lower().startswith('cusa') else base
    return src.parent


def default_output_path():
    return HERE.parent / 'Output'


def identity(st):
    return st.st_dev, st.st_ino


def is_redirect(st):
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, 'st_file_attributes', 0) & 0x400)


def checked_path(path):
    path = Path(os.path.abspath(os.fspath(path)))
    for part in (*reversed(path.parents), path):
        try:
            st = part.lstat()
        except FileNotFoundError:
            continue
        if is_redirect(st):
            raise ValueError('Symbolic links and junctions are not allowed in extraction write paths.')
        if part != path and not stat.S_ISDIR(st.st_mode):
            raise ValueError('An output path ancestor is not a directory.')
    return path


def output_path(src, requested=None):
    base = game_root(src)
    out = checked_path(Path(requested).expanduser() if requested else default_output_path())
    forbidden = [src, base / 'CUSA00068', base / 'CUSA00068-patch', HERE]
    if src.parent != base:
        forbidden.append(src.parent)
    if out == base or out in base.parents or out in src.parents or out == src or out in HERE.parents:
        raise ValueError('Choose a new output folder, not a source or application ancestor.')
    if any(out.is_relative_to(p) for p in forbidden):
        raise ValueError('Output cannot be inside the original game data or application files.')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Output folder must be new or empty; existing exports will not be overwritten.')
    return out


def require_identity(path, expected, directory=False):
    path = checked_path(path)
    st = path.lstat()
    if identity(st) != expected or (not stat.S_ISDIR(st.st_mode) if directory else not stat.S_ISREG(st.st_mode)):
        raise RuntimeError('Extraction path was replaced; refusing further writes or cleanup.')
    if not directory and st.st_nlink != 1:
        raise RuntimeError('Extraction file has multiple hard links; refusing further writes.')
    return path


def verify_workspace_tree(work, expected):
    require_identity(work, expected, directory=True)
    stack = [work]
    while stack:
        folder = stack.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                st = entry.stat(follow_symlinks=False)
                if is_redirect(st):
                    raise RuntimeError('Unexpected link or junction in temporary workspace.')
                if stat.S_ISDIR(st.st_mode):
                    if st.st_dev != expected[0]:
                        raise RuntimeError('Unexpected mounted filesystem in temporary workspace.')
                    stack.append(Path(entry.path))
                elif not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                    raise RuntimeError('Unexpected file type or hard link in temporary workspace.')
    require_identity(work, expected, directory=True)


@contextmanager
def private_workspace(log):
    base = checked_path(tempfile.gettempdir())
    work = Path(tempfile.mkdtemp(prefix='knacked_character_', dir=base))
    expected = identity(work.lstat())
    try:
        yield work
    finally:
        try:
            verify_workspace_tree(work, expected)
            shutil.rmtree(work)
        except (OSError, ValueError, RuntimeError):
            log('WARNING: Temporary workspace could not be safely cleaned. It was left in the system temporary directory; no other folders were removed.')


def git_blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def get_tools():

    p = HERE / 'backend' / 'tools'
    for name, expected in BLOBS.items():
        f = p / (name + '.py')
        if not f.is_file():
            raise FileNotFoundError(f'Missing bundled backend: {f}. Re-extract the ZIP.')
        data = f.read_bytes()
        if git_blob(data) != expected and git_blob(data.replace(b'\r\n', b'\n')) != expected:
            raise ValueError(f'Bundled backend failed integrity check: {f}. Re-extract the ZIP.')
    return p


def glb_info(path, animated=True):

    with path.open('rb') as f:
        magic, version, length = struct.unpack('<4sII', f.read(12))
        if magic != b'glTF' or version != 2 or length != path.stat().st_size:
            raise ValueError(f'Invalid GLB header: {path.name}')
        size, typ = struct.unpack('<I4s', f.read(8))
        if typ != b'JSON' or size > length - 20:
            raise ValueError(f'Invalid GLB JSON chunk: {path.name}')
        d = json.loads(f.read(size))
        bin_size, bin_type = struct.unpack('<I4s', f.read(8))
        if bin_type != b'BIN\0' or f.tell() + bin_size != length:
            raise ValueError(f'Invalid GLB BIN chunk: {path.name}')
    if len(d.get('buffers', [])) != 1 or d['buffers'][0]['byteLength'] > bin_size:
        raise ValueError(f'Invalid embedded buffer: {path.name}')
    for record in d.get('buffers', []) + d.get('images', []):
        if 'uri' in record and not record['uri'].startswith('data:'):
            raise ValueError(f'External dependency in {path.name}')
    if not d.get('meshes') or not d.get('nodes'):
        raise ValueError(f'Empty model: {path.name}')
    clips = d.get('animations', [])
    if animated and (not clips or not all(a.get('channels') and a.get('samplers') for a in clips)):
        raise ValueError(f'No playable animation clips: {path.name}')
    for a in clips:
        for c in a['channels']:
            if not 0 <= c['sampler'] < len(a['samplers']) or not 0 <= c['target'].get('node', -1) < len(d['nodes']):
                raise ValueError(f'Invalid animation channel: {path.name}')
    return dict(clips=len(clips), animation_names=[x.get('name','') for x in clips], meshes=len(d['meshes']), bytes=length)


class ExtractionCancelled(RuntimeError):
    pass


def terminate_tree(p):
    if p.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, creationflags=subprocess.CREATE_NO_WINDOW)
        if p.poll() is None:
            p.kill()
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def publish_models(src, out, pending, check_cancel, report_path, on_published=lambda relative: None, on_partial=lambda relative: None, guard=lambda: None):
    guard()
    checked_path(out)
    out_id = identity(out.lstat())
    if set(out.iterdir()) != {report_path}:
        raise ValueError('Output folder changed during extraction. No files overwritten.')
    require_identity(report_path, identity(report_path.lstat()))
    owned_dirs = {out: out_id}
    for source, relative in pending:
        check_cancel()
        guard()
        if len(relative.parts) != 3 or relative.parts[0] not in ('Characters', 'Relics') or relative.parts[1] not in FORMS or not re.fullmatch(r'[A-Za-z0-9_-]+\.glb', relative.name):
            raise ValueError('Invalid output model path.')
        require_identity(out, out_id, directory=True)
        dest = out / relative
        for folder in (dest.parent.parent, dest.parent):
            if folder not in owned_dirs:
                checked_path(folder)
                folder.mkdir()
                owned_dirs[folder] = identity(folder.lstat())
            require_identity(folder, owned_dirs[folder], directory=True)
        checked_path(dest)
        created = False
        try:
            with source.open('rb') as reader, dest.open('xb') as writer:
                created = True
                shutil.copyfileobj(reader, writer, 4 * 1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
        except BaseException:
            if created:
                on_partial(relative)
            raise
        on_published(relative)
    check_cancel()


def _extract(src, out, relics, workers, timeline, log, progress, cancel, report, save_report):
    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise ExtractionCancelled('Extraction cancelled.')
    check_cancel()
    if not 1 <= workers <= min(61, os.cpu_count() or 1):
        raise ValueError('Invalid worker count.')
    if not math.isfinite(timeline) or timeline <= 0:
        raise ValueError('Timeline rate must be positive.')
    try:
        import numpy
        import PIL
    except ImportError as e:
        raise RuntimeError('NumPy and Pillow must already be installed in your Python environment. No automatic downloads are performed.') from e
    tools = get_tools()
    stages_done = 0
    model_count = 0
    relic_count = 0
    warnings = []
    pending = []
    prepared = {}
    stage_count = 12 + (1 if relics else 0)
    with private_workspace(log) as work:
        root = work / 'export'
        special = work / 'special'
        def run(label, module, *args, inline=False):
            nonlocal stages_done
            check_cancel()
            report["stage"] = label
            save_report()
            log('\n' + label)
            cmd = [sys.executable, '-u'] + (['-c', module] if inline else [str(tools / (module + '.py'))]) + list(map(str, args))
            env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', TEMP=str(work), TMP=str(work), TMPDIR=str(work))
            tail = []
            group = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
            with subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env, **group) as p:
                lines = queue.Queue()
                def read_lines():
                    try:
                        for line in p.stdout:
                            lines.put(line.rstrip())
                    finally:
                        lines.put(None)
                reader = threading.Thread(target=read_lines, daemon=True)
                reader.start()
                try:
                    while True:
                        check_cancel()
                        try:
                            line = lines.get(timeout=.1)
                        except queue.Empty:
                            continue
                        if line is None:
                            break
                        log(line.replace(str(work), "[temporary workspace]"))
                        tail.append(line)
                        if len(tail) > 60: tail.pop(0)
                    while p.poll() is None:
                        check_cancel()
                        time.sleep(.05)
                    rc = p.returncode
                    check_cancel()
                except BaseException:
                    terminate_tree(p)
                    p.wait()
                    raise
                finally:
                    reader.join(timeout=2)
            stages_done += 1
            progress(stages_done, stage_count + 1)
            if rc:
                raise RuntimeError(f'{label} failed (exit {rc}). See console output.')
        def prepare(p, group, name, animated):
            check_cancel()
            info = glb_info(p, animated)
            relative = Path(group) / name / p.name
            pending.append((p, relative))
            prepared[relative] = dict(file=relative.as_posix(), form=name, kind=group, **info)
            return info
        run('Read original character metadata', 'knack_cdata_scan', src, '--out', root/'SourceData/cdata_scan')
        run('Decode special character layouts', 'knack_assembly', src, '--out', special)
        
        if relics:
            run('Decode individual special relic meshes', 'knack_export_custom', src, '--out', special/'Parts')
        run('Embed special character textures', 'knack_texture_materials', '--source', special/'custom_texture_research.zip', '--assembled', special/'Assembled', '--parts', special/'Parts', '--out', root)
        for folder in ('Layouts', 'RawMetadata', 'RawModelRecords', 'RawTextures'):
            if (special/folder).is_dir():
                shutil.copytree(special/folder, root/folder, dirs_exist_ok=True)
        run('Build special character rigs', 'knack_rig', '--source', root/'Assembled', '--layouts', root/'Layouts', '--out', root)
        run('Apply special character skin weights', 'knack_skn', '--root', root)
        run('Decode original motion tracks', 'knack_animations', '--input', src, '--out', root/'Animations')
        run('Embed special character animation clips', 'knack_animation_export', '--root', root, '--fps', timeline)
        args = ['--input', src, '--root', root, '--workers', workers, '--fps', timeline]
        if not relics:
            args.append('--no-parts')
        run('Export original, environmental and Robo characters', 'knack_non_special_parallel', *args)
        
        try:
            run('Decode character face meshes', FACE_CODE, tools, src, root/'RemainingResearch/Faces', inline=True)
            run('Collect character texture corrections', 'knack_collect_face_textures', '--root', root)
            run('Apply face, Ice and Robo texture corrections', 'knack_texture_completion', '--root', root, '--patch-models')
            run('Integrate original body and face', 'knack_face_integrate', '--root', root)
        except ExtractionCancelled:
            raise
        except Exception as e:
            warnings.append('Optional character appearance refinement incomplete.')
            report['warnings'] = warnings
            save_report()
            log('WARNING: '+str(e))
        
        for form in FORMS:
            folder = root/'Assembled'/form
            models = sorted(p for p in folder.glob('*.glb') if '_Animated' in p.stem and not p.stem.endswith('_TextureFix'))
            if not models:
                raise RuntimeError(f'No animated outputs for {form}.')
            if form == 'Robo':
                expected = {f'Robo_{layout}_Animated' + ('' if timeline == 60 else '_' + hashlib.sha256(repr((float(timeline), [])).encode()).hexdigest()[:8]) for layout in ROBO_LAYOUTS}
                if {p.stem for p in models} != expected:
                    raise RuntimeError('Missing or unexpected Robo Knack layouts.')
            if form in SPECIAL and len(models) != len(SPECIAL_LAYOUTS):
                raise RuntimeError(f'Unexpected number of special layouts: {form}: {len(models)}')
            for p in models:
                face = folder/'FaceIntegrated'/(p.stem+'_FaceIntegrated.glb')
                fix = p.with_name(p.stem+'_TextureFix.glb')
                best = face if face.is_file() else fix if fix.is_file() else p
                info = prepare(best, 'Characters', form, True)
                if form == 'Robo':
                    rig = json.loads(p.with_suffix('.rig.json').read_text(encoding='utf-8'))
                    layout = next(k for k in ROBO_LAYOUTS if p.stem.startswith('Robo_'+k+'_Animated'))
                    if (info['clips'] != ROBO_CLIPS or rig.get('animation_source') != ROBO_LAYOUTS[layout] or rig.get('clips') != ROBO_CLIPS or rig.get('unmapped_joints') or rig.get('relic_count') != 138 or rig.get('joint_count') != 124):
                        raise RuntimeError('Incomplete Robo Knack geometry or animation bank.')
                    prepared[Path('Characters') / form / best.name].update(animation_source=rig['animation_source'], joints=rig['joint_count'], relic_instances=rig['relic_count'], zero_span_entries=rig['zero_span_entries'])
                model_count += 1
                log(f'  {form}: {best.name} ({info["clips"]} clips)')
        standard_count = sum(relative.parts[1] in STANDARD for _, relative in pending if relative.parts[0] == 'Characters')
        if standard_count != 35:
            raise RuntimeError(f'Expected 35 standard layouts from pinned backend, found {standard_count}.')
        if relics:
            for form in FORMS:
                folder = root/'Parts'/form
                for p in sorted(folder.glob('*.glb')):
                    if p.stem.endswith(('_Static', '_TextureFix')):
                        continue
                    fix = p.with_name(p.stem+'_TextureFix.glb')
                    prepare(fix if fix.is_file() else p, 'Relics', form, False)
                    relic_count += 1
                if form == 'Robo' and sum(relative.parts[:2] == ('Relics', form) for _, relative in pending) != ROBO_PARTS:
                    raise RuntimeError('Incomplete Robo Knack relic set.')
                if not any(relative.parts[:2] == ('Relics', form) for _, relative in pending):
                    raise RuntimeError(f'No individual relic meshes for {form}.')
        check_cancel()
        if len({relative for _, relative in pending}) != len(pending):
            raise RuntimeError('Duplicate model export names.')
        log('\nWriting final GLB models')
        report["stage"] = "Writing final GLB models"
        save_report()
        def published(relative):
            report['models'].append(prepared[relative])
            count = 'character_count' if relative.parts[0] == 'Characters' else 'relic_count'
            report[count] += 1
            save_report()
        def partial(relative):
            report.setdefault('incomplete_files', []).append(relative.as_posix())
            save_report()
        publish_models(src, out, pending, check_cancel, out / "ExportReport.json", published, partial, save_report)
        report["character_count"] = model_count
        report["relic_count"] = relic_count
        progress(stage_count + 1, stage_count + 1)
    if warnings:
        log('WARNING: Export complete with appearance refinement warnings. See extraction log.')
    log(f'\nExported {model_count} animated models and {relic_count} individual relic meshes.\n{out}')
    return out


def extract(source, destination=None, relics=False, workers=2, timeline=60.0, log=print, progress=lambda a,b: None, cancel=None):
    if cancel is not None and cancel.is_set():
        raise ExtractionCancelled('Extraction cancelled.')
    src = locate_source(source)
    out = output_path(src, destination)
    if not 1 <= workers <= min(61, os.cpu_count() or 1):
        raise ValueError('Invalid worker count.')
    if not math.isfinite(timeline) or timeline <= 0:
        raise ValueError('Timeline rate must be positive.')
    get_tools()
    report = dict(status='running', stage='Preparing extraction', progress=0, stages_completed=0,
                  stages_total=13 + int(relics), include_relics=relics, workers=workers,
                  timeline_rate=timeline, character_count=0, relic_count=0, models=[], warnings=[])
    checked_path(out)
    out.mkdir(parents=True, exist_ok=True)
    checked_path(out)
    out_id = identity(out.lstat())
    if any(out.iterdir()):
        raise ValueError('Output folder must be new or empty; existing exports will not be overwritten.')
    report_path = out / 'ExportReport.json'
    with report_path.open('x+', encoding='utf-8') as report_file:
        report_id = identity(os.fstat(report_file.fileno()))
        def save_report():
            require_identity(out, out_id, directory=True)
            require_identity(report_path, report_id)
            payload = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
            report_file.seek(0)
            report_file.write(payload)
            report_file.truncate()
            report_file.flush()
        def update(done, total):
            report.update(stages_completed=done, stages_total=total, progress=min(99, round(100*done/max(1,total))))
            save_report()
            progress(done, total)
        save_report()
        try:
            result = _extract(src, out, relics, workers, timeline, log, update, cancel, report, save_report)
        except BaseException as exc:
            report.update(status='cancelled' if isinstance(exc, ExtractionCancelled) else 'failed', error_type=type(exc).__name__)
            try:
                save_report()
            except (OSError, RuntimeError, ValueError):
                log('WARNING: Export report could not be safely updated.')
            raise
        report.update(status='complete', stage='Complete', progress=100)
        save_report()
        return result


def launch_ui():
    from knacked_ui import launch
    launch()


def main():
    ap=argparse.ArgumentParser(description="Knacked character and relic GLB extractor")
    ap.add_argument('--game',help='Unpacked game folder or player.cdata')
    ap.add_argument('--out',help='New/empty output directory')
    ap.add_argument('--relics',action='store_true',help='Include individual static relic GLBs')
    ap.add_argument('--workers',type=int,default=min(2,os.cpu_count() or 1))
    ap.add_argument('--timeline-rate',type=float,default=60.0,help='Source timeline units per second (provisional, not resampling)')
    ap.add_argument('--ui',action='store_true')
    ap.add_argument('--plan',action='store_true',help='Validate source/output and show plan without writes')
    a=ap.parse_args()
    if a.ui or not a.game:
        if a.plan:ap.error('--plan requires --game')
        launch_ui();return 0
    try:
        if a.plan:
            src=locate_source(a.game);out=output_path(src,a.out)
            print(json.dumps(dict(source=str(src),output=str(out),forms=FORMS,expected_layouts=59,individual_relics=a.relics,backend_revision=REV),indent=2));return 0
        extract(a.game,a.out,a.relics,a.workers,a.timeline_rate);return 0
    except Exception as e:
        print('ERROR:',e,file=sys.stderr);return 1

if __name__=='__main__':
    sys.exit(main())
