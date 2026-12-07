




import argparse,hashlib,json,zipfile,os
from pathlib import Path,PurePosixPath
NAMES={'cchk_cor_prats_h_ta_00_c','cchk_cor_prats_h_ta_00_n','cchk_cor_prats_h_ta_00_sa','cchk_gls_prats_ta_00_hdr','cchk_gls_prats_ta_00_n','cchk_cor_prats_h_ta_01_sa','cchk_gls_prats_ta_00_rc','cchk_ice_prats_ta_00_e','cchk_c2p_parts_ta_00_n'}
def collect(root,out):
    root=root.resolve();out=out.resolve();reports={}
    for p in sorted(root.glob('NonSpecial_export_*.json')):
        for t in json.loads(p.read_text(encoding='utf-8'))['textures']:
            if t['name'] in NAMES:
                if t['name'] in reports and reports[t['name']]['sha256']!=t['sha256']:raise ValueError('Conflicting texture reports: '+t['name'])
                reports[t['name']]=t
    missing=NAMES-reports.keys()
    if missing:raise ValueError('Texture report entries missing: '+', '.join(sorted(missing)))
    files=[]
    for name,t in sorted(reports.items()):
        rel=PurePosixPath(t['raw'].replace('\\','/'));p=(root/rel).resolve()
        if not p.is_relative_to(root):raise ValueError('Unsafe path: '+str(rel))
        b=p.read_bytes();h=hashlib.sha256(b).hexdigest()
        if b[:4]!=b'TEXI' or h!=t['sha256']:raise ValueError('Invalid source or hash mismatch: '+str(p))
        files.append((name,b,t))
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_name(out.name+'.tmp')
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            rows=[]
            for name,b,t in files:
                path='Textures/'+name+'.texi';z.writestr(path,b);rows.append(dict(name=name,bytes=len(b),path=path,sha256=t['sha256'],format_id=t['format_id'],width=t['width'],height=t['height']))
            z.writestr('manifest.json',json.dumps({'textures':rows},indent=2))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError('ZIP CRC failure')
        os.replace(tmp,out)
    finally:tmp.unlink(missing_ok=True)
    print(f'{len(files)} source textures -> {out} ({out.stat().st_size/1048576:.2f} MiB)')
if __name__=='__main__':
    p=argparse.ArgumentParser(description="knack collect face textures");p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--out',type=Path);a=p.parse_args();collect(a.root,a.out or a.root/'face_texture_inputs.zip')
