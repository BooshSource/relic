



import argparse, collections, hashlib, json, math, os, re, struct
from pathlib import Path
import numpy as np

VARIANTS=('Brittle','Dark','Diamond','Massive','Sunstone','Vampire')
LAYOUTS={'60_300':300,'300_1200':1200,'1200_5000':5000,'5000':5000}
TABLES=('cor_skin_0300','cor_skin_1200','cor_skin_5000','gls_skin_0300','gls_skin_1200','big_skin_2000','big_skin_2300','big_skin_3000','big_skin_5000')
MAPS={'endpoint':dict(zip(LAYOUTS,('0300','1200','5000','5000'))),'transition':dict(zip(LAYOUTS,('0300','0300','1200','5000')))}

def need(cond,msg):
    if not cond: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def write_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        need(path.is_file() and path.read_bytes()==data,f'Existing different output: {path}; not overwritten')
        return
    
    try:
        f=path.open('xb')
    except FileExistsError: raise ValueError(f'Output already exists: {path}')
    try:
        with f: f.write(data)
    except BaseException:
        path.unlink(missing_ok=True); raise

def write_json(path,d): write_new(path,(json.dumps(d,indent=2,allow_nan=False)+'\n').encode())

def decode(path):
    b=path.read_bytes(); need(len(b)>0 and len(b)%28==0,f'Invalid SKN length: {path}')
    rows=collections.defaultdict(list)
    for rid,slot,raw,w in struct.iter_unpack('<HH20sf',b):
        name=raw.rstrip(b'\0').decode('ascii'); need(re.fullmatch(r'jnt_[A-Za-z0-9_]+',name) is not None,f'Invalid joint: {name}')
        need(math.isfinite(w) and 0<=w<=1,f'Invalid weight: {w}')
        rows[rid].append({'influence':slot,'joint':name,'weight':w})
    for rid,a in rows.items():
        a.sort(key=lambda x:x['influence']); need([x['influence'] for x in a]==list(range(len(a))) and len(a)<=4,f'Invalid slots: {rid}')
        need(len({x['joint'] for x in a})==len(a) and abs(sum(x['weight'] for x in a)-1)<1e-6,f'Invalid weights: {rid}')
    return {'source_filename':path.name,'sha256':sha(b),'record_size':28,'records':len(b)//28,'relic_count':len(rows),'relics':dict(sorted(rows.items()))}

def find_table(root,name):
    candidates=[]
    for folder in (root/'RawMetadata',root/'SourceData'/'cdata_scan'/'metadata'):
        if folder.is_dir(): candidates += sorted(folder.glob('*'+name+'.skn'))
    need(bool(candidates),f'Missing {name}.skn in KnackFinal/RawMetadata or SourceData/cdata_scan/metadata')
    need(len({sha(p.read_bytes()) for p in candidates})==1,f'Conflicting copies of {name}.skn')
    return candidates[0]

def read_glb(path):
    b=path.read_bytes(); need(len(b)>=28 and struct.unpack_from('<4sII',b)==(b'glTF',2,len(b)),f'Invalid GLB: {path}')
    n,t=struct.unpack_from('<I4s',b,12); need(t==b'JSON' and n+28<=len(b),'Invalid JSON chunk')
    d=json.loads(b[20:20+n]); size,tag=struct.unpack_from('<I4s',b,20+n); need(tag==b'BIN\0' and size+28+n==len(b),'Invalid BIN chunk')
    return d,bytearray(b[28+n:]),sha(b)

def accessor(d,b,i):
    a=d['accessors'][i]; v=d['bufferViews'][a['bufferView']]; dt={5121:'u1',5123:'<u2',5126:'<f4'}[a['componentType']]; typ=np.dtype(dt)
    need(a['type']=='VEC4' and not a.get('sparse') and not a.get('normalized') and v['buffer']==0,'Unsupported skin accessor')
    off=v.get('byteOffset',0)+a.get('byteOffset',0); stride=v.get('byteStride',4*typ.itemsize); n=a['count']; end=off+(n-1)*stride+4*typ.itemsize
    need(n>0 and stride>=4*typ.itemsize and end<=v.get('byteOffset',0)+v['byteLength']<=len(b),'Skin accessor outside buffer')
    return np.ndarray((n,4),dtype=typ,buffer=b,offset=off,strides=(stride,typ.itemsize))

def serialize(d,b):
    j=json.dumps(d,separators=(',',':'),allow_nan=False).encode(); j+=b' '*(-len(j)%4); b+=b'\0'*(-len(b)%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(b),b'BIN\0')+b

def patch(path,layout,table,mode):
    d,b,source_hash=read_glb(path); meta=json.loads(path.with_suffix('.rig.json').read_text(encoding='utf-8')); rows=meta['relics']; want=LAYOUTS[layout]
    need(meta['layout']==layout and len(rows)==want and {r['relic_id'] for r in rows}==set(range(want)),f'Manifest mismatch: {path}')
    need(len(d['skins'])==1 and len(d['meshes'])==1,'Expected original single-skin rig export')
    joints=d['skins'][0]['joints']; names=[d['nodes'][i]['name'] for i in joints]; need(len(names)==len(set(names)),'Duplicate joint names'); ji={n:i for i,n in enumerate(names)}
    prims=d['meshes'][0]['primitives']; arrays=[]; seen=[]; used=set()
    for p in prims:
        a=p['attributes']; ids=(a['JOINTS_0'],a['WEIGHTS_0']); need(not (set(ids)&used),'Shared skin accessor unsupported'); used.update(ids)
        
        for i in ids:
            v=d['accessors'][i]['bufferView']; need(sum(x.get('bufferView')==v for x in d['accessors'])==1,'Shared skin buffer view unsupported')
        j,w=(accessor(d,b,i) for i in ids); need(j.dtype.kind=='u' and w.dtype.kind=='f' and j.shape==w.shape and len(j)==d['accessors'][a['POSITION']]['count'],'Unexpected skin layout')
        arrays.append((j,w)); seen.append(np.zeros(len(j),dtype=bool))
    matched=changed=multi=verts=0; applied=[]
    for r in rows:
        rid=r['relic_id']; pi=r['primitive']; start=r['vertex_start']; count=r['vertex_count']; j,w=arrays[pi]; end=start+count
        need(0<=start<end<=len(j) and not seen[pi][start:end].any(),f'Invalid relic vertex range: {rid}'); seen[pi][start:end]=True
        old=r['joint_index']; need(names[old]==r['joint'] and np.all(j[start:end,0]==old) and np.all(j[start:end,1:]==0) and np.all(w[start:end,0]==1) and np.all(w[start:end,1:]==0),f'Unexpected original rigid assignment: {rid}')
        if rid not in table['relics']: continue
        influences=table['relics'][rid]; need(all(x['joint'] in ji for x in influences),f'Unknown joint for relic {rid}')
        jj=np.zeros(4,dtype=j.dtype); ww=np.zeros(4,dtype=w.dtype)
        for k,x in enumerate(influences): jj[k]=ji[x['joint']]; ww[k]=x['weight']
        need(int(jj.max())<len(joints) and abs(float(ww.sum())-1)<1e-6,'Invalid output weights')
        matched+=1; multi+=int(sum(x['weight']>0 for x in influences)>1)
        if not (np.array_equal(jj,j[start]) and np.array_equal(ww,w[start])): changed+=1; verts+=count
        j[start:end]=jj; w[start:end]=ww
        applied.append({'relic_id':rid,'previous_joint':r['joint'],'primitive':pi,'vertex_start':start,'vertex_count':count,'influences':influences})
    need(all(x.all() for x in seen),'Manifest does not cover all vertices')
    for j,w in arrays:
        need(np.all(j<len(joints)) and np.isfinite(w).all() and np.all(w>=0) and np.max(np.abs(w.sum(axis=1)-1))<1e-6,'Output skin validation failed')
    
    d.setdefault('extras',{})['skn_preview']={'source_table':table['source_filename'],'mapping':mode,'warning':'Original relic weights applied as glTF linear blend skinning. Runtime rigid transform blending and stage selection not established.'}
    d['asset']['generator']='Knack SKN linear skin preview'; out=serialize(d,b)
    
    _,original,_=read_glb(path); ranges=sorted((v.get('byteOffset',0),v.get('byteOffset',0)+v['byteLength']) for v in (d['bufferViews'][d['accessors'][i]['bufferView']] for i in used)); pos=0
    for a,z in ranges:
        need(a>=pos and original[pos:a]==b[pos:a],'Unexpected non-skin byte modification'); pos=z
    need(original[pos:]==b[pos:],'Unexpected trailing modification')
    report={'source':path.name,'source_sha256':source_hash,'output_sha256':sha(out),'layout':layout,'table':table['source_filename'],'mapping':mode,'relics':want,'matched':matched,'multi_influence':multi,'changed':changed,'changed_vertices':verts,'assignments':applied}
    return out,report

def main():
    p=argparse.ArgumentParser(description="knack skn");p.add_argument('--root',type=Path,default=Path('AssetResearch/KnackFinal'));p.add_argument('--mapping',choices=MAPS,default='endpoint');p.add_argument('--decode-only',action='store_true');a=p.parse_args();root=a.root.resolve();need(root.is_dir(),f'Missing {root}; run from knack-windows')
    tables={name:decode(find_table(root,name)) for name in TABLES}; folder=root/'Skinning'; models=[]
    if not a.decode_only:
        for v in VARIANTS:
            for l in LAYOUTS:
                src=root/'Assembled'/v/f'{v}_{l}_Rigged.glb'; need(src.is_file() and src.with_suffix('.rig.json').is_file(),f'Missing original rig or metadata: {src}'); models.append((src,l))
    for n,t in tables.items(): write_json(folder/(n+'.json'),t)
    reports=[]
    for src,l in models:
        t=tables['cor_skin_'+MAPS[a.mapping][l]]; data,r=patch(src,l,t,a.mapping); suffix='_SKN' if a.mapping=='endpoint' else '_SKN_Transition'; dest=src.with_name(src.stem+suffix+'.glb'); write_new(dest,data); write_json(dest.with_suffix('.skn.json'),r); reports.append({k:v for k,v in r.items() if k!='assignments'});print(f'{dest.name}: {r["matched"]} explicit assignments, {r["changed"]} changed relics',flush=True)
    write_json(folder/('skn_tables_manifest.json'),{'tables':{n:{k:v for k,v in t.items() if k!='relics'} for n,t in tables.items()},'mapping_candidates':MAPS,'warning':'SKN records are recovered exactly. Runtime blend algorithm, applicability to custom variants, and stage mapping are unverified.'})
    if reports: write_json(folder/('skn_preview_'+a.mapping+'_manifest.json'),reports)
    print(f'Done: {len(tables)} decoded tables, {len(reports)} preview GLBs. Source files untouched.')

if __name__=='__main__': main()
