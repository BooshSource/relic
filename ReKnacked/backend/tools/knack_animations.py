



import argparse, hashlib, json, math, re, struct, zipfile
from pathlib import Path

NAMES = {f'chunk_model_{n}.toro' for n in (60,300,1200,5000)} | {f'chunk_model_{n}_big.toro' for n in (2000,5000)} | {f'chunk_model_{n}_2p.toro' for n in (60,300)}
STRIDES = {0x07b6db89:68,0xedb76b89:76,0x00007b89:52}

def u32(b,p): return struct.unpack_from('<I',b,p)[0]
def sha(b): return hashlib.sha256(b).hexdigest()
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()==b: return
        raise FileExistsError(f'Existing output differs; refusing to overwrite: {p}')
    t=p.with_name(p.name+'.partial')
    with t.open('xb') as f: f.write(b)
    t.replace(p)
def js(p,d): put(p,(json.dumps(d,indent=2,allow_nan=False)+'\n').encode())

def load_itro(p):
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            ns=[n for n in z.namelist() if n.lower().endswith('_itro.bin')]
            if len(ns)!=1: raise ValueError('Expected exactly one ITRO file in ZIP')
            return z.read(ns[0])
    with p.open('rb') as f:
        h=f.read(8)
        if h[:4]==b'ITRO':
            f.seek(0); return f.read()
        size=p.stat().st_size; off=16
        while off+8<=size:
            f.seek(off); tag,n=struct.unpack('<4sI',f.read(8)); end=off+n+4
            if n<4 or end>size or not re.fullmatch(rb'[A-Z0-9_]{4}',tag): raise ValueError(f'Invalid CDATA chunk at {off:#x}')
            if tag==b'ITRO':
                f.seek(off); return f.read(n+4)
            off=end
    raise ValueError('No ITRO found')

def records(b):
    magic,size,n,marker=struct.unpack_from('<4sIII',b)
    if magic!=b'ITRO' or size+4!=len(b) or marker!=0xffffffff or not 0<n<100000 or 16+n*256+12>len(b): raise ValueError('Invalid ITRO header')
    names=[b[16+i*256:16+(i+1)*256].split(b'\0',1)[0].decode('ascii') for i in range(n)]
    p=16+n*256; n2,_,count=struct.unpack_from('<III',b,p); p+=12
    if n2!=n: raise ValueError('ITRO directory mismatch')
    for i in range(count):
        fmt,_,_,_,prim,_,vc,ic=struct.unpack_from('<6I2i',b,p)
        if fmt not in STRIDES or vc<0 or prim not in (2,3): raise ValueError(f'Unknown mesh format at {p:#x}')
        p=(p+72+STRIDES[fmt]*vc+abs(ic)*(2 if ic<0 else 4)+3)&~3
        if p>len(b): raise ValueError('Truncated mesh')
    found={}
    for name in names:
        version,n=struct.unpack_from('<II',b,p); end=p+n+4
        if version!=1 or n<36 or end>len(b): raise ValueError(f'Bad model record: {name}')
        stem=name.rsplit('/',1)[-1]
        if name.startswith('models/character/player/') and stem in NAMES:
            if stem in found: raise ValueError(f'Duplicate model: {stem}')
            found[stem]=(name,p,b[p:end])
        p=end
    if p!=len(b) or set(found)!=NAMES: raise ValueError('ITRO record coverage mismatch')
    return found

def inspect(a,stem):
    node_count=u32(a,20); name_len=u32(a,36); p=40+name_len
    if a[40:p].split(b'\0',1)[0].decode('ascii')!=stem[:-5] or a[p]!=0: raise ValueError('Unexpected model name header')
    group,count=struct.unpack_from('<II',a,p+1); start=p+9; end=start+660*count
    if group!=1 or count!=748 or end>len(a): raise ValueError('Unexpected animation table')
    entries=[]
    for i in range(count):
        q=start+i*660; raw=a[q:q+660]; name=raw[:32].split(b'\0',1)[0].decode('ascii'); x,y,z,f,k=struct.unpack_from('<III f I',raw,32)
        if not re.fullmatch(r'[A-Za-z0-9_]+',name) or not math.isfinite(f): raise ValueError('Invalid animation entry')
        entries.append(dict(index=i,name=name,record_offset=q,field_32_u32=x,field_36_u32=y,field_40_u32=z,field_44_f32=f,field_48_u32=k))
    if len({x['name'] for x in entries})!=count: raise ValueError('Duplicate animation name')
    nodes=[]
    for m in re.finditer(rb'[A-Za-z_][A-Za-z0-9_]{2,100}\x00',a):
        s=m.start()
        if s<end+4: continue
        n1,n2=struct.unpack_from('<HH',a,s-4)
        if n1!=n2 or n1!=((len(m.group())+3)&~3) or s+n1+24>len(a): continue
        q=s+n1; par,unknown,mark,typ,flags,mode=struct.unpack_from('<iIfIII',a,q)
        if mark!=1e8 or not -1<=par<node_count: continue
        row=dict(index=len(nodes),name=m.group()[:-1].decode(),parent=par,name_offset=s,header_offset=q,type=typ,flags=flags,mode=mode,post_header_offset=q+24)
        if mode==2 and q+72<=len(a):
            v=struct.unpack_from('<12f',a,q+24)
            if all(math.isfinite(t) for t in v): row['observed_trs']=dict(translation=v[:3],scale=v[4:7],rotation_xyzw=v[8:12])
        nodes.append(row)
    if len(nodes)!=node_count or any(n['parent']>=i for i,n in enumerate(nodes)): raise ValueError('Node hierarchy mismatch')
    for i,n in enumerate(nodes):
        q=n['post_header_offset']; stop=nodes[i+1]['name_offset']-4 if i+1<len(nodes) else len(a)
        if stop<q: raise ValueError('Overlapping node window')
        n['candidate_payload_window_end']=stop
        n['candidate_payload_window_bytes']=stop-q
        if n['mode']==1 and q+16<=stop: n['leading_payload_u32']=list(struct.unpack_from('<4I',a,q))
    return {'entry_stride':660,'entry_table_offset':start,'entry_count':count,'entries':entries,'node_count':node_count,'nodes':nodes,'notes':['Field labels describe storage offsets, not proven timing semantics.','Candidate node windows may include trailing metadata; last window includes model tail.','Mode 1 tracks are not decoded into transforms or keyframes. Mirrored/alias entries may share data.']},a[start:end]

def main():
    ap=argparse.ArgumentParser(description="knack animations"); ap.add_argument('--input',type=Path); ap.add_argument('--out',type=Path); args=ap.parse_args()
    root=Path(__file__).resolve().parent
    if args.input: src=args.input.resolve()
    else:
        src=root.parent.parent/'CUSA00068'/'data'/'cdata'/'player.cdata'
        if not src.is_file(): src=Path('CUSA00068/data/cdata/player.cdata').resolve()
    if not src.is_file(): raise FileNotFoundError(f'Player archive missing: {src}')
    out=(args.out or root/'Animations').resolve()
    b=load_itro(src); recs=records(b); del b
    prepared=[]
    for stem,(name,offset,a) in sorted(recs.items()):
        index,table=inspect(a,stem); prepared.append((stem,name,offset,a,index,table))
    manifest=[]
    for stem,name,offset,a,index,table in prepared:
        key=stem[:-5]; raw=out/'RawRecords'/(key+'.toro_record'); cat=out/'Catalogs'/(key+'.json'); tab=out/'Tables'/(key+'.bin')
        put(raw,a); put(tab,table); js(cat,index)
        manifest.append(dict(asset=name,itro_offset=offset,bytes=len(a),sha256=sha(a),raw=raw.relative_to(out).as_posix(),catalog=cat.relative_to(out).as_posix(),table=tab.relative_to(out).as_posix(),animation_entries=index['entry_count'],nonzero_field_36=sum(x['field_36_u32']>0 for x in index['entries']),nodes=index['node_count'],mode_1_nodes=sum(x['mode']==1 for x in index['nodes'])))
        print(f'{key}: {index["entry_count"]} entries, {index["node_count"]} nodes')
    js(out/'animation_manifest.json',{'records':manifest,'status':'Original records and animation directory extracted. No playable animation clips generated.'})
    print(f'Extracted {len(manifest)} records into {out}. Existing game assets and GLBs untouched.')
if __name__=='__main__': main()
