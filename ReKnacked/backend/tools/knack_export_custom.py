

import argparse, json, math, struct, zipfile, re
from pathlib import Path

VARIANTS={'dim':'Diamond','rby':'Vampire','eme':'Massive','drk':'Dark','lht':'Brittle','sun':'Sunstone'}
STRIDES={0x07b6db89:68,0xedb76b89:76,0x00007b89:52,0x3db6dc49:84}

def parse(data):
    magic,size,n,marker=struct.unpack_from('<4sIII',data)
    if magic!=b'ITRO' or size+4!=len(data) or marker!=0xffffffff: raise ValueError('Invalid ITRO container')
    names=[data[16+i*256:16+(i+1)*256].split(b'\0',1)[0].decode('ascii') for i in range(n)]
    for name in names:
        if name.startswith("models/character/player/") and not all(re.fullmatch(r"[A-Za-z0-9_~.-]+", v) and v not in (".","..") and not v.endswith(".") for v in name.split("/")):
            raise ValueError("Unsafe character asset name")
    off=16+n*256
    n2,other,count=struct.unpack_from('<III',data,off); off+=12
    if n2!=n: raise ValueError('Directory count mismatch')
    meshes=[]
    for i in range(count):
        fmt,a,fmt2,c,primitive,flags,vc,ic=struct.unpack_from('<6Ii i',data,off)
        stride=STRIDES.get(fmt)
        if stride is None or vc<0 or primitive not in (2,3): raise ValueError(f'Unsupported mesh {i} at {off:#x}: {fmt:#x}')
        start=off+72; idx=start+stride*vc; width=2 if ic<0 else 4
        end=idx+abs(ic)*width
        if end>len(data): raise ValueError('Truncated buffer')
        meshes.append((off,start,idx,stride,vc,ic,primitive))
        off=(end+3)&~3
    models=[]
    for i,name in enumerate(names):
        version,length,*rest=struct.unpack_from('<10I',data,off)
        end=off+length+4
        if version!=1 or end>len(data) or end<=off: raise ValueError(f'Invalid model {i}')
        models.append((name,off,end)); off=end
    if off!=len(data): raise ValueError(f'Unparsed bytes: {len(data)-off}')
    return meshes,models

def load(path):
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.lower().endswith('_itro.bin')]
            if len(names)!=1: raise ValueError('Expected one ITRO binary in ZIP')
            return z.read(names[0])
    b=path.read_bytes()
    if b[:4]==b'ITRO': return b
    
    off=0
    while True:
        off=b.find(b'ITRO',off)
        if off<0: raise ValueError('Player ITRO not found')
        if off+16<=len(b):
            size,n,marker=struct.unpack_from('<III',b,off+4)
            if 0<n<100000 and marker==0xffffffff and size>=12+n*256 and off+size+4<=len(b) and b[off+16:off+40]==b'models/character/player/':
                return b[off:off+size+4]
        off+=4

def mesh_data(data,rec):
    off,start,idx,stride,vc,ic,primitive=rec
    if stride!=68: raise ValueError('Custom exporter only supports verified rigid 68-byte format')
    pos=[]; norm=[]; uv=[]
    for i in range(vc):
        o=start+i*stride
        pos.append(struct.unpack_from('<3f',data,o+56))
        x,y,z=struct.unpack_from('<3b',data,o+36); l=math.sqrt(x*x+y*y+z*z)
        if l==0: raise ValueError('Zero normal')
        norm.append((x/l,y/l,z/l)); uv.append(struct.unpack_from('<2f',data,o))
    if not all(math.isfinite(f) for arr in (pos,norm,uv) for v in arr for f in v): raise ValueError('Nonfinite attributes')
    mn=[min(v[j] for v in pos) for j in range(3)]; mx=[max(v[j] for v in pos) for j in range(3)]
    bbox=struct.unpack_from('<6f',data,off+48)
    if any(abs(x-y)>1e-5 for x,y in zip(mn+mx,bbox)): raise ValueError('Bounding box mismatch')
    if ic==0: ix=list(range(vc))
    else: ix=list(struct.unpack_from('<'+str(abs(ic))+('H' if ic<0 else 'I'),data,idx))
    restart=65535 if ic<0 else 4294967295
    tris=[]
    if primitive==2:
        if len(ix)%3: raise ValueError('Invalid triangle list')
        tris=[tuple(ix[i:i+3]) for i in range(0,len(ix),3)]
    else:
        strip=[]
        for i in ix:
            if i==restart: strip=[];continue
            strip.append(i)
            if len(strip)>=3:
                a,b,c=strip[-3:]; tris.append((b,a,c) if len(strip)%2==0 else (a,b,c))
    if any(x>=vc for t in tris for x in t): raise ValueError('Index out of range')
    tris=[t for t in tris if len(set(t))==3]
    
    dots=[]
    for a,b,c in tris:
        u=[pos[b][i]-pos[a][i] for i in range(3)]; v=[pos[c][i]-pos[a][i] for i in range(3)]
        cross=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]); dots.append(sum(cross[i]*(norm[a][i]+norm[b][i]+norm[c][i]) for i in range(3)))
    reverse=sum(x<0 for x in dots)>sum(x>0 for x in dots)
    if reverse: tris=[(a,c,b) for a,b,c in tris]
    return pos,norm,uv,tris,mn,mx,reverse

def glb(name,attrs):
    pos,norm,uv,tris,mn,mx,reverse=attrs
    blob=bytearray(); views=[]; access=[]
    def add(rows,fmt,component,kind,target,bounds=None):
        while len(blob)%4:blob.append(0)
        start=len(blob)
        for row in rows:blob.extend(struct.pack(fmt,*row))
        views.append(dict(buffer=0,byteOffset=start,byteLength=len(blob)-start,target=target))
        a=dict(bufferView=len(views)-1,componentType=component,count=len(rows),type=kind)
        if bounds:a.update(min=bounds[0],max=bounds[1])
        access.append(a);return len(access)-1
    p=add(pos,'<3f',5126,'VEC3',34962,(mn,mx)); n=add(norm,'<3f',5126,'VEC3',34962); u=add(uv,'<2f',5126,'VEC2',34962)
    ix=add([(x,) for t in tris for x in t],'<I',5125,'SCALAR',34963)
    doc=dict(asset=dict(version='2.0',generator='Knack ITRO custom mesh exporter'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(name=name,mesh=0)],meshes=[dict(name=name,primitives=[dict(attributes=dict(POSITION=p,NORMAL=n,TEXCOORD_0=u),indices=ix,mode=4)])],buffers=[dict(byteLength=len(blob))],bufferViews=views,accessors=access)
    js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);blob+=b'\0'*(-len(blob)%4)
    return struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(blob))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(blob),b'BIN\0')+blob

def export(data,out):
    meshes,models=parse(data);out.mkdir(parents=True,exist_ok=True); results=[]
    for i,(name,off,end) in enumerate(models):
        parts=name.split('/')
        if len(parts)!=7 or parts[3]!='custom' or parts[4] not in VARIANTS or parts[5]!='parts':continue
        a=data[off:end];m=a.find(b'castshadow_mate')
        if m<12:raise ValueError('Missing mesh reference: '+name)
        index=struct.unpack_from('<I',a,m-12)[0]
        if index>=len(meshes):raise ValueError('Invalid mesh reference: '+name)
        attrs=mesh_data(data,meshes[index]); stem=Path(name).stem
        folder=out/VARIANTS[parts[4]];folder.mkdir(exist_ok=True); dest=folder/(stem+'.glb');dest.write_bytes(glb(stem,attrs))
        results.append(dict(asset=name,model_id=i,mesh_id=index,vertices=len(attrs[0]),triangles=len(attrs[3]),bounds=[attrs[4],attrs[5]],winding_reversed=attrs[6],file=dest.relative_to(out).as_posix()))
    (out/'manifest.json').write_text(json.dumps(dict(geometry_buffers=len(meshes),directory_entries=len(models),parts=results),indent=2),encoding='utf-8')
    print(f'Exported {len(results)} parts from {len(meshes)} buffers to {out}')
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description="knack export custom");p.add_argument('input',nargs='?',type=Path,default=Path('CUSA00068/data/cdata/player.cdata'));p.add_argument('--out',type=Path,default=Path('AssetResearch/CustomKnackMeshes'));args=p.parse_args(); export(load(args.input),args.out)
