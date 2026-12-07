





import argparse, collections, copy, hashlib, io, json, math, os, re, struct, tempfile, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
from PIL import Image

STRIDES={0x07b6db89:68,0xedb76b89:76,0x00007b89:52,0x3db6dc49:84}
DT={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
WIDTH={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
PATHS=('translation','rotation','scale')
def parse(data):
    magic,size,n,marker=struct.unpack_from('<4sIII',data)
    if magic!=b'ITRO' or size+4!=len(data) or marker!=0xffffffff: raise ValueError('Invalid ITRO container')
    names=[data[16+i*256:16+(i+1)*256].split(b'\0',1)[0].decode('ascii') for i in range(n)]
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

def mesh_data(data,rec):
    off,start,idx,stride,vc,ic,primitive=rec
    if stride not in (52,68,76): raise ValueError('Unsupported rigid part vertex format')
    pos=[]; norm=[]; uv=[]
    for i in range(vc):
        o=start+i*stride
        pos.append(struct.unpack_from('<3f',data,o+stride-12))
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

def nodes_from_model(a):
    count=struct.unpack_from('<I',a,20)[0]; nodes=[]
    for m in re.finditer(rb'[A-Za-z_][A-Za-z0-9_]{2,100}\x00',a):
        s=m.start()
        if s<4:continue
        n1,n2=struct.unpack_from('<HH',a,s-4)
        if n1!=n2 or n1!=((len(m.group())+3)&~3) or s+n1+24>len(a):continue
        par,unk,marker,typ,flags,mode=struct.unpack_from('<iIfIII',a,s+n1)
        if marker!=1e8 or not -1<=par<count:continue
        row=dict(name=m.group()[:-1].decode(),parent=par,offset=s,type=typ,flags=flags,mode=mode)
        if mode==2:
            f=struct.unpack_from('<12f',a,s+n1+24)
            if not all(math.isfinite(v) for v in f):raise ValueError('nonfinite transform')
            q=f[8:12]; norm=math.sqrt(sum(x*x for x in q))
            if abs(norm-1)>0.01:raise ValueError(f'invalid quaternion {row}')
            row.update(translation=f[:3],scale=f[4:7],rotation=[x/norm for x in q])
        nodes.append(row)
    if len(nodes)!=count:raise ValueError(f'Node count mismatch: {len(nodes)} vs {count}')
    if any(n['parent']>=i for i,n in enumerate(nodes)):raise ValueError('Unexpected parent order')
    return nodes

def read_acc(d,b,i):
    a=d['accessors'][i]; assert 'sparse' not in a, 'Sparse source accessor unsupported'; v=d['bufferViews'][a['bufferView']]; assert v['buffer']==0
    dt=np.dtype(DT[a['componentType']]); w=WIDTH[a['type']]; offset=v.get('byteOffset',0)+a.get('byteOffset',0); stride=v.get('byteStride',w*dt.itemsize)
    assert offset+(a['count']-1)*stride+w*dt.itemsize<=v.get('byteOffset',0)+v['byteLength']
    arr=np.ndarray((a['count'],w),dtype=dt,buffer=b,offset=offset,strides=(stride,dt.itemsize)).copy()
    if a.get('normalized') and dt.kind in 'iu':
        arr=np.maximum(-1,arr.astype(np.float64)/np.iinfo(dt).max)
    return arr

def trs(n):
    if 'matrix' in n: return np.array(n['matrix'],dtype=float).reshape(4,4).T
    x,y,z,w=n.get('rotation',[0,0,0,1]); q=math.sqrt(x*x+y*y+z*z+w*w); x,y,z,w=x/q,y/q,z/q,w/q
    m=np.eye(4);m[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])*np.array(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0]);return m

def normalize(a):
    mag=np.linalg.norm(a,axis=1,keepdims=True)
    if np.any(mag<1e-12): raise ValueError('Zero-length vector')
    return a/mag

def fallback_tangents(p,n,uv,idx):
    
    i=idx.reshape(-1,3); e1=p[i[:,1]]-p[i[:,0]];e2=p[i[:,2]]-p[i[:,0]];u=uv[i[:,1]]-uv[i[:,0]];v=uv[i[:,2]]-uv[i[:,0]];det=u[:,0]*v[:,1]-u[:,1]*v[:,0]; good=np.abs(det)>1e-12
    t=np.zeros_like(p,dtype=float);s=np.zeros_like(p,dtype=float)
    if np.any(good):
        a=(e1[good]*v[good,1,None]-e2[good]*u[good,1,None])/det[good,None];c=(e2[good]*u[good,0,None]-e1[good]*v[good,0,None])/det[good,None]
        for k in range(3):np.add.at(t,i[good,k],a);np.add.at(s,i[good,k],c)
    t-=n*np.sum(n*t,axis=1,keepdims=True);bad=np.linalg.norm(t,axis=1)<1e-10
    if np.any(bad):
        axis=np.eye(3)[np.argmin(np.abs(n[bad]),axis=1)];t[bad]=np.cross(axis,n[bad])
    t=normalize(t);h=np.where(np.sum(np.cross(n,t)*s,axis=1)<0,-1,1)
    return np.column_stack((t,h))

class Writer:
    def __init__(self,d,b):
        self.d={k:copy.deepcopy(d[k]) for k in ('materials','images','textures','samplers','extensionsUsed','extensionsRequired','extensions') if k in d}
        if d.get('extensionsUsed'):raise ValueError('Source uses extensions; use uncompressed KnackTextured inputs')
        self.d.update(asset={'version':'2.0','generator':'Knack rigid joint reconstruction v1'},scene=0,accessors=[],bufferViews=[],meshes=[],nodes=[],skins=[],scenes=[]);self.b=bytearray()
        for im in self.d.get('images',[]):
            if 'bufferView' not in im:raise ValueError('Expected embedded images')
            v=d['bufferViews'][im['bufferView']];off=v.get('byteOffset',0);im['bufferView']=self.view(b[off:off+v['byteLength']])
    def view(self,data,target=None):
        self.b.extend(b'\0'*(-len(self.b)%4));v={'buffer':0,'byteOffset':len(self.b),'byteLength':len(data)};self.b.extend(data)
        if target:v['target']=target
        i=len(self.d['bufferViews']);self.d['bufferViews'].append(v);return i
    def acc(self,a,kind,typ,target=None,bounds=False):
        a=np.ascontiguousarray(a,dtype=DT[typ]);assert a.ndim==2 and a.shape[1]==WIDTH[kind] and np.isfinite(a).all() and len(a)
        v={'bufferView':self.view(a.tobytes(),target),'componentType':typ,'count':len(a),'type':kind}
        if bounds:v.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        i=len(self.d['accessors']);self.d['accessors'].append(v);return i
    def save(self,p):
        self.d['buffers']=[{'byteLength':len(self.b)}];j=json.dumps(self.d,separators=(',',':'),allow_nan=False).encode();j+=b' '*(-len(j)%4);self.b.extend(b'\0'*(-len(self.b)%4));p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('wb') as f:f.write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(self.b)));f.write(struct.pack('<I4s',len(j),b'JSON'));f.write(j);f.write(struct.pack('<I4s',len(self.b),b'BIN\0'));f.write(self.b)

def u32(b,p): return struct.unpack_from('<I',b,p)[0]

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

def need(v,msg):
    if not v: raise ValueError(msg)

def sha(b): return hashlib.sha256(b).hexdigest()

def read_glb(path):
    b=path.read_bytes();need(len(b)>=28 and struct.unpack_from('<4sII',b)==(b'glTF',2,len(b)),f'Invalid GLB: {path}');n,t=struct.unpack_from('<I4s',b,12);need(t==b'JSON' and n+28<=len(b),'Bad JSON chunk');d=json.loads(b[20:20+n]);sz,t=struct.unpack_from('<I4s',b,20+n);need(t==b'BIN\0' and n+28+sz==len(b),'Bad BIN chunk');return d,b[28+n:]

def sample_at(f,v,x,rot):
    i=int(np.searchsorted(f,x));
    if i==0:return v[0].copy()
    if i==len(f):return v[-1].copy()
    if f[i]==x:return v[i].copy()
    a=v[i-1]; b=v[i]; u=(x-f[i-1])/(f[i]-f[i-1])
    if rot:
        dot=float(np.dot(a,b));b=-b if dot<0 else b;dot=min(1.,abs(dot))
        if dot<.9995:
            theta=math.acos(dot); return (math.sin((1-u)*theta)*a+math.sin(u*theta)*b)/math.sin(theta)
        out=a+(b-a)*u;return out/np.linalg.norm(out)
    return a+(b-a)*u

def slice_track(f,v,start,end,rot):
    a=int(np.searchsorted(f,start,'left'));z=int(np.searchsorted(f,end,'right')); ff=f[a:z].copy();vv=v[a:z].copy()
    if len(ff)==0 or ff[0]!=start: ff=np.insert(ff,0,start);vv=np.vstack((sample_at(f,v,start,rot),vv))
    if ff[-1]!=end:ff=np.append(ff,end);vv=np.vstack((vv,sample_at(f,v,end,rot)))
    if rot:
        
        dots=np.sum(vv[1:]*vv[:-1],axis=1); sign=np.concatenate(([1.],np.cumprod(np.where(dots<0,-1.,1.))));vv*=sign[:,None]
    if len(vv)>2 and np.all(vv==vv[0]):ff=ff[[0,-1]];vv=vv[[0,-1]]
    return ff-start,vv.astype('<f4')

class Append:
    def __init__(self,d,b):self.d=d;self.b=bytearray(b);self.cache={}
    def accessor(self,arr,kind):
        arr=np.ascontiguousarray(arr,dtype='<f4');raw=arr.tobytes();key=(kind,raw)
        if key in self.cache:return self.cache[key]
        self.b.extend(b'\0'*(-len(self.b)%4)); off=len(self.b); self.b.extend(raw); v=len(self.d['bufferViews']);self.d['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(raw)))
        a=dict(bufferView=v,componentType=5126,count=len(arr),type=kind)
        if kind=='SCALAR': a.update(min=[float(arr.min())],max=[float(arr.max())])
        i=len(self.d['accessors']);self.d['accessors'].append(a);self.cache[key]=i;return i

def verify(path,src,d0,b0):
    d,b=read_glb(path);need(b[:len(b0)]==b0,'Original binary prefix altered');need(all(d[k]==d0[k] for k in ('nodes','skins','meshes','materials','textures','images') if k in d0),'Original GLB metadata altered')
    done=set()
    for a in d['animations']:
        targets=set()
        for c in a['channels']:
            n=c['target']['node'];axis=c['target']['path'];need((n,axis) not in targets,'Duplicate animation target');targets.add((n,axis));s=a['samplers'][c['sampler']];key=(s['input'],s['output'],axis)
            if key in done:continue
            done.add(key);x,y=(d['accessors'][s[k]] for k in ('input','output'));need(x['type']=='SCALAR' and y['type']==('VEC4' if axis=='rotation' else 'VEC3') and x['count']==y['count'],'Invalid animation accessor')
            def arr(a):
                v=d['bufferViews'][a['bufferView']];o=v['byteOffset'];need(o%4==0 and o+v['byteLength']<=len(b),'Invalid animation buffer view');return np.frombuffer(b,dtype='<f4',count=v['byteLength']//4,offset=o)
            t=arr(x);v=arr(y);need(t[0]==0 and np.all(np.diff(t)>0) and np.isfinite(v).all(),'Invalid animation times or values');
            if axis=='rotation':need(np.max(abs(np.linalg.norm(v.reshape(-1,4),axis=1)-1))<2e-6,'Non-unit rotation')
    return len(d['animations'])

def dds_header(w,h,mips,dxgi,block,cube=False):
    flags=0x1007|0x20000|(0x8 if cube else 0x80000)
    pitch=w*16 if cube else max(1,(w+3)//4)*max(1,(h+3)//4)*block
    caps=0x1000|0x8|0x400000
    hdr=[124,flags,h,w,pitch,0,mips]+[0]*11+[32,4,int.from_bytes(b'DX10','little'),0,0,0,0,0]+[caps,0xfe00 if cube else 0,0,0,0]
    return b'DDS '+struct.pack('<31I',*hdr)+struct.pack('<5I',dxgi,3,4 if cube else 0,1,0)

VARIANTS={'cor':'Original','gls':'Glass','wod':'Wood','ice':'Ice','irn':'Metal','big':'Giant','c2p':'Robo'}
PART_PREFIX='models/character/player/'
PART_RE=re.compile(r'(cor|gls|wod|ice|irn|big|c2p)_[a-z0-9]+_\d{4}$')
MOTION_STEMS=[f'chunk_model_{n}' for n in (60,300,1200,5000)]+[f'chunk_model_{n}_big' for n in (2000,5000)]+[f'chunk_model_{n}_2p' for n in (60,300)]
FMT={0x01000008:(71,1,8,'BC1'),0x01000020:(77,3,16,'BC3'),0x01080000:(98,7,16,'BC7'),0x01040001:(83,5,16,'BC5_UNORM'),0x41010000:(2,None,16,'RGBA32_FLOAT_CUBE')}

def safe_put(p,raw):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=raw: raise FileExistsError(f'Conflicting existing file: {p}. Never overwritten.')
        return
    with p.open('xb') as f:
        try: f.write(raw)
        except BaseException:
            f.close();p.unlink(missing_ok=True);raise

def js(p,obj): safe_put(p,(json.dumps(obj,indent=2,allow_nan=False)+'\n').encode())
def safe_glb(p,d,b):
    d['buffers']=[{'byteLength':len(b)}];
    for k in ('images','textures','materials','samplers','skins'):
        if k in d and not d[k]:d.pop(k)
    if not d.get('textures'):d.pop('samplers',None)
    j=json.dumps(d,separators=(',',':'),allow_nan=False).encode(); j+=b' '*(-len(j)%4); b=bytes(b)+b'\0'*(-len(b)%4)
    need(28+len(j)+len(b)<2**32,'GLB exceeds 4 GiB limit')
    safe_put(p,struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(b),b'BIN\0')+b)

def scan_archive(path):
    rows=[]; size=path.stat().st_size; off=16
    with path.open('rb') as f:
        while off<size:
            f.seek(off);tag,n=struct.unpack('<4sI',f.read(8));end=off+n+4
            need(n>=4 and end<=size and re.fullmatch(rb'[A-Z0-9_]{4}',tag),f'Invalid CDATA at {off:#x}')
            if tag==b'TEXI':
                gn,nn=struct.unpack('<II',f.read(8)); need(gn+nn+28<=end-f.tell(),'Bad TEXI header');f.read(gn);name=f.read(nn).split(b'\0')[0].decode('ascii');need(re.fullmatch(r'[A-Za-z0-9_~.-]+',name) and name not in ('.','..') and not name.endswith('.'),'Unsafe texture name');fields=struct.unpack('<7I',f.read(28));rows.append(dict(name=name,offset=off,size=end-off,fields=fields))
            off=end
    need(off==size,'Trailing archive bytes');return rows

def decode_texture(raw,root,stem):
    tag,n,gn,nn=struct.unpack_from('<4sIII',raw); p=16+gn+nn;name=raw[16+gn:p].split(b'\0')[0].decode('ascii'); _,w,h,depth,fmt,bpp,sz=struct.unpack_from('<7I',raw,p)
    need(tag==b'TEXI' and n+4==len(raw) and 0<sz<=len(raw)-p-28 and 0<w<=16384 and 0<h<=16384,'Invalid TEXI')
    folder=root/'Textures'/'NonSpecial';dest=folder/(stem+'.texi');safe_put(dest,raw);row=dict(name=name,raw=str(dest.relative_to(root)),format_id=hex(fmt),width=w,height=h,sha256=sha(raw));png=None
    if fmt not in FMT or depth!=1:
        row['status']='raw preserved; unverified format';return row,png
    dxgi,bc,block,label=FMT[fmt];cube=bc is None; sizes=[max(1,w>>i)*max(1,h>>i)*16 if cube else max(1,(max(1,w>>i)+3)//4)*max(1,(max(1,h>>i)+3)//4)*block for i in range(max(w,h).bit_length())];possible=[i for i in range(1,len(sizes)+1) if sum(sizes[:i])*(6 if cube else 1)==sz]
    if len(possible)!=1:row['status']='raw preserved; unverified mip packing';return row,png
    mip=possible[0];payload=raw[-sz:];dd=folder/(stem+'.dds');safe_put(dd,dds_header(w,h,mip,dxgi,block,cube)+payload);row.update(dds=str(dd.relative_to(root)),format=label,mips=mip)
    if not cube:
        try:
            im=Image.frombytes('RGB' if bc==5 else 'RGBA',(w,h),payload[:sizes[0]],'bcn',bc)
            if bc==5:
                a=np.asarray(im).astype(float)/255; x=a[:,:,0]*2-1; y=a[:,:,1]*2-1; a[:,:,2]=(np.sqrt(np.maximum(0,1-x*x-y*y))+1)/2; im=Image.fromarray(np.uint8(np.clip(a*255+.5,0,255)))
            buf=io.BytesIO();im.save(buf,format='PNG');safe_put(folder/(stem+'.png'),buf.getvalue());buf=io.BytesIO();im.convert('RGB').save(buf,format='PNG');png=buf.getvalue();safe_put(folder/(stem+'_rgb.png'),png);row['png']=str((folder/(stem+'.png')).relative_to(root))
        except (ValueError,OSError,NotImplementedError) as ex:
            row['status']='DDS preserved; PNG decoder unavailable: '+str(ex);return row,None
    row['status']='decoded DDS' if cube else 'decoded DDS and PNG';return row,png

def skin_tables(root,archive):
    result={};files={}
    
    if archive and archive.suffix.lower()=='.cdata':
        with archive.open('rb') as f:
            total=archive.stat().st_size;off=16
            while off<total:
                f.seek(off);tag,n=struct.unpack('<4sI',f.read(8));end=off+n+4;need(n>=4 and end<=total,'Invalid FILE scan')
                if tag==b'FILE':
                    nl,extra,sz,padded,_,_=struct.unpack('<6I',f.read(24));need(nl<=end-f.tell(),'Bad FILE name');name=f.read(nl).split(b'\0')[0].decode('ascii');start=f.tell()+extra
                    if name.endswith(('.skn','.cpt','.tcv')):
                        need(re.fullmatch(r'[A-Za-z0-9_~.-]+',Path(name).name),'Unsafe metadata filename');need(start+sz<=end and sz<=padded,'Bad FILE size');f.seek(start);files[Path(name).name]=f.read(sz)
                off=end
    for folder in [root/'RawMetadata',root/'SourceData'/'cdata_scan'/'metadata']:
        if folder.is_dir():
            for p in folder.iterdir():
                if p.suffix in ('.skn','.cpt','.tcv'):
                    name=re.sub(r'^[0-9a-fA-F]{8}_','',p.name);raw=p.read_bytes();need(name not in files or files[name]==raw,'Conflicting metadata '+name);files[name]=raw
    for name,raw in sorted(files.items()):
        if not any(f.is_file() and f.read_bytes()==raw for f in (root/'RawMetadata').glob('*'+name)):
            safe_put(root/'RawMetadata'/'NonSpecial'/name,raw)
        if not name.endswith('.skn'):continue
        need(len(raw)%28==0,'Invalid SKN '+name); groups=collections.defaultdict(list)
        for rid,slot,n,w in struct.iter_unpack('<HH20sf',raw):
            nm=n.rstrip(b'\0').decode('ascii');need(nm.startswith('jnt_') and 0<=w<=1,'Invalid weight');groups[rid].append((slot,nm,w))
        for rid,group in groups.items():
            group.sort();need(len(group)<=4 and [g[0] for g in group]==list(range(len(group))) and abs(sum(g[2] for g in group)-1)<1e-6,'Invalid SKN influences')
        result[Path(name).stem]=dict(groups)
    return result

def material(writer,refs,pngs,cache,code):
    key=(tuple(refs),code)
    if key in cache:return cache[key]
    d=writer.d; d.setdefault('materials',[]);d.setdefault('images',[]);d.setdefault('textures',[]);d.setdefault('samplers',[dict(wrapS=10497,wrapT=10497,magFilter=9729,minFilter=9987)])
    def tex(name):
        k=('image',name)
        if k not in cache:
            i=len(d['images']);d['images'].append(dict(name=name,bufferView=writer.view(pngs[name]),mimeType='image/png'));cache[k]=len(d['textures']);d['textures'].append(dict(source=i,sampler=0))
        return dict(index=cache[k])
    pbr=dict(metallicFactor=0.,roughnessFactor=.45);m=dict(name=code+'_preview_'+str(len(d['materials'])),pbrMetallicRoughness=pbr,extras=dict(original_texture_references=refs,material_status='Approximate glTF preview; original material record retained.'))
    by={n.rsplit('_',1)[-1]:n for n in refs if n in pngs}
    if 'c' in by:pbr['baseColorTexture']=tex(by['c'])
    elif 'sa' in by:pbr['baseColorTexture']=tex(by['sa']);m['extras']['preview_color_source']='SA RGB fallback, not verified diffuse'
    if 'n' in by:m['normalTexture']=tex(by['n'])
    if 'e' in by:m.update(emissiveTexture=tex(by['e']),emissiveFactor=[1,1,1])
    
    if code in ('gls','ice'):m['extras']['reflection_shader_not_reproduced']=True
    cache[key]=len(d['materials']);d['materials'].append(m);return cache[key]

def part_geometry(data,meshes,rec):
    name,s,e=rec;raw=data[s:e];m=raw.find(b'castshadow_mate');need(m>=12,'Missing primary mesh reference '+name);idx=u32(raw,m-12);need(idx<len(meshes),'Invalid primary mesh ID');a=mesh_data(data,meshes[idx]);p,n,uv,tri=map(np.asarray,a[:4]);p=p.astype(float);n=normalize(n.astype(float));uv=uv.astype(float);tri=tri.astype(np.int64);need(len(tri)>0,'Empty mesh '+name);return idx,(p,n,uv,tri)

def part_glb(root,path,geom,refs,pngs,code):
    p,n,u,i=geom;w=Writer({},b'');d=w.d;mat=material(w,refs,pngs,{},code)
    attrs=dict(POSITION=w.acc(p,'VEC3',5126,34962,True),NORMAL=w.acc(n,'VEC3',5126,34962),TEXCOORD_0=w.acc(u,'VEC2',5126,34962))
    if 'normalTexture' in d['materials'][mat]:attrs['TANGENT']=w.acc(fallback_tangents(p,n,u,i),'VEC4',5126,34962)
    d.update(nodes=[dict(name=path.stem,mesh=0)],scenes=[dict(nodes=[0])],meshes=[dict(name=path.stem,primitives=[dict(attributes=attrs,indices=w.acc(i.reshape(-1,1),'SCALAR',5125,34963),material=mat,mode=4)])]);d.pop('skins',None);safe_glb(path,d,w.b)

def make_rig(ns,instances,parts,pngs,weights,label,high):
    w=Writer({},b'');d=w.d;world=[]
    for x in ns:
        need(x['mode'] in (0,1,2),'Unexpected transform mode in layout');m=trs(x);world.append(m if x['parent']<0 else world[x['parent']]@m)
    jsidx={i for i,x in enumerate(ns) if x['name'].startswith('jnt_') and not x['name'].endswith('shape')}
    for i,stem,rid in instances:jsidx.add(ns[i]['parent'])
    for i in list(jsidx):
        j=ns[i]['parent']
        while j>=0:jsidx.add(j);j=ns[j]['parent']
    jj=sorted(jsidx);need(all(ns[j]['mode'] in (0,2) for j in jj),'Unsupported animated ancestor in native layout');remap={v:i for i,v in enumerate(jj)};names={ns[j]['name']:remap[j] for j in jj};need(len(names)==len(jj),'Duplicate joint names');roots=[]
    for j in jj:
        x=ns[j];r={'name':x['name'],'extras':{'source_layout_index':j}};r.update({k:x[k] for k in PATHS if k in x});d['nodes'].append(r)
        if x['parent']<0:roots.append(remap[j])
        else:d['nodes'][remap[x['parent']]].setdefault('children',[]).append(remap[j])
    inv=np.linalg.inv(np.stack([world[j] for j in jj]));need(np.max(abs(np.stack([world[j] for j in jj])@inv-np.eye(4)))<1e-7,'Inverse bind verification failed');ib=w.acc(inv.transpose(0,2,1).reshape(-1,16),'MAT4',5126);skin=dict(name='Original layout hierarchy',joints=list(range(len(jj))),inverseBindMatrices=ib)
    if len(roots)==1:skin['skeleton']=roots[0]
    d['skins']=[skin]; groups=collections.defaultdict(list);mapped=0;unmapped=[];records=[]
    for i,stem,rid in instances:
        
        actual=stem+'_h' if high and stem+'_h' in parts else stem;need(actual in parts,'Missing part '+actual);groups[actual].append((i,rid))
    mats={};prims=[];vertices=triangles=0
    for stem,rows in sorted(groups.items()):
        part=parts[stem];p,n,u,tri=part['geometry'];mat=material(w,part['refs'],pngs,mats,part['code']);tan=fallback_tangents(p,n,u,tri) if 'normalTexture' in d['materials'][mat] else None
        nv=len(p);count=len(rows)*nv;P=np.empty((count,3),np.float32);N=np.empty_like(P);U=np.tile(u,(len(rows),1));J=np.zeros((count,4),np.uint16);W=np.zeros((count,4),np.float32);I=np.empty((len(rows)*tri.size,1),np.uint32);T=np.empty((count,4),np.float32) if tan is not None else None
        for k,(i,rid) in enumerate(rows):
            x=ns[i];par=ns[x['parent']]['name'];sl=slice(k*nv,(k+1)*nv);m=world[i];lin=m[:3,:3];det=np.linalg.det(lin);need(abs(det)>1e-12,'Singular relic transform');P[sl]=p@lin.T+m[:3,3];nn=normalize(n@np.linalg.inv(lin));N[sl]=nn
            influences=weights.get(rid) if weights is not None else None
            if influences and all(nm in names for _,nm,_ in influences):
                for z,(_,nm,v) in enumerate(influences):J[sl,z]=names[nm];W[sl,z]=v
                mapped+=1;used='SKN'
            else:
                J[sl,0]=names[par];W[sl,0]=1.;used='rigid'
                if influences:unmapped.append(x['name'])
            ii=(tri[:,[0,2,1]] if det<0 else tri).ravel();I[k*tri.size:(k+1)*tri.size,0]=ii+k*nv
            if T is not None:
                tt=tan[:,:3]@lin.T;T[sl,:3]=normalize(tt-nn*np.sum(nn*tt,axis=1,keepdims=True));T[sl,3]=tan[:,3]*np.sign(det)
            records.append(dict(source_node=x['name'],source_layout_index=i,relic_id=rid,joint=par,primitive=len(prims),vertex_start=k*nv,vertex_count=nv,weight_source=used,source_part=stem,local_trs={a:x[a] for a in PATHS}))
        need(np.max(abs(W.sum(1)-1))<1e-6 and J.max()<len(jj),'Skin weight check failed')
        attrs=dict(POSITION=w.acc(P,'VEC3',5126,34962,True),NORMAL=w.acc(N,'VEC3',5126,34962),TEXCOORD_0=w.acc(U,'VEC2',5126,34962),JOINTS_0=w.acc(J,'VEC4',5123,34962),WEIGHTS_0=w.acc(W,'VEC4',5126,34962))
        if T is not None:attrs['TANGENT']=w.acc(T,'VEC4',5126,34962)
        prims.append(dict(attributes=attrs,indices=w.acc(I,'SCALAR',5125,34963),material=mat,mode=4,extras=dict(source_mesh=stem)));vertices+=count;triangles+=len(I)//3
    d['meshes']=[dict(name=label,primitives=prims)];mn=len(d['nodes']);d['nodes'].append(dict(name=label+'_Mesh',mesh=0,skin=0));d['scenes']=[dict(nodes=roots+[mn])];d['extras']=dict(source_layout=label,material_status='PBR approximation; original materials retained separately',visibility_status='All named relic instances; runtime visibility unresolved')
    return d,w.b,dict(vertices=vertices,triangles=triangles,relic_count=len(instances),joint_count=len(jj),skn_assignments=mapped,missing_skn_joints=unmapped,relics=records)

def motion_from_raw(raw,stem):
    catalog,_=inspect(raw,stem+'.toro');nodes=catalog['nodes'];names={x['name']:x for x in nodes};tracks={};need(len(names)==len(nodes),'Duplicate source animation nodes')
    for n in nodes:
        if n['mode']!=1:continue
        p=n['post_header_offset'];end=n['candidate_payload_window_end'];need(u32(raw,p)==1,'Bad motion header');p+=4;cc=[]
        for axis in PATHS:
            typ,c,dup=struct.unpack_from('<iII',raw,p);p+=12;need(typ in (-15,-16) and c==dup and c>0,'Bad track header');dt=np.dtype('<f2' if typ==-15 else '<f4');need(p+c*4*dt.itemsize+4+c*4<=end,'Track overflow');v=np.frombuffer(raw,dtype=dt,count=c*4,offset=p).reshape(c,4).astype(float);p+=c*4*dt.itemsize;need(u32(raw,p)==c,'Track timeline mismatch');p+=4;packed=np.frombuffer(raw,dtype='<u4',count=c,offset=p);p+=c*4;f=(packed&0x7fffff).astype(np.int64);need(np.all(packed>>23==1) and f[0]==0 and np.all(np.diff(f)>0) and np.isfinite(v).all(),'Bad source timeline')
            if axis=='rotation':
                l=np.linalg.norm(v,axis=1);need(np.max(abs(l-1))<.002,'Bad source rotation');v/=l[:,None]
            else:v=v[:,:3]
            cc.append((f,v))
        tracks[n['name']]=cc
    entries=[];zero=[]
    for e in catalog['entries']:
        q=e['record_offset'];name=raw[q:q+32].split(b'\0')[0].decode('ascii');start,c,f40,f44,f48=struct.unpack_from('<IIIfI',raw,q+32);row=dict(name=name,start=start,count=c,field40=f40,field44=f44,field48=f48);(entries if c else zero).append(row)
    stop=max(e['start']+e['count']-1 for e in entries);need(all(f[-1]<=stop for cc in tracks.values() for f,v in cc),'Motion timeline bounds');return stem,nodes,names,tracks,entries,zero

def source_for(code,label):
    nums=[int(x) for x in re.findall(r'\d+',label.removeprefix('shk_2p_') if code=='c2p' else label)]
    if code=='c2p':return f'chunk_model_{60 if len(nums)>1 and nums[0]==60 else 300}_2p'
    if code=='big':return f'chunk_model_{2000 if nums[0]<3000 else 5000}_big'
    
    
    if code=='cor':return f'chunk_model_{nums[0]}'
    n=nums[0];return f'chunk_model_{min((60,300,1200,5000),key=lambda x:abs(math.log(x/n)))}'

def qmul(a,b):
    a=np.asarray(a);b=np.asarray(b);xyz=a[...,3:4]*b[...,:3]+b[...,3:4]*a[...,:3]+np.cross(a[...,:3],b[...,:3]);w=a[...,3:4]*b[...,3:4]-np.sum(a[...,:3]*b[...,:3],axis=-1,keepdims=True);return np.concatenate([xyz,w],axis=-1)

def map_motion(d,stage):
    stem,nodes,names,tracks,entries,zero=stage;gn=d['nodes'];parents={c:i for i,n in enumerate(gn) for c in n.get('children',[])};mapping=[];retarget={};missing=[];exact=0;adjusted=0
    for i in d['skins'][0]['joints']:
        n=gn[i];nm=n['name'];src=names.get(nm)
        if nm not in tracks:
            if src is None:missing.append(nm)
            continue
        sp=nodes[src['parent']]['name'] if src['parent']>=0 else None;gp=gn[parents[i]]['name'] if i in parents else None
        if sp!=gp:missing.append(nm+' (parent mismatch)');continue
        rest=[np.asarray(n.get('translation',[0,0,0]),float),np.asarray(n.get('rotation',[0,0,0,1]),float),np.asarray(n.get('scale',[1,1,1]),float)];cc=tracks[nm];t,q,s=[v[0] for _,v in cc];et=np.max(abs(t-rest[0]));er=1-abs(np.dot(q,rest[1])/np.linalg.norm(rest[1]));es=np.max(abs(s-rest[2]));same=et<=max(.003,float(np.max(abs(rest[0])))*.00055) and er<1e-6 and es<.002
        if same:retarget[nm]=cc;exact+=1
        else:
            
            
            qi=q*np.array([-1.,-1.,-1.,1.]);rot=qmul(qmul(rest[1],qi),cc[1][1]);rot/=np.linalg.norm(rot,axis=1,keepdims=True);sv=cc[2][1];need(np.all(abs(s)>1e-8),'Zero source rest scale');retarget[nm]=[(cc[0][0],cc[0][1]-t+rest[0]),(cc[1][0],rot),(cc[2][0],sv/s*rest[2])];adjusted+=1
        mapping.append((i,nm,rest))
    need(len(mapping)>=100,'Insufficient compatible animation joints')
    return mapping,retarget,dict(animation_source=stem,rest_matched_joints=exact,retargeted_joints=adjusted,unmapped_joints=missing,zero_span_entries=len(zero))

def add_motion(d,b,stage,fps,selected):
    mapping,tracks,report=map_motion(d,stage);entries=stage[4];app=Append(d,b);anims=[];ranges={}
    for e in entries:
        if selected and e['name'] not in selected:continue
        start=e['start'];end=start+e['count']-1;samplers=[];channels=[];sampler_index={}
        if (start,end) in ranges:samplers,channels=ranges[start,end]
        else:
            for i,nm,rest in mapping:
                for k,(f,v) in enumerate(tracks[nm]):
                    ff,vv=slice_track(f,v,start,end,k==1);rr=rest[k];delta=min(np.max(abs(vv-rr)),np.max(abs(vv+rr))) if k==1 else np.max(abs(vv-rr))
                    if delta<1e-8:continue
                    t=app.accessor(ff.astype(float)/fps,'SCALAR');val=app.accessor(vv,'VEC4' if k==1 else 'VEC3');key=(t,val)
                    if key not in sampler_index:sampler_index[key]=len(samplers);samplers.append(dict(input=t,output=val,interpolation='LINEAR'))
                    channels.append(dict(sampler=sampler_index[key],target=dict(node=i,path=PATHS[k])))
            if not channels:
                i,nm,rest=mapping[0];ff,vv=slice_track(*tracks[nm][0],start,end,False);t=app.accessor(ff/fps,'SCALAR');val=app.accessor(vv,'VEC3');samplers=[dict(input=t,output=val,interpolation='LINEAR')];channels=[dict(sampler=0,target=dict(node=i,path='translation'))]
            ranges[start,end]=(samplers,channels)
        anims.append(dict(name=e['name'],samplers=samplers,channels=channels,extras=dict(source=e,preview_timeline_units_per_second=fps,standalone_preview=True)))
    need(anims and (not selected or set(selected)=={a['name'] for a in anims}),'Missing or zero-span selected clip');need(app.b[:len(b)]==b,'Original binary prefix altered');d['animations']=anims;report['clips']=len(anims);return app.b,report

def weight_choice(code,label,tables):
    nums=[int(x) for x in re.findall(r'\d+',label.removeprefix('shk_2p_') if code=='c2p' else label)]
    if code=='cor':name=f'cor_skin_{nums[-1]:04}'
    elif code=='gls' and nums[-1] in (300,1200):name=f'gls_skin_{nums[-1]:04}'
    elif code=='big':name=f'big_skin_{nums[-1]}'
    else:return None,None
    return name,tables.get(name)

def validate_rig(p):
    d,b=read_glb(p);nv=nt=0;need(len(d['skins'])==1,'Missing rig');nj=len(d['skins'][0]['joints']);ib=read_acc(d,b,d['skins'][0]['inverseBindMatrices']);need(len(ib)==nj and np.isfinite(ib).all(),'Invalid inverse bind matrices');
    for pr in d['meshes'][0]['primitives']:
        a=pr['attributes'];pos=read_acc(d,b,a['POSITION']);n=read_acc(d,b,a['NORMAL']);j=read_acc(d,b,a['JOINTS_0']);w=read_acc(d,b,a['WEIGHTS_0']);ix=read_acc(d,b,pr['indices']);need(len(pos)==len(n)==len(j)==len(w) and np.isfinite(pos).all() and np.max(abs(np.linalg.norm(n,axis=1)-1))<1e-5 and j.max()<nj and np.min(w)>=0 and np.max(abs(w.sum(1)-1))<1e-6 and ix.max()<len(pos) and len(ix)%3==0,'GLB geometry/skin verification failed');nv+=len(pos);nt+=len(ix)//3
        if 'TANGENT' in a:
            t=read_acc(d,b,a['TANGENT']);need(np.max(abs(np.linalg.norm(t[:,:3],axis=1)-1))<1e-5 and np.max(abs(np.sum(t[:,:3]*n,axis=1)))<1e-5,'Bad tangents')
    return dict(vertices=nv,triangles=nt,joints=nj,clips=len(d.get('animations',[])))


_WORKER = None

def init_export_worker(root, parts, pngs, tables, motion_paths, options):
    global _WORKER
    _WORKER = (root, parts, pngs, tables, motion_paths, options, {})

def export_layout(task):
    root, parts, pngs, tables, motion_paths, a, motion_cache = _WORKER
    lay, out, source_hash = task
    code=lay['code'];label=lay['stem'];meta=out.with_suffix('.rig.json')
    selected_clips=set(a.clip or [])
    name,weights=weight_choice(code,label,tables)
    need(not out.exists() and not meta.exists(),'Output appeared during export: '+str(out))
    d,b,info=make_rig(lay['nodes'],lay['instances'],parts,pngs,weights,label,not a.low_detail);info.update(skn_table=name,skn_table_present=weights is not None,source=lay['asset'],source_sha256=source_hash,file=out.relative_to(root).as_posix())
    if not a.no_animations:
        base_binary=bytes(b);base_doc=json.loads(json.dumps({k:d[k] for k in ('nodes','skins','meshes','materials','textures','images') if k in d and d[k]}))
        stem=source_for(code,label);need(stem in motion_paths,'Animation source missing')
        if stem not in motion_cache:
            motion_cache.clear();motion_cache[stem]=motion_from_raw(Path(motion_paths[stem]).read_bytes(),stem)
        b,anim=add_motion(d,b,motion_cache[stem],a.fps,selected_clips);info.update(anim);d['extras']['animation_status']='Original source tracks; rest-offset retarget applied where source rest differs. Timing provisional.'
    else:info['clips']=0
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.knack-check-',dir=out.parent) as td:
        candidate=Path(td)/out.name;safe_glb(candidate,d,b);v=validate_rig(candidate)
        if not a.no_animations:need(verify(candidate,None,base_doc,base_binary)==info['clips'],'Animation verification mismatch')
        need(v['vertices']==info['vertices'] and v['triangles']==info['triangles'] and v['clips']==info['clips'],'Final GLB check mismatch');raw=candidate.read_bytes();info['sha256']=sha(raw);safe_put(out,raw);del raw
    js(meta,info);return {k:v for k,v in info.items() if k!='relics'}

def main():
    ap=argparse.ArgumentParser(description="knack non special parallel");ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--input',type=Path);ap.add_argument('--variant',choices=list(VARIANTS.values()),action='append');ap.add_argument('--layout',action='append',help='Exact original layout stem (e.g. shk_cor_60_300)');ap.add_argument('--no-animations',action='store_true');ap.add_argument('--clip',action='append');ap.add_argument('--fps',type=float,default=60.);ap.add_argument('--low-detail',action='store_true',help='Prefer non-_h source meshes');ap.add_argument('--no-parts',action='store_true');ap.add_argument('--inventory-only',action='store_true');ap.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1),help='Independent export processes (default up to 4; 1 = serial)');a=ap.parse_args();need(1<=a.workers<=min(61,os.cpu_count() or 1),'Invalid worker count');need(math.isfinite(a.fps) and a.fps>0,'Invalid fps');need(not(a.no_animations and a.clip),'Conflicting animation options')
    root=a.root.resolve();src=(a.input or root.parent.parent/'CUSA00068/data/cdata/player.cdata').resolve();need(src.is_file(),f'Missing source: {src}');need(root!=src.parent and not root.is_relative_to(src.parent),'Output cannot be inside original game data directory');root.mkdir(parents=True,exist_ok=True)
    data=load_itro(src);meshes,models=parse(data);model_by_stem={};parts={};layouts=[];extra=[];selected={k for k,v in VARIANTS.items() if not a.variant or v in a.variant};txrows=[]
    if src.suffix.lower()=='.cdata':txrows=scan_archive(src)
    elif src.suffix.lower()=='.zip':
        with zipfile.ZipFile(src) as z:
            if 'manifest.json' in z.namelist():txrows=json.loads(z.read('manifest.json')).get('textures',[])
    txnames={x['name'] for x in txrows};refs_all=set()
    for mid,(name,s,e) in enumerate(models):
        if not name.startswith(PART_PREFIX):continue
        rel=name[len(PART_PREFIX):].split('/');need(all(re.fullmatch(r'[A-Za-z0-9_~.-]+',v) and v not in ('.','..') and not v.endswith('.') for v in rel),'Unsafe character asset name');stem=Path(name).stem;model_by_stem[stem]=(mid,name,s,e)
        if rel[0] not in VARIANTS:continue
        code=rel[0];raw=data[s:e]
        if len(rel)==3 and rel[1]=='parts':
            strings={x.decode() for x in re.findall(rb'[A-Za-z0-9_~.-]{4,}',raw)};refs=sorted((strings&txnames)|{x for x in strings if x.startswith(('cchk_','btex_','etx_'))});refs_all.update(refs);idx,geom=part_geometry(data,meshes,(name,s,e));need(stem not in parts,'Duplicate part stem');parts[stem]=dict(code=code,asset=name,model_id=mid,mesh_id=idx,refs=refs,geometry=geom,range=(s,e));
        elif stem.startswith('shk_'):
            ns=nodes_from_model(raw);instances=[]
            for i,n in enumerate(ns):
                if PART_RE.fullmatch(n['name']):
                    key,rid=n['name'].rsplit('_',1);instances.append((i,key,int(rid)))
            need(instances and len({ns[i]['name'] for i,_,_ in instances})==len(instances),'Duplicate full relic names');layouts.append(dict(code=code,asset=name,stem=stem,model_id=mid,nodes=ns,instances=instances,range=(s,e)))
        else:
            x=dict(code=code,asset=name,model_id=mid,range=(s,e));extra.append(x)
            if stem.startswith('face_'):
                strings={t.decode() for t in re.findall(rb'[A-Za-z0-9_~.-]{4,}',raw)};refs=sorted((strings&txnames)|{t for t in strings if t.startswith(('cchk_','btex_','etx_'))});refs_all.update(refs);idx,geom=part_geometry(data,meshes,(name,s,e));x.update(mesh_id=idx,refs=refs,geometry=geom)
    need(len(parts)==306 and len(layouts)==35,f'Unexpected archive inventory {len(parts)} parts, {len(layouts)} layouts; refusing to assume compatibility')
    for lay in layouts:need(all(stem in parts for _,stem,_ in lay['instances']),'Unresolved layout part: '+lay['stem'])
    jobs=[l for l in layouts if l['code'] in selected and (not a.layout or l['stem'] in a.layout)];need(jobs,'No matching layouts');print(f'Parsed {len(parts)} part records and {len(layouts)} layouts; selected {len(jobs)} layouts',flush=True)
    if a.layout:need(set(a.layout)=={l['stem'] for l in jobs},'Unknown selected layout')
    inventory=dict(parts=[{k:v for k,v in x.items() if k!='geometry'} for x in parts.values()],layouts=[{k:v for k,v in l.items() if k not in ('nodes','instances')}|{'relic_count':len(l['instances'])} for l in layouts],extra_records=[{k:v for k,v in x.items() if k!='geometry'} for x in extra])
    if a.inventory_only:js(root/'NonSpecial_inventory.json',inventory);return
    
    prefixes=tuple('cchk_'+c+'_' for c in VARIANTS); wanted=refs_all|{x for x in txnames if x.startswith(prefixes)};texture_report=[];pngs={};raw_dir=root/'RawTextures';existing={}
    if raw_dir.is_dir():
        for f in raw_dir.glob('*.texi'):
            
            nm=re.sub(r'^[0-9a-fA-F]{8}_','',f.stem);existing[nm]=f
    if src.suffix.lower()=='.cdata':
        with src.open('rb') as f:
            for t in txrows:
                if t['name'] not in wanted:continue
                f.seek(t['offset']);raw=f.read(t['size']);row,png=decode_texture(raw,root,f"{t['offset']:08x}_{t['name']}");texture_report.append(row)
                if png is not None:pngs[t['name']]=png
    else:
        for t in txrows:
            if t['name'] not in wanted or t['name'] not in existing:continue
            row,png=decode_texture(existing[t['name']].read_bytes(),root,f"{t['offset']:08x}_{t['name']}");texture_report.append(row)
            if png is not None:pngs[t['name']]=png
    tables=skin_tables(root,src);print(f'Textures: {len(texture_report)} original records, {len(pngs)} PNG maps; SKN tables {len(tables)}',flush=True)
    
    for stem,x in parts.items():
        if x['code'] not in selected:continue
        s,e=x['range'];safe_put(root/'RawModelRecords'/f"{x['model_id']:04d}_{stem}.toro_record",data[s:e]);
        mi=x['mesh_id'];off,vs,ix,st,vc,ic,pr=meshes[mi];end=ix+abs(ic)*(2 if ic<0 else 4);safe_put(root/'RawModelRecords'/'GeometryBuffers'/f'{mi:04d}.bin',data[off:end])
        if not a.no_parts:part_glb(root,root/'Parts'/VARIANTS[x['code']]/(stem+'.glb'),x['geometry'],x['refs'],pngs,x['code'])
    for x in extra:
        if x['code'] not in selected:continue
        s,e=x['range'];stem=Path(x['asset']).stem;safe_put(root/'RawModelRecords'/f"{x['model_id']:04d}_{stem}.toro_record",data[s:e])
        if 'geometry' in x:
            mi=x['mesh_id'];off,vs,ix,st,vc,ic,pr=meshes[mi];end=ix+abs(ic)*(2 if ic<0 else 4);safe_put(root/'RawModelRecords'/'GeometryBuffers'/f'{mi:04d}.bin',data[off:end])
            if not a.no_parts:part_glb(root,root/'Parts'/VARIANTS[x['code']]/(stem+'_Static.glb'),x['geometry'],x['refs'],pngs,x['code'])
    print('Part exports and original model records ready',flush=True)
    
    report=[None]*len(jobs);pending=[];motion_paths={};selected_clips=set(a.clip or []);destinations=set()
    for index,lay in enumerate(jobs):
        code=lay['code'];label=lay['stem'];variant=VARIANTS[code];s,e=lay['range'];safe_put(root/'RawModelRecords'/f"{lay['model_id']:04d}_{label}.toro_record",data[s:e]);js(root/'Layouts'/'NonSpecial'/(label+'.json'),{k:v for k,v in lay.items() if k!='range'});name,weights=weight_choice(code,label,tables);base=variant+'_'+label.removeprefix('shk_');suffix='_Rigged' if a.no_animations else '_Animated';suffix+=('_Low' if a.low_detail else '');suffix+=('_'+sha(repr((a.fps,sorted(selected_clips))).encode())[:8] if a.clip or a.fps!=60 else '');out=root/'Assembled'/variant/(base+suffix+'.glb');meta=out.with_suffix('.rig.json')
        source_hash=sha(data[s:e]);need(out not in destinations,'Duplicate output: '+str(out));destinations.add(out)
        if out.exists() and meta.exists():
            previous=json.loads(meta.read_text());need(previous['sha256']==sha(out.read_bytes()) and previous['source_sha256']==sha(data[s:e]),'Existing output does not match recorded checksum');report[index]={k:v for k,v in previous.items() if k!='relics'};print('Verified existing '+out.name,flush=True);continue
        need(not out.exists() and not meta.exists(),'Incomplete existing output; move aside before retry: '+str(out))
        if not a.no_animations:
            stem=source_for(code,label);need(stem in model_by_stem,'Animation source missing');mid,_,ms,me=model_by_stem[stem]
            if stem not in motion_paths:
                path=root/'RawModelRecords'/f'{mid:04d}_{stem}.toro_record';safe_put(path,data[ms:me]);motion_paths[stem]=path
        pending.append((index,(lay,out,source_hash)))
    del data
    count=min(a.workers,len(pending));completed=len(jobs)-len(pending)
    print(f'{completed}/{len(jobs)} layouts already present; {len(pending)} pending, {count} export workers',flush=True)
    def finish(index,result):
        nonlocal completed
        report[index]=result;completed+=1
        print(f"[{completed}/{len(jobs)}] {Path(result['file']).name}: {result['vertices']:,} vertices, {result['joint_count']} joints, {result['clips']} clips; validated",flush=True)
    if count==1:
        init_export_worker(root,parts,pngs,tables,motion_paths,a)
        for index,task in pending:finish(index,export_layout(task))
    elif count>1:
        
        with ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context('spawn'),initializer=init_export_worker,initargs=(root,parts,pngs,tables,motion_paths,a)) as pool:
            futures={pool.submit(export_layout,task):(index,task[1]) for index,task in pending}
            try:
                for future in as_completed(futures):
                    index,out=futures[future]
                    try: result=future.result()
                    except Exception as exc: raise RuntimeError(f'Export failed for {out}: {exc}') from exc
                    finish(index,result)
            except BaseException:
                for future in futures:future.cancel()
                raise
    need(all(row is not None for row in report),'Missing layout results')
    key=sha(repr((sorted(selected),[x['stem'] for x in jobs],a.no_animations,a.low_detail,a.fps,sorted(selected_clips),a.no_parts)).encode())[:10]
    js(root/('NonSpecial_export_'+key+'.json'),dict(source=str(src),inventory=inventory,textures=texture_report,missing_texture_records=sorted(wanted-{x['name'] for x in texture_report}),outputs=report,limitations=['Native named body layouts, including all named relics; actual runtime visibility and LOD selection unresolved.','Original/giant/glass SKN tables applied using endpoint naming; other forms use rigid parent assignments rather than unverified table reuse.','No dedicated environmental motion banks identified; animation previews use explicit local rest-offset retargeting where needed. Playback rate provisional; zero-span entries and engine blend/IK logic unresolved.','Primary part geometry exported. Two additional face meshes exported as static geometry; original packed skinning buffers preserved, but face bone palette not mapped and faces are not attached to body rigs.','PBR materials approximate; unsupported texture encodings preserved in raw TEXI; original shaders not embedded in GLB.','Tangents generated with UV derivative fallback, not MikkTSpace.','A few parts have no texture name in their original record; the corresponding atlas is preserved but not guessed into the material.']))
    print(f'Completed {len(report)} character GLBs under {root}',flush=True)

if __name__=='__main__':
    mp.freeze_support()
    main()
