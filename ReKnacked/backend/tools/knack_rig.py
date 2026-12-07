



import argparse, collections, copy, json, math, re, struct
from pathlib import Path
import numpy as np

DT={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
WIDTH={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
LAYOUTS=('60_300','300_1200','1200_5000','5000')

def read_glb(p):
    b=p.read_bytes(); magic,version,total=struct.unpack_from('<4sII',b); assert (magic,version,total)==(b'glTF',2,len(b)),p
    n,t=struct.unpack_from('<I4s',b,12); assert t==b'JSON'; d=json.loads(b[20:20+n]); sz,t=struct.unpack_from('<I4s',b,20+n); assert t==b'BIN\0' and 28+n+sz==len(b)
    return d,b[28+n:]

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

def rig(src,layout_file,out):
    d,b=read_glb(src);layout=json.loads(layout_file.read_text());ns=layout['nodes']; instances={int(k):v for k,v in layout['relic_instances'].items()}; world=[]
    for i,n in enumerate(ns):
        if n['mode'] not in (0,1,2):raise ValueError('Unknown node mode')
        m=trs(n);world.append(m if n['parent']<0 else world[n['parent']]@m)
    
    joints={i for i,n in enumerate(ns) if n['name'].startswith('jnt_') and not n['name'].endswith('shape')}
    for i in instances:
        j=ns[i]['parent'];assert j in joints,(i,ns[j]['name'])
    for j in list(joints):
        p=ns[j]['parent']
        while p>=0:joints.add(p);p=ns[p]['parent']
    joints=sorted(joints); ji={n:i for i,n in enumerate(joints)}; assert len(joints)<65536
    assert all(ns[j]['mode'] in (0,2) for j in joints)
    writer=Writer(d,b);g=writer.d;roots=[]
    for j in joints:
        n=ns[j];r={'name':n['name'],'extras':{'source_layout_index':j}}
        if n['mode']==2:r.update({k:n[k] for k in ('translation','rotation','scale')})
        g['nodes'].append(r)
        if n['parent']<0:roots.append(ji[j])
        else:g['nodes'][ji[n['parent']]].setdefault('children',[]).append(ji[j])
    assert len(roots)==1
    inv=np.linalg.inv(np.stack([world[j] for j in joints])); binderr=float(np.max(np.abs(np.stack([world[j] for j in joints])@inv-np.eye(4))))
    ib=writer.acc(inv.transpose(0,2,1).reshape(-1,16),'MAT4',5126)
    g['skins']=[{'name':'Knack original layout joints','joints':list(range(len(joints))),'inverseBindMatrices':ib,'skeleton':roots[0]}]
    
    par={c:i for i,n in enumerate(d['nodes']) for c in n.get('children',[])}; cache={}
    def sw(i):
        if i not in cache:cache[i]=sw(par[i])@trs(d['nodes'][i]) if i in par else trs(d['nodes'][i])
        return cache[i]
    byid={}
    for i,n in enumerate(d['nodes']):
        if 'mesh' not in n:continue
        id_=n.get('extras',{}).get('relic_id')
        if id_ is None:
            match=re.search(r'_(\d{4})$',n.get('name',''));assert match,('Cannot identify relic',n);id_=int(match.group(1))
        assert id_ not in byid;byid[id_]=(i,n['mesh'])
    assert set(byid)=={v[1] for v in instances.values()},'Relic IDs do not match source layout'
    groups=collections.defaultdict(list); source_err=0.
    for i,(key,rid) in instances.items():
        si,mi=byid[rid];assert d['meshes'][mi]['name'].endswith('_'+key),(key,d['meshes'][mi]['name'])
        source_err=max(source_err,float(np.max(np.abs(sw(si)-world[i]))));groups[mi].append((i,rid))
    assert source_err<0.005,('Source placement differs',source_err)
    
    pose_names={'jnt_head','jnt_arm_l','jnt_upperleg_r'};posed=[]; pose_delta=np.eye(4);a=math.radians(25);pose_delta[:3,:3]=[[math.cos(a),0,math.sin(a)],[0,1,0],[-math.sin(a),0,math.cos(a)]]
    for i,n in enumerate(ns):
        m=trs(n)
        if n['name'] in pose_names:m=m@pose_delta
        posed.append(m if n['parent']<0 else posed[n['parent']]@m)
    pose_err=0.; max_move=0.; manifest=[]; prims=[]; tangent_fallback=0; source_tangents=0; vertex_total=0; triangle_total=0
    for mi,rows in sorted(groups.items()):
        mesh=d['meshes'][mi]
        for pi,p in enumerate(mesh['primitives']):
            assert p.get('mode',4)==4 and 'indices' in p
            attrs=p['attributes']; assert set(attrs)<= {'POSITION','NORMAL','TEXCOORD_0','TANGENT'},('Unexpected attributes',attrs)
            pos=read_acc(d,b,attrs['POSITION']).astype(float);norm=normalize(read_acc(d,b,attrs['NORMAL']).astype(float));uv=read_acc(d,b,attrs['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in attrs else None;idx=read_acc(d,b,p['indices']).reshape(-1).astype(np.int64); assert len(idx)%3==0 and idx.min()>=0 and idx.max()<len(pos)
            mat=p.get('material'); needs=mat is not None and 'normalTexture' in d['materials'][mat]
            tan=None
            if 'TANGENT' in attrs:tan=read_acc(d,b,attrs['TANGENT']).astype(float);source_tangents+=1
            elif needs:
                assert uv is not None;tan=fallback_tangents(pos,norm,uv,idx);tangent_fallback+=1
            n=len(pos); count=n*len(rows);P=np.empty((count,3),dtype=np.float32);N=np.empty_like(P);J=np.zeros((count,4),dtype=np.uint16);W=np.zeros((count,4),dtype=np.float32);W[:,0]=1;I=np.empty((len(rows)*len(idx),1),dtype=np.uint32);T=np.empty((count,4),dtype=np.float32) if tan is not None else None
            U=np.tile(uv,(len(rows),1)).astype(np.float32) if uv is not None else None
            for k,(i,rid) in enumerate(rows):
                j=ns[i]['parent'];m=world[i];linear=m[:3,:3];det=np.linalg.det(linear);assert abs(det)>1e-12
                sl=slice(k*n,(k+1)*n);v=pos@linear.T+m[:3,3];nn=normalize(norm@np.linalg.inv(linear));P[sl]=v;N[sl]=nn;J[sl,0]=ji[j]
                ii=idx.reshape(-1,3)[:,[0,2,1]].reshape(-1) if det<0 else idx;I[k*len(idx):(k+1)*len(idx),0]=ii+k*n
                if T is not None:
                    tt=tan[:,:3]@linear.T;tt=normalize(tt-nn*np.sum(nn*tt,axis=1,keepdims=True));T[sl,:3]=tt;T[sl,3]=np.where(tan[:,3]<0,-1,1)*np.sign(det)
                
                v0=np.r_[v[0],1.]; direct=posed[i]@np.r_[pos[0],1.]; skin=posed[j]@inv[ji[j]]@v0;pose_err=max(pose_err,float(np.max(np.abs(direct-skin))));max_move=max(max_move,float(np.linalg.norm(direct-v0)))
                manifest.append({'relic_id':rid,'source_node':ns[i]['name'],'joint':ns[j]['name'],'joint_index':ji[j],'primitive':len(prims),'vertex_start':k*n,'vertex_count':n,'local_trs':{x:ns[i][x] for x in ('translation','rotation','scale')}})
            newattrs={'POSITION':writer.acc(P,'VEC3',5126,34962,True),'NORMAL':writer.acc(N,'VEC3',5126,34962),'JOINTS_0':writer.acc(J,'VEC4',5123,34962),'WEIGHTS_0':writer.acc(W,'VEC4',5126,34962)}
            if U is not None:newattrs['TEXCOORD_0']=writer.acc(U,'VEC2',5126,34962)
            if T is not None:newattrs['TANGENT']=writer.acc(T,'VEC4',5126,34962)
            prim={'attributes':newattrs,'indices':writer.acc(I,'SCALAR',5125,34963),'mode':4,'extras':{'source_mesh':mesh['name'],'source_primitive':pi}}
            if mat is not None:prim['material']=mat
            prims.append(prim);vertex_total+=count;triangle_total+=len(I)//3
    assert binderr<1e-7 and pose_err<1e-6 and max_move>0, (binderr,pose_err,max_move)
    g['meshes']=[{'name':src.stem+'_RigidRelics','primitives':prims}];mnode=len(g['nodes']);g['nodes'].append({'name':src.stem+'_SkinnedMesh','mesh':0,'skin':0});g['scenes']=[{'nodes':roots+[mnode]}]
    g['extras']={'layout':layout_file.stem,'rig':'Rigid one-joint weights derived from original relic parent hierarchy; no runtime deformation or animation decoded','tangents':'preserved source; fallback UV derivative tangents where absent, not MikkTSpace','material_status':'Preserved source preview materials, not original shaders'}
    dest=out/(src.stem+'_Rigged.glb');writer.save(dest)
    report={'file':dest.name,'source':str(src),'layout':layout_file.stem,'joint_count':len(joints),'weighted_joint_count':len({r['joint'] for r in manifest}),'relic_count':len(instances),'vertices':vertex_total,'triangles':triangle_total,'source_placement_max_abs_error':source_err,'inverse_bind_max_abs_error':binderr,'test_pose_max_abs_error':pose_err,'test_pose_max_displacement':max_move,'source_tangent_primitives':source_tangents,'fallback_tangent_primitives':tangent_fallback,'relics':sorted(manifest,key=lambda x:x['relic_id'])}
    dest.with_suffix('.rig.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(f'{dest.name}: {len(instances)} relics, {len(joints)} joints, {vertex_total} vertices, pose error {pose_err:.3g}',flush=True);return {k:v for k,v in report.items() if k!='relics'}

def main():
    ap=argparse.ArgumentParser(description="knack rig");ap.add_argument('--source',type=Path);ap.add_argument('--layouts',type=Path);ap.add_argument('--out',type=Path,default=Path('AssetResearch/KnackRigged'));ap.add_argument('--variant',choices=['Diamond','Vampire','Massive','Dark','Brittle','Sunstone']);ap.add_argument('--layout',choices=LAYOUTS);a=ap.parse_args()
    source=a.source or next((p for p in (Path('AssetResearch/KnackFinal/Assembled'),Path('AssetResearch/KnackTextured/Assembled')) if p.is_dir()),None)
    layouts=a.layouts or next((p for p in (Path('AssetResearch/KnackFinal/Layouts'),Path('AssetResearch/FullCustomKnack/Layouts')) if p.is_dir()),None)
    if source is None or layouts is None:ap.error('Assembled GLBs or layout JSONs missing; supply --source and --layouts or run previous extraction steps')
    files=sorted(source.glob('*/*.glb'));reports=[]
    for p in files:
        label=p.stem.removeprefix(p.parent.name+'_')
        if label not in LAYOUTS or (a.variant and p.parent.name!=a.variant) or (a.layout and label!=a.layout):continue
        reports.append(rig(p,layouts/(label+'.json'),a.out/'Assembled'/p.parent.name))
    expected=(1 if a.variant else 6)*(1 if a.layout else 4)
    if len(reports)!=expected:raise SystemExit(f'Expected {expected} models, found {len(reports)}; check inputs')
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'rig_manifest.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    print(f'Done: {len(reports)} models. Original assets untouched. Output: {a.out}')
if __name__=='__main__':main()
