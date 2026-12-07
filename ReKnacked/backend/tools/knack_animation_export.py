





import argparse, hashlib, json, math, os, struct, tempfile
from pathlib import Path
import numpy as np

STAGES={'60_300':60,'300_1200':300,'1200_5000':1200,'5000':5000}
VARIANTS=('Brittle','Dark','Diamond','Massive','Sunstone','Vampire')
PATHS=('translation','rotation','scale')
def need(v,msg):
    if not v: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def read_json(p): return json.loads(p.read_text(encoding='utf-8'))
def u32(b,p): return struct.unpack_from('<I',b,p)[0]

def load_stage(root,count):
    stem=f'chunk_model_{count}'; folder=root/'Animations'; manifest=read_json(folder/'animation_manifest.json')
    m=next(x for x in manifest['records'] if Path(x['raw']).stem==stem)
    b=(folder/'RawRecords'/f'{stem}.toro_record').read_bytes(); need(sha(b)==m['sha256'],f'Source checksum mismatch: {stem}')
    d=read_json(folder/'Catalogs'/f'{stem}.json'); tracks={}; nodes=d['nodes']; names={n['name']:n for n in nodes}
    need(len(names)==len(nodes),'Duplicate source node names')
    for n in nodes:
        if n['mode']!=1: continue
        p=n['post_header_offset']; end=n['candidate_payload_window_end']; nm=n['name']; need(u32(b,p)==1 and p+4<=end,f'Bad TRS header {nm}'); p+=4; cc=[]
        for axis in PATHS:
            typ,c,dup=struct.unpack_from('<iII',b,p); p+=12
            need(typ in (-15,-16) and 0<c==dup and p+c*(8 if typ==-15 else 16)+4<=end,f'Bad {axis} count {nm}')
            dt=np.dtype('<f2' if typ==-15 else '<f4'); v=np.frombuffer(b,dtype=dt,count=c*4,offset=p).reshape(c,4).astype(np.float64); p+=c*4*dt.itemsize
            need(u32(b,p)==c and p+4+c*4<=end,f'Bad timeline count {nm}');p+=4
            packed=np.frombuffer(b,dtype='<u4',count=c,offset=p);p+=4*c
            f=(packed&0x7fffff).astype(np.int64);need(np.all(packed>>23==1) and f[0]==0 and np.all(np.diff(f)>0) and np.isfinite(v).all(),f'Bad timeline {nm}')
            if axis=='rotation':
                length=np.linalg.norm(v,axis=1);need(np.max(abs(length-1))<0.002,f'Bad quaternion {nm}');v/=length[:,None]
            else:v=v[:,:3]
            cc.append((f,v))
        tracks[nm]=cc
    entries=[]; skipped=[]
    for e in d['entries']:
        q=e['record_offset']; name=b[q:q+32].split(b'\0')[0].decode('ascii'); start,c,field40,field44,field48=struct.unpack_from('<IIIfI',b,q+32)
        need(name==e['name'] and start==e['field_32_u32'] and c==e['field_36_u32'],f'Catalog mismatch {name}')
        row=dict(name=name,start=start,count=c,field40=field40,field44=field44,field48=field48)
        (entries if c else skipped).append(row)
    stop=max(e['start']+e['count']-1 for e in entries);need(all(f[-1]<=stop for cc in tracks.values() for f,v in cc),'Key outside timeline')
    return stem,nodes,names,tracks,entries,skipped

def read_glb(path):
    b=path.read_bytes();need(len(b)>=28 and struct.unpack_from('<4sII',b)==(b'glTF',2,len(b)),f'Invalid GLB: {path}');n,t=struct.unpack_from('<I4s',b,12);need(t==b'JSON' and n+28<=len(b),'Bad JSON chunk');d=json.loads(b[20:20+n]);sz,t=struct.unpack_from('<I4s',b,20+n);need(t==b'BIN\0' and n+28+sz==len(b),'Bad BIN chunk');return d,b[28+n:]

def joint_mapping(d,stage):
    stem,nodes,names,tracks,entries,skipped=stage
    need(len(d['skins'])==1 and not d.get('animations'),'Expected a static single-skin GLB')
    need(len(d['buffers'])==1 and 'uri' not in d['buffers'][0],'Expected embedded buffer')
    gn=d['nodes']; j=d['skins'][0]['joints']; parent={c:i for i,n in enumerate(gn) for c in n.get('children',[])}
    mapping=[]; missing=[]; errors=[]
    for i in j:
        n=gn[i];nm=n['name'];need('matrix' not in n,f'Matrix node {nm} cannot receive TRS animations')
        if nm not in tracks:
            if nm not in names:missing.append(nm)
            continue
        src=names[nm]; sp=nodes[src['parent']]['name'] if src['parent']>=0 else None; gp=gn[parent[i]]['name'] if i in parent else None;need(sp==gp,f'Hierarchy mismatch {nm}')
        rest=[np.array(n.get('translation',[0,0,0])),np.array(n.get('rotation',[0,0,0,1])),np.array(n.get('scale',[1,1,1]))]; cc=tracks[nm]; t,q,s=[v[0] for f,v in cc]
        et=float(np.max(abs(t-rest[0])));er=float(1-abs(np.dot(q,rest[1])/np.linalg.norm(rest[1])));es=float(np.max(abs(s-rest[2])));need(et<=max(.003,float(np.max(abs(rest[0])))*.00055) and er<1e-6 and es<.002,f'Rest transform mismatch {stem} {nm}: {et},{er},{es}')
        mapping.append((i,nm,rest));errors.append(et)
    need(len(mapping)>=110 and set(missing)<= {'jnt_rotbase'},f'Unexpected missing joints: {missing}')
    return mapping,missing,max(errors)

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

def build(d,b,stage,fps,selected):
    mapping,missing,maxerr=joint_mapping(d,stage);stem,nodes,names,tracks,entries,skipped=stage
    app=Append(d,b); anims=[]; total=0; ranges={}
    for e in entries:
        if selected and e['name'] not in selected:continue
        start=e['start'];end=start+e['count']-1;samplers=[];channels=[];sampler_index={}
        
        if (start,end) in ranges:
            samplers,channels=ranges[start,end]
        else:
            for i,nm,rest in mapping:
                for k,(f,v) in enumerate(tracks[nm]):
                    ff,vv=slice_track(f,v,start,end,k==1)
                    
                    
                    rr=rest[k]; delta=min(np.max(abs(vv-rr)),np.max(abs(vv+rr))) if k==1 else np.max(abs(vv-rr))
                    if delta<1e-8: continue
                    t=app.accessor(ff.astype(np.float64)/fps,'SCALAR'); val=app.accessor(vv,'VEC4' if k==1 else 'VEC3'); key=(t,val)
                    if key not in sampler_index:sampler_index[key]=len(samplers);samplers.append(dict(input=t,output=val,interpolation='LINEAR'))
                    channels.append(dict(sampler=sampler_index[key],target=dict(node=i,path=PATHS[k])))
            if not channels:
                i,nm,rest=mapping[0];ff,vv=slice_track(*tracks[nm][0],start,end,False);t=app.accessor(ff/fps,'SCALAR');val=app.accessor(vv,'VEC3');samplers=[dict(input=t,output=val,interpolation='LINEAR')];channels=[dict(sampler=0,target=dict(node=i,path='translation'))]
            ranges[start,end]=(samplers,channels)
        anims.append(dict(name=e['name'],samplers=samplers,channels=channels,extras=dict(source=e,preview_timeline_units_per_second=fps,standalone_preview=True)))
        total+=len(channels)
    need(anims and (not selected or set(selected)=={a['name'] for a in anims}),'Requested clip missing or zero-span')
    d['animations']=anims;d['buffers'][0]['byteLength']=len(app.b);need(app.b[:len(b)]==b,'Original binary buffer modified')
    return d,app.b,dict(clips=len(anims),channels=total,mapped_joints=len(mapping),unmapped_static_joints=missing,max_rest_translation_error=maxerr,skipped_zero_span=len(skipped))

def save(path,d,b):
    j=json.dumps(d,separators=(',',':'),allow_nan=False).encode();j+=b' '*(-len(j)%4);b.extend(b'\0'*(-len(b)%4));total=28+len(j)+len(b);need(total<2**32,'GLB exceeds format limit')
    
    with path.open('xb') as f:
        try:
            f.write(struct.pack('<4sII',b'glTF',2,total));f.write(struct.pack('<I4s',len(j),b'JSON'));f.write(j);f.write(struct.pack('<I4s',len(b),b'BIN\0'));f.write(b)
        except BaseException:
            f.close();path.unlink(missing_ok=True);raise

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

def main():
    ap=argparse.ArgumentParser(description="knack animation export");ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--fps',type=float,default=60);ap.add_argument('--variant',choices=VARIANTS,action='append');ap.add_argument('--stage',choices=STAGES,action='append');ap.add_argument('--clip',action='append',help='Optional named clip filter; default all direct entries');args=ap.parse_args();need(math.isfinite(args.fps) and args.fps>0,'Invalid FPS')
    root=args.root.resolve(); variants=args.variant or VARIANTS; stages=args.stage or STAGES; selected=set(args.clip or []); jobs=[]
    for l in stages:
        for v in variants:
            src=root/'Assembled'/v/f'{v}_{l}_Rigged_SKN.glb';need(src.is_file(),f'Missing SKN GLB: {src}. Run knack_skn.py first.');suffix='_Animated' if not selected and args.fps==60 else '_Animated_'+hashlib.sha256(repr((args.fps,sorted(selected))).encode()).hexdigest()[:10];out=src.with_name(src.stem+suffix+'.glb');jobs.append((l,v,src,out))
    report=[]
    for l in stages:
        stage=load_stage(root,STAGES[l]);print(f'{stage[0]}: {len(stage[3])} TRS nodes, {len(stage[4])} direct entries, {len(stage[5])} zero-span entries',flush=True)
        for _,v,src,out in [j for j in jobs if j[0]==l]:
            if out.exists():
                print(f'Existing output preserved: {out.name}',flush=True);continue
            d,b=read_glb(src);d0={k:d[k] for k in ('nodes','skins','meshes','materials','textures','images') if k in d};d,bb,info=build(d,b,stage,args.fps,selected);save(out,d,bb);del d,bb
            n=verify(out,src,d0,b);need(n==info['clips'],'Clip count mismatch');report.append(dict(file=out.relative_to(root).as_posix(),bytes=out.stat().st_size,**info));print(f'{out.name}: {n} clips, {info["channels"]} channels, {out.stat().st_size/1e6:.1f} MB; verified',flush=True)
        
    if report:
        p=root/'Animations'/('playable_export_report_'+hashlib.sha256(repr((args.fps,tuple(variants),tuple(stages),sorted(selected))).encode()).hexdigest()[:10]+'.json')
        data=dict(fps=args.fps,notes=['Playback rate provisional. Original timing field meanings not proven.','LINEAR interpolation and standalone playback are previews; game additive blending, IK, root-motion processing and zero-span aliases unresolved.','Raw records and all original assets remain unchanged.'],outputs=report)
        if not p.exists():
            with p.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
    print('Done. Source GLBs and game files untouched.',flush=True)
if __name__=='__main__':main()
