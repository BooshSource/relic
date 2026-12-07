



import argparse, collections, json, re, struct, zipfile, hashlib, math
from pathlib import Path
import numpy as np
import knack_non_special_parallel as k


def face(raw, meshes, data, name, out):
    count=k.u32(raw,20); mesh_count=k.u32(raw,28);p=40+k.u32(raw,36)
    assert raw[p]==0; groups,nclip=struct.unpack_from('<II',raw,p+1);assert groups==1
    clips=[]
    for i in range(nclip):
        q=p+9+i*660; nm=raw[q:q+32].split(b'\0')[0].decode();st,n,x,rate,ev=struct.unpack_from('<IIIfI',raw,q+32);clips.append(dict(name=nm,start=st,count=n,field40=x,field44=rate,field48=ev,raw_hex=raw[q:q+660].hex()))
    nodes=[]; tracks={};zero=[]
    for m in re.finditer(rb'[A-Za-z_][A-Za-z0-9_]{2,100}\x00',raw):
        s=m.start();l,l2=struct.unpack_from('<HH',raw,s-4);q=s+l
        if l!=l2 or l!=((len(m.group())+3)&~3) or q+24>len(raw):continue
        par,unk,marker,ty,flags,mode=struct.unpack_from('<iIfIII',raw,q)
        if marker!=1e8:continue
        assert -1<=par<len(nodes);nm=m.group()[:-1].decode();nodes.append(dict(name=nm,parent=par,mode=mode,offset=s,payload=q+24,type=ty,flags=flags))
    assert len(nodes)==count and len({n['name'] for n in nodes})==count
    names={n['name']:i for i,n in enumerate(nodes)}
    m=raw.find(b'castshadow_mate'); assert m>8+mesh_count*4
    ids=struct.unpack_from('<%dI'%mesh_count,raw,m-8-mesh_count*4);assert all(i<len(meshes) for i in ids)
    shapes=[];world=[];maxframe=0
    for i,n in enumerate(nodes):
        p=n['payload'];mode=n['mode'];cc=[]
        if mode==1:
            assert k.u32(raw,p)==1;p+=4
            for axis in k.PATHS:
                typ,c,dup=struct.unpack_from('<iII',raw,p);p+=12;assert typ in (-15,-16) and c==dup and c>0
                dt=np.dtype('<f2' if typ==-15 else '<f4');v=np.frombuffer(raw,dtype=dt,count=4*c,offset=p).reshape(c,4).astype(float);p+=c*4*dt.itemsize;assert k.u32(raw,p)==c;p+=4
                words=np.frombuffer(raw,dtype='<u4',count=c,offset=p);p+=4*c;f=(words&0x7fffff).astype(np.int64);assert np.all(words>>23==1) and f[0]==0 and np.all(np.diff(f)>0) and np.isfinite(v).all();maxframe=max(maxframe,int(f[-1]));stored=v.copy()
                if axis=='rotation':
                    lengths=np.linalg.norm(v,axis=1);assert np.all((lengths==0)|(abs(lengths-1)<.002));bad=lengths==0
                    if bad.any():zero.append(dict(node=n['name'],frames=f[bad].tolist()));v[bad]=[0,0,0,1];lengths[bad]=1
                    v/=lengths[:,None]
                else:v=v[:,:3]
                cc.append((f,v));n.setdefault('source_tracks',{})[axis]=dict(format=typ,frames=f.tolist(),values=stored.tolist())
            tracks[i]=cc;n.update({axis:v[0].tolist() for axis,(f,v) in zip(k.PATHS,cc)})
        elif mode==2:
            v=struct.unpack_from('<12f',raw,p);p+=48;r=np.array(v[8:12]);ln=np.linalg.norm(r);assert ln==0 or abs(ln-1)<.002
            if ln==0:zero.append(dict(node=n['name'],static=True));r=np.array([0,0,0,1]);ln=1
            n.update(translation=v[:3],scale=v[4:7],rotation=(r/ln).tolist(),source_static=list(v))
        else:assert mode==0
        mat=k.trs(n);world.append(mat if n['parent']<0 else world[n['parent']]@mat)
        if not n['name'].endswith('shape'):continue
        
        h=struct.unpack_from('<9I',raw,p);num=h[4]&65535
        if h[1]!=1 or not num or h[2]+num>len(ids):continue
        palette=[]
        if h[6]==1 and h[7]==1 and 0<h[8]<128:
            t=p+36
            for _ in range(h[8]):
                l=k.u32(raw,t);t+=4;assert 0<l<=128 and l%4==0;nm=raw[t:t+l].split(b'\0')[0].decode();t+=l;assert nm in names;palette.append(nm)
        shapes.append(dict(node=i,name=n['name'],payload_offset=p,header=list(h),mesh_ids=list(ids[h[2]:h[2]+num]),palette=palette))
    
    w=k.Writer({},b'');d=w.d;d['nodes']=[];roots=[]
    for i,n in enumerate(nodes):
        row={'name':n['name'],**{a:n[a] for a in k.PATHS if a in n}};d['nodes'].append(row)
        if n['parent']<0:roots.append(i)
        else:d['nodes'][n['parent']].setdefault('children',[]).append(i)
    d['scenes']=[{'nodes':roots.copy()}];verified=[]
    for sh in shapes:
        if not sh['palette']:continue
        joint_ids=[names[nm] for nm in sh['palette']];matrices=np.stack([world[i] for i in joint_ids]);assert np.all(abs(np.linalg.det(matrices[:,:3,:3]))>1e-10)
        
        ib=np.linalg.inv(matrices);assert np.max(abs(matrices@ib-np.eye(4)))<1e-7
        skin=len(d['skins']);d['skins'].append(dict(joints=joint_ids,inverseBindMatrices=w.acc(ib.transpose(0,2,1).reshape(-1,16),'MAT4',5126),name=sh['name']))
        prims=[]
        for mid in sh['mesh_ids']:
            o,s,ix,stride,nv,ic,pr=meshes[mid];assert stride==76
            a=np.frombuffer(data[s:s+nv*stride],np.uint8).reshape(nv,stride);wt=a[:,40:44];ji=a[:,44:48].astype(np.uint16);assert np.all(wt.sum(1)==255) and ji.max()<len(joint_ids)
            pos=np.ascontiguousarray(a[:,64:76]).view('<f4').reshape(nv,3);uv=np.ascontiguousarray(a[:,:8]).view('<f4').reshape(nv,2);norm=k.normalize(a[:,48:51].view(np.int8).astype(float));assert np.max(abs(np.r_[pos.min(0),pos.max(0)]-struct.unpack_from('<6f',data,o+48)))<1e-5
            _,_,_,tri,*_=k.mesh_data(data,meshes[mid]);tri=np.array(tri);v0,v1,v2=pos[tri[:,0]],pos[tri[:,1]],pos[tri[:,2]];dot=np.sum(np.cross(v1-v0,v2-v0)*norm[tri].sum(1),1)
            if (dot<0).sum()>(dot>0).sum():tri=tri[:,[0,2,1]]
            attrs=dict(POSITION=w.acc(pos,'VEC3',5126,34962,True),NORMAL=w.acc(norm,'VEC3',5126,34962),TEXCOORD_0=w.acc(uv,'VEC2',5126,34962),JOINTS_0=w.acc(ji,'VEC4',5123,34962),WEIGHTS_0=w.acc(wt.astype(float)/255,'VEC4',5126,34962))
            prims.append(dict(attributes=attrs,indices=w.acc(tri.reshape(-1,1),'SCALAR',5125,34963),mode=4));verified.append(dict(mesh=mid,vertices=nv,palette=sh['palette']))
        mesh=len(d['meshes']);d['meshes'].append(dict(name=sh['name'],primitives=prims));d['scenes'][0]['nodes'].append(len(d['nodes']));d['nodes'].append(dict(name=sh['name']+'_Skinned',mesh=mesh,skin=skin))
    if clips:
        d['animations']=[]
        for clip in clips:
            st=clip['start'];en=st+clip['count']-1;channels=[];samplers=[]
            for i,cc in tracks.items():
                for axis,(f,v) in zip(k.PATHS,cc):
                    ff,vv=k.slice_track(f,v,st,en,axis=='rotation');ti=w.acc((ff/60).reshape(-1,1),'SCALAR',5126,bounds=True);vi=w.acc(vv,'VEC4' if axis=='rotation' else 'VEC3',5126);channels.append(dict(sampler=len(samplers),target=dict(node=i,path=axis)));samplers.append(dict(input=ti,output=vi,interpolation='LINEAR'))
            d['animations'].append(dict(name=clip['name'],channels=channels,samplers=samplers))
    d['extras']={'limitations':'Skinned facial subsets only, untextured. Frame-0 bind assumed; zero quaternion mapped to identity for GLB only; cor_size preview at 60 units/s is a size-domain track, not a verified timed animation.'}
    target=out/(name+'_SkinnedPreview.glb');k.safe_glb(target,d,w.b)
    rd,rb=k.read_glb(target)
    for mesh in rd['meshes']:
        for prim in mesh['primitives']:
            attrs=prim['attributes'];assert np.max(abs(k.read_acc(rd,rb,attrs['WEIGHTS_0']).sum(1)-1))<1e-6
    report=dict(name=name,sha256=k.sha(raw),nodes=nodes,clips=clips,max_frame=maxframe,shapes=shapes,mesh_directory=list(ids),verified_skin_meshes=verified,zero_quaternions=zero,limitations=d['extras']['limitations']);k.js(out/(name+'.json'),report)
    return dict(name=name,nodes=len(nodes),animated_nodes=len(tracks),keys=sum(len(f) for cc in tracks.values() for f,v in cc),shape_records=len(shapes),skinned_meshes=len(verified),skin_vertices=sum(x['vertices'] for x in verified),clips=[x['name'] for x in clips],zero_quaternion_records=len(zero))


def audio(src,out):
    rows=[]
    if src.suffix.lower()!='.cdata':return rows
    with src.open('rb') as f:
        off=16;total=src.stat().st_size
        while off<total:
            f.seek(off);tag,n=struct.unpack('<4sI',f.read(8));size=n+4;assert n>=4 and off+size<=total
            start=off;off+=size
            if tag!=b'SOUD':continue
            f.seek(start);b=f.read(size);assert b[:4]==b'SOUD'
            
            nl=k.u32(b,8);n=k.u32(b,20);nm=b[32:32+nl].split(b'\0')[0].decode('ascii');p=32+nl;assert p+n<=len(b)
            name=Path(nm).name;assert name and name not in ('.','..');k.safe_put(out/(name+'.soud'),b);k.safe_put(out/name,b[p:p+n]);rows.append(dict(name=nm,offset=start,bytes=n,magic=b[p:p+4].hex(),sha256=k.sha(b[p:p+n])))
    return rows


def main():
    ap=argparse.ArgumentParser(description="knack remaining research");ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'RemainingResearch');ap.add_argument('--runtime-zip',type=Path);args=ap.parse_args();out=args.out;data=k.load_itro(args.input);meshes,models=k.parse(data);report={'faces':[]};motion=[];layouts={}
    for name,s,e in models:
        stem=Path(name).stem
        if stem in ('face_cor_h','face_gls_a'):report['faces'].append(face(data[s:e],meshes,data,stem,out/'Faces'))
        if stem.startswith('shk_') and name.startswith(k.PART_PREFIX):
            ns=k.nodes_from_model(data[s:e]);rows={}
            for i,n in enumerate(ns):
                if k.PART_RE.fullmatch(n['name']):
                    assert n['name'] not in rows;rows[n['name']]=dict(joint=ns[n['parent']]['name'],**{a:n[a] for a in k.PATHS if a in n})
            if rows:layouts[stem]=rows
        if stem in k.MOTION_STEMS:
            d,_=k.inspect(data[s:e],stem+'.toro');entries=d['entries'];direct={r['name']:r for r in entries if r['field_36_u32']};zero=[]
            for r in entries:
                if r['field_36_u32']:continue
                nm=r['name'];q=r['record_offset'];raw=data[s+q:s+q+660];refs=[]
                for j in range(16):
                    field=raw[52+32*j:84+32*j];value=field.split(b'\0')[0].decode('ascii');assert not value or re.fullmatch(r'[A-Za-z0-9_]+',value)
                    if value:refs.append(dict(slot=j,name=value,resolves=value in {e['name'] for e in entries}))
                zero.append(dict(entry=r,blend_references=refs,raw_hex=raw.hex()))
            spans=collections.defaultdict(list)
            for nm,r in direct.items():spans[(r['field_32_u32'],r['field_36_u32'])].append(nm)
            motion.append(dict(name=stem,entries=len(entries),direct=len(direct),zero=len(zero),blend_definitions=sum(bool(x['blend_references']) for x in zero),blend_reference_count=sum(len(x['blend_references']) for x in zero),unresolved_blend_references=sorted({ref['name'] for x in zero for ref in x['blend_references'] if not ref['resolves']}),unique_spans=len(spans),shared_span_groups=[dict(start=s,count=c,names=ns) for (s,c),ns in spans.items() if len(ns)>1],zero_entries=zero,table_sha256=k.sha(data[s+d['entry_table_offset']:s+d['entry_table_offset']+660*len(entries)])))
    growth=[]
    families=collections.defaultdict(list)
    for nm in layouts:families[re.sub(r'_\d.*$','',nm)].append(nm)
    for fam,ns in sorted(families.items()):
        ns.sort(key=lambda n:tuple(map(int,re.findall(r'\d+',n.split(fam,1)[1]))))
        for a,b in zip(ns,ns[1:]):
            x,y=layouts[a],layouts[b];shared=set(x)&set(y);growth.append(dict(family=fam,source=a,target=b,shared=len(shared),same_parent=sum(x[n]['joint']==y[n]['joint'] for n in shared),changed_parent=sorted(n for n in shared if x[n]['joint']!=y[n]['joint']),added=sorted(set(y)-set(x)),removed=sorted(set(x)-set(y))))
    k.js(out/'GrowthLayoutCrosswalk.json',dict(layouts=layouts,candidate_pairs=growth,note='Names define identity, family and numeric sorting only nominate candidate transitions; no runtime attachment or visibility rule proven.'));report['growth_layouts']=len(layouts);report['growth_pairs']=len(growth)
    k.js(out/'AnimationSpanAudit.json',motion);report['motions']=[{k:v for k,v in r.items() if k not in ('zero_entries','shared_span_groups')} for r in motion]
    if args.runtime_zip:
        with zipfile.ZipFile(args.runtime_zip) as z:b=z.read('CUSA00068/data/scripts/playeraction.cbin')
        symbols=[]
        for m in re.finditer(rb'[A-Za-z_][A-Za-z0-9_]{3,100}\x00',b):
            nm=m.group()[:-1].decode();tags=[tag for tag,pat in {'growth':'chunk|parts|relic|vacuum','face':'face|eye|jaw','motion':'motion|frame|blend|state','physics':'collision|gravity|physics|hit|damage|ragdoll','audio':'sound|voice|stepping'}.items() if re.search(pat,nm,re.I)]
            if tags:symbols.append(dict(name=nm,offset=m.start(),tags=tags))
        k.js(out/'ActionSymbolIndex.json',dict(sha256=k.sha(b),symbols=symbols,note='String occurrences, not decoded bytecode or proven function boundaries.'));report['action_symbols']=len(symbols)
    report['audio']=audio(args.input,out/'Audio');k.js(out/'ResearchReport.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
