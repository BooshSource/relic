




import argparse, copy, json, re, collections, tempfile
from pathlib import Path
import numpy as np
import knack_non_special_parallel as k

FRAMES={'shk_cor_60_300':60,'shk_cor_300_1200':300,'shk_cor_1200_5000':1200,'shk_cor_5000':5001}
def sampled(n,f):
    r={a:n[a] for a in k.PATHS if a in n}
    for a,t in n.get('source_tracks',{}).items():
        v=np.array(t['values'],float)
        if a=='rotation':
            v[np.linalg.norm(v,axis=1)==0]=[0,0,0,1];v/=np.linalg.norm(v,axis=1)[:,None]
        else:v=v[:,:3]
        r[a]=k.sample_at(np.array(t['frames']),v,f,a=='rotation').tolist()
    return r

def worlds(d):
    w={}
    def visit(i,parent):
        k.need(i not in w,'Multiple parents or cyclic graph');n=d['nodes'][i];w[i]=parent@k.trs(n)
        for j in n.get('children',[]):visit(j,w[i])
    for i in d['scenes'][d.get('scene',0)]['nodes']:visit(i,np.eye(4))
    return w

def integrate(src,meta,face,facejson,dst):
    d,b=k.read_glb(src);fd,fb=k.read_glb(face);f=json.loads(facejson.read_text());r=json.loads(meta.read_text())
    k.need(r['sha256']==k.sha(src.read_bytes()),'Source hash mismatch (use original body GLB and matching rig.json)')
    layout=d['extras']['source_layout'];frame=FRAMES[layout];ns=f['nodes'];names={n['name']:i for i,n in enumerate(d['nodes'])};fn={n['name']:i for i,n in enumerate(ns)};bw=worlds(d)
    fw=[];base=[]
    for n in ns:
        p=n['parent'];fw.append((fw[p] if p>=0 else np.eye(4))@k.trs(sampled(n,frame)));base.append((base[p] if p>=0 else np.eye(4))@k.trs(n))
    root=fn['jnt_face'];A=bw[names['jnt_face']]@np.linalg.inv(fw[root]);k.need(np.max(abs(A[:3,:3]-np.eye(3)))<.001,'Unexpected face attachment orientation')
    old_animations=copy.deepcopy(d.get('animations',[]));old_binary=b;out=bytearray(b);scene=d['scenes'][d.get('scene',0)];mapped={root:names['jnt_face']};errors=[]
    def map_joint(i):
        if i in mapped:return mapped[i]
        n=ns[i];name=n['name'];p=map_joint(n['parent'])
        if name in names:
            j=names[name];pos=float(np.linalg.norm((A@fw[i])[:3,3]-bw[j][:3,3]));rot=float(np.linalg.norm((A@fw[i])[:3,:3]-bw[j][:3,:3]));k.need(pos<.025 and rot<.01,'Shared face joint mismatch: '+name);errors.append([name,pos,rot])
        else:
            j=len(d['nodes']);d['nodes'].append({'name':'face_detail_'+name,**sampled(n,frame)});d['nodes'][p].setdefault('children',[]).append(j)
        mapped[i]=j;return j
    def add_acc(a,kind,typ,bounds=False,target=None):
        a=np.ascontiguousarray(a,dtype=k.DT[typ]);k.need(np.isfinite(a).all() and len(a)>0,'Invalid appended accessor');out.extend(b'\0'*(-len(out)%4));v=dict(buffer=0,byteOffset=len(out),byteLength=a.nbytes);out.extend(a.tobytes());
        if target:v['target']=target
        i=len(d['bufferViews']);d['bufferViews'].append(v);ac=dict(bufferView=i,componentType=typ,type=kind,count=len(a))
        if bounds:ac.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        j=len(d['accessors']);d['accessors'].append(ac);return j
    
    relics={x['source_node']:x for x in r['relics']};replaced=[];skipped=[];removals=collections.defaultdict(list);new_meshes=[];checks=[]
    
    out.extend(b'\0'*(-len(out)%4));baseoff=len(out);out.extend(fb);vo=len(d['bufferViews']);ao=len(d['accessors'])
    for v in fd['bufferViews']:
        x=copy.deepcopy(v);x['byteOffset']=baseoff+v.get('byteOffset',0);d['bufferViews'].append(x)
    for a in fd['accessors']:
        x=copy.deepcopy(a);x['bufferView']+=vo;d['accessors'].append(x)
    io=len(d.setdefault('images',[]));to=len(d.setdefault('textures',[]));so=len(d.setdefault('samplers',[]));mo=len(d.setdefault('materials',[]))
    for x in fd.get('images',[]):x=copy.deepcopy(x);x['bufferView']+=vo;d['images'].append(x)
    d['samplers'].extend(copy.deepcopy(fd.get('samplers',[])))
    for x in fd.get('textures',[]):
        x=copy.deepcopy(x);x['source']+=io
        if 'sampler' in x:x['sampler']+=so
        d['textures'].append(x)
    for x in fd.get('materials',[]):
        x=copy.deepcopy(x)
        for block in [x,x.get('pbrMetallicRoughness',{})]:
            for key,v in block.items():
                if key.endswith('Texture') and isinstance(v,dict):v['index']+=to
        d['materials'].append(x)
    for n in fd['nodes']:
        if 'mesh' not in n:continue
        m=fd['meshes'][n['mesh']];name=m['name'].removesuffix('_bindmodelshape');rec=relics.get(name)
        if rec is None:skipped.append(name);continue
        skin=fd['skins'][n['skin']];jointsrc=skin['joints'];js=[map_joint(i) for i in jointsrc];ib=k.read_acc(fd,fb,skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);k.need(np.max(abs(np.stack([base[i] for i in jointsrc])@ib-np.eye(4)))<.002,'Face inverse bind mismatch')
        newib=ib@np.linalg.inv(A);si=len(d['skins']);d['skins'].append(dict(name='Original face '+name,joints=js,inverseBindMatrices=add_acc(newib.transpose(0,2,1).reshape(-1,16),'MAT4',5126)))
        prs=[];posed=[];ww=worlds(d);mat=np.stack([ww[j] for j in js])@newib
        for pr in m['primitives']:
            q=copy.deepcopy(pr);a=pr['attributes'];pos=k.read_acc(fd,fb,a['POSITION']);norm=k.read_acc(fd,fb,a['NORMAL']);M=A@base[fn[m['name']]];P=pos@M[:3,:3].T+M[:3,3];N=k.normalize(norm@np.linalg.inv(M[:3,:3]));J=k.read_acc(fd,fb,a['JOINTS_0']).astype(int);W=k.read_acc(fd,fb,a['WEIGHTS_0']);k.need(J.max()<len(js) and np.max(abs(W.sum(1)-1))<1e-6,'Invalid facial weights');ph=np.c_[P,np.ones(len(P))];deformed=np.sum(np.einsum('nvij,nj->nvi',mat[J],ph)*W[:,:,None],axis=1)[:,:3];k.need(np.isfinite(deformed).all(),'Nonfinite posed face');posed.append(deformed)
            q['attributes']={key:val+ao for key,val in a.items()};q['attributes']['POSITION']=add_acc(P,'VEC3',5126,True,34962);q['attributes']['NORMAL']=add_acc(N,'VEC3',5126,target=34962);q['indices']+=ao;q['material']+=mo;prs.append(q)
        orig=d['meshes'][0]['primitives'][rec['primitive']];pos=k.read_acc(d,b,orig['attributes']['POSITION']);lo=rec['vertex_start'];hi=lo+rec['vertex_count'];old=pos[lo:hi];new=np.concatenate(posed);extent=float(np.linalg.norm(np.ptp(old,axis=0)));shift=float(np.linalg.norm((new.min(0)+new.max(0)-old.min(0)-old.max(0))/2));ratio=float(np.linalg.norm(np.ptp(new,axis=0))/max(extent,1e-9));checks.append(dict(name=name,center_distance=shift,old_extent=extent,extent_ratio=ratio))
        
        k.need(shift<max(extent*.15,.03) and .9<ratio<1.1,'Facial geometry differs too far: '+str(checks[-1]));removals[rec['primitive']].append((lo,hi));replaced.append(name);mi=len(d['meshes']);d['meshes'].append(dict(name=m['name'],primitives=prs));scene['nodes'].append(len(d['nodes']));d['nodes'].append(dict(name='FaceMesh_'+name,mesh=mi,skin=si))
    body=[];removed=0
    for i,pr in enumerate(d['meshes'][0]['primitives']):
        if i not in removals:body.append(pr);continue
        ix=k.read_acc(d,b,pr['indices']).reshape(-1,3);kill=np.zeros(len(ix),bool)
        for lo,hi in removals[i]:
            mask=(ix>=lo)&(ix<hi);k.need(np.all(mask.any(1)==mask.all(1)),'Relic triangles cross vertex ranges');k.need(mask.all(1).any(),'No triangles for replaced relic');kill|=mask.all(1)
        removed+=int(kill.sum());keep=ix[~kill]
        if len(keep):pr['indices']=add_acc(keep.reshape(-1,1),'SCALAR',5125,target=34963);body.append(pr)
    d['meshes'][0]['primitives']=body;k.need(d.get('animations',[])==old_animations and out[:len(old_binary)]==old_binary,'Body animation data altered');d['extras']['face_integration']={'source':face.name,'size_frame':frame,'replaced':replaced,'skipped_absent':skipped,'limitations':'Preview: facial detail joints sampled at native size; shared face joints follow original body animation. Independent facial expressions, material shader and visibility not reconstructed.'}
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.face-check-',dir=dst.parent) as td:
        trial=Path(td)/dst.name;k.safe_glb(trial,d,out);rd,rb=k.read_glb(trial);k.need(rd['animations']==old_animations and rb[:len(b)]==b,'Written animation data differs');worlds(rd)
        for n in rd['nodes']:
            if 'skin' not in n:continue
            s=rd['skins'][n['skin']];k.need(len(k.read_acc(rd,rb,s['inverseBindMatrices']))==len(s['joints']),'Skin count mismatch')
            for pr in rd['meshes'][n['mesh']]['primitives']:
                a=pr['attributes'];J=k.read_acc(rd,rb,a['JOINTS_0']);W=k.read_acc(rd,rb,a['WEIGHTS_0']);I=k.read_acc(rd,rb,pr['indices']);k.need(J.max()<len(s['joints']) and np.max(abs(W.sum(1)-1))<1e-6 and I.max()<len(J),'Invalid written face mesh')
        k.safe_put(dst,trial.read_bytes())
    return dict(file=dst.name,frame=frame,original_clips=len(old_animations),replaced=replaced,skipped_absent=skipped,removed_triangles=removed,shared_joint_errors=errors,geometry_checks=checks,sha256=k.sha(dst.read_bytes()))

def main():
    ap=argparse.ArgumentParser(description="knack face integrate");ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--body',type=Path);ap.add_argument('--face-dir',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args();root=a.root;faces=a.face_dir or root/'RemainingResearch/Faces';out=a.out or root/'Assembled/Original/FaceIntegrated';out.mkdir(parents=True,exist_ok=True);paths=[a.body] if a.body else sorted((root/'Assembled/Original').glob('*_Animated*.glb'));results=[]
    for p in paths:
        if not p.with_suffix('.rig.json').exists():continue
        print('Integrating',p.name,flush=True);results.append(integrate(p,p.with_suffix('.rig.json'),faces/'face_cor_h_TexturedPreview.glb',faces/'face_cor_h.json',out/(p.stem+'_FaceIntegrated.glb')))
    k.need(bool(results),'No eligible Original body GLBs');k.js(out/'face_integration_report.json',results);print('Finished',len(results),'models')
if __name__=='__main__':main()
