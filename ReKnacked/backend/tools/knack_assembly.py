

import argparse, json, math, re, struct, zipfile
from pathlib import Path
import knack_export_custom as geo

LAYOUTS={0:'60_300',1:'300_1200',2:'1200_5000',3:'5000'}

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2),encoding='utf-8')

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

def glb_doc(name,attrs):
    b=geo.glb(name,attrs); n=struct.unpack_from('<I',b,12)[0]; d=json.loads(b[20:20+n]);return d,b[28+n:]

def serialize(doc,blob):
    doc['buffers']=[{'byteLength':len(blob)}]; js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4); blob+=b'\0'*(-len(blob)%4)
    return struct.pack('<4sII',b'glTF',2,28+len(js)+len(blob))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(blob),b'BIN\0')+blob

def assemble(data,out,raw=False):
    meshes,models=geo.parse(data); layouts={}; variants={v:{} for v in geo.VARIANTS}; allrefs=set()
    if raw:
        d=out/'RawModelRecords';d.mkdir(parents=True,exist_ok=True)
        for i,(name,start,end) in enumerate(models):
            if name.startswith('models/character/player/'):
                (d/f'{i:04d}_{Path(name).stem}.toro_record').write_bytes(data[start:end])
    for i,name in LAYOUTS.items():
        path,s,e=models[i]; ns=nodes_from_model(data[s:e]); parts={}
        for idx,n in enumerate(ns):
            m=re.fullmatch(r'cor_([a-z0-9]+)_([0-9]{4})',n['name'])
            if m:parts[idx]=(m.group(1),int(m.group(2)))
        expected=[300,1200,5000,5000][i]
        if sorted(v[1] for v in parts.values())!=list(range(expected)):raise ValueError('Unexpected instance IDs')
        layouts[name]=(ns,parts)
        write_json(out/'Layouts'/(name+'.json'),{'asset':path,'nodes':ns,'relic_instances':parts,'note':'Mode 2 TRS decoded; mode 0 identity; mode 1 raw only. Runtime interpolation/visibility not decoded.'})
    for i,(name,s,e) in enumerate(models):
        p=name.split('/')
        if len(p)!=7 or p[3]!='custom' or p[4] not in variants or p[5]!='parts':continue
        a=data[s:e]; m=a.find(b'castshadow_mate'); index=struct.unpack_from('<I',a,m-12)[0]; stem=Path(name).stem; key=stem.split('_',1)[1]
        refs=sorted(set(x.decode() for x in re.findall(rb'(?:cchk|btex|etx)_[A-Za-z0-9_]+',a)));allrefs.update(refs)
        variants[p[4]][key]=(geo.mesh_data(data,meshes[index]),stem,refs)
    result=[]; material_manifest={}
    for code,parts in variants.items():
        assert len(parts)==31
        name=geo.VARIANTS[code]; folder=out/'Assembled'/name;folder.mkdir(parents=True,exist_ok=True)
        docbase=dict(asset={'version':'2.0','generator':'Knack shared-layout reconstruction'},scene=0,meshes=[],accessors=[],bufferViews=[],materials=[])
        blob=bytearray(); meshmap={}; material_manifest[name]={}
        for key,(attrs,stem,refs) in parts.items():
            d,b=glb_doc(stem,attrs); va=len(docbase['bufferViews']); aa=len(docbase['accessors']); offset=len(blob); blob.extend(b)
            for v in d['bufferViews']:v['byteOffset']=v.get('byteOffset',0)+offset;docbase['bufferViews'].append(v)
            for v in d['accessors']:v['bufferView']+=va;docbase['accessors'].append(v)
            primitive=d['meshes'][0]['primitives'][0];primitive['attributes']={k:v+aa for k,v in primitive['attributes'].items()};primitive['indices']+=aa
            
            primitive['material']=len(docbase['materials']);docbase['materials'].append({'name':stem+'_untextured','extras':{'original_texture_references':refs}})
            meshmap[key]=len(docbase['meshes']);docbase['meshes'].append(d['meshes'][0]);material_manifest[name][stem]=refs
        for label,(ns,instances) in layouts.items():
            needed=set(instances)
            for i in list(needed):
                p=ns[i]['parent']
                while p>=0:needed.add(p);p=ns[p]['parent']
            remap={i:j for j,i in enumerate(sorted(needed))}; nodes=[]; roots=[]
            for i,j in remap.items():
                n=ns[i];node={'name':n['name'].replace('cor_',code+'_',1) if i in instances else n['name']}
                if n['mode']==2:node.update({k:n[k] for k in ('translation','rotation','scale')})
                elif n['mode']!=0:raise ValueError('Unknown transform on active ancestor')
                if i in instances:node['mesh']=meshmap[instances[i][0]];node['extras']={'relic_id':instances[i][1]}
                nodes.append(node)
                if n['parent']<0:roots.append(j)
                else:nodes[remap[n['parent']]].setdefault('children',[]).append(j)
            doc=dict(docbase,nodes=nodes,scenes=[{'nodes':roots}],extras={'layout':label,'status':'provisional shared-layout static reconstruction; no runtime visibility, animation or textures'})
            p=folder/(name+'_'+label+'.glb');p.write_bytes(serialize(doc,bytearray(blob)))
            result.append({'file':p.relative_to(out).as_posix(),'instances':len(instances),'nodes':len(nodes)})
    write_json(out/'material_references.json',material_manifest);write_json(out/'assembly_manifest.json',{'models':result,'referenced_textures':sorted(allrefs)})
    print(f'Exported {len(result)} shared-layout GLBs to {out}');return allrefs

def extract_textures(src,out,refs):
    texdir=out/'RawTextures';texdir.mkdir(parents=True,exist_ok=True); rows=[]; pos=16; total=src.stat().st_size
    with src.open('rb') as f:
        while pos+8<=total:
            f.seek(pos); tag,size=struct.unpack('<4sI',f.read(8));end=pos+size+4
            if size<4 or end>total or not re.fullmatch(rb'[A-Z0-9_]{4}',tag):raise ValueError(f'Invalid chunk at {pos:#x}')
            if tag==b'FILE':
                fields=struct.unpack('<6I',f.read(24)); nlen,extra,plen,padded=fields[:4]
                if nlen<=min(8192,end-f.tell()):
                    name=f.read(nlen).split(b'\0',1)[0].decode('ascii','replace'); start=f.tell()+extra
                    if start+plen<=end and plen<=padded:
                        f.seek(start); d=out/'RawMetadata';d.mkdir(exist_ok=True)
                        leaf=Path(name).name
                        if not re.fullmatch(r'[A-Za-z0-9_~.-]+',leaf) or leaf in ('.','..') or leaf.endswith('.'):
                            raise ValueError('Unsafe metadata filename')
                        (d/f'{pos:08x}_{leaf}').write_bytes(f.read(plen))
            if tag==b'TEXI':
                f.seek(pos);raw=f.read(size+4);glen,nlen=struct.unpack_from('<II',raw,8); start=16+glen; p=start+nlen
                if p+28>len(raw):raise ValueError('Short TEXI header')
                name=raw[start:p].split(b'\0',1)[0].decode('ascii','replace'); fields=struct.unpack_from('<7I',raw,p)
                safe=re.sub(r'[^A-Za-z0-9_.-]','_',name); file=f'{pos:08x}_{safe}.texi';(texdir/file).write_bytes(raw)
                rows.append({'name':name,'file':file,'offset':pos,'size':len(raw),'fields':fields,'referenced_by_custom_model':name in refs})
            pos=end
    if pos!=total:raise ValueError('Trailing archive bytes')
    found={r['name'] for r in rows};write_json(out/'texture_manifest.json',{'textures':rows,'unresolved_references':sorted(refs-found)})
    
    with zipfile.ZipFile(out/'custom_texture_research.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for r in rows:
            if r['referenced_by_custom_model']:z.write(texdir/r['file'],'RawTextures/'+r['file'])
        for n in ('texture_manifest.json','material_references.json'):z.write(out/n,n)
    print(f'Extracted {len(rows)} raw TEXI chunks; {sum(r["referenced_by_custom_model"] for r in rows)} referenced chunks in research ZIP; unresolved names {len(refs-found)}')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description="knack assembly");ap.add_argument('input',nargs='?',type=Path,default=Path('CUSA00068/data/cdata/player.cdata'));ap.add_argument('--out',type=Path,default=Path('AssetResearch/FullCustomKnack'));a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);refs=assemble(geo.load(a.input),a.out,raw=a.input.suffix.lower()=='.cdata')
    if a.input.suffix.lower()=='.cdata':extract_textures(a.input,a.out,refs)
