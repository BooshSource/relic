



import argparse, io, json, math, re, struct, zipfile
from pathlib import Path
from PIL import Image
CODES={'dim':'Diamond','rby':'Vampire','eme':'Massive','drk':'Dark','lht':'Brittle','sun':'Sunstone'}
FORMATS={0x01000008:(71,1,8,'BC1'),0x01000020:(77,3,16,'BC3'),0x01080000:(98,7,16,'BC7'),0x41010000:(2,None,16,'RGBA32_FLOAT_CUBE')}

def dds_header(w,h,mips,dxgi,block,cube=False):
    flags=0x1007|0x20000|(0x8 if cube else 0x80000)
    pitch=w*16 if cube else max(1,(w+3)//4)*max(1,(h+3)//4)*block
    caps=0x1000|0x8|0x400000
    hdr=[124,flags,h,w,pitch,0,mips]+[0]*11+[32,4,int.from_bytes(b'DX10','little'),0,0,0,0,0]+[caps,0xfe00 if cube else 0,0,0,0]
    return b'DDS '+struct.pack('<31I',*hdr)+struct.pack('<5I',dxgi,3,4 if cube else 0,1,0)

def decode(raw,out):
    tag,size,gn,nn=struct.unpack_from('<4sIII',raw)
    assert tag==b'TEXI' and size+4==len(raw)
    p=16+gn+nn; name=raw[16+gn:p].split(b'\0')[0].decode('ascii')
    _,w,h,depth,fmt,bpp,n=struct.unpack_from('<7I',raw,p)
    if fmt not in FORMATS: raise ValueError(f'{name}: unknown format {fmt:#x}')
    dxgi,bc,block,label=FORMATS[fmt]; payload=raw[-n:]; cube=bc is None
    if not re.fullmatch(r'cchk_(dim|rby|eme|drk|lht|sun)_prats_ta_00_[a-z]+',name):raise ValueError(name)
    variant=CODES[name.split('_')[1]]; folder=out/'Textures'/variant; folder.mkdir(parents=True,exist_ok=True)
    mips=max(w,h).bit_length(); sizes=[(max(1,w>>i)*max(1,h>>i)*16 if cube else max(1,(max(1,w>>i)+3)//4)*max(1,(max(1,h>>i)+3)//4)*block) for i in range(mips)]
    assert sum(sizes)*(6 if cube else 1)==n,(name,n,sizes)
    
    (folder/(name+'.dds')).write_bytes(dds_header(w,h,mips,dxgi,block,cube)+payload)
    row={'name':name,'variant':variant,'format':label,'header_format':hex(fmt),'width':w,'height':h,'mips':mips,'payload_offset':len(raw)-n,'payload_bytes':n,'dds':str((folder/(name+'.dds')).relative_to(out))}
    if cube:
        preview=Image.new('RGB',(w*3,h*2)); peak=0.0
        for f in range(6):
            start=f*sum(sizes); pixels=list(struct.iter_unpack('<4f',payload[start:start+sizes[0]])); peak=max(peak,max(max(px[:3]) for px in pixels));
            if not all(math.isfinite(c) for px in pixels for c in px):raise ValueError('Nonfinite HDR data')
            rgb=[tuple(round(255*(max(0,c)/(1+max(0,c)))**(1/2.2)) for c in px[:3]) for px in pixels]
            im=Image.new('RGB',(w,h));im.putdata(rgb);im.save(folder/f'{name}_face{f}_preview.png');preview.paste(im,((f%3)*w,(f//3)*h))
        preview.save(folder/(name+'_faces_preview.png'));row.update(peak_top_mip=peak,face_order='source order, axis labels unverified',preview='Reinhard tone mapped, not original HDR')
    else:
        im=Image.frombytes('RGBA',(w,h),payload[:sizes[0]],'bcn',bc); im.save(folder/(name+'.png'));im.getchannel('A').save(folder/(name+'_alpha.png'))
        
        im.convert('RGB').save(folder/(name+'_rgb.png'));row['png']=str((folder/(name+'.png')).relative_to(out))
    return row

def texture_glb(src,dest,variant,refs,texout):
    b=src.read_bytes();magic,ver,total,l,tag=struct.unpack_from('<4sIII4s',b);assert magic==b'glTF' and ver==2 and total==len(b) and tag==b'JSON'; doc=json.loads(b[20:20+l]);bl,bt=struct.unpack_from('<I4s',b,20+l);assert bt==b'BIN\0';blob=bytearray(b[28+l:28+l+bl]); assert len(blob)==bl
    doc.setdefault('materials',[]);doc.setdefault('images',[]);doc.setdefault('textures',[]);doc['samplers']=[{'wrapS':10497,'wrapT':10497,'magFilter':9729,'minFilter':9987}]; cached={}
    def embed(n,normal=False):
        if n not in cached:
            p=texout/'Textures'/variant/(n+'_rgb.png');data=p.read_bytes();blob.extend(b'\0'*(-len(blob)%4));offset=len(blob);blob.extend(data)
            vi=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(data)}); ii=len(doc['images']);doc['images'].append({'name':n,'bufferView':vi,'mimeType':'image/png'}); ti=len(doc['textures']);doc['textures'].append({'source':ii,'sampler':0});cached[n]=ti
        return {'index':cached[n]}
    mats={}
    for mesh in doc['meshes']:
        name=mesh['name']; r=refs.get(name,[]); key=tuple(r)
        if key not in mats:
            names={n.rsplit('_',1)[-1]:n for n in r}; pbr={'metallicFactor':0.0,'roughnessFactor':0.4}; m={'name':variant+'_preview','pbrMetallicRoughness':pbr,'extras':{'original_texture_references':r,'note':'Approximate preview; game shader, HDR cubemap, SA/RA channel semantics not reproduced.'}}
            
            base=names.get('c') or names.get('sa');
            if base:pbr['baseColorTexture']=embed(base);m['extras']['preview_color_source']=base
            if 'n' in names:m['normalTexture']=embed(names['n']);m['extras']['normal_orientation']='source convention, tangent handedness not independently verified'
            if not r:m['name']='Unassigned_original_reference'
            mats[key]=len(doc['materials']);doc['materials'].append(m)
        for prim in mesh['primitives']:prim['material']=mats[key]
    
    used=sorted(set(mats.values())); remap={old:i for i,old in enumerate(used)};doc['materials']=[doc['materials'][i] for i in used]
    for mesh in doc['meshes']:
        for p in mesh['primitives']:p['material']=remap[p['material']]
    doc.setdefault('extras',{})['material_status']='Textured static preview; original shader and cubemap not implemented.'
    doc['buffers']=[{'byteLength':len(blob)}];js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);blob.extend(b'\0'*(-len(blob)%4));dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(blob))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(blob),b'BIN\0')+blob)

def main():
    ap=argparse.ArgumentParser(description="knack texture materials");ap.add_argument('--source',type=Path,default=Path('AssetResearch/FullCustomKnack/custom_texture_research.zip'));ap.add_argument('--assembled',type=Path,default=Path('AssetResearch/FullCustomKnack/Assembled'));ap.add_argument('--parts',type=Path,default=Path('AssetResearch/CustomKnackMeshes'));ap.add_argument('--out',type=Path,default=Path('AssetResearch/KnackTextured'));a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.source) as z:
        refs=json.loads(z.read('material_references.json')); rows=[decode(z.read(n),a.out) for n in z.namelist() if n.endswith('.texi')];(a.out/'material_references.json').write_text(json.dumps(refs,indent=2))
    names={r['name'] for r in rows};missing=sorted({x for v in refs.values() for r in v.values() for x in r}-names);assert not missing,missing
    counts={}
    for root,kind in [(a.assembled,'Assembled'),(a.parts,'Parts')]:
        counts[kind]=0
        for p in sorted(root.glob('*/*.glb')):
            variant=p.parent.name
            if variant not in refs:continue
            texture_glb(p,a.out/kind/variant/p.name,variant,refs[variant],a.out);counts[kind]+=1
    (a.out/'texture_manifest.json').write_text(json.dumps({'textures':rows,'missing_references':missing,'textured_glbs':counts,'material_policy':'Use _c RGB or _sa RGB fallback, _n normal map; retain original packed maps separately. No exact game shading claim.'},indent=2));print(f'Decoded {len(rows)} textures; textured GLBs: {counts}; output {a.out}')
if __name__=='__main__':main()
