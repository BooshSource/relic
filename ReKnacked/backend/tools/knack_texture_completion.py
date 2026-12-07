



import argparse, hashlib, io, json, math, struct, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
F={0x01000008:(71,1,8,False,'BC1'),0x01080000:(98,7,16,False,'BC7'),0x00080000:(98,7,16,False,'BC7'),0x01040001:(83,5,16,False,'BC5_UNORM'),0x01020000:(95,6,16,False,'BC6H_UF16'),0x41020000:(95,6,16,True,'BC6H_UF16'),0x41010000:(2,None,16,True,'RGBA32_FLOAT')}
NEW={0x00080000,0x01040001,0x01020000,0x41020000}

def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=b: raise FileExistsError(str(p))
        return
    tmp=p.with_name(p.name+'.partial');tmp.write_bytes(b);tmp.rename(p)
def js(p,d):put(p,(json.dumps(d,indent=2,allow_nan=False)+'\n').encode())
def png(im):
    b=io.BytesIO();im.save(b,format='PNG');return b.getvalue()
def dds(w,h,m,dxgi,block,cube):
    linear=dxgi!=2;size=((w+3)//4)*((h+3)//4)*block if linear else w*16
    fields=[124,0x1007|(0x80000 if linear else 8)|(0x20000 if m>1 else 0),h,w,size,0,m]+[0]*11+[32,4,int.from_bytes(b'DX10','little'),0,0,0,0,0]+[0x1000|(0x8 if m>1 or cube else 0)|(0x400000 if m>1 else 0),0xfe00 if cube else 0,0,0,0]
    return b'DDS '+struct.pack('<31I',*fields)+struct.pack('<5I',dxgi,3,4 if cube else 0,1,0)
def decode(z,out):
    rows=[]; manifest=json.loads(z.read('manifest.json'))
    for entry in manifest['textures']:
        raw=z.read(entry['path']);assert hashlib.sha256(raw).hexdigest()==entry['sha256']
        tag,n,gn,nn=struct.unpack_from('<4sIII',raw);p=16+gn+nn;name=raw[16+gn:p].split(b'\0')[0].decode();_,w,h,dep,fmt,bpp,sz=struct.unpack_from('<7I',raw,p)
        assert tag==b'TEXI' and n+4==len(raw) and dep==1 and name==entry['name'] and name==Path(name).name
        dx,bc,block,cube,label=F[fmt];payload=raw[-sz:];sizes=[max(1,w>>i)*max(1,h>>i)*16 if bc is None else ((max(1,w>>i)+3)//4)*((max(1,h>>i)+3)//4)*block for i in range(max(w,h).bit_length())];choices=[i for i in range(1,len(sizes)+1) if sum(sizes[:i])*(6 if cube else 1)==sz];assert len(choices)==1,(name,sz);m=choices[0]
        put(out/(name+'.texi'),raw);dd=dds(w,h,m,dx,block,cube)+payload;put(out/(name+'.dds'),dd);assert dd[148:]==payload
        row=dict(name=name,format_id=hex(fmt),format=label,width=w,height=h,mips=m,cube=cube,source_sha256=entry['sha256'],payload_sha256=hashlib.sha256(payload).hexdigest(),confidence='inferred from coherent decode and exact payload length' if fmt in NEW else 'previously identified format',preview=None)
        for face in range(6 if cube else 1):
            blockdata=payload[face*sum(sizes[:m]):face*sum(sizes[:m])+sizes[0]]
            if bc is None:
                a=np.frombuffer(blockdata,'<f4').reshape(h,w,4);assert np.isfinite(a).all();rgb=np.maximum(a[:,:,:3],0);im=Image.fromarray(np.uint8(np.clip((rgb/(1+rgb))**(1/2.2)*255,0,255)))
            else:
                im=Image.frombytes('RGB' if bc in (5,6) else 'RGBA',(w,h),blockdata,'bcn',bc)
                if bc==5:
                    a=np.asarray(im).astype(float)/255;x=a[:,:,0]*2-1;y=a[:,:,1]*2-1;zz=np.sqrt(np.maximum(0,1-x*x-y*y));a[:,:,2]=(zz+1)/2;im=Image.fromarray(np.uint8(np.clip(a*255+.5,0,255)))
            suffix=f'_face{face}_preview.png' if cube else '_preview.png';put(out/(name+suffix),png(im));
            if not cube:row['preview']=name+suffix
        rows.append(row)
    js(out/'texture_completion_manifest.json',rows);return rows

def read_glb(p):
    raw=p.read_bytes();magic,v,total,n,tag=struct.unpack_from('<4sIII4s',raw);assert (magic,v,total,tag)==(b'glTF',2,len(raw),b'JSON');d=json.loads(raw[20:20+n]);l,t=struct.unpack_from('<I4s',raw,20+n);assert t==b'BIN\0' and 28+n+l==len(raw);return d,bytearray(raw[28+n:])
def patch(src,dest,tex,face=None):
    d,b=read_glb(src);old=bytes(b);cache={};changed=0
    def embed(name):
        if name in cache:return {'index':cache[name]}
        data=(tex/(name+'_preview.png')).read_bytes();im=Image.open(io.BytesIO(data));im.verify();b.extend(b'\0'*(-len(b)%4));o=len(b);b.extend(data);vi=len(d['bufferViews']);d['bufferViews'].append(dict(buffer=0,byteOffset=o,byteLength=len(data)));images=d.setdefault('images',[]);i=len(images);images.append(dict(name=name,bufferView=vi,mimeType='image/png'));textures=d.setdefault('textures',[]);cache[name]=len(textures);textures.append(dict(source=i));return {'index':cache[name]}
    if face:
        m=dict(name='Facial preview (not original shader)',pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=.45),extras=dict(material_status='Shared atlas preview, per-primitive original material and runtime visibility not verified'))
        prefix='cchk_cor_prats_h_ta_00_' if face=='cor' else 'cchk_gls_prats_ta_00_';m['normalTexture']=embed(prefix+'n')
        if face=='cor':m['pbrMetallicRoughness']['baseColorTexture']=embed(prefix+'c')
        else:m['pbrMetallicRoughness']['baseColorFactor']=[.75,.86,.95,1];m['extras']['original_HDR_cubemap']=prefix+'hdr';m['extras']['note']='Opaque preview only; original glass reflection/refraction not implemented.'
        d['materials']=[m]
        for mesh in d['meshes']:
            for p in mesh['primitives']:p['material']=0
        changed=1
    else:
        for m in d.get('materials',[]):
            refs=m.get('extras',{}).get('original_texture_references',[])
            if 'cchk_c2p_parts_ta_00_n' in refs and 'normalTexture' not in m:m['normalTexture']=embed('cchk_c2p_parts_ta_00_n');changed+=1
            if 'cchk_ice_prats_ta_00_e' in refs and 'emissiveTexture' not in m:m['emissiveTexture']=embed('cchk_ice_prats_ta_00_e');m['emissiveFactor']=[1,1,1];m.setdefault('extras',{})['emissive_preview']='BC6H converted to clipped 8-bit RGB; original HDR DDS retained separately';changed+=1
    if not changed:return 0
    assert b[:len(old)]==old;d['buffers']=[{'byteLength':len(b)}];j=json.dumps(d,separators=(',',':'),allow_nan=False).encode();j+=b' '*(-len(j)%4);b.extend(b'\0'*(-len(b)%4));assert 28+len(j)+len(b)<2**32
    put(dest,struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(b),b'BIN\0')+b);dd,bb=read_glb(dest);assert bb[:len(old)]==old;return changed

def main():
    a=argparse.ArgumentParser(description="knack texture completion");a.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);a.add_argument('--input',type=Path);a.add_argument('--patch-models',action='store_true');o=a.parse_args();root=o.root;tex=root/'Textures'/'Completed';source=o.input or root/'face_texture_inputs.zip'
    if source.is_file():
        with zipfile.ZipFile(source) as z:rows=decode(z,tex)
    else:rows=json.loads((tex/'texture_completion_manifest.json').read_text())
    report=[]
    for stem,code in [('face_cor_h','cor'),('face_gls_a','gls')]:
        p=root/'RemainingResearch'/'Faces'/(stem+'_SkinnedPreview.glb')
        if p.exists():
            q=p.with_name(stem+'_TexturedPreview.glb');report.append(dict(file=str(q.relative_to(root)),changes=patch(p,q,tex,code)))
    if o.patch_models:
        for folder in ('Assembled','Parts'):
            for p in sorted((root/folder).rglob('*.glb')):
                if p.stem.endswith('_TextureFix') or not any(x in p.parts for x in ('Robo','Ice')):continue
                q=p.with_name(p.stem+'_TextureFix.glb');n=patch(p,q,tex)
                if n:report.append(dict(file=str(q.relative_to(root)),changes=n))
    print(json.dumps(dict(textures=len(rows),patched=report),indent=2))
if __name__=='__main__':main()
