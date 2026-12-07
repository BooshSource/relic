
import struct
import sys
from pathlib import Path

def resource(kind, name, data, lang=0x409):
    header=struct.pack('<IIHHHHIHHII',len(data),32,0xffff,kind,0xffff,name,0,0x1030,lang,0,0)
    return header+data+b'\0'*((-len(data))%4)

def build(source, dest):
    ico=Path(source).read_bytes()
    reserved,kind,count=struct.unpack_from('<HHH',ico)
    assert (reserved,kind)==(0,1)
    result=struct.pack('<IIHHHHIHHII',0,32,0xffff,0,0xffff,0,0,0,0,0,0)
    group=ico[:6]
    for i in range(count):
        entry=ico[6+16*i:22+16*i]
        size,offset=struct.unpack_from('<II',entry,8)
        data=ico[offset:offset+size];assert len(data)==size
        result+=resource(3,i+1,data)
        group+=entry[:12]+struct.pack('<H',i+1)
    result+=resource(14,1,group)
    Path(dest).write_bytes(result)
if __name__=='__main__':build(*sys.argv[1:])
