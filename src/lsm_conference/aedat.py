"""Raw IBM Gesture polarity packets, implemented from the vendor AEDAT 3.1 specification.

https://docs.inivation.com/software/software-advanced-usage/file-formats/aedat-3.1.html
"""
from pathlib import Path
import struct
import numpy as np

DTYPE=np.dtype([('x',np.int16),('y',np.int16),('t',np.int64),('p',bool)])


def read_ibm_aedat(path:Path,source_id:int=0)->np.ndarray:
    arrays=[];path=Path(path);size=path.stat().st_size
    with path.open('rb') as f:
        if f.readline().strip()!=b'#!AER-DAT3.1':raise ValueError('raw IBM reader requires AEDAT 3.1')
        while True:
            line=f.readline()
            if not line or not line.startswith(b'#'):raise ValueError('missing AEDAT header terminator')
            if line.startswith(b'#Format:') and line.split(b':',1)[1].strip()!=b'RAW':
                raise ValueError('unsupported AEDAT packet encoding')
            if line.strip()==b'#!END-HEADER':break
        while f.tell()<size:
            header=f.read(28)
            if len(header)!=28:raise ValueError('truncated packet header')
            kind,source,event_size,offset,overflow,capacity,number,valid=struct.unpack('<hhiiiiii',header)
            if min(source,event_size,offset,overflow,capacity,number,valid)<0 or valid>number or capacity!=number:
                raise ValueError('invalid AEDAT file packet counts')
            if capacity*event_size>size-f.tell():raise ValueError('truncated event packet')
            payload=f.read(capacity*event_size)
            if source!=source_id or kind not in (0,1):continue
            if event_size!=8 or offset!=4:raise ValueError('unsupported polarity/special event layout')
            words=np.frombuffer(payload,dtype='<u4').reshape(-1,2);addresses=words[:,0]
            keep=(addresses&1)!=0
            if int(keep.sum())!=valid:raise ValueError('event validity count mismatch')
            if kind==0:
                if np.any(keep&(((addresses>>1)&127)==1)):raise ValueError('timestamp reset requires segmented recording policy')
                continue
            addresses=addresses[keep];timestamps=words[keep,1].astype(np.int64)
            if np.any(timestamps>=2**31):raise ValueError('invalid signed event timestamp')
            result=np.empty(len(addresses),dtype=DTYPE)
            result['x']=(addresses>>17)&32767;result['y']=(addresses>>2)&32767
            result['p']=((addresses>>1)&1).astype(bool);result['t']=(np.int64(overflow)<<31)|timestamps
            if np.any(result['x']>=128) or np.any(result['y']>=128):raise ValueError('IBM pixel outside 128x128 sensor')
            arrays.append(result)
    events=np.concatenate(arrays) if arrays else np.empty(0,dtype=DTYPE)
    if np.any(np.diff(events['t'])<0):raise ValueError('nonmonotonic source timestamps')
    return events
