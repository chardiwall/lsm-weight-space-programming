import struct
import numpy as np
import pytest
from lsm_conference.aedat import read_ibm_aedat


def packet(kind,words,overflow=0):
    valid=sum(bool(address&1) for address,_ in words)
    return struct.pack('<hhiiiiii',kind,0,8,4,overflow,len(words),len(words),valid)+b''.join(struct.pack('<II',a,t) for a,t in words)


def test_polarity_packet_multiplicity_validity_and_overflow(tmp_path):
    path=tmp_path/'events.aedat'
    address=(3<<17)|(4<<2)|(1<<1)|1
    path.write_bytes(b'#!AER-DAT3.1\r\n#Format: RAW\r\n#!END-HEADER\r\n'+packet(1,[(address,10),(address,10),(0,11)],2))
    events=read_ibm_aedat(path)
    assert len(events)==2
    assert events['x'].tolist()==[3,3] and events['y'].tolist()==[4,4]
    assert events['p'].tolist()==[True,True]
    assert events['t'].tolist()==[(2<<31)+10]*2


def test_truncation_and_timestamp_reset_rejected(tmp_path):
    path=tmp_path/'events.aedat';header=b'#!AER-DAT3.1\r\n#!END-HEADER\r\n'
    path.write_bytes(header+packet(1,[(1,10)])[:-1])
    with pytest.raises(ValueError,match='truncated'):read_ibm_aedat(path)
    path.write_bytes(header+packet(0,[(3,10)]))
    with pytest.raises(ValueError,match='reset'):read_ibm_aedat(path)
