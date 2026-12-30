"""In-memory savemat fixtures only. No path, cache, archive or external record."""
import dataclasses
import io
import os
import struct
import sys
import unittest
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "OMP_NUM_THREADS",
            "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oxreader as ox
import numpy as np
from scipy.io import loadmat, savemat


def samples(at=50, span=30):
    # Exact eighths of a second. Place voltage before step_index in the field table.
    t = np.arange((at+span)*8+1, dtype=np.float64)[:,None]/8
    i = np.where(t < at, 20*np.cos(t), -68.)
    i[at*8-1] = -68.  # current alone is deliberately ambiguous
    return dict(voltage=3.25 + np.sin(t)/8, time=t, current=i,
                step_index=np.where(t < at, 16, 17).astype("u1"))


def encode(fields, compressed=False, name="data"):
    f = io.BytesIO()
    savemat(f, {name:fields}, format="5", do_compression=compressed, long_field_names=True)
    return f.getvalue()


def tags(b, start, end):
    """Offsets for surgical mutations of little-endian uncompressed SciPy fixtures."""
    while start < end:
        kind, short, size = struct.unpack_from("<HHI", b, start)
        p = start + (4 if short else 8)
        n = short or size
        yield start, kind, p, n
        start = start+8 if short else p+8*((n+7)//8)
    assert start == end


def big_endian(raw):
    # Reverse the individual scalars of an in-memory savemat file. Confirm the
    # resulting representation independently with scipy.io.loadmat.
    b = bytearray(raw)
    b[124:128] = b"\x01\x00MI"
    def convert(lo, hi):
        for off, kind, p, n in tags(raw, lo, hi):
            b[off:off+4] = raw[off:off+4][::-1]
            if p == off+8:
                b[off+4:p] = raw[off+4:p][::-1]
            if kind == 14:
                convert(p,p+n)
            else:
                width = {1:1, 2:1, 3:2, 4:2, 5:4, 6:4, 7:4, 9:8, 12:8, 13:8}[kind]
                for pos in range(p,p+n,width):
                    b[pos:pos+width] = raw[pos:pos+width][::-1]
    convert(128, len(raw))
    return bytes(b)


def put32(buf, pos, value):
    return buf[:pos] + struct.pack("<I", value) + buf[pos+4:]


class Reader(unittest.TestCase):
    def reject(self, payload, rule=None, record="ID1_1"):
        with self.assertRaises(ox.Rejected) as exc:
            ox.read_training(payload, record)
        if rule is not None:
            self.assertEqual(exc.exception.rule, rule)
        self.assertIsNone(exc.exception.__context__)
        self.assertEqual(str(exc.exception), f"{exc.exception.record} [{exc.exception.rule}]")

    def against_scipy(self, payload, record="ID1_1"):
        data = loadmat(io.BytesIO(payload), mat_dtype=True, squeeze_me=False)["data"][0,0]
        cut, = np.flatnonzero(data["step_index"][1:,0] != data["step_index"][:-1,0])+1
        result = ox.read_training(payload, record)
        self.assertEqual(result.pulse_start, float(data["time"][cut,0]))
        for name in ("time","current","voltage"):
            got = getattr(result, name)
            self.assertIs(type(got), tuple)
            self.assertTrue(all(type(x) is float for x in got))
            np.testing.assert_array_equal(got, data[name][:cut,0].astype(np.float64))
        return result

    def test_numeric_storage_order_and_compression(self):
        for j, dtype in enumerate(("i1","u1","i2","u2","i4","u4","i8","u8","f4","f8")):
            fields = samples()
            fields["step_index"] = fields["step_index"].astype(dtype)
            fields["current"] = fields["current"].astype("i2" if j%2 else "f4")
            fields["voltage"] = fields["voltage"].astype(dtype)
            fields["time"] = fields["time"].astype("f4" if j%3 else "f8")
            fields["ignored_channel"] = np.full((2,3), np.nan)
            if j%2:
                fields = dict(reversed(fields.items()))
            record = f"ID{1+j//5}_{1+j%5}"
            with self.subTest(dtype=dtype):
                self.against_scipy(encode(fields, bool(j%2)), record)
        self.against_scipy(big_endian(encode(samples())), "ID2_5.mat")

    def test_short_and_regular_tags_and_packed_double(self):
        b = encode(samples())
        root = list(tags(b,136,len(b)))
        # Both data and the field-width tag normally fit in a small element.
        for off, kind, p, n in root[2:4]:
            self.assertEqual((p-off,n),(4,4))
            regular = struct.pack("<II",kind,n) + b[p:p+n] + bytes(4)
            c = b[:off] + regular + b[off+8:]
            self.against_scipy(put32(c,132,len(c)-136))
        # Lossless integer storage under a declared double matrix class.
        flags = root[-1][2]+8
        self.against_scipy(put32(b, flags, 6))

    def test_pulse_voltage_is_never_numeric_input(self):
        expected = ox.read_training(encode(samples()), "ID1_2")
        self.assertEqual(len(expected.voltage), 400)
        self.assertEqual(expected.current[-1], -68.)
        self.assertEqual([x.name for x in dataclasses.fields(expected)],
                         ["time","current","voltage","pulse_start"])
        for compressed in (False,True):
            fields = samples()
            fields["voltage"][400:,0] = np.resize([np.nan, np.inf, -np.inf, -1., 6., 1e99],241)
            lengths, decode = [], ox._numbers
            def observe(item, data):
                lengths.append(len(data)//item.size)
                return decode(item, data)
            with patch.object(ox, "_numbers", observe):
                got = ox.read_training(encode(fields,compressed), "ID1_2")
            self.assertEqual(lengths,[641,641,641,400])
            self.assertEqual(got, expected)

    def test_inclusive_clock_current_and_span_limits(self):
        for at,span,start in ((45,29,-1e-6),(65,31,1e-6)):
            fields = samples(at,span)
            fields["time"][0] = start
            fields["current"][:2,0] = [120.,-120.]
            fields["current"][-2:,0] = [-70.,-66.]
            fields["voltage"][:2,0] = [np.nextafter(0.,1.), np.nextafter(6.,0.)]
            self.against_scipy(encode(fields,True))
        fields = samples()
        fields["time"][1] = 0.2
        self.against_scipy(encode(fields))

    def test_admission_failures(self):
        for name,index,value,rule in (
                ("time",0,1.1e-6,"clock"), ("time",1,np.nextafter(.2,1.),"clock"),
                ("time",3,.25,"clock"), ("time",5,.4,"clock"), ("time",-1,np.inf,"clock"),
                ("time",150,np.nan,"clock"), ("current",0,120.01,"current"),
                ("current",-1,np.nan,"current"), ("current",400,-70.01,"pulse_current"),
                ("current",-1,-65.99,"pulse_current"), ("voltage",399,6.,"drive_voltage"),
                ("voltage",0,0.,"drive_voltage"), ("voltage",205,np.nan,"drive_voltage"),
                ("voltage",3,np.inf,"drive_voltage"), ("step_index",401,16,"step_transition"),
                ("step_index",0,17,"step_transition"), ("step_index",100,15,"step_transition")):
            with self.subTest(field=name, index=index, value=value):
                fields = samples()
                fields[name][index] = value
                self.reject(encode(fields),rule)
        for at,span in ((44,30),(66,30),(50,28),(50,32)):
            self.reject(encode(samples(at,span)),"pulse_timing")
        for step in (16.,17.,16.5,np.nan):
            self.reject(encode({**samples(), "step_index":np.full((641,1),step)}),"step_transition")

    def test_training_id_and_bytes_only(self):
        for identifier in ("ID3_1","ID2_0","ID1_6","ID1_1.mat.bak","../ID1_1","unknown",None):
            self.reject(None,"training_id",identifier)
        for obj in (io.BytesIO(), "not a payload", bytearray(), None):
            self.reject(obj,"bytes_only")

    def test_struct_shapes_and_classes(self):
        d = samples()
        self.reject(encode(d, name="DATA"),"array_name")
        self.reject(encode(np.ones((1,1))),"scalar_struct")
        many = np.empty((1,2), dtype=[("time","O")])
        many["time"][:] = 0.
        self.reject(encode(many),"scalar_struct")
        for invalid in (d["time"].T, d["time"][:-1], np.empty((0,1)), d["time"][:,:,None],
                        np.ones((641,2)), d["time"].astype(bool), d["time"]+1j,
                        np.full((641,1),"x"), {"nested":1}):
            self.reject(encode({**d,"time":invalid},True))
        self.reject(encode({**d,"temp":d["current"]}).replace(b"current\0",b"curXent\0",1),
                    "missing_field")
        self.reject(encode(d).replace(b"voltage\0",b"current\0",1),"field_name")

    def test_extents_classes_and_malformed_elements(self):
        raw = encode(samples())
        root = list(tags(raw,136,len(raw)))
        _,_,p,n = root[5]  # voltage matrix in a fabricated fixture
        flags, dims, _, real = list(tags(raw,p,p+n))
        cases = [raw[:n] for n in (0,127,128,135,136,len(raw)-1)]
        cases += [raw + raw[128:], raw+b"\0", raw[:126]+b"XX"+raw[128:],
                  put32(raw,116,1), put32(raw,132,0xffffffff),
                  put32(raw,root[2][0],(5<<16)|1), put32(raw,root[3][2],65),
                  put32(raw,root[4][0]+4,0xffffffff), put32(raw,root[5][0]+4,n-8),
                  put32(raw,flags[2], 7), put32(raw,flags[2], 6 | 0x200),
                  put32(raw,dims[2],0xffffffff), put32(raw,dims[2],641+1),
                  put32(raw,real[0],14), put32(raw,real[0]+4,real[3]-1)]
        for i,b in enumerate(cases):
            with self.subTest(mutation=i):
                self.reject(b)
        with patch.object(ox,"MAX_ROWS",640):
            self.reject(raw,"column_shape")
        with patch.object(ox,"MAX_INPUT",len(raw)-1):
            self.reject(raw,"file_extent")

    def test_compressed_bounds_and_integrity(self):
        raw = encode(samples(),True)
        stream = raw[136:]
        for altered in (stream[:-1],stream+b"X",stream+stream,bytes([stream[0]^1])+stream[1:]):
            self.reject(put32(raw[:136]+altered,132,len(altered)),"compressed_stream")
        with patch.object(ox,"MAX_INFLATED",512):
            self.reject(raw,"compressed_stream")


class ProtocolColumns(unittest.TestCase):
    def test_all_registered_ids_and_scipy_columns(self):
        fields = samples(47,29)
        fields["voltage"] = fields["voltage"].astype("f4")
        fields["step_index"] = fields["step_index"].astype("i2")
        fields["voltage"][376:,0] = np.linspace(2.6, 2.9, 233)
        buffers = (encode(fields), encode(dict(reversed(fields.items())), True))
        mat = loadmat(io.BytesIO(buffers[0]), mat_dtype=True)["data"][0,0]
        cut = int(np.flatnonzero(mat["step_index"][:,0] == 17)[0])
        for cell in range(1,6):
            for repeat in range(1,6):
                record, training = f"ID{cell}_{repeat}", cell <= 2
                with self.subTest(record=record):
                    cols = ox.read_columns(buffers[repeat%2],record,training=training)
                    t,i,v,step = cols
                    self.assertEqual((t,i,v,step), (cols.time,cols.current,cols.voltage,cols.step))
                    self.assertEqual(tuple(map(len,cols)),(609,609,376 if training else 609,609))
                    for column, key in zip(cols, ("time","current","voltage","step_index")):
                        self.assertIs(type(column),tuple)
                        self.assertTrue(all(type(x) is float for x in column))
                        end = cut if training and key == "voltage" else None
                        np.testing.assert_array_equal(column,mat[key][:end,0])
                    self.assertEqual((step[cut-1],step[cut],t[cut]),(16,17,47))
                    self.assertEqual(i[-1],-68)

    def test_exclusion_precedes_voltage_decoding_and_validation(self):
        fields = samples(52,31)
        fields["voltage"] = fields["voltage"].astype("f4")
        original = ox._numbers
        for index,value in ((416,np.nan),(417,np.inf),(-2,0.),(-1,6.)):
            with self.subTest(index=index):
                voltage = fields["voltage"].copy()
                voltage[index,0] = value
                data = encode({**fields,"voltage":voltage}, index < 0)
                lengths = []
                def observe(item, buf):
                    lengths.append(len(buf)//item.size)
                    return original(item,buf)
                with patch.object(ox, "_numbers", observe):
                    got = ox.read_columns(data,"ID2_3",training=True)
                    self.assertEqual(lengths,[665,665,665,416])
                    lengths.clear()
                    with self.assertRaises(ox.Rejected) as err:
                        ox.read_columns(data,"ID4_3",training=False)
                    self.assertEqual(lengths,[665]*4)
                self.assertEqual((err.exception.record,err.exception.rule),("ID4_3","held_voltage"))
                self.assertIsNone(err.exception.__context__)
                np.testing.assert_array_equal(got.voltage,fields["voltage"][:416,0])

    def test_reject_wrong_partition_before_parsing(self):
        with patch.object(ox, "_matrix", side_effect=AssertionError("premature parse")):
            for cell in range(1,6):
                for repeat in range(1,6):
                    label = f"ID{cell}_{repeat}"
                    with self.assertRaises(ox.Rejected) as err:
                        ox.read_columns(b"",label,training=cell>2)
                    self.assertEqual(err.exception.rule, "training_id" if cell>2 else "held_id")
            for label in ("ID0_1","ID6_1","ID1_0","ID4_6","ID3_5.mat","id2_3","ID2_01",
                          "../ID5_3","ID5_1\n",None):
                for role in (True,False):
                    self.assertRaises(ox.Rejected,ox.read_columns,b"",label,training=role)
            for role in (None,1,0,"false",np.bool_(True)):
                self.assertRaisesRegex(ox.Rejected,"training_flag",ox.read_columns,b"","ID3_1",
                                       training=role)
            self.assertRaises(TypeError, ox.read_columns,b"","ID1_1")
            self.assertRaises(TypeError, ox.read_columns,b"","ID3_1",False)
            for obj in (io.BytesIO(), "ID3_1.mat", bytearray(), None):
                self.assertRaisesRegex(ox.Rejected,"bytes_only",ox.read_columns,obj,"ID3_1",
                                       training=False)

    def test_drive_wrapper_and_shared_full_record_eligibility(self):
        fields = samples(49,30)
        raw = big_endian(encode(fields))
        cols = ox.read_columns(raw, "ID1_3", training=True)
        drive = ox.read_training(raw, "ID1_3.mat")
        n = len(cols.voltage)
        self.assertEqual(drive,ox.Drive(cols.time[:n],cols.current[:n],cols.voltage,cols.time[n]))
        self.assertEqual(n,392)
        self.assertRaises(ox.Rejected,ox.read_training,raw,"ID3_1.mat")
        fields["current"][-1,0] = -60.
        bad = encode(fields, True)
        for role, name in ((True,"ID2_1"),(False,"ID5_5")):
            self.assertRaisesRegex(ox.Rejected,"pulse_current",ox.read_columns,bad,name,training=role)
        with self.assertRaises(ox.Rejected) as err:
            ox.read_training(bad,"ID2_1.mat")
        self.assertEqual(err.exception.record,"ID2_1.mat")
        self.assertIsNone(err.exception.__context__)


if __name__ == "__main__":
    unittest.main()
