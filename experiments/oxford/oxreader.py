"""Narrow, bytes-only MAT v5 decoder for Oxford protocol columns. No file or network API."""
from dataclasses import dataclass
from math import isfinite
import re
import struct
from typing import NamedTuple
import zlib

__all__ = ("Columns", "Drive", "Rejected", "read_columns", "read_training")

# Parser resource limits, independent of the scientific eligibility rules.
MAX_INPUT = 64 << 20
MAX_INFLATED = 64 << 20
MAX_ROWS = 1_000_000
MAX_FIELDS = 128
_REQUIRED = {b"time", b"current", b"voltage", b"step_index"}
_INT8, _INT32, _UINT32, _MATRIX, _COMPRESSED = 1, 5, 6, 14, 15
# mi storage code -> (mx class, standard-size Python struct format)
_NUMERIC = {1:(8,"b"), 2:(9,"B"), 3:(10,"h"), 4:(11,"H"), 5:(12,"i"),
            6:(13,"I"), 7:(7,"f"), 9:(6,"d"), 12:(14,"q"), 13:(15,"Q")}


class Columns(NamedTuple):
    """Full time, current and step. Training voltage ends immediately before step 17."""
    time: tuple[float, ...]
    current: tuple[float, ...]
    voltage: tuple[float, ...]
    step: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Drive:
    """Detached drive columns in native units. pulse_start is an exclusive time bound."""
    time: tuple[float, ...]
    current: tuple[float, ...]
    voltage: tuple[float, ...]
    pulse_start: float


class Rejected(ValueError):
    """Failures disclose the record identifier and rule only."""
    def __init__(self, record, rule):
        self.record, self.rule = record, rule
        super().__init__(f"{record} [{rule}]")


class _Invalid(Exception):
    pass


def _need(condition, rule):
    if not condition:
        raise _Invalid(rule)


class _Elements:
    """Each cursor is confined to its enclosing element, including any padding."""
    def __init__(self, data, order):
        self.rest, self.order = data, order

    def take(self, expected=None, length=None):
        b = self.rest
        _need(len(b) >= 8, "truncated_tag")
        word, size = struct.unpack_from(self.order + "II", b)
        small = word >> 16
        if small:
            _need(small <= 4, "small_tag")
            kind, size, offset, end = word & 65535, small, 4, 8
        else:
            kind, offset = word, 8
            # MATLAB compressed streams end immediately after the zlib data.
            end = 8 + size + (0 if kind == _COMPRESSED else (-size) % 8)
        _need(end <= len(b), "element_extent")
        _need(expected is None or kind == expected, "element_type")
        _need(length is None or size == length, "element_size")
        self.rest = b[end:]
        return kind, b[offset:offset+size]

    def done(self):
        _need(not self.rest, "trailing_element")

    def header(self, name):
        flags, reserved = struct.unpack(self.order+"II", self.take(_UINT32, 8)[1])
        _need(flags <= 255 and reserved == 0, "array_flags")
        shape = struct.unpack(self.order+"ii", self.take(_INT32, 8)[1])
        _need(self.take(_INT8, len(name))[1] == name, "array_name")
        return flags, shape


def _matrix(payload):
    _need(128 <= len(payload) <= MAX_INPUT, "file_extent")
    order = {b"IM":"<", b"MI":">"}.get(payload[126:128])
    _need(order and struct.unpack_from(order+"H", payload, 124)[0] == 256, "mat_version")
    _need(payload[116:124] in (bytes(8), b" "*8), "subsystem")
    stream = _Elements(memoryview(payload)[128:], order)
    kind, body = stream.take()
    stream.done()
    if kind == _COMPRESSED:
        dec = zlib.decompressobj()
        raw = dec.decompress(body, MAX_INFLATED+1)
        _need(len(raw) <= MAX_INFLATED and dec.eof and not dec.unused_data
              and not dec.unconsumed_tail, "compressed_stream")
        stream = _Elements(memoryview(raw), order)
        kind, body = stream.take(_MATRIX)
        stream.done()
    _need(kind == _MATRIX, "top_level")
    return _Elements(body, order)


def _columns(payload):
    matrix = _matrix(payload)
    _need(matrix.header(b"data") == (2, (1,1)), "scalar_struct")
    width = struct.unpack(matrix.order+"i", matrix.take(_INT32, 4)[1])[0]
    _, names = matrix.take(_INT8)
    _need(1 <= width <= 64 and len(names) % width == 0 and
          4 <= len(names)//width <= MAX_FIELDS, "field_table")
    seen, columns = set(), {}
    rows = None
    for offset in range(0, len(names), width):
        name, nul, pad = bytes(names[offset:offset+width]).partition(b"\0")
        _need(nul and not any(pad) and re.fullmatch(rb"[A-Za-z][A-Za-z0-9_]*", name)
              and name not in seen, "field_name")
        seen.add(name)
        _, body = matrix.take(_MATRIX)
        if name not in _REQUIRED:
            continue  # Opaque, bounded field. Never traverse unrelated channels.
        child = _Elements(body, matrix.order)
        cls, (n, m) = child.header(b"")
        _need(0 < n <= MAX_ROWS and m == 1 and (rows is None or n == rows), "column_shape")
        rows = n
        storage, data = child.take()
        child.done()
        _need(storage in _NUMERIC, "numeric_storage")
        canonical, fmt = _NUMERIC[storage]
        # A double-class matrix can be packed in a narrower lossless representation.
        _need(cls == canonical or (cls == 6 and 1 <= storage <= 7), "numeric_class")
        item = struct.Struct(matrix.order + fmt)
        _need(len(data) == n * item.size, "column_extent")
        columns[name] = item, data
    matrix.done()
    _need(columns.keys() == _REQUIRED, "missing_field")
    return columns


def _numbers(item, data):
    return tuple(float(x) for x, in item.iter_unpack(data))


def _decode(payload, *, training):
    cols = _columns(payload)
    steps = _numbers(*cols[b"step_index"])
    cut = next((i for i, x in enumerate(steps) if x == 17), len(steps))
    _need(0 < cut < len(steps) and all(x == (16 if i < cut else 17)
          for i,x in enumerate(steps)), "step_transition")
    t = _numbers(*cols[b"time"])
    _need(abs(t[0]) <= 1e-6 and all(0 < t[i]-t[i-1] <= 0.2 for i in range(1,len(t))),
          "clock")
    _need(45 <= t[cut] <= 65 and 29 <= t[-1]-t[cut] <= 31, "pulse_timing")
    current = _numbers(*cols[b"current"])
    _need(all(abs(x) <= 120 for x in current), "current")
    _need(all(-70 <= current[i] <= -66 for i in range(cut,len(t))), "pulse_current")
    # Training exclusion happens before interpreting even one pulse voltage.
    # No returned tuple retains a view of the input or the decompressed bytes.
    item, voltage_bytes = cols[b"voltage"]
    if training:
        voltage_bytes = voltage_bytes[:cut*item.size]
    voltage = _numbers(item, voltage_bytes)
    _need(all(isfinite(x) and 0 < x < 6 for x in voltage),
          "drive_voltage" if training else "held_voltage")
    return Columns(t, current, voltage, steps)


def read_columns(payload: bytes, record: str, *, training: bool) -> Columns:
    """Read one protocol record. Require a bare label and an explicit Boolean role."""
    if type(training) is not bool:
        del payload, record, training
        raise Rejected("unknown", "training_flag")
    pattern = r"ID[12]_[1-5]" if training else r"ID[345]_[1-5]"
    if type(record) is not str or not re.fullmatch(pattern, record):
        del payload, record
        raise Rejected("unknown", "training_id" if training else "held_id")
    try:
        _need(type(payload) is bytes, "bytes_only")
        return _decode(payload, training=training)
    except _Invalid as exc:
        rule = exc.args[0]
    except zlib.error:
        rule = "compressed_stream"
    # Raise outside the parser exception context, without retaining its raw buffers.
    del payload
    raise Rejected(record, rule)


def read_training(payload: bytes, record: str) -> Drive:
    """Return drive-only columns, retaining the original optional .mat label suffix."""
    try:
        key = record.removesuffix(".mat") if type(record) is str else None
        cols = read_columns(payload, key, training=True)
    except Rejected as exc:
        failed = (record if exc.record != "unknown" else "unknown", exc.rule)
    else:
        cut = len(cols.voltage)
        return Drive(cols.time[:cut], cols.current[:cut], cols.voltage, cols.time[cut])
    finally:
        del payload, record, key
    raise Rejected(*failed)
