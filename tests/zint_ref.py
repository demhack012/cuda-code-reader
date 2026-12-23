"""Reference symbols for every type, from the Zint library bundled with zxing-cpp (built as build/zintref)."""
import ctypes, os
import numpy as np
_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")
_lib = None

def encode(symbology, data, mode=0, o1=-1, o2=0, o3=0):
    """Module matrix (1 = dark) and the height of every row in modules."""
    global _lib
    if _lib is None: _lib = ctypes.CDLL(os.path.abspath(os.path.join(_dir, "zintref.dll" if os.name == "nt" else "libzintref.so")))
    if isinstance(data, str): data = data.encode("latin-1")
    out = np.zeros(1 << 18, np.uint8); r, c = ctypes.c_int(), ctypes.c_int(); h = (ctypes.c_float * 200)(); err = ctypes.create_string_buffer(100)
    e = _lib.zintref_encode(symbology, mode, o1, o2, o3, data, len(data), out.ctypes.data_as(ctypes.c_void_p), out.size, ctypes.byref(r), ctypes.byref(c), h, err)
    if e: raise ValueError(f"zint {symbology}: {err.value.decode()}")
    return out[:r.value * c.value].reshape(r.value, c.value).copy(), [float(h[i]) for i in range(r.value)]
