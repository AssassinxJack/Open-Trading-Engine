"""Optional, source-pinned Compass CPU kernels."""

import ctypes
import hashlib
import sys
import sysconfig
from array import array
from functools import lru_cache
from pathlib import Path

DLL_SIZE = 867840
DLL_SHA256 = "b2093a3431dc9afd8c149b361ba1d6ac57b858c40dc603a02be3780280fd8003"


@lru_cache(maxsize=1)
def _library():
    if sys.platform != "win32" or sysconfig.get_platform() != "win-amd64":
        return None

    import _winapi

    path = Path(__file__).absolute().with_suffix(".dll")
    try:
        if path.resolve(strict=True) != path:
            return None
        source = path.with_suffix(".rs").read_bytes().replace(b"\r\n", b"\n")
        # Deny writes and renames while checking and mapping the pinned binary.
        handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, 0, 0)
        try:
            data, error = _winapi.ReadFile(handle, DLL_SIZE + 1)
            if error or len(data) != DLL_SIZE or hashlib.sha256(data).hexdigest() != DLL_SHA256:
                return None
            lib = ctypes.CDLL(str(path), winmode=0x800)
        finally:
            _winapi.CloseHandle(handle)
        identity = lib.compass_compute_source_v1
        identity.argtypes, identity.restype = [], ctypes.c_char_p
        if identity() != source:
            return None
        return lib
    except (OSError, AttributeError):
        return None


def _ema_kernel():
    lib = _library()
    if lib is None:
        return None
    run = lib.compass_ema_last_v1
    run.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
    run.restype = ctypes.c_int
    return run


@lru_cache(maxsize=1)
def _exit_kernel():
    lib = _library()
    if lib is None:
        return None
    run = lib.compass_fixed_exit_v1
    double_ptr = ctypes.POINTER(ctypes.c_double)
    run.argtypes = [double_ptr, ctypes.c_size_t, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_bool, double_ptr]
    run.restype = ctypes.c_ssize_t
    return run


def fixed_exit(marks, mark_type, start, deadline, stop, target, long):
    run = _exit_kernel()
    if run is None:
        return None
    rows = array("d")
    for mark in marks:
        if (type(mark) is not mark_type or type(mark.ms) is not int or abs(mark.ms) >= 2**53
                or type(mark.price) is not float or type(mark.funding_cash) is not float
                or type(mark.funding_bps) is not float or mark.funding_bps
                or type(mark.force_exit) is not bool
                or (mark.accounting_ms is not None and (
                    type(mark.accounting_ms) is not int or not mark.force_exit
                    or not start < mark.accounting_ms < mark.ms))):
            return None
        rows.extend((mark.ms, mark.price, mark.funding_cash, mark.force_exit))
    funding = ctypes.c_double()
    index = run((ctypes.c_double * len(rows)).from_buffer(rows), len(marks), start,
                deadline, stop, target, long, ctypes.byref(funding))
    return (index, funding.value) if index >= 0 else None


def ema_last(rows):
    """Return a signed crossing, zero for no crossing, or None for fallback."""
    run = _ema_kernel()
    if run is None:
        return None
    closes = [row["c"] for row in rows]
    if any(type(close) is not float for close in closes):
        return None
    values = array("d", closes)
    return run((ctypes.c_double * len(values)).from_buffer(values), len(values))
