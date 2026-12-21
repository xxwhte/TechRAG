"""Tie a local llama-server to its Windows parent, even on abrupt console close."""

import ctypes as ct
from ctypes import wintypes as wt

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class BasicLimits(ct.Structure):
    _fields_ = [
        ("time_limits", ct.c_int64 * 2),
        ("flags", wt.DWORD),
        ("minimum_working_set", ct.c_size_t),
        ("maximum_working_set", ct.c_size_t),
        ("process_count", wt.DWORD),
        ("affinity", ct.c_size_t),
        ("priority", wt.DWORD),
        ("scheduling", wt.DWORD),
    ]


class ExtendedLimits(ct.Structure):
    _fields_ = [
        ("basic", BasicLimits),
        ("io_counters", ct.c_uint64 * 6),
        ("memory_limits", ct.c_size_t * 4),
    ]


def bind_child(process):
    """Return a close callback. The job owns only the child we just launched."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes = [wt.LPVOID, wt.LPCWSTR]
    create.restype = wt.HANDLE
    configure = kernel.SetInformationJobObject
    configure.argtypes = [wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD]
    assign = kernel.AssignProcessToJobObject
    assign.argtypes = [wt.HANDLE, wt.HANDLE]
    close = kernel.CloseHandle
    close.argtypes = [wt.HANDLE]
    job = create(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    try:
        if not configure(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())
        if not assign(job, int(process._handle)):
            raise ct.WinError(ct.get_last_error())
    except BaseException:
        close(job)
        raise
    return lambda: close(job)
