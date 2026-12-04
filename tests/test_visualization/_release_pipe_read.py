"""Independently release a verified pending Windows read if channel.close stalls."""

import ctypes
import os
import sys
import threading
from ctypes import wintypes


def main(tid: int) -> int:
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenThread.restype = wintypes.HANDLE
    api.GetThreadIOPendingFlag.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.OpenThread(0x0040, False, tid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        finished = threading.Event()
        os.write(2, b"ready\n")
        assert os.read(0, 1) == b"s"

        def wait_for_close():
            assert os.read(0, 1) == b""
            finished.set()

        threading.Thread(target=wait_for_close, daemon=True).start()
        if finished.wait(timeout=1):
            return 0
        pending = wintypes.BOOL()
        if not api.GetThreadIOPendingFlag(handle, ctypes.byref(pending)):
            raise ctypes.WinError(ctypes.get_last_error())
        assert pending.value, "Reader must still be pending before supplying the release byte"
        assert os.write(1, b"x") == 1
        return 1
    finally:
        api.CloseHandle(handle)


if __name__ == "__main__":
    # Reserve exit 1 for the deliberate release, including when Python raises.
    try:
        result = main(int(sys.argv[1]))
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(2)
    sys.exit(result)
