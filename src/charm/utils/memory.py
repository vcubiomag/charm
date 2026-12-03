import ctypes
import sys


def trim_heap():
    """Return the free memory of the heap to the system.

    glibc keeps a free page that has memory in use above it in the heap. Fitting the atlas leaves close to a gigabyte of
    such pages between the small blocks that outlive it. The other allocators charm runs on return them by themselves.
    """
    if sys.platform == "linux":
        malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if malloc_trim is not None:
            malloc_trim(0)
