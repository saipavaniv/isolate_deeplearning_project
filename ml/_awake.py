"""Ask Windows not to sleep while this process runs (per-process request, no settings changed)."""
import sys
def keep_awake():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
