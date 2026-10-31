"""Exec a capture command that cannot outlive its owning Python process on Linux."""

import ctypes
import os
import signal
import sys


def main():
    if len(sys.argv) < 3:
        return 2
    expected_parent = int(sys.argv[1])
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            return 1
    # Covers the race where the parent died before prctl was installed.
    if os.getppid() != expected_parent:
        return 1
    os.execvp(sys.argv[2], sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
