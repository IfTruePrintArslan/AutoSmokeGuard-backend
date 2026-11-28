"""
Which process is *really* behind a pid — identity that survives pid reuse.

Why a pid is not enough
-----------------------
The recovery sweep (:func:`analysis.worker.recover_interrupted_jobs`) asks
"is the process that stamped this row still running?".  A pid only names a
*slot*, and slots are reused:

* **Container restarts.**  ``docker compose kill backend`` followed by
  ``docker compose up -d backend`` restarts the *same* container: it keeps its
  hostname, but every start gets a brand-new PID namespace, which hands out
  pids from 1 again.  The new gunicorn workers land on exactly the small pids
  (24, 25, ...) the killed ones had, so "is pid 24 alive?" answers yes about
  a process that has never heard of the row.  Observed for real: an
  interrupted ``running`` row sat at 46% "segmenting" until the *next*
  restart, logged as "its owner (pid 24) is still running on this host".
* **Ordinary pid wrap-around** on a long-lived host, which is rarer but the
  same mistake.

So the owner stamp also records two things a reused pid cannot fake:

* :func:`process_start_identity` — when the process holding the pid was
  started.  Two processes that ever hold the same pid on one machine were
  started at different times, so a live pid whose start identity differs
  from the recorded one is somebody else.
* :func:`pid_namespace_identity` — which PID namespace (and which kernel
  boot) the pid belonged to.  When the whole namespace has been replaced,
  every process that was in it is gone, whatever pids the new one reuses.

Platform support, and what happens without it
---------------------------------------------
=========  ===================================  =============================
Platform   Process start identity               PID-namespace identity
=========  ===================================  =============================
Linux      ``/proc/<pid>/stat`` field 22        kernel ``boot_id``, the
           (start time in clock ticks since     ``/proc/self/ns/pid`` link,
           boot)                                and PID 1's start identity
macOS      ``sysctl(KERN_PROC_PID)`` start      none (macOS has no PID
           time, to the microsecond             namespaces)
Windows /  none                                 none
other
=========  ===================================  =============================

Every function here answers ``None`` when it cannot tell, and every caller
treats ``None`` as "no evidence" — i.e. it keeps the pid-only behaviour the
sweep had before these fields existed.  The same holds for stamps written
before they existed: a missing field is never evidence of anything.

Nothing in this module ever signals a process: it only *reads* (``/proc``
files and ``sysctl``).  That matters most on Windows, where the POSIX
liveness idiom ``os.kill(pid, 0)`` terminates the process instead (see
:func:`analysis.worker.process_is_alive`); off POSIX this module does
nothing at all.

Deliberately stdlib-only and Django-free, so it can be exercised inside a
bare container to check the Linux readings against a real restart.
"""
import os
import struct
import sys

#: Identity tokens are ``'<scheme>:<value>'`` strings.  Tokens are compared
#: only when their schemes match, so a token written by a different reader
#: (another platform, or a future change to how it is read) is "no evidence",
#: never "a different process".
_LINUX_SCHEME = 'linux-proc'
_DARWIN_SCHEME = 'darwin-sysctl'

#: 1-based position of ``starttime`` in ``/proc/<pid>/stat`` (see proc(5)).
_STAT_STARTTIME_FIELD = 22
#: ``/proc/<pid>/stat`` fields after the ``(comm)`` one start at field 3.
_STAT_FIRST_FIELD_AFTER_COMM = 3

#: ``<sys/sysctl.h>``: ``CTL_KERN``, ``KERN_PROC``, ``KERN_PROC_PID``.
_DARWIN_KERN_PROC_PID_MIB = (1, 14, 1)
#: ``sizeof(struct kinfo_proc)`` is 648 on 64-bit macOS; leave headroom.
_DARWIN_KINFO_PROC_BUFFER = 4096
#: ``kinfo_proc`` begins with ``extern_proc``, whose first member is the
#: union holding ``struct timeval p_starttime`` — ``{int64 tv_sec; int32
#: tv_usec}`` on every 64-bit macOS ABI.  Native byte order, no padding read.
_DARWIN_STARTTIME_LAYOUT = '=qi'

#: Keys of :func:`pid_namespace_identity`.
NS_KERNEL_BOOT = 'kernel_boot'
NS_INODE = 'ns'
NS_INIT_START = 'init_start'


def as_pid(pid):
    """``pid`` as a positive ``int``, or ``None``."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _on_linux():
    return os.name == 'posix' and sys.platform.startswith('linux')


def _on_darwin():
    return os.name == 'posix' and sys.platform == 'darwin'


# ---------------------------------------------------------------------------
# Linux: /proc
# ---------------------------------------------------------------------------

def _proc_is_ours():
    """
    True when ``/proc`` describes *this* process's PID namespace.

    ``/proc/<pid>`` is resolved in the namespace ``/proc`` was mounted for.
    If that is not ours (a host ``/proc`` bind-mounted into a container, an
    odd sandbox), ``/proc/24`` is some other namespace's pid 24 and every
    reading below would be about the wrong process — so they are all
    abandoned.  ``/proc/self`` names our pid *as /proc sees it*; it equals
    ``os.getpid()`` exactly when the namespaces agree.
    """
    try:
        return os.readlink('/proc/self') == str(os.getpid())
    except OSError:
        return False


def _linux_start(pid):
    try:
        with open(f'/proc/{pid}/stat', 'rb') as handle:
            raw = handle.read()
    except OSError:
        # Gone, hidden (``hidepid``) or unreadable: no evidence either way.
        return None
    return _start_from_proc_stat(raw, pid)


def _start_from_proc_stat(raw, pid):
    """The start identity in one ``/proc/<pid>/stat`` line, or ``None``."""
    # Field 2 is the executable name in parentheses, and it may itself
    # contain spaces and ')'.  Everything after the *last* ')' is field 3 on.
    head, closing, tail = raw.rpartition(b')')
    if not closing:
        return None
    fields = tail.split()
    index = _STAT_STARTTIME_FIELD - _STAT_FIRST_FIELD_AFTER_COMM
    try:
        if int(head.split(b'(', 1)[0]) != pid:
            return None
        ticks = int(fields[index])
    except (IndexError, ValueError):
        return None
    return f'{_LINUX_SCHEME}:{ticks}'


def _read_first_line(path):
    try:
        with open(path, encoding='ascii') as handle:
            return handle.readline().strip() or None
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# macOS: sysctl(CTL_KERN, KERN_PROC, KERN_PROC_PID, pid)
# ---------------------------------------------------------------------------

_darwin_sysctl = None


def _darwin_sysctl_function():
    """``libc.sysctl`` with its argument types declared, or ``None``."""
    global _darwin_sysctl
    if _darwin_sysctl is None:
        try:
            import ctypes
            # Our own handle, so declaring argtypes cannot clash with anyone
            # else's view of the same symbol.
            function = ctypes.CDLL(None, use_errno=True).sysctl
            function.argtypes = (
                ctypes.POINTER(ctypes.c_int), ctypes.c_uint,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p, ctypes.c_size_t,
            )
            function.restype = ctypes.c_int
        except (ImportError, OSError, AttributeError):
            function = False
        _darwin_sysctl = function
    return _darwin_sysctl or None


def _darwin_start(pid):
    sysctl = _darwin_sysctl_function()
    if sysctl is None:
        return None
    import ctypes

    mib = (ctypes.c_int * 4)(*_DARWIN_KERN_PROC_PID_MIB, pid)
    buffer = ctypes.create_string_buffer(_DARWIN_KINFO_PROC_BUFFER)
    size = ctypes.c_size_t(len(buffer))
    if sysctl(mib, len(mib), buffer, ctypes.byref(size), None, 0) != 0:
        return None
    layout = struct.calcsize(_DARWIN_STARTTIME_LAYOUT)
    if size.value < layout:
        # No such process: the kernel reports success and copies nothing.
        return None
    seconds, microseconds = struct.unpack_from(
        _DARWIN_STARTTIME_LAYOUT, buffer.raw, 0)
    if seconds <= 0 or not 0 <= microseconds < 1_000_000:
        return None
    return f'{_DARWIN_SCHEME}:{seconds}.{microseconds:06d}'


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_start_identity(pid):
    """
    An opaque token for *the process currently holding* ``pid``, or ``None``.

    Stable for that process's whole life, and different for any other
    process that holds the same pid on this machine before or after it.
    ``None`` means "cannot tell" (no such process, unreadable, or a platform
    without a reader) and must never be read as "dead".
    """
    pid = as_pid(pid)
    if pid is None:
        return None
    if _on_linux():
        return _linux_start(pid) if _proc_is_ours() else None
    if _on_darwin():
        return _darwin_start(pid)
    return None


def pid_namespace_identity():
    """
    Identify the PID namespace this process lives in, or ``None``.

    A dict of whichever of these could be read (Linux only):

    * ``kernel_boot`` — ``/proc/sys/kernel/random/boot_id``, a UUID per
      kernel boot.  A reboot ends every namespace.
    * ``ns`` — the ``/proc/self/ns/pid`` link (``'pid:[4026532198]'``).
      Two namespaces alive at the same time never share it, but the kernel
      recycles the number once one is gone, so on its own it cannot prove
      a namespace is the *same* one — which is why it is not alone.
    * ``init_start`` — the start identity of PID 1 *in this namespace*.  A
      namespace lives exactly as long as its PID 1, and a restarted
      container's PID 1 was necessarily started later.

    Every process of one namespace reads the same dict.
    """
    if not _on_linux() or not _proc_is_ours():
        return None
    identity = {}
    kernel_boot = _read_first_line('/proc/sys/kernel/random/boot_id')
    if kernel_boot:
        identity[NS_KERNEL_BOOT] = kernel_boot
    try:
        identity[NS_INODE] = os.readlink('/proc/self/ns/pid')
    except OSError:
        pass
    init_start = _linux_start(1)
    if init_start:
        identity[NS_INIT_START] = init_start
    return identity or None


def _scheme(token):
    return token.split(':', 1)[0] if ':' in token else None


def same_process(recorded, pid):
    """
    Is ``pid`` still held by the process whose start identity is ``recorded``?

    ``True`` / ``False`` / ``None`` (no evidence).  ``False`` is returned only
    on a positive mismatch: both tokens read, by the same reader, and
    different.  A missing ``recorded`` (a stamp from before this field
    existed, or from a platform without a reader) is ``None``.

    Call it only for a pid already known to be alive: a pid that has exited
    reads as ``None`` here, not ``False``.
    """
    if not isinstance(recorded, str) or _scheme(recorded) is None:
        return None
    current = process_start_identity(pid)
    if current is None or _scheme(current) != _scheme(recorded):
        return None
    return current == recorded


def same_pid_namespace(recorded, current):
    """
    Were ``recorded`` and ``current`` read in the same PID namespace?

    ``True`` / ``False`` / ``None`` (no evidence).  Only the components both
    sides managed to read are compared; ``False`` means at least one of them
    positively differs, ``True`` that all shared ones agree, ``None`` that
    nothing could be compared (either side missing, or no shared component).
    """
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return None
    shared = [key for key in (NS_KERNEL_BOOT, NS_INODE, NS_INIT_START)
              if recorded.get(key) and current.get(key)]
    if not shared:
        return None
    return all(recorded[key] == current[key] for key in shared)
