"""Show dashboard status and controls in the Windows tray."""
from __future__ import annotations

import json
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT)]
import runlock  # noqa: E402

from dashboard import first_start  # noqa: E402

PORT = first_start.port(ROOT)   # for the maintenance start below; the menu looks again each time
LOG = ROOT / "logs" / "dashboard_console.log"   # what the dashboard prints
# Run the dashboard without a window.
DASHBOARD = [str(Path(sys.executable).with_name("pythonw.exe")), str(ROOT / "dashboard_server.py"), "--console-log"]
POLL_S = 7
GREEN, GREY, AMBER = "#22c55e", "#64748b", "#f59e0b"
NAMES = {"live": "Live", "demo": "Demo", "liquidations": "Liquidation collector"}


class Desk:
    """This folder's dashboard, asked as its page asks it. Every request says whose dashboard it wants: another copy on the port refuses."""

    def __init__(self, open_url: Callable[..., Any] = urllib.request.urlopen):
        self.open, self.token = open_url, None

    def ask(self, path: str, timeout: float, body: Optional[Dict[str, Any]] = None) -> bytes:
        headers = {"X-Desk-Copy": first_start.copy_id(ROOT)}
        if body is not None:
            headers.update({"Content-Type": "application/json", "X-Desk-Token": self.token or ""})
        req = urllib.request.Request(first_start.url(ROOT) + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
        return self.open(req, timeout=timeout).read()

    def bots(self) -> Optional[Dict[str, Any]]:
        """/api/bots, or None when the dashboard does not answer (or does not give this PC its buttons)."""
        try:
            got = json.loads(self.ask("/api/bots", 4))
            return got if isinstance(got, dict) and got.get("control") else None
        except Exception:  # noqa: BLE001  off, starting, or busy
            return None

    def post(self, path: str, body: Dict[str, Any]) -> str:
        """One of the page's own buttons, with its token (read from the page, as the page has it); its answer."""
        for _ in range(2):   # a dashboard restarted since the last click gives a new token
            try:
                if not self.token:
                    page = self.ask("/", 4).decode("utf-8", "replace")
                    found = re.search(r'name="desk-token" content="([^"]+)"', page)
                    self.token = found.group(1) if found else None
                return str(json.loads(self.ask(path, 10, body)).get("message", ""))
            except urllib.error.HTTPError as e:
                if e.code != 403:
                    try:
                        return str(json.loads(e.read() or b"{}").get("message") or f"refused ({e.code})")
                    except ValueError:
                        return f"refused ({e.code})"
                self.token = None
            except Exception as e:  # noqa: BLE001
                return f"The dashboard does not answer ({type(e).__name__})."
        return "The dashboard refused the tray."


def training(root: Path = ROOT) -> str:
    """The training's state, as the dashboard's Programs line reads it."""
    from dashboard.training_page import training_summary_state

    st = training_summary_state(Path(root) / "state" / "auto_train.json")
    if runlock.is_locked(Path(root) / "state" / "training.lock") or st.get("state") == "running":
        return f"running ({st.get('step') or 'starting'})"
    return "idle"


def look(b: Optional[Dict[str, Any]]) -> str:
    """The dot's colour: amber when something needs a look, green while Live runs, else grey."""
    if b is None or any((b.get(k) or {}).get("stopping") for k in NAMES):
        return AMBER
    return GREEN if (b.get("live") or {}).get("running") else GREY


def picture(colour: str) -> Any:
    """The header's logo with the status dot in its free corner, large enough to read at 16 px."""
    from PIL import Image, ImageDraw
    try:
        img = Image.open(ROOT / "dashboard" / "logo-64.png").convert("RGBA")
    except (OSError, SyntaxError):   # missing or broken (a broken PNG is a SyntaxError): the dot alone, the tray still runs
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((35, 35, 63, 63), fill=colour, outline="#0b1220", width=3)
    return img


def lines(b: Optional[Dict[str, Any]], train: str) -> List[str]:
    """One line per program, for the tooltip and the top of the menu."""
    if b is None:
        return ["Dashboard off", f"Training: {train}"]
    said = lambda st: "stopping" if st.get("stopping") else "running" if st.get("running") else "off"  # noqa: E731
    return [f"{name}: {said(b.get(k) or {})}" for k, name in NAMES.items()] + [f"Training: {train}"]


def phone_url() -> str:
    """the address the dashboard's window used to print, for a phone at home or over the VPN (view only)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # sends nothing: it only asks Windows which address faces the network
        return f"http://{s.getsockname()[0]}:{first_start.port(ROOT)}/"
    except OSError:
        return ""
    finally:
        s.close()


def menu(b: Optional[Dict[str, Any]], train: str, phone: str = "") -> List[tuple]:
    """(label, what, enabled): what is an action name, a list of (label, action) for a sub menu, or None for a line."""
    out: List[tuple] = [(x, None, False) for x in lines(b, train)] + [("-", None, False), ("Open dashboard", "open", True), ("First setup", "setup", True)]
    if b is not None and phone:   # a line to read, not a button
        out.append((f"Phone, view only: {phone}", None, False))
    if b is None:
        out.append(("Start dashboard", "start_dashboard", True))
    else:
        live, demo, liq = (b.get(k) or {} for k in NAMES)
        out.append(("Stop Demo", "demo_stop", not demo.get("stopping")) if demo.get("running") else ("Start Demo", "demo_start", True))
        if demo.get("running"):   # two clicks
            out.append(("Restart Demo", [("Yes, restart Demo", "demo_restart")], not demo.get("stopping")))
        out.append(("Stop collector", "liq_stop", not liq.get("stopping")) if liq.get("running")
                   else ("Start collector", "liq_start", True))
        if liq.get("running"):
            out.append(("Restart collector", [("Yes, restart the collector", "liq_restart")], not liq.get("stopping")))
        if live.get("running"):   # two clicks: the sub menu, then its one item
            late = " (no valid approval waits, so Live would stay off: first Put on Live on the dashboard)" if live.get("start_problem") else ""
            out.append(("Stop Live", [("Yes, stop Live" + late, "live_stop")], not live.get("stopping")))
            out.append(("Restart Live... (stops it, then opens the dashboard: you type LIVE there)",
                        [("Yes, stop Live and open its page" + late, "live_restart")], not live.get("stopping")))
        else:   # never from here: the dashboard's Live page, where you type LIVE
            out.append(("Start Live... (opens the dashboard: you type LIVE there)", "open_live", True))
        # Restart only the dashboard, in two clicks, also while a round runs : the round is its own process, and a
        # stopped round resumes after its finished steps
        out.append(("Restart dashboard" if train == "idle" else "Restart dashboard (a running round may stop; it then continues later)",
                    [("Yes, restart", "restart")], True))
        out.append(("Stop dashboard", [("Yes, stop the dashboard", "dashboard_stop")], True) if train == "idle"
                   else ("Stop dashboard (not while a training round runs)", None, False))
    out.append(("Open dashboard log", "open_log", True))   # also when it is off: why it ended
    return out + [("-", None, False), ("Quit tray", "quit", True)]


def restart(desk: Desk, run: Callable[[Any], Any], wait: Callable[[float], Any] = time.sleep, back_s: int = 30) -> str:
    """The dashboard server alone: it ends itself (POST /api/shutdown, from this PC with the page's token), then
    The tray starts it again. Live, Demo, the collector and a training run on: they are their own programs.
    No process is looked up or ended from here."""
    said = desk.post("/api/shutdown", {"restart": True})   # the dashboard lets a restart through while a round runs
    if not said.startswith("The dashboard stops"):
        return said   # refused: say why
    for _ in range(10):   # its port free again before the new one starts
        if desk.bots() is None:
            break
        wait(1)
    desk.token = None   # the new dashboard gives a new one
    run(DASHBOARD)   # Run without a window.
    for _ in range(back_s):
        wait(1)
        if desk.bots() is not None:
            return "The dashboard is back."
    return f"Dashboard off: it did not come back within {back_s} s."


def bounce(desk: Desk, env: str, web: Callable[[str], Any], wait: Callable[[float], Any] = time.sleep,
           off_s: int = 120) -> str:
    """the page's Stop, then wait until the dashboard says it is off; then the page's Start (Demo, the collector)
    or, for Live, only its page, where the operator types LIVE."""
    said = desk.post("/api/bot/stop", {"env": env})
    for _ in range(off_s):
        b = desk.bots()
        st = (b or {}).get(env) or {}
        if b is not None and not st.get("running") and not st.get("stopping"):
            if env == "live":
                web(first_start.page(ROOT, "/?env=live"))
                return "Live is off. Its page is open: type LIVE there to start it again."
            return desk.post("/api/bot/start", {"env": env})
        wait(1)
    return f"{NAMES[env]} was not off within {off_s} s, so it was not started again ({said})"


def start(what: Any) -> Any:
    """A list: a program started without a window (the dashboard); else a file opened as Windows opens it."""
    if isinstance(what, list):
        return subprocess.Popen(what, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return os.startfile(what)


def stop_dashboard(desk: Desk) -> str:
    """the dashboard ends itself through the same /api/shutdown as Restart (refused while a round runs), and is
    not started again: Start dashboard in this menu brings it back."""
    said = desk.post("/api/shutdown", {})
    return "The dashboard is stopped. Start it again from this menu." if said.startswith("The dashboard stops") else said


def actions(desk: Desk, web: Callable[[str], Any] = webbrowser.open,
            run: Callable[[Any], Any] = start) -> Dict[str, Callable[[], Any]]:
    """What each menu item does. Live is only ever stopped from here; starting it is the dashboard's, with LIVE typed."""
    return {"open": lambda: web(first_start.page(ROOT)), "setup": lambda: web(first_start.page(ROOT, "/setup")),
            "open_live": lambda: web(first_start.page(ROOT, "/?env=live")),
            "demo_start": lambda: desk.post("/api/bot/start", {"env": "demo"}),
            "demo_stop": lambda: desk.post("/api/bot/stop", {"env": "demo"}),
            "liq_start": lambda: desk.post("/api/bot/start", {"env": "liquidations"}),
            "liq_stop": lambda: desk.post("/api/bot/stop", {"env": "liquidations"}),
            "live_stop": lambda: desk.post("/api/bot/stop", {"env": "live"}),
            "start_dashboard": lambda: run(DASHBOARD),   # Launch without a window.
            "restart": lambda: restart(desk, run),
            "dashboard_stop": lambda: stop_dashboard(desk),
            "open_log": lambda: run(str(LOG)) if LOG.exists() else "No dashboard log yet.",
            **{f"{k}_restart": (lambda env=env: bounce(desk, env, web))
               for k, env in (("demo", "demo"), ("liq", "liquidations"), ("live", "live"))}}


# Maintenance start through the tray. A tool's own Popen, or a Shell.Application it makes
# itself, starts inside the tool's process tree, which can end with the tool. The desktop view's
# own Shell.Application belongs to Explorer, so Explorer itself starts the fixed dashboard, as a double-click does. The
# route: FindWindowSW(SWC_DESKTOP) -> top-level browser -> active view -> its background object; it needs no open folder window.
DESKTOP_START_PS = r"""$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
[ComImport, Guid("85CB6900-4D95-11CF-960C-0080C7F4EE85"), InterfaceType(ComInterfaceType.InterfaceIsDual)]
public interface IShellWindowsX {
  void a1(); void a2(); void a3(); void a4(); void a5(); void a6(); void a7(); void a8();
  [return: MarshalAs(UnmanagedType.IDispatch)]
  object FindWindowSW([In, MarshalAs(UnmanagedType.Struct)] ref object loc, [In, MarshalAs(UnmanagedType.Struct)] ref object locRoot, int swClass, out int hwnd, int options);
}
[ComImport, Guid("6d5140c1-7436-11ce-8034-00aa006009fa"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IServiceProviderX { [return: MarshalAs(UnmanagedType.IUnknown)] object QueryService(ref Guid sid, ref Guid iid); }
[ComImport, Guid("000214E2-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IShellBrowserX {
  void b1(); void b2(); void b3(); void b4(); void b5(); void b6(); void b7(); void b8(); void b9(); void b10(); void b11(); void b12();
  IShellViewX QueryActiveShellView();
}
[ComImport, Guid("000214E3-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IShellViewX {
  void c1(); void c2(); void c3(); void c4(); void c5(); void c6(); void c7(); void c8(); void c9(); void c10(); void c11(); void c12();
  [return: MarshalAs(UnmanagedType.IUnknown)] object GetItemObject(uint item, ref Guid iid);
}
public static class OkxDesktopShell {
  [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] static extern IntPtr GetShellWindow();
  [DllImport("kernel32.dll")] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
  [DllImport("kernel32.dll")] static extern bool GetProcessTimes(IntPtr h, out long made, out long ended, out long kernel, out long user);
  [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
  [DllImport("kernel32.dll")] static extern void GetSystemTimeAsFileTime(out long now);
  public static uint OwnerPid, ShellPid;
  public static long OwnerMade;
  public static long Now() { long now; GetSystemTimeAsFileTime(out now); return now; }   // the clock process times use
  public static object View() {
    var sw = (IShellWindowsX)Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("9BA05972-F6A8-11CF-A442-00A0C90A8F39")));
    object loc = 0, root = null; int hwnd;   // CSIDL_DESKTOP, SWC_DESKTOP=8, SWFO_NEEDDISPATCH=1
    var disp = sw.FindWindowSW(ref loc, ref root, 8, out hwnd, 1);
    if (disp == null || hwnd == 0) throw new InvalidOperationException("no desktop");
    GetWindowThreadProcessId((IntPtr)hwnd, out OwnerPid);
    GetWindowThreadProcessId(GetShellWindow(), out ShellPid);
    IntPtr h = OpenProcess(0x1000, false, OwnerPid); long x;   // PROCESS_QUERY_LIMITED_INFORMATION
    bool read = h != IntPtr.Zero && GetProcessTimes(h, out OwnerMade, out x, out x, out x);
    if (h != IntPtr.Zero) CloseHandle(h);
    if (!read) throw new InvalidOperationException("the desktop's process cannot be read");
    Guid sid = new Guid("4C96BE40-915C-11CF-99D3-00AA004AE837"), iidBrowser = typeof(IShellBrowserX).GUID;
    var browser = (IShellBrowserX)((IServiceProviderX)disp).QueryService(ref sid, ref iidBrowser);
    Guid iidDispatch = new Guid("00020400-0000-0000-C000-000000000046");
    return browser.QueryActiveShellView().GetItemObject(0, ref iidDispatch);   // SVGIO_BACKGROUND
  }
}
'@
$view = [OkxDesktopShell]::View()
$owner = [OkxDesktopShell]::OwnerPid
$e = Get-CimInstance Win32_Process -Filter "ProcessId=$owner" -Property ProcessId,Name,SessionId
if (-not $e -or $e.Name -ne 'explorer.exe' -or $owner -ne [OkxDesktopShell]::ShellPid -or
    $e.SessionId -ne [Diagnostics.Process]::GetCurrentProcess().SessionId) { throw 'the view is not this session''s desktop Explorer' }
$before = [OkxDesktopShell]::Now()
$view.Application.ShellExecute($env:OKX_DESK_FILE, $env:OKX_DESK_ARGS, $env:OKX_DESK_DIR, 'open', 0)
'asked'
ConvertTo-Json -Compress -InputObject ([ordered]@{taken = [int]$owner; created = [long][OkxDesktopShell]::OwnerMade; before = [long]$before})
"""
START_S, BACK_S, EXISTING_S = 60, 90, 30
EPOCH_FT, FT_S = 116444736000000000, 10_000_000   # FILETIME of 1970-01-01 UTC; FILETIME units per second
BODY_MAX, HEAD_MAX = 8_000_000, 65_536   # bytes of /api/training read at most: body, headers
HEADER = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+:[\t\x20-\x7e\x80-\xff]*")   # RFC 9110 token, then a clean value
SERVES_IPV4 = ("127.0.0.1", "0.0.0.0")   # IPv4 listeners that take 127.0.0.1; an IPv6 one is never assumed to
# What the running dashboard imports or serves: changed after it started, it runs older code than the folder has
CODE = ("dashboard_server.py", "dashboard_data.py", "tools/training_page.py", "dashboard/release.txt")   # required
CODE_DIR, CODE_SUFFIXES = "dashboard", (".py", ".html")   # and every such file in it
# One whole lifecycle line of dashboard/server.py's _lifecycle (with its created= FILETIME); a fragment never counts
LIFECYCLE = re.compile(rb"^--- dashboard (\S[^\r\n]*?) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) pid=(\d+) ppid=(\d+) "
                       rb"created=(\d+)((?: [a-z_]+=\S*)*) ---\r?$", re.M)   # any event: "error SystemExit" too


def powershell(script: str, env: Dict[str, str], timeout: float = 30) -> "subprocess.CompletedProcess[str]":
    """A fixed script of this module, its values in the environment (never in the script text), UTF-8 both ways."""
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                           "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n" + script],
                          env={**os.environ, **env}, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def port_taken() -> bool:
    """True when something accepts on 127.0.0.1:8770; False only for a definite refusal (nothing listens). Any other
    error (denied, timed out, unknown) raises, so the caller refuses and never starts on a guess."""
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=5).close()   # Windows retries a refusal for 2.02 s
        return True
    except ConnectionRefusedError:
        return False


def served_release(timeout: float, port: int = PORT, clock: Callable[[], float] = time.monotonic) -> Optional[str]:
    """The release marker the dashboard on 127.0.0.1 serves on /api/training ("<build> <name>", plus " (old code:
    Dashboard)" when it says so itself), or None. One plain HTTP/1.0 GET with Connection: close on its own socket (no
    proxy, no redirect followed). The dashboard (BaseHTTPRequestHandler, HTTP/1.0) closes after its answer, so the
    answer is read to its end, every receive waiting only for the time left: then headers of at most HEAD_MAX bytes,
    status 200, exactly one Content-Length, no transfer or content encoding, and a body of exactly that length (at
    most BODY_MAX) with a well-formed version, all checked by the timeout. However the bytes arrive, the same answer
    gives the same result; a server that keeps the connection open gets None. The marker is read from disk per
    request: it never proves by itself which code runs."""
    end = clock() + timeout
    buf = b""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
            s.settimeout(max(0.001, end - clock()))
            s.sendall(b"GET /api/training HTTP/1.0\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n" % port)
            while True:
                left = end - clock()
                if left <= 0:
                    return None
                s.settimeout(left)
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
                cut = buf.find(b"\r\n\r\n")
                if cut > HEAD_MAX or (cut < 0 and len(buf) > HEAD_MAX + 3) or len(buf) > HEAD_MAX + 4 + BODY_MAX:
                    return None   # headers or answer too long, whatever the split
        head, sep, body = buf.partition(b"\r\n\r\n")
        if not sep or _framed(head) != len(body):
            return None
        v = json.loads(body, parse_constant=_no_constant).get("version")
        if not isinstance(v, dict) or type(v.get("build")) is not int or v["build"] < 1 \
                or not isinstance(v.get("name"), str) or not v["name"] or not isinstance(v.get("old"), list) \
                or not all(isinstance(x, str) for x in v["old"]):
            return None
        said = f"{v['build']} {v['name']}" + (" (old code: Dashboard)" if "Dashboard" in v["old"] else "")
    except Exception:  # noqa: BLE001  off, cut off, undecodable, too deep (RecursionError) or not an object: closed
        return None
    return said if clock() <= end else None


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not JSON")   # the dashboard never sends NaN or Infinity


def _framed(head: bytes) -> int:
    """The body length a 200 answer's headers frame exactly, else -1 (also for any malformed header line)."""
    status, *fields = head.split(b"\r\n")
    if not re.fullmatch(rb"HTTP/1\.[01] 200 [\t\x20-\x7e\x80-\xff]*", status) \
            or not all(HEADER.fullmatch(f) for f in fields):
        return -1   # a stray CR or LF, a control character, a malformed or folded field name
    pairs = [(n.lower(), v.strip(b" \t")) for n, v in (f.split(b":", 1) for f in fields)]
    sizes = [v for n, v in pairs if n == b"content-length"]
    names = {n for n, _ in pairs}
    if len(sizes) != 1 or not re.fullmatch(rb"[0-9]{1,9}", sizes[0]) or int(sizes[0]) > BODY_MAX \
            or b"transfer-encoding" in names or b"content-encoding" in names:
        return -1
    return int(sizes[0])


def installed_release() -> str:
    try:
        return (ROOT / "dashboard" / "release.txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def _kernel() -> Any:
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32")   # its own instance: no argtypes change for other users of kernel32
    k.CreateToolhelp32Snapshot.restype, k.OpenProcess.restype = w.HANDLE, w.HANDLE
    k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    k.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
    k.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)]
    k.CloseHandle.argtypes = [w.HANDLE]
    return k


def windows_look(port: int = PORT) -> Dict[str, Any]:
    """Windows' own tables, read-only: the IPv4 listeners on the port {rows: [[address, pid]]} and every process
    {procs: {pid: [ppid, name]}}, with made(pid) -> (creation FILETIME, exe) or None for a process that is gone."""
    import ctypes
    import struct
    from ctypes import wintypes as w
    size, iphlp = w.DWORD(0), ctypes.WinDLL("iphlpapi")
    for _ in range(4):   # the table can grow between the size question and the read
        buf = ctypes.create_string_buffer(max(size.value, 4))
        err = iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, socket.AF_INET, 3, 0)   # OWNER_PID_LISTENER
        if err != 122:
            break
    if err:
        raise OSError(err, "GetExtendedTcpTable")
    rows = []
    for i in range(struct.unpack_from("<I", buf, 0)[0]):
        _state, addr, lport, _ra, _rp, pid = struct.unpack_from("<6I", buf, 4 + 24 * i)
        if socket.ntohs(lport & 0xFFFF) == port:
            rows.append([socket.inet_ntoa(struct.pack("<I", addr)), pid])

    class Entry(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD), ("heap", ctypes.c_size_t),
                    ("module", w.DWORD), ("threads", w.DWORD), ("ppid", w.DWORD), ("base", w.LONG), ("flags", w.DWORD),
                    ("exe", w.WCHAR * 260)]
    k, procs = _kernel(), {}
    snap = k.CreateToolhelp32Snapshot(2, 0)   # TH32CS_SNAPPROCESS
    if snap in (None, ctypes.c_void_p(-1).value):
        raise OSError("CreateToolhelp32Snapshot")
    try:
        e = Entry(size=ctypes.sizeof(Entry))
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            procs[e.pid] = [e.ppid, e.exe]
            ok = k.Process32NextW(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)

    def made(pid: int) -> Optional[tuple]:
        h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            t = [w.FILETIME() for _ in range(4)]
            name, n = ctypes.create_unicode_buffer(32768), w.DWORD(32768)
            if not k.GetProcessTimes(h, *(ctypes.byref(x) for x in t)) or not k.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(n)):
                return None
            return t[0].dwHighDateTime << 32 | t[0].dwLowDateTime, name.value
        finally:
            k.CloseHandle(h)
    return {"rows": sorted(rows), "procs": procs, "made": made}


def listener(look: Callable[[], Dict[str, Any]] = windows_look) -> Dict[str, Any]:
    """{rows, owner, chain}: owner is the one pid among IPv4 listeners serving 127.0.0.1 (else None), chain that pid and
    its parents while they are pythonw, up to and with the first other one; a parent that is gone, unreadable or made
    after its child (its pid reused) ends the chain. {} when Windows cannot be read."""
    try:
        got = look()
        owners = sorted({pid for addr, pid in got["rows"] if addr in SERVES_IPV4})
        chain: List[Dict[str, Any]] = []
        pid = owners[0] if len(owners) == 1 else 0
        while pid and len(chain) < 6 and pid in got["procs"]:
            ppid, name = got["procs"][pid]
            made = got["made"](pid)
            if made is None or (chain and made[0] > chain[-1]["created"]):
                break
            chain.append({"pid": pid, "ppid": ppid, "name": name, "created": made[0], "exe": made[1]})
            if not name.lower().startswith("pythonw"):
                break
            pid = ppid
        return {"rows": got["rows"], "owners": owners, "chain": chain}
    except Exception:  # noqa: BLE001  unreadable: never a guess
        return {}


def listened(pid: int, created: int) -> Optional[Dict[str, Any]]:
    """The last whole lifecycle line of process (pid, created) in this desk's dashboard log, when it is its
    "listening" line: {ppid, address}; else None (no line, it stopped, restarts or failed since, or one of its lines
    has an impossible date). A log that exists but cannot be read raises OSError. Only a dashboard_server.py started
    from this desk's folder writes there."""
    last = None
    for name in ("dashboard_console_old.log", "dashboard_console.log"):   # older first: the newest line wins
        try:
            text = (ROOT / "logs" / name).read_bytes()
        except FileNotFoundError:
            continue   # absent is no evidence; any other read error raises: unreadable evidence never confirms
        for m in LIFECYCLE.finditer(text):
            if int(m[3]) == pid and int(m[5]) == created:
                try:
                    datetime.strptime(m[2].decode(), "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    return None   # an impossible date in its own record: damaged, so no evidence
                last = m
    if last is None or last[1] != b"listening":
        return None
    extra = dict(f.split(b"=", 1) for f in last[6].split())
    if set(extra) != {b"address"}:
        return None
    return {"ppid": int(last[4]), "address": extra[b"address"].decode("ascii", "replace")}


def known_sources() -> None:
    """Each known source (CODE) is a regular file this account can open (opened, never read); else OSError."""
    for name in CODE:
        f = ROOT / name
        if not stat.S_ISREG(f.stat().st_mode):
            raise IsADirectoryError(f"{name} is not a regular file")
        with open(f, "rb"):
            pass


def fresh(created: int) -> List[str]:
    """The dashboard's files changed after its process was made: it then runs or serves older code than the folder.
    Listed and stat'ed strictly (Path.glob would skip what it cannot read): a known source that is missing, not a
    regular file or cannot be opened, an unreadable dashboard folder or entry raises OSError, so a hidden newer file
    never passes. Only the known sources (CODE) are opened, and none is read; other entries give metadata only."""
    started = (created - EPOCH_FT) / FT_S
    known_sources()
    with os.scandir(ROOT / CODE_DIR) as entries:   # the rest: names and file times only, any letter case
        files = [ROOT / n for n in CODE] + [Path(e.path) for e in entries if e.name.lower().endswith(CODE_SUFFIXES)]
    newer = set()
    for f in files:
        st = f.stat()
        if stat.S_ISREG(st.st_mode) and st.st_mtime > started:
            newer.add(str(f.relative_to(ROOT)))
    return sorted(newer)



def identity(seen: Dict[str, Any], me: int, ack: Optional[Dict[str, Any]] = None) -> str:
    """'' when 127.0.0.1:8770 has one owner and it is this desk's dashboard: its last lifecycle line in this desk's
    log, for that exact process (pid and creation FILETIME), is "listening" on an address it holds, from its parent
    (same ppid, readable, made before it); this desk's.venv pythonw among them; not this caller; no dashboard file
    newer than it. With ack (a start of ours): above the.venv pythonw stands exactly that Explorer (pid, creation
    FILETIME, this Windows' explorer.exe), and the.venv pythonw was made at or after the ask (exact FILETIMEs)."""
    owners, chain = seen.get("owners"), seen.get("chain") or []
    if not seen:
        return f"port {PORT}'s owner could not be read"
    if len(owners or []) != 1:
        return f"port {PORT} has {'no single' if owners else 'no'} IPv4 owner serving 127.0.0.1 ({owners or 'none'})"
    if not chain or chain[0]["pid"] != owners[0]:
        return f"port {PORT}'s owner {owners[0]} could not be read"
    if len(chain) < 2 or chain[1]["pid"] != chain[0]["ppid"]:
        return f"the parent (pid {chain[0]['ppid']}) of port {PORT}'s owner is gone or unreadable"
    try:
        log = listened(chain[0]["pid"], chain[0]["created"])
    except OSError as e:
        return f"this desk's dashboard log could not be read ({type(e).__name__})"
    host, _, port = (log or {}).get("address", "").rpartition(":")
    if log is None or log["ppid"] != chain[0]["ppid"] or port != str(PORT) or host not in SERVES_IPV4             or [host, owners[0]] not in seen["rows"]:
        return f"no listening line of this process (pid {owners[0]}) in this desk's dashboard log matches it"
    venv = os.path.normcase(str(ROOT / ".venv" / "Scripts" / "pythonw.exe"))
    exes = [os.path.normcase(p["exe"]) for p in chain]
    if venv not in exes:
        return "it does not run from this desk's .venv"
    if any(p["pid"] == me for p in chain):
        return "the dashboard is a child of this caller"
    newer = fresh(chain[0]["created"])
    if newer:
        return f"files changed after it started, so it may run older code: {', '.join(newer)}"
    if ack:
        if ack["created"] > ack["before"]:
            return f"Explorer {ack['taken']} was made after the start was asked"
        top = exes.index(venv) + 1
        parent = chain[top] if top < len(chain) else {}
        system = os.path.normcase(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe"))
        if (parent.get("pid"), parent.get("created")) != (ack["taken"], ack["created"]) \
                or os.path.normcase(parent.get("exe") or "") != system:
            return f"its parent is {parent.get('name')} (pid {parent.get('pid')}), not the desktop Explorer {ack['taken']}"
        if chain[top - 1]["created"] < ack["before"]:
            return "the .venv pythonw was made before the start was asked"
    return ""


def explorer_ack(stdout: str) -> Optional[Dict[str, Any]]:
    """The start script's answer: {taken: Explorer pid, created: its creation FILETIME, before: the ask's FILETIME}."""
    try:
        ack = json.loads((stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
    if not isinstance(ack, dict) or any(type(ack.get(k)) is not int or ack[k] < 1 for k in ("taken", "created", "before")):
        return None
    return ack


def lineage(chain: List[Dict[str, Any]]) -> str:
    return " <- ".join(f"{p.get('name')} {p.get('pid')}" for p in chain)


def within(read: Callable[[], Any], deadline: float, clock: Callable[[], float]) -> Any:
    """read when it ends by the deadline; else TimeoutError. Only read-only observation runs here (Windows' tables,
    the log and file times), never a start: Windows cannot cancel a stuck table or file read, so a late one is left
    to end on its own in a daemon thread, changing nothing, and its result is ignored."""
    box: Dict[str, Any] = {}

    def go() -> None:
        try:
            box["value"] = read()
        except Exception as e:  # noqa: BLE001  handed to the caller
            box["error"] = e
    worker = threading.Thread(target=go, name="desk-check", daemon=True)
    worker.start()
    worker.join(max(0.0, deadline - clock()))
    if worker.is_alive() or clock() > deadline:
        raise TimeoutError
    if "error" in box:
        raise box["error"]
    return box["value"]


def confirm(served: Callable[[float], Optional[str]], look: Callable[[], Dict[str, Any]], want: str,
            wait: Callable[[float], Any], clock: Callable[[], float], deadline: float, me: int,
            ack: Optional[Dict[str, Any]] = None) -> tuple:
    """(why not, served, chain), all by the deadline: the installed marker served, then the listener, the marker again,
    and the listener again with identity, which must be the same rows and processes. HTTP and every read-only
    observation wait only for the time left; anything later does not count."""
    late = "the checks did not finish by the deadline"
    got = None
    while (left := deadline - clock()) > 0:
        got = served(min(15.0, left))
        if got == want:
            break
        wait(min(1.0, max(0.0, deadline - clock())))
    else:
        return f"by the deadline it served {got or 'nothing'}, installed is {want}", got, []
    try:
        seen = within(lambda: listener(look), deadline, clock)
        left = deadline - clock()
        again = served(min(15.0, left)) if left > 0 else None
        if deadline - clock() <= 0:
            return late, got, []
        after, why = within(lambda: (lambda a: (a, identity(a, me, ack)))(listener(look)), deadline, clock)
    except TimeoutError:
        return late, got, []
    except OSError as e:   # a file or table that vanished or is locked mid-check: no evidence
        return f"the checks could not read what they need ({type(e).__name__})", got, []
    if again != want:
        return f"its answer did not hold (it then served {again or 'nothing'})", got, []
    if not seen or not after:
        return identity({}, me), got, []
    pin = lambda s: (s.get("rows"), [(p["pid"], p["created"]) for p in s.get("chain") or []])  # noqa: E731
    if pin(seen) != pin(after):
        return f"port {PORT}'s listener or process changed during the check", got, after.get("chain") or []
    return why, got, after.get("chain") or []


def desktop_dashboard(ps: Callable[..., Any] = powershell, taken: Callable[[], bool] = port_taken,
                      served: Callable[[float], Optional[str]] = served_release, wait: Callable[[float], Any] = time.sleep,
                      clock: Callable[[], float] = time.monotonic, back_s: float = BACK_S,
                      look: Callable[[], Dict[str, Any]] = windows_look) -> tuple:
    """(exit code, message). One start, never a retry, watch or stop. A dashboard already on the port counts only
    when identity confirms it and it serves the installed marker; anything else refuses. Without this session's
    desktop Explorer nothing starts. Every step, the first probe included, ends by one monotonic deadline. Survival
    after the caller ends needs a later run from a new session."""
    begun = clock()
    pythonw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
    def first() -> tuple:   # read-only, so a late one may be left running; it decides nothing
        release, port_busy = installed_release(), taken()
        if release and not port_busy:
            known_sources()   # before Explorer is ever asked; freshness checks them again later
        return release, port_busy, pythonw.is_file()
    try:
        want, busy, venv = within(first, begun + min(EXISTING_S, back_s), clock)
    except TimeoutError:
        return 1, "The first checks (release file, port, sources, venv) did not finish in time. Nothing started."
    except OSError as e:
        return 1, f"The first checks could not read what they need ({type(e).__name__}). Nothing started."
    if not want:
        return 1, "dashboard/release.txt is missing: nothing to check a dashboard against. Nothing started."
    me = os.getpid()
    if busy:
        why, got, chain = confirm(served, look, want, wait, clock, begun + EXISTING_S, me)
        if why:
            return 1, f"Port {PORT} is in use and not confirmed: {why}. Nothing started or stopped."
        return 0, (f"This desk's dashboard already runs and serves {got} (installed {want}), with no dashboard file "
                   f"newer than its process; process {lineage(chain)}. Nothing started. Who started it, and whether "
                   "it outlives that, is not judged here.")
    deadline = begun + back_s
    if not venv:   # Explorer would show an error dialog on the operator's desktop
        return 1, f"{pythonw} is missing. Nothing started."
    if deadline - clock() <= 1:
        return 1, "No time was left for a start. Nothing started."
    args = subprocess.list2cmdline([str(ROOT / "dashboard_server.py"), "--console-log", "--no-browser"])
    try:
        ran = ps(DESKTOP_START_PS, {"OKX_DESK_FILE": str(pythonw), "OKX_DESK_ARGS": args, "OKX_DESK_DIR": str(ROOT)},
                 timeout=min(START_S, deadline - clock()))
    except subprocess.TimeoutExpired:
        return 1, ("The desktop start gave no answer in time; the dashboard may still come up. Nothing is retried: run "
                   "this again in a minute to check.")
    except (OSError, subprocess.SubprocessError):
        ran = None
    asked = ran is not None and "asked" in (ran.stdout or "").splitlines()   # printed right after ShellExecute
    ack = explorer_ack(ran.stdout) if asked and ran.returncode == 0 else None
    if ack is None:
        if asked:   # Explorer was asked but the script failed after or its answer cannot be checked: never retry
            return 1, ("The desktop start ran but its Explorer answer could not be checked; the dashboard may come "
                       "up. Nothing is retried: run this again in a minute to check.")
        return 1, "This session's desktop Explorer did not take the start (no signed-in desktop, or it refused). Nothing else was tried."
    why, got, chain = confirm(served, look, want, wait, clock, deadline, me, ack)
    if why:
        return 1, f"Explorer {ack['taken']} was asked to start the dashboard, but it is not confirmed: {why}. Nothing was stopped."
    return 0, (f"The dashboard serves {got} (installed {want}), with no dashboard file newer than its process, started "
               f"by this session's desktop Explorer: {lineage(chain)}. Survival after this caller ends is not proven "
               "here: run this again from a new session; it then reports the same pids.")


def main() -> int:
    if sys.argv[1:] == ["--desktop-dashboard"]:
        code, said = desktop_dashboard()
        print(said)
        return code
    lock = runlock.acquire(runlock.lock_path("tray", ROOT))
    if lock is None:
        return 0   # a tray already runs
    import pystray

    desk, stop = Desk(), threading.Event()
    todo = actions(desk)
    icon = pystray.Icon("open_trading_engine", picture(AMBER), "Open Trading Engine")

    def do(name: str) -> Callable[..., None]:
        def go(*_a: Any) -> None:
            if name == "quit":
                stop.set()
                icon.stop()
                return

            def work() -> None:
                said = todo[name]()
                if isinstance(said, str) and said:
                    try:
                        icon.notify(said[:250], "Open Trading Engine")
                    except Exception:  # noqa: BLE001  a message only
                        pass
                refresh()
            threading.Thread(target=work, daemon=True).start()
        return go

    def build(b: Optional[Dict[str, Any]], train: str) -> Any:
        items = []
        for label, what, on in menu(b, train, phone_url() if first_start.phone(ROOT) else ""):
            if label == "-":
                items.append(pystray.Menu.SEPARATOR)
            elif isinstance(what, list):
                items.append(pystray.MenuItem(label, pystray.Menu(*[pystray.MenuItem(x, do(a)) for x, a in what]), enabled=on))
            else:
                items.append(pystray.MenuItem(label, do(what) if what else None, enabled=on and what is not None))
        return pystray.Menu(*items)

    def refresh() -> None:
        b, train = desk.bots(), training()
        icon.icon = picture(look(b))
        icon.title = "Open Trading Engine\n" + "\n".join(lines(b, train))[:105]   # Windows keeps 127 characters
        icon.menu = build(b, train)
        icon.update_menu()

    def loop(_icon: Any) -> None:
        while not stop.is_set():
            try:
                icon.visible = True   # Windows refuses it while there is no taskbar: the next look tries again
                refresh()
            except Exception:  # noqa: BLE001  the next look tries again
                pass
            stop.wait(POLL_S)

    try:
        icon.run(loop)
    finally:
        runlock.release(lock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
