"""Run public market downloads independently of dashboard requests and Training."""

import threading
import time

from dashboard import gear_store
from engine.market import dashboard_feeds


DAY_S = 24 * 60 * 60


class MarketDownloads:
    def __init__(self, root):
        self.root = root
        self._lock = threading.Lock()
        self._running = False
        self._attempted_s = 0
        self._checked_s = None   # when the daily check last looked; None: it has not run in this dashboard
        self._looking = False   # a look is going on now; the CMOM part can take minutes
        self._error = None

    def cmom_enabled(self):
        return gear_store.value(self.root, "market_downloads", "cmom")

    def set_cmom_enabled(self, enabled):
        gear_store.change(self.root, "market_downloads", "cmom", enabled, who="this PC", local=True)

    def status(self):
        with self._lock:
            running, error = self._running, self._error
        report = {**dashboard_feeds.status(self.root), "running": running, "refresh_error": error,
                  "daily": gear_store.value(self.root, "market_downloads", "daily"), "checked_s": self._checked_s, "looking": self._looking}
        enabled = self.cmom_enabled()
        coverage = {}
        if enabled:
            from engine.market import cmom_prepare

            now = int(time.time() * 1000)
            try:
                coverage = cmom_prepare.coverage_status(Path(self.root) / "data/klines", now)
            except (OSError, ValueError, TypeError):
                coverage = {"status": "unavailable", "issues": ["Cannot read local CMOM coverage"]}
        report["cmom_daily"] = {**coverage, "enabled": enabled, "status": coverage.get("status", "disabled")}
        return report

    def start(self, *, last_update_s=None):
        """Return immediately. A scheduled attempt also respects manual attempts and saved coverage."""
        with self._lock:
            now = time.time()
            if self._running or (last_update_s is not None and now - max(last_update_s, self._attempted_s) < DAY_S):
                return False
            threading.Thread(target=self._refresh, name="market-downloads", daemon=True).start()
            self._running = True
            self._attempted_s = now
            self._error = None
            return True

    def _refresh(self):
        error = None
        try:
            dashboard_feeds.refresh(self.root, incremental=True)
        except Exception as exc:
            error = f"Market downloads failed ({type(exc).__name__})."
        finally:
            with self._lock:
                self._error = error
                self._running = False

    def watch(self, stop):
        while not stop.is_set():
            self._looking = True
            try:
                self._look(stop)
            finally:
                self._looking = False
            stop.wait(60 - time.time() % 60)

    def _look(self, stop):
        cmom_enabled = self.cmom_enabled()
        if cmom_enabled:
            from engine.market import cmom_prepare

            try:
                cmom_prepare.tick(self.root, stopped=lambda: stop.is_set() or not self.cmom_enabled())
            except (OSError, ValueError, TypeError) as error:
                print(f"CMOM daily preparation could not save coverage ({error})", flush=True)
        self._checked_s = time.time()   # now the gold and M2 part really looks
        try:
            last_update_s = dashboard_feeds.status(self.root).get("updated_s") or 0
        except (OSError, ValueError):
            last_update_s = 0
        if not stop.is_set() and gear_store.value(self.root, "market_downloads", "daily"):
            self.start(last_update_s=last_update_s)
