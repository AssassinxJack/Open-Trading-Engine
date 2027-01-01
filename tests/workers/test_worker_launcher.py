"""Offline checks for pool configuration and discovery."""
import hashlib
from pathlib import Path

import pytest
from workers import launcher as ln


def test_worker_off_without_coordinator_setting(monkeypatch):
    monkeypatch.delenv("OTE_WORKER_COORDINATORS", raising=False)
    with pytest.raises(ValueError, match="Remote workers are off"):
        ln.pool_discover(Path("fixture"))


@pytest.mark.parametrize(("results", "message"), [
    ([("enrollment", "a"), ("operating", "a")], "addresses disagree"),
    ([("operating", "a"), ("operating", "b")], "addresses disagree"),
    ([(None, "a")], "unknown mode"),
    ([ConnectionRefusedError()], "offline or unreachable"),
])
def test_b375_discovery_refuses_ambiguous_offline_or_unknown_coordinator(monkeypatch, results, message):
    class Client:
        def __init__(self, address, ca, *, timeout):
            self.result = results[int(address)]
            self.peer = None

        def request(self, method, path):
            assert (method, path) == ("GET", "/mode")
            if isinstance(self.result, OSError):
                raise self.result
            mode, self.peer = self.result
            return {"mode": mode}

    monkeypatch.setenv("OTE_WORKER_COORDINATORS", ",".join(map(str, range(len(results)))))
    monkeypatch.setattr(ln, "PoolClient", Client)
    with pytest.raises(ValueError, match=message):
        ln.pool_discover(Path("fixture"))


@pytest.mark.parametrize("status", ["rejected", "expired", "revoked"])
def test_b375_pair_refusal_is_distinct_and_never_uses_client_certificate(monkeypatch, capsys, status):
    import ssl

    from tools.worker_farm import resources

    monkeypatch.setattr(ln, "enrollment_request", lambda *_: {"certificate": "fixture"})
    monkeypatch.setattr(ssl, "PEM_cert_to_DER_cert", lambda _: b"fixture")
    monkeypatch.setattr(resources, "_memory", lambda: (16, 8))
    fingerprint = hashlib.sha256(b"fixture").hexdigest()

    class Client:
        def __init__(self, host, ca, identity=None, **options):
            assert host == "fixture" and identity is None and options["pin"] == "a" * 64

        def request(self, method, path, body):
            assert (method, path) == ("POST", "/join")
            return {"status": status, "fingerprint": fingerprint}

    monkeypatch.setattr(ln, "PoolClient", Client)
    assert ln.pool_pair(Path("fixture"), (), ("enrollment", "fixture", "a" * 64)) == 1
    assert f"Pairing {status}." in capsys.readouterr().out


def b363_results(self, client, index):
    """Reproduce how an older desktop launcher collects results."""
    import shutil
    import tempfile
    import zipfile

    role = index["lane"]
    for folder in sf.lane(self.share, role, "outbox").glob("*.done"):
        attempt = folder.name.removesuffix(".done")
        if not sf._POOL_LEASE.fullmatch(attempt + ".json"):
            continue
        uploaded = folder.with_suffix(".uploaded")
        if uploaded.is_file():
            if f"{attempt}.json" not in index["entries"]:
                shutil.rmtree(sf.beneath(folder.parent, folder.name))
                uploaded.unlink(missing_ok=True)
            continue
        receipt = sf.read(sf.beneath(folder, sf.RECEIPT))
        with tempfile.TemporaryFile(dir=self.local) as file:
            with zipfile.ZipFile(file, "w") as archive:
                archive.write(sf.beneath(folder, sf.RECEIPT), sf.RECEIPT)
                for name in receipt.get("files", {}):
                    archive.write(sf.beneath(folder, f"files/{name}"), f"files/{name}")
            file.seek(0)
            client.request("PUT", f"/result/{attempt}", file)
        uploaded.touch()


class Child:
    def __init__(self, argv, code=None):
        self.argv, self.code = argv, code
        self.release = next(p for p in argv[3].replace("\\", "/").split("/") if p.startswith("b175-"))

    def poll(self):
        return self.code

    def terminate(self):
        raise AssertionError("the launcher never kills a runner")
