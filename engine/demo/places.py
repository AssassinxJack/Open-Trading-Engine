"""Reserve Demo slots for designated accounts and keep an account for every finished round.

A finished round's account is retried until it exists and is kept when a newer round completes.
best.json identifies the best round. The training champion is used until a round passes the exam."""
import hashlib
import json
import time
from pathlib import Path

from engine.core.state import atomic_write

PLAIN = None   # the third place, for example "squeeze fut 10x". Empty until a strategy passed the entry test and the owner names it
ROUNDS = Path("logs") / "paper_lab" / "round_places.json"   # written by Demo for Training's page: the round accounts that stand or stood, and why the others do not yet
ASKED = Path("logs") / "paper_lab" / "all_strategies_asked.json"
BEST = Path("logs") / "training" / "compass" / "best.json"   # written by the replacing rule alone (engine/learning/best_model.py)
CHAMPION = Path("models") / "lightgbm_all_auto_bodem.txt"


def place(account):
    name, strategy = account["name"], account.get("strategy")
    if name == PLAIN:
        return "plain"
    if account.get("selector_model") and account.get("selector_mode") == "learn":
        return "live"
    if account.get("challenger") and " champion-" in name and account.get("exit_variant") and not account.get("exit_test"):
        return {"breakout": "best", "all": "all strategies"}.get(strategy)
    return None   # a round's account asks for no place: every finished round has one


def free(root, accounts, account):
    """Whether this account may be made now: it has a place, and nobody stands there. The best model's is always the present
    champion's own: the one before it goes when this one runs (paper_lab.make_room)."""
    at = place(account)
    if at == "best":
        return account.get("model_hash") == champion(root) and (best_round(root) is None or all(place(a) != at for a in accounts))
    if at is None or at == "all strategies" and not (Path(root) / ASKED).exists():
        return False
    return all(place(a) != at for a in accounts)


def champion(root):
    """The short hash of Training's champion file, as its account's model_hash has it. None without one."""
    try:
        return hashlib.sha256((Path(root) / CHAMPION).read_bytes()).hexdigest()[:8]
    except OSError:
        return None


def best_round(root):
    """The account id best.json names; None without that file. "unreadable" is no account, so it makes and closes nothing."""
    try:
        return json.loads((Path(root) / BEST).read_bytes())["demo_account"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        return "unreadable"


def active(accounts):
    return [a for a in holding(accounts) if not a.get("model_fault")]


def holding(accounts):
    """Every account that has a place: also one whose model can not be read for a moment, because it comes back."""
    return [a for a in accounts if not (a.get("drain_only") or a.get("retiring") or a.get("blown"))]


def without_account(root, now_ms):
    """[(round, when its training ended, why, whether that is a fault by now)]: the rounds of the engine whose account does not stand in Demo yet. Until then such a round is not finished."""
    from engine.demo import round_accounts

    root = Path(root)
    try:
        saved = json.loads((root / ROUNDS).read_bytes())
        stands, told = set(saved["stands"]), dict(saved["waits"])
    except FileNotFoundError:
        stands, told = set(), {}
    except (OSError, ValueError, KeyError, TypeError):
        stands, told = set(), {"all rounds": "Demo's list of its round accounts can not be read"}
    out = []
    for path in (root / BEST).parent.glob("*/completed.json"):
        ident, at = path.parent.name, None
        try:
            record = json.loads(path.read_bytes())
            if not record.get("engine") or round_accounts.manifest_path(root, ident).stem in stands:
                continue
            if type(record["completed_ms"]) is not int or not 0 < record["completed_ms"] < 4_102_444_800_000:
                raise ValueError("no time in it")
            at, why = record["completed_ms"], told.pop(ident, None)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            why = f"its completion record can not be read ({type(error).__name__})"
        out.append((ident, at, why or "Demo makes it within a minute when it runs.", bool(why) or now_ms - at >= 300_000))
    return sorted([*out, *((ident, None, why, True) for ident, why in told.items())], key=lambda one: (-(one[1] or 0), one[0]))


def ask(root):
    atomic_write(Path(root) / ASKED, json.dumps({"asked_ms": int(time.time() * 1000)}))
