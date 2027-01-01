"""Position count limits in Demo and Live. No model or training round
changes them. Not in risk.py or config.py: those are part of Training's code fingerprint. A position above a limit is never
closed for it, only a new one is refused."""
MAX_OPEN = 10      # Paper and exam ceiling. Also caps saved Live models. Live's risk.max_positions defaults to 3.
MAX_ONE_WAY = 6    # Shared by Demo and Live.


def refusal(sides, side, most=None):
    """Why no position on `side` ("long" or "short") may be added to the open `sides`, or None. A side of None is not known
    and counts as the same one. most: also refuse at this many open."""
    if most and len(sides) >= most:
        return f"{len(sides)} positions open, at most {most} allowed"
    same = sum(s in (side, None) for s in sides)
    return f"{same} {side} positions open, at most {MAX_ONE_WAY} in one direction" if same >= MAX_ONE_WAY else None
