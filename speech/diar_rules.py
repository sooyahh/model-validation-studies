"""Label-free two-speaker rules. No statistics or models are estimated here."""

SR = 8000


def assignment(scores):
    """No reference roles or evaluation-derived decision threshold."""
    threshold = tuple(-1 if z is None else int(z > 0) for z in scores)
    if None in scores or scores[0] == scores[1]:
        return threshold, threshold, False
    relative = (int(scores[0] > scores[1]), int(scores[1] > scores[0]))
    if threshold[0] != threshold[1] and threshold != relative:
        raise AssertionError("Discordant independent predictions must retain their order")
    return threshold, relative, True


def exclusive(turns, n):
    """Discard predicted simultaneous speech without consulting the reference."""
    changes = []
    for start, stop, cluster in turns:
        a, b = max(0, round(SR * start)), min(n, round(SR * stop))
        if cluster not in (0, 1):
            raise ValueError("Expected two speakers")
        if b > a:
            changes.extend(((a, cluster, 1), (b, cluster, -1)))
    last, active, result = 0, [0, 0], []
    for t, c, update in sorted(changes):
        if last < t and (bool(active[0]) != bool(active[1])):
            k = int(active[1] > 0)
            if result and result[-1][1:] == (last, k):
                result[-1] = (result[-1][0], t, k)
            else:
                result.append((last, t, k))
        active[c] += update
        last = t
    return result
