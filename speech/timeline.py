"""Score one two-role call on half-open sample intervals, with no collar.

The caller supplies the time base (8 kHz in the study). All durations are integer
sample counts. Reference overlap is masked even when a detection covers it.
"""

from operator import index


def _counts(reference, segments, n_samples):
    """Sweep endpoints instead of allocating an array for every audio sample."""
    if n_samples < 0 or set(reference) != {0, 1}:
        raise ValueError("Expected nonnegative length and both role keys")
    events = [(n_samples, 0, 0)]

    def add(start, stop, track):
        if not 0 <= start < stop <= n_samples:
            raise ValueError("Invalid sample interval")
        events.extend(((start, track, 1), (stop, track, -1)))

    for role in (0, 1):
        for start, stop in reference[role]:
            add(index(start), index(stop), role)
    previous = 0
    for start, stop, cluster in segments:
        start, stop, cluster = index(start), index(stop), index(cluster)
        if start < previous or cluster not in (0, 1):
            raise ValueError("Expected ordered disjoint segments with clusters 0 or 1")
        add(start, stop, 2 + cluster)
        previous = stop

    # Rows are role 0, role 1, silence, overlap. Columns are cluster 0,
    # cluster 1, no detection. Repeated intervals of one role count once.
    matrix = [[0, 0, 0] for _ in range(4)]
    active = [0] * 4
    last = 0
    for time, track, change in sorted(events):
        if time > last:
            mask = int(active[0] > 0) + 2 * int(active[1] > 0)
            row = (2, 0, 1, 3)[mask]
            col = 0 if active[2] else 1 if active[3] else 2
            matrix[row][col] += time - last
            last = time
        active[track] += change
    return matrix


def tally(reference, segments, predictions, n_samples):
    """Return flat counts for partition quality and end-to-end role decisions.

    The one-to-one alignment minimizes confusion on detected single-role speech.
    It only scores the partition and the call-level assignment diagnostic. For
    each rule, role error time uses its actual decisions, including abstentions.
    False alarms are separate and shared by all rules.

    Joint scoring requires both reference roles, both detected clusters on
    single-role speech, and a unique best alignment. A tie gives neither mapping
    credit. Both_supported additionally checks positive time in each matched cell.
    """
    n_samples = index(n_samples)
    a, b, silence, overlap = _counts(reference, segments, n_samples)
    direct, swapped = a[0] + b[1], a[1] + b[0]
    detected = (a[0] + b[0], a[1] + b[1])
    reverse = int(swapped > direct)
    aligned = (reverse, 1 - reverse)
    eligible = int(direct != swapped and min(sum(a), sum(b), *detected) > 0)
    out = dict(
        n_samples=n_samples, reference=sum(a) + sum(b), reference_0=sum(a),
        reference_1=sum(b), overlap=sum(overlap), nonspeech=sum(silence),
        false_alarm=silence[0] + silence[1], missed=a[2] + b[2], missed_0=a[2],
        missed_1=b[2], detected_0=detected[0], detected_1=detected[1],
        ref0_cluster0=a[0], ref0_cluster1=a[1], ref1_cluster0=b[0], ref1_cluster1=b[1],
        confusion=min(direct, swapped), mapping_tie=int(direct == swapped),
        mapping_swapped=reverse, joint_eligible=eligible,
        both_supported=int(eligible and min(a[aligned[0]], b[aligned[1]]) > 0),
    )
    for rule, labels in predictions.items():
        roles = tuple(map(index, labels))
        if len(roles) != 2 or not set(roles) <= {-1, 0, 1}:
            raise ValueError("Expected one decision in {-1, 0, 1} per cluster")
        # Misses and abstentions both count against the actual reference role.
        wrong = [row[2] + sum(row[c] for c in (0, 1) if roles[c] != role)
                 for role, row in enumerate((a, b))]
        out[f"{rule}_wrong_0"], out[f"{rule}_wrong_1"] = wrong
        out[f"{rule}_wrong"] = sum(wrong)
        out[f"{rule}_abstain"] = sum(detected[c] for c in (0, 1) if roles[c] == -1)
        out[f"{rule}_joint_covered"] = int(eligible and -1 not in roles)
        out[f"{rule}_joint_correct"] = int(eligible and roles == aligned)
    return out
