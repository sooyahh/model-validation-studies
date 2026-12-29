"""Small artificial timelines with exact integer sample counts."""

from itertools import product
import unittest

from speech.timeline import tally


class Timeline(unittest.TestCase):
    def test_swapped_clusters_misses_overlap_and_abstentions(self):
        # Each sample in [3, 6) belongs to role 0 only, despite duplicate labels.
        ref = {0: [(3, 6), (1, 12)], 1: [(10, 22)]}
        det = [(0, 8, 1), (8, 10, 0), (10, 14, 1), (16, 25, 0)]
        rules = {"match": [1, 0], "flip": [0, 1], "skip": [-1, 0], "same": [0, 0]}
        r = tally(ref, det, rules, 30)
        expected = dict(
            reference=19, reference_0=9, reference_1=10, overlap=2, nonspeech=9,
            false_alarm=4, missed_0=0, missed_1=2, missed=2, detected_0=8, detected_1=9,
            ref0_cluster0=2, ref0_cluster1=7, ref1_cluster0=6, ref1_cluster1=2,
            mapping_swapped=1, confusion=4, joint_eligible=1, both_supported=1,
            match_wrong_0=2, match_wrong_1=4, match_wrong=6, match_joint_correct=1,
            flip_wrong=15, flip_joint_correct=0, skip_abstain=8, skip_wrong=12,
            skip_joint_covered=0, skip_joint_correct=0, same_wrong=10,
            same_joint_covered=1, same_joint_correct=0,
        )
        for key, value in expected.items():
            self.assertEqual(r[key], value, key)

    def test_tied_mapping_does_not_select_a_winner(self):
        ref = {0: [(0, 2), (4, 6)], 1: [(2, 4), (6, 8)]}
        r = tally(ref, [(0, 4, 0), (4, 8, 1)], {"a": [0, 1], "b": [1, 0]}, 8)
        self.assertEqual(r["mapping_tie"], 1)
        self.assertEqual(r["joint_eligible"], 0)
        for rule in ("a", "b"):
            self.assertEqual(r[f"{rule}_joint_correct"], 0)
            self.assertEqual(r[f"{rule}_wrong"], 4)
        self.assertEqual(r["confusion"], 4)

    def test_only_single_role_detections_count_towards_eligibility(self):
        ref = {0: [(0, 4)], 1: [(2, 8)]}
        r = tally(ref, [(0, 2, 0), (2, 4, 1), (8, 9, 1)], {"p": [0, -1]}, 9)
        self.assertEqual(r["false_alarm"], 1)
        self.assertEqual(r["missed"], 4)
        self.assertEqual(r["p_wrong"], 4)
        self.assertEqual(r["p_abstain"], 0)
        self.assertEqual(r["joint_eligible"], 0)
        self.assertEqual(r["mapping_tie"], 0)

    def test_no_detections(self):
        r = tally({0: [(0, 2)], 1: [(2, 4)]}, [], {"p": [-1, -1]}, 5)
        self.assertEqual(r["p_wrong"], 4)
        self.assertEqual(r["p_abstain"], 0)
        self.assertEqual(r["confusion"], 0)
        self.assertEqual(r["mapping_tie"], 1)
        self.assertEqual(r["joint_eligible"], 0)

    def test_one_sample_boundaries_against_direct_scoring(self):
        # Enumerate all role and cluster combinations without assuming a mapping.
        truth = [0, 1, 0, 0, 1, 1, 0]
        ref = {k: [(i, i + 1) for i, role in enumerate(truth) if role == k] for k in (0, 1)}
        rules = {str(i): labels for i, labels in enumerate(product((-1, 0, 1), repeat=2))}
        for clusters in product((-1, 0, 1), repeat=len(truth)):
            det = [(i, i + 1, c) for i, c in enumerate(clusters) if c != -1]
            r = tally(ref, det, rules, len(truth))
            self.assertEqual(r["reference"], r["missed"] + r["detected_0"] + r["detected_1"])
            for name, labels in rules.items():
                wrong = sum(c == -1 or labels[c] != role for c, role in zip(clusters, truth))
                self.assertEqual(r[f"{name}_wrong"], wrong)
            best = min(r[name + "_wrong"] for name, labels in rules.items() if set(labels) == {0, 1})
            self.assertEqual(r["missed"] + r["confusion"], best)

    def test_invalid_intervals_and_decisions(self):
        ref = {0: [], 1: []}
        for det in [[(0, 4, 0), (3, 5, 1)], [(0, 1, 2)], [(1, 1, 0)], [(-1, 2, 1)], [(0, 6, 0)]]:
            with self.assertRaises(ValueError):
                tally(ref, det, {}, 5)
        for labels in ([0], [0, 1, 0], [0, 2]):
            with self.assertRaises(ValueError):
                tally(ref, [], {"bad": labels}, 5)
