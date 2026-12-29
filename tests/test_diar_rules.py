"""Input order, ties and overlapping anonymous speaker tracks."""
from itertools import product
import unittest

from speech.diar_rules import assignment, exclusive


class AutomaticRules(unittest.TestCase):
    def test_unordered_clusters_and_missing_scores(self):
        for left, right in product((None, -5, -2, 0, 1, 4), repeat=2):
            threshold, relative, usable = assignment((left, right))
            self.assertEqual(assignment((right, left)), (threshold[::-1], relative[::-1], usable))
            self.assertEqual(usable, None not in (left, right) and left != right)
            if not usable:
                self.assertEqual(threshold, relative)
            else:
                self.assertEqual(sum(relative), 1)
                self.assertEqual(relative[0], int(left > right))
                self.assertEqual(threshold != relative, threshold[0] == threshold[1])
        self.assertEqual(assignment((0, None)), ((0, -1), (0, -1), False))

    def test_common_offset_cannot_flip_rank(self):
        self.assertEqual(assignment((1, 2)), ((1, 1), (0, 1), True))
        self.assertEqual(assignment((-28, -27)), ((0, 0), (0, 1), True))

    def test_drop_predicted_overlap_and_merge_same_track(self):
        self.assertEqual(exclusive([], 8000), [])
        turns = [(-.5, .5, 0), (.25, .75, 1), (.75, 2, 1)]
        self.assertEqual(exclusive(turns, 8000), [(0, 2000, 0), (4000, 8000, 1)])
        self.assertEqual(exclusive([(.2, .9, 1), (0, .7, 1)], 8000), [(0, 7200, 1)])
        self.assertEqual(exclusive([(0, 1, 0), (0, 1, 1)], 8000), [])
