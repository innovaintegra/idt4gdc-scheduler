import unittest
from model import minimize_multiple_splices_sum

class TestSpliceMinimization(unittest.TestCase):

    def test_basic_example(self):
        lsts = [
            [4, 1, 8, 7, 3, 2],
            [6, 5, 9, 2, 4, 1],
            [3, 7, 2, 8, 6, 4]
        ]
        lengths = [2]  # Single splice length

        result = minimize_multiple_splices_sum(lsts, lengths)

        # Check that the result is not None
        self.assertIsNotNone(result)

        # Check that the result contains expected information
        for l, idx, splice, splice_sum in result:
            self.assertIsInstance(l, int)
            self.assertIsInstance(idx, int)
            self.assertIsInstance(splice, list)
            self.assertIsInstance(splice_sum, int)
            self.assertEqual(len(splice), 2)  # Since the length of splice is 2

    def test_multiple_splices(self):
        lsts = [
            [10, 1, 8, 7, 3, 5],
            [4, 6, 9, 2, 3, 1],
            [3, 2, 8, 6, 9, 4]
        ]
        lengths = [2, 3]  # Two splice lengths

        result = minimize_multiple_splices_sum(lsts, lengths)

        # Check that the result is not None
        self.assertIsNotNone(result)

        # Check that two splices are present in the result
        splice_lengths = [len(splice) for _, _, splice, _ in result]
        self.assertIn(2, splice_lengths)
        self.assertIn(3, splice_lengths)

    def test_no_solution(self):
        lsts = [
            [1, 2, 3],
            [4, 5, 6]
        ]
        lengths = [4]  # No valid splice possible (length 4 is too large)

        result = minimize_multiple_splices_sum(lsts, lengths)

        # Check that the result is None
        self.assertIsNone(result)

    def test_single_list_multiple_splices(self):
        lsts = [
            [1, 2, 3, 4, 5]
        ]
        lengths = [2, 3]  # Two splices with different lengths

        result = minimize_multiple_splices_sum(lsts, lengths)

        # Check that the result is not None
        self.assertIsNotNone(result)

        # Check that two splices are selected from the same list
        self.assertEqual(len(result), 2)  # One splice of length 2, one of length 3

    def test_empty_lists(self):
        lsts = []
        lengths = [2]

        result = minimize_multiple_splices_sum(lsts, lengths)

        # Check that the result is None
        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()