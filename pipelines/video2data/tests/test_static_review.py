import unittest
from video2data.web.backend.static_server import byte_range


class RangeTests(unittest.TestCase):
    def test_browser_ranges(self):
        self.assertEqual(byte_range('bytes=0-1',100),(0,1))
        self.assertEqual(byte_range('bytes=20-',100),(20,99))
        self.assertEqual(byte_range('bytes=-10',100),(90,99))
        self.assertEqual(byte_range('bytes=90-999',100),(90,99))

    def test_unsatisfied_and_multiple_ranges(self):
        for value in ['bytes=100-','bytes=4-3','bytes=-0','bytes=0-1,4-5']:
            with self.assertRaises(ValueError):byte_range(value,100)
