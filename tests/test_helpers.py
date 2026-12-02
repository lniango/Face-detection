import unittest
# https://www.stephane-robert.info/docs/developper/programmation/python/tests/unittest-1/

from helpers import convert_and_trim_bb

class FakeImage:
    shape = (100, 200, 3)
    
class FakeRectangle:
    def left(self):
        return -10

    def top(self):
        return 20

    def right(self):
        return 250

    def bottom(self):
        return 120
    
class ConvertAndTrimBoundingBoxTests(unittest.TestCase):
    def test_bounding_box_is_trimmed_to_image_boundaries(self):
        image = FakeImage()
        rectangle = FakeRectangle()

        result = convert_and_trim_bb(image, rectangle)

        self.assertEqual(result, (0, 20, 200, 80))


if __name__ == "__main__":
    unittest.main()