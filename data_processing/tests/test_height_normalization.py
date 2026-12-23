import copy
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting
from general_motion_retargeting.params import IK_CONFIG_DICT


class HeightNormalizationTest(unittest.TestCase):
    def setUp(self):
        with open(IK_CONFIG_DICT['xrobot']['walker']) as f:
            self.config = json.load(f)

    def make(self, height, normalized=True):
        config = copy.deepcopy(self.config)
        if not normalized:
            config.pop('normalize_human_height', None)
        with patch('general_motion_retargeting.motion_retarget.json.load', return_value=config):
            with redirect_stdout(io.StringIO()):
                return GeneralMotionRetargeting('xrobot', 'walker', height, verbose=False)

    def test_ratios(self):
        assumed = self.config['human_height_assumption']
        for height, normalized, expected in [(1.6, True, assumed / 1.6), (assumed, True, 1.),
                                             (1.6, False, 1.6 / assumed), (None, True, 1.)]:
            with self.subTest(height=height, normalized=normalized):
                model = self.make(height, normalized)
                for value in model.human_scale_table.values():
                    self.assertAlmostEqual(value, expected)

    def test_invalid_height(self):
        for height in [0., -1., float('inf'), float('nan')]:
            with self.subTest(height=height), self.assertRaises(ValueError):
                self.make(height)

    def test_equal_proportion_targets(self):
        assumed = self.config['human_height_assumption']
        gaps = []
        for height in [1.6, assumed]:
            model = self.make(height)
            human = {'Pelvis': [np.array([0., 0., height / assumed]), np.array([1., 0., 0., 0.])],
                     'Left_Foot': [np.zeros(3), np.array([1., 0., 0., 0.])],
                     'Right_Foot': [np.zeros(3), np.array([1., 0., 0., 0.])]}
            targets = model.scale_human_data(human, 'Pelvis', model.human_scale_table)
            targets = model.offset_human_data_to_ground(targets)
            gaps.append(targets['Pelvis'][0][2] - targets['Left_Foot'][0][2])
        np.testing.assert_allclose(gaps, [1., 1.])


if __name__ == '__main__':
    unittest.main()
