import json
from pathlib import Path
import unittest

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]


class WalkerAlignmentTest(unittest.TestCase):
    def test_config_alignment(self):
        folder = ROOT / 'data_processing/general_motion_retargeting/ik_configs'
        source = json.loads((folder / 'smplx_to_walker.json').read_text())
        target = json.loads((folder / 'xrobot_to_walker.json').read_text())
        rename = lambda name: '_'.join(part.capitalize() for part in name.split('_'))
        self.assertTrue(target['normalize_human_height'])
        self.assertEqual(target['human_root_name'], rename(source['human_root_name']))
        for key in ['robot_root_name', 'ground_height',
                    'use_ik_match_table1', 'use_ik_match_table2']:
            self.assertEqual(target[key], source[key])
        # Live XRobot normalizes the operator to its own reference height.
        self.assertEqual(source['human_height_assumption'], 1.75)
        self.assertEqual(target['human_height_assumption'], 1.65)
        self.assertEqual(target['human_scale_table'],
                         {rename(k): v for k, v in source['human_scale_table'].items()})
        model = ET.parse(ROOT / 'assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml')
        bodies = {body.attrib['name'] for body in model.iter('body')}
        conversion = Rotation.from_quat([0, 0, -1, 0], scalar_first=True)
        for table in ['ik_match_table1', 'ik_match_table2']:
            self.assertEqual(set(target[table]), set(source[table]))
            for body, entry in source[table].items():
                actual = target[table][body]
                self.assertEqual(actual[0], rename(entry[0]))
                self.assertEqual(actual[1:4], entry[1:4])
                self.assertIn(body, bodies)
                expected = conversion * Rotation.from_quat(entry[4], scalar_first=True)
                np.testing.assert_allclose(Rotation.from_quat(actual[4], scalar_first=True).as_matrix(),
                                           expected.as_matrix(), atol=1e-9)
            bases = {'knee_pitch_l_link': [-.5, .5, -.5, -.5],
                     'ankle_roll_r_link': [-.5, .5, -.5, -.5],
                     'wrist_roll_l_link': [1, 0, 1, 0],
                     'wrist_roll_r_link': [0, 1, 0, -1]}
            for body, quat in bases.items():
                np.testing.assert_allclose(Rotation.from_quat(target[table][body][4], scalar_first=True).as_matrix(),
                                           Rotation.from_quat(quat, scalar_first=True).as_matrix(), atol=1e-9)


if __name__ == '__main__':
    unittest.main()
