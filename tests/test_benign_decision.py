"""CPU synthetic safeguards for patient-group decision-rule diagnosis."""
from argparse import Namespace
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import diagnose_benign_decision as diagnostic

ROOT = Path(__file__).resolve().parents[1]


class BenignDecisionTests(unittest.TestCase):
    def fixture(self):
        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        probabilities = np.array([[.4, .1, .05, .45]]*2 + [[.05, .85, .05, .05]]*2
                                 + [[.05, .05, .85, .05]]*2 + [[.05, .05, .05, .85]]*2)
        return probabilities, labels, ['x', 'y']*4, [f'i{i}' for i in range(8)]

    def test_group_crossfit_can_recover_benign_without_extra_cancer_errors(self):
        probabilities, labels, groups, ids = self.fixture()
        result = diagnostic.crossfit(probabilities, labels, groups, ids)
        self.assertEqual(result['baseline']['recall'][0], 0)
        self.assertEqual(result['group_crossfit']['recall'][0], 1)
        self.assertTrue(result['heldout_safeguards_pass'])
        for fold in result['folds']:
            self.assertNotIn(fold['held_group'], fold['fitting_groups'])
            self.assertEqual(len(fold['held_ids']), 4)
            self.assertEqual(fold['fitting_class_counts'], [1, 1, 1, 1])

    def test_held_group_labels_cannot_choose_its_own_offset(self):
        probabilities, labels, groups, ids = self.fixture()
        baseline = diagnostic.crossfit(probabilities, labels, groups, ids)
        labels[::2] = [3, 3, 1, 2]
        changed = diagnostic.crossfit(probabilities, labels, groups, ids)
        self.assertEqual(baseline['folds'][0]['offset'], changed['folds'][0]['offset'])
        np.testing.assert_array_equal(np.array(baseline['predictions'])[::2],
                                      np.array(changed['predictions'])[::2])

    def test_cancer_safeguards_reject_apparent_benign_gain_and_missing_class(self):
        probabilities, labels, _, _ = self.fixture()
        probabilities[2:4] = [.4, .5, .05, .05]
        offset, _ = diagnostic.fit_offset(probabilities, labels)
        self.assertEqual(offset, 0)
        offset, reason = diagnostic.fit_offset(probabilities[:2], labels[:2])
        self.assertEqual((offset, reason), (0, 'missing_fitting_class'))

    def test_heldout_harm_is_reported_even_when_fitting_groups_were_safe(self):
        probabilities, labels, groups, ids = self.fixture()
        probabilities[2] = [.4, .5, .05, .05]  # x cancer harmed by offset fitted on y.
        result = diagnostic.crossfit(probabilities, labels, groups, ids)
        self.assertFalse(result['heldout_safeguards_pass'])
        self.assertGreater(result['group_crossfit']['cancer_to_benign'], 0)
        self.assertFalse(result['deployment_authorized'])

    def test_prediction_identity_and_patient_group_checks(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            path = Path(tmp)/'val.csv'
            rows = [{'source_id': 'a', 'label': 0, 'group_id': 'p1', 'patient_id': '1'},
                    {'source_id': 'b', 'label': 1, 'group_id': 'p1', 'patient_id': '1'}]
            def write(duplicate=False, invalid=False):
                with path.open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['pid', 'true', 'pred', 'p_良性', 'p_原位癌', 'p_浸润癌', 'p_正常'])
                    writer.writerow(['a', 0, 0, float('nan') if invalid else .7, .1, .1, .1])
                    writer.writerow(['a' if duplicate else 'b', 1, 1, .1, .7, .1, .1])
            write()
            diagnostic.read_predictions(path, {'val': rows})
            for duplicate, invalid in [(True, False), (False, True)]:
                write(duplicate, invalid)
                with self.assertRaises(ValueError):
                    diagnostic.read_predictions(path, {'val': rows})
            write()
            rows[1]['group_id'] = 'different'
            with self.assertRaisesRegex(ValueError, 'known patient'):
                diagnostic.read_predictions(path, {'val': rows})

    def test_prepare_never_fits_and_frozen_plan_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            output = Path(tmp)
            plan = {'offset_grid': [0], 'group_summary': []}
            with patch.object(diagnostic, 'prepare', return_value=(plan, [None])), \
                    patch.object(diagnostic, 'crossfit') as fit, contextlib.redirect_stdout(io.StringIO()):
                diagnostic.run(Namespace(run=False), ROOT, output)
                fit.assert_not_called()
                self.assertFalse((output/'decision_report.json').exists())
                with self.assertRaises(ValueError):
                    diagnostic.freeze(output/'plan.json', {'offset_grid': [1]})
                self.assertEqual(json.loads((output/'plan.json').read_text()), plan)


if __name__ == '__main__':
    unittest.main()
