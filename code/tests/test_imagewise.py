"""Synthetic software checks only; no THINGS data or training is used."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_imagewise as a


class ImagewiseTests(unittest.TestCase):
    def test_matrix_matches_independent_pearson(self):
        rng = np.random.default_rng(2)
        pred, truth = rng.normal(size=(8, 13)), rng.normal(size=(8, 13))
        c = a.spatial_matrix(pred, truth)
        expected = np.array([[pearsonr(p, y)[0] for y in truth] for p in pred])
        np.testing.assert_allclose(c, expected, atol=1e-14)
        # A shift or positive scaling within each spatial pattern changes no r.
        np.testing.assert_allclose(a.spatial_matrix(3*pred+9, truth-2), c, atol=1e-14)

    def test_perfect_match_and_image_shuffle(self):
        truth = np.eye(8)
        labels = np.repeat(np.arange(4), 2)
        t = a.image_statistics(a.spatial_matrix(truth, truth), labels)
        np.testing.assert_allclose(t.matched_r, 1)
        np.testing.assert_allclose(t.wrong_all_r, -1/7)
        np.testing.assert_allclose(t.pairwise_win_fraction, 1)
        self.assertTrue((t.wrong_same_category_n == 1).all())
        self.assertTrue((t.wrong_different_category_n == 6).all())
        shuffled = a.image_statistics(a.spatial_matrix(truth[::-1], truth), labels)
        self.assertLess(shuffled.matched_r.mean(), 0)

    def test_common_template_is_not_image_specific(self):
        # All images share exactly one nonconstant spatial pattern. r=1 is
        # possible without any image specificity; margin=0, win fraction=.5.
        y = np.tile(np.arange(10), (8, 1))
        t = a.image_statistics(a.spatial_matrix(y, y), np.repeat(np.arange(4), 2))
        np.testing.assert_allclose(t.matched_r, 1)
        np.testing.assert_allclose(t.margin_all, 0)
        np.testing.assert_allclose(t.margin_same_category, 0)
        np.testing.assert_allclose(t.pairwise_win_fraction, .5)

    def test_degenerate_and_invalid_inputs(self):
        y = np.eye(4)
        p = y.copy(); p[0] = 0
        c = a.spatial_matrix(p, y)
        self.assertTrue(np.isnan(c[0]).all())
        t = a.image_statistics(c, np.arange(4))
        self.assertTrue(t.wrong_same_category_r.isna().all())
        self.assertTrue(np.isnan(t.matched_r.iloc[0]))
        p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            a.spatial_matrix(p, y)

    def test_paired_category_bootstrap(self):
        labels = np.repeat(np.arange(4), 2)
        np.testing.assert_allclose(a.bootstrap_mean(np.ones(8)*.125, labels, 100, 1), [.125, .125])
        values = np.repeat([0., 1., 2., 3.], 2)
        rng = np.random.default_rng(17)
        expected = np.quantile(np.arange(4.)[rng.integers(0, 4, (200, 4))].mean(1), [.025, .975])
        np.testing.assert_allclose(a.bootstrap_mean(values, labels, 200, 17), expected)

    def test_cli_pipeline_and_source_integrity(self):
        with tempfile.TemporaryDirectory(prefix='imagewise_synthetic_') as directory:
            root = Path(directory)
            source, prepared, out = root/'formal', root/'prepared', root/'output'
            source.mkdir(); prepared.mkdir(); (source/'splits').mkdir()
            manifest = pd.DataFrame({'stimulus': [f'synthetic_{i}' for i in range(8)],
                                     'concept': np.repeat(np.arange(4), 2)})
            manifest.to_csv(prepared/'manifest.csv', index=False)
            cfg = {'seeds': [42], 'models': ['resnet18', 'resnet50'],
                   'subjects': ['01', '02', '03'], 'representations': ['raw', 'pca256']}
            a.write_json(source/'contract.json', {'config': cfg, 'inputs': {
                'manifest': a.sha256(prepared/'manifest.csv')}})
            a.write_json(source/'COMPLETE.json', {'status': 'complete'})
            a.write_json(source/'splits/42.json', {'test': list(range(8))})
            rng = np.random.default_rng(19)
            for model in cfg['models']:
                for rep in cfg['representations']:
                    for sub in cfg['subjects']:
                        d = source/'cells'/f'42_{model}_{rep}_sub-{sub}_forward'
                        d.mkdir(parents=True)
                        y = rng.normal(size=(8, 20)).astype('float32')
                        np.savez(d/'predictions.npz', truth=y, id=y+.4*rng.normal(size=y.shape),
                                 ood=y+1.2*rng.normal(size=y.shape), test_indices=np.arange(8))
                        a.write_json(d/'metrics.json', {'seed': 42, 'model': model,
                            'representation': rep, 'subject': sub, 'direction': 'forward',
                            'test_n': 8, 'brain_width': 20,
                            'predictions_sha256': a.sha256(d/'predictions.npz')})
            before = {p: a.sha256(p) for p in source.rglob('*') if p.is_file()}
            args = argparse.Namespace(source=source, prepared=prepared, out=out,
                representations=['raw', 'pca256'], bootstrap=100, seed=23, threads=1,
                save_matrices=True, synthetic_label=True)
            a.analyze(args)
            complete = a.read_json(out/'COMPLETE.json')
            self.assertEqual(complete['forward_cells'], 12)
            for relative, digest in complete['output_sha256'].items():
                self.assertEqual(a.sha256(out/relative), digest)
            self.assertEqual(before, {p: a.sha256(p) for p in before})
            summary = pd.read_csv(out/'cell_summary.csv')
            self.assertEqual(len(summary), 12*2*len(a.METRICS))
            self.assertTrue((summary.n_valid == 8).all())
            qa = Path(__file__).resolve().parents[1]/'imagewise_qa'
            qa.mkdir(exist_ok=True)
            shutil.copy2(out/'overview_raw.png', qa/'overview_SYNTHETIC.png')
            with self.assertRaises(FileExistsError):
                a.analyze(args)
            args.out = root/'corrupt_output'
            prediction = next((source/'cells').glob('*/predictions.npz'))
            with prediction.open('ab') as f:
                f.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                a.analyze(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
