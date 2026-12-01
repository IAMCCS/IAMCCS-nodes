"""Known-motion, rendering, depth and ComfyUI boundary checks for GrayTracker."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("graytracker_test_module", ROOT / "iamccs_graytracker.py")
tracker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracker)


class GrayTrackerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        base = rng.integers(0, 256, (192, 320, 3), dtype=np.uint8)
        self.frames = []
        self.masks = np.zeros((6, 192, 320), np.uint8)
        for index in range(6):
            image = cv2.warpAffine(base, np.float32([[1, 0, 3*index], [0, 1, 2*index]]),
                                   (320, 192), borderMode=cv2.BORDER_REFLECT)
            self.masks[index, 70:125, 135:185] = 1
            image[70:125, 135:185] = [220, 40+index, 30]
            self.frames.append(image)
        self.frames = np.stack(self.frames)
        self.settings = dict(min_distance=25, max_markers=28, mask_margin=5, feather_sigma=0)

    def run_guide(self, **settings):
        return tracker.prepare_graytracker(self.frames, self.masks, **{**self.settings, **settings})

    def test_tracks_follow_background_and_preserve_actor(self):
        output, history, report = self.run_guide()
        delta = []
        for previous, current in zip(history, history[1:]):
            by_id = {t['id']: t for t in previous}
            for track in current:
                if track['id'] in by_id:
                    old = by_id[track['id']]
                    delta.append([track['x']-old['x'], track['y']-old['y']])
                self.assertFalse(135 <= track['x'] < 185 and 70 <= track['y'] < 125)
        np.testing.assert_allclose(np.median(delta, axis=0), [3, 2], atol=.25)
        np.testing.assert_array_equal(output[self.masks.astype(bool)], self.frames[self.masks.astype(bool)])
        self.assertEqual(report['frames_without_tracks'], 0)

    def test_gray_control_removes_all_background_pixels(self):
        output, history, _ = self.run_guide(mode='gray_only')
        self.assertTrue(np.all(output[~self.masks.astype(bool)] == 127))
        self.assertTrue(all(not frame for frame in history))

    def test_styles_opacity_and_negative_contrast(self):
        outputs = []
        for style in tracker.STYLES:
            image, _, _ = self.run_guide(marker_style=style, fade_in_frames=0)
            outputs.append(image)
            self.assertGreater(image[~self.masks.astype(bool)].max(), 127)
        self.assertFalse(np.array_equal(outputs[0], outputs[1]))
        invisible, _, report = self.run_guide(marker_opacity=0)
        self.assertTrue(np.all(invisible[~self.masks.astype(bool)] == 127))
        self.assertTrue(report['warnings'])
        dark, _, _ = self.run_guide(marker_contrast=-90, fade_in_frames=0)
        self.assertLess(dark[~self.masks.astype(bool)].min(), 127)

    def test_external_depth_sizes_markers_without_changing_tracks(self):
        far = np.zeros((1, 192, 320, 3), np.float32)
        near = np.ones_like(far)
        _, far_tracks, _ = self.run_guide(depth_mode='external_depth', depth_images=far)
        _, near_tracks, _ = self.run_guide(depth_mode='external_depth', depth_images=near)
        for f, n in zip(far_tracks, near_tracks):
            for a, b in zip(f, n):
                self.assertEqual((a['id'], a['x'], a['y']), (b['id'], b['x'], b['y']))
                self.assertLess(a['marker_size'], b['marker_size'])
        _, inverted, _ = self.run_guide(depth_mode='external_depth', depth_images=near, invert_depth=True)
        self.assertEqual(inverted[0][0]['marker_size'], far_tracks[0][0]['marker_size'])

    def test_vertical_perspective_is_reported_as_proxy(self):
        _, history, report = self.run_guide(depth_mode='vertical_perspective')
        tracks = sorted(history[0], key=lambda t: t['y'])
        self.assertLess(tracks[0]['marker_size'], tracks[-1]['marker_size'])
        self.assertIn('visual proxy', report['depth_semantics'])

    def test_invalid_masks_depth_and_textureless_background(self):
        with self.assertRaisesRegex(ValueError, 'one foreground mask'):
            tracker.prepare_graytracker(self.frames, self.masks[:1])
        with self.assertRaisesRegex(ValueError, 'requires depth_images'):
            self.run_guide(depth_mode='external_depth')
        with self.assertRaisesRegex(ValueError, 'match the video resolution'):
            self.run_guide(depth_mode='external_depth', depth_images=np.zeros((1, 2, 2)))
        colorized = np.zeros((1, 192, 320, 3), np.float32)
        colorized[..., 0] = 1
        with self.assertRaisesRegex(ValueError, 'must be grayscale'):
            self.run_guide(depth_mode='external_depth', depth_images=colorized)
        _, _, report = tracker.prepare_graytracker(np.full_like(self.frames, 80), self.masks)
        self.assertEqual(report['frames_without_tracks'], len(self.frames))
        self.assertTrue(report['warnings'])

    def test_comfy_tensor_contract_progress_and_cancellation(self):
        events = []
        management = ModuleType('comfy.model_management')
        management.throw_exception_if_processing_interrupted = lambda: events.append('check')
        utils = ModuleType('comfy.utils')
        class Bar:
            def __init__(self, count): self.count = count
            def update_absolute(self, done, total): events.append((done, total))
        utils.ProgressBar = Bar
        comfy = ModuleType('comfy')
        comfy.model_management = management
        comfy.utils = utils
        modules = {'comfy': comfy, 'comfy.model_management': management, 'comfy.utils': utils}
        with patch.dict(sys.modules, modules):
            output, tracks, report = tracker.IAMCCS_GrayTracker().prepare(
                torch.from_numpy(self.frames).float()/255, torch.from_numpy(self.masks),
                mode='gray_only', feather_sigma=0)
            self.assertEqual(output.shape, self.frames.shape)
            self.assertEqual(output.dtype, torch.float32)
            self.assertTrue(0 <= output.min() <= output.max() <= 1)
            self.assertEqual(len(json.loads(tracks)), len(self.frames))
            self.assertEqual(json.loads(report)['processing_device'], 'cpu')
            self.assertIn((6, 6), events)
            def cancel(): raise InterruptedError('cancelled')
            management.throw_exception_if_processing_interrupted = cancel
            with self.assertRaises(InterruptedError):
                tracker.IAMCCS_GrayTracker().prepare(torch.from_numpy(self.frames).float()/255,
                                                   torch.from_numpy(self.masks))

    def test_additive_registration_and_schema(self):
        schema = tracker.IAMCCS_GrayTracker.INPUT_TYPES()
        self.assertEqual(schema['optional']['depth_images'][0], 'IMAGE')
        self.assertIs(tracker.NODE_CLASS_MAPPINGS['IAMCCS_GrayTracker'], tracker.IAMCCS_GrayTracker)
        tree = ast.parse((ROOT / '__init__.py').read_text(encoding='utf-8'))
        imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == 'iamccs_graytracker']
        self.assertEqual(len(imports), 1)


if __name__ == '__main__':
    unittest.main()
