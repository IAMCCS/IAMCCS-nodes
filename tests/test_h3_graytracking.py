"""R49 guide routing, marker-off semantics and prompt authority checks."""
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_prompter_native_qwen import prompter

PACKAGE = "graytracking_r49_tests"
package = ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE] = package
gray = importlib.import_module(PACKAGE + ".iamccs_h3_graytracking")


class GrayTrackingTests(unittest.TestCase):
    def test_defaults_preserve_existing_video_and_schema_controls(self):
        config = gray.configuration({})
        self.assertFalse(config["enabled"])
        self.assertTrue(config["markers"])
        self.assertEqual(config["marker_style"], "cross")
        self.assertIn("external_depth", gray.settings_schema()[gray.PREFIX + "depth_mode"][0])

    def test_v3_preview_node_schema_is_valid(self):
        info = gray.IAMCCS_H3GrayTrackingReference.GET_NODE_INFO_V1()
        self.assertTrue(info["output_node"])
        self.assertEqual(info["output"], ["IAMCCS_SUPERNODE_LINX", "STRING"])
        self.assertTrue(info["input"]["optional"]["foreground_masks"][1]["lazy"])

    def test_gray_only_keeps_foreground_and_removes_background(self):
        raw = np.full((3, 64, 96, 3), 45, np.uint8)
        raw[:, 16:48, 32:64] = [120, 180, 220]
        masks = np.zeros((3, 64, 96), np.uint8)
        masks[:, 16:48, 32:64] = 1
        config = gray.configuration({gray.PREFIX + "markers": False, gray.PREFIX + "feather_sigma": 0})
        result, _, report = gray.prepare_frames(torch.from_numpy(raw).float()/255, torch.from_numpy(masks), config)
        self.assertTrue(torch.equal((result[:, 20:44, 36:60]*255).round().byte(), torch.from_numpy(raw[:, 20:44, 36:60])))
        self.assertTrue(torch.all((result[:, :8]*255).round() == 127))
        self.assertEqual(report["mode"], "gray_only")

    def test_reference_and_charswap_route_only_video_preserving_audio(self):
        audio = {"waveform": torch.zeros(1, 1, 120), "sample_rate": 24000}
        original = torch.zeros(2, 8, 8, 3)
        guide = torch.ones_like(original)
        bus = {"resources": {gray.REFERENCE_VIDEO: original, "iamccs_minimax_h3_ref_video_audio": audio,
                gray.SWAP_SOURCE: {"video": original, "audio": audio, "fps": 30}}}
        ref = gray.replace_guide(bus, guide, "ref2va", {})
        swap = gray.replace_guide(bus, guide, "v2va_face_swap_lora", {})
        self.assertIs(ref["resources"][gray.REFERENCE_VIDEO], guide)
        self.assertIs(ref["resources"]["iamccs_minimax_h3_ref_video_audio"], audio)
        self.assertIs(swap["resources"][gray.SWAP_SOURCE]["video"], guide)
        self.assertIs(swap["resources"][gray.SWAP_SOURCE]["audio"], audio)
        self.assertIs(bus["resources"][gray.SWAP_SOURCE]["video"], original)

    def test_normalized_sam_points_and_empty_optional_background(self):
        self.assertEqual(gray._points("[[1,0]]", 100, 80, True).tolist(), [[99, 0]])
        self.assertEqual(gray._points("[]", 100, 80).shape, (0, 2))
        with self.assertRaises(ValueError):
            gray._points("[[2,0]]", 100, 80, True)

    def test_graytracking_prompt_keeps_constraints_and_six_sections(self):
        project = {"sections": {"subject_definitions": "<Picture 1> defines a woman in a red coat.",
            "summary": "Transfer the performance in the supplied courtyard.",
            "retention_analysis": "Preserve source articulation.",
            "detailed_description": "Do not add a zoom. No new walk cycle.",
            "overall_soundscape": "Keep the source dialogue.", "non_diegetic_music": "No music."}}
        text, _ = prompter._compose_prompt(project, "graytracking_reference", "manual", "")
        self.assertIn("Do not add a zoom", text)
        self.assertIn("[reference generation]", text)
        self.assertEqual(sum(text.count(key + ":\n") for key, _ in prompter.MODE_SECTIONS["graytracking_reference"]), 6)
        self.assertNotIn("soldier", text)
        self.assertNotIn("ten-second", text)

    def test_natural_request_and_marker_state_reach_assistant(self):
        keys = [key for key, _ in prompter.MODE_SECTIONS["graytracking_reference"]]
        for state in ["WITH moving markers", "WITHOUT markers; gray-only"]:
            system, user = prompter._assistant_instruction("graytracking_reference", {}, "GUIDE STATE: " + state,
                keys, request_text="Una donna attraversa il cortile e dice Ciao.")
            self.assertIn("Una donna", json.loads(user)["request"])
            self.assertIn(state, json.loads(user)["direction"])
            self.assertIn("source articulation timing", system)
            self.assertIn("overrides", system)
            self.assertIn("not an empty template", system)
            self.assertIn("Empty strings are invalid", system)
        for enabled in [True, False]:
            system, _ = prompter._assistant_instruction("graytracking_reference", {}, "", keys,
                request_text="Retain the supplied performance.", graytracking_markers=enabled)
            self.assertIn("REQUIRED GUIDE CONTRACT", system)
            self.assertIn("WITH moving tracking crosses" if enabled else "WITHOUT tracking markers", system)
            self.assertIn("separately define", system)

    def test_authoring_mode_routes_to_native_engine_and_preserves_reference_roles(self):
        for engine, expected in [("ref2va", "ref2va"), ("charswap", "v2va_face_swap_lora")]:
            project = {"graytracking_engine": engine, "sections": {"summary": "Transfer the supplied performance."},
                "ai_visual_files": [{"name": "actor.png", "path": "actor.png"}, {"name": "courtyard.png", "path": "courtyard.png"}]}
            output = prompter.IAMCCS_Prompter().compose(project, "graytracking_reference", "global", "manual", "replace", 6800)
            resources = output["result"][0]["resources"]
            self.assertEqual(resources["iamccs_prompter_injection"]["task_mode"], expected)
            if engine == "charswap":
                self.assertEqual(resources["iamccs_h3_swap_reference"]["path"], "actor.png")
                self.assertEqual(resources["iamccs_h3_edit_environment"]["path"], "courtyard.png")


if __name__ == "__main__":
    unittest.main()
