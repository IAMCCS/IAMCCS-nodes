import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_prompter_native_qwen import prompter


class RequestCompilationTests(unittest.TestCase):
    def test_request_is_authority_and_selected_drafts_are_not_context(self):
        sections = {"scene": "Previous railway scene", "camera": "Old camera", "acting": "Keep her tired performance"}
        system, user = prompter._assistant_instruction(
            "t2va", sections, "Develop the requested shot", ["scene", "camera"],
            request_text="Una donna posa una tazza sul tavolo.",
        )
        message = json.loads(user)
        self.assertEqual(message["request"], "Una donna posa una tazza sul tavolo.")
        self.assertEqual(message["existing_context"], {"acting": "Keep her tired performance"})
        self.assertNotIn("Previous railway scene", user)
        self.assertIn("in English", system)
        self.assertIn("Never emit timing placeholders", system)
        self.assertEqual(sections["scene"], "Previous railway scene")

    def test_request_returns_generated_fields(self):
        generated = {"scene": "A woman approaches a table holding a cup.", "camera": "A fixed eye-level composition holds the table in view."}
        with patch.object(prompter, "native_json_chat", return_value=generated) as writer:
            fields, report = prompter.rewrite_sections_with_ai(
                "qwen_native", "", "__workflow__", "", "t2va", {"scene": "", "camera": ""},
                target_keys=["scene", "camera"], request_text="Una donna posa una tazza sul tavolo.",
            )
        self.assertEqual(fields, generated)
        self.assertEqual(report["rewritten_sections"], ["camera", "scene"])
        self.assertIn('"request":', writer.call_args.args[2])

    def test_request_echo_is_not_reported_as_success(self):
        brief = "Una donna posa una tazza sul tavolo."
        with patch.object(prompter, "native_json_chat", return_value={"scene": brief, "camera": brief}):
            with self.assertRaisesRegex(RuntimeError, "echoed REQUEST"):
                prompter.rewrite_sections_with_ai(
                    "qwen_native", "", "__workflow__", "", "t2va", {"scene": "", "camera": ""},
                    target_keys=["scene", "camera"], request_text=brief,
                )

    def test_single_field_rewrite_keeps_its_original_contract(self):
        _, user = prompter._assistant_instruction("t2va", {"scene": "A quiet room"}, target_keys=["scene"])
        self.assertEqual(json.loads(user)["rough_sections"], {"scene": "A quiet room"})

    def test_acting_is_placed_by_reference_and_rendered_verbatim(self):
        body = "His jaw tightens; he is not at full panic."
        block = f'<Subject 2> got the following emotion: <emo>{body}</emo>'
        with patch.object(prompter, "native_json_chat", return_value={"acting": "__IAMCCS_ACTING_1__."}) as writer:
            fields, report = prompter.rewrite_sections_with_ai(
                "qwen_native", "", "__workflow__", "", "i2va", {}, target_keys=["acting"],
                request_text=f"He notices movement. {block}", user_direction=f"Compile REQUEST: He notices movement. {block}",
            )
        self.assertEqual(report["preserved_acting_cues"], 1)
        self.assertIn("Put each cue only in acting", writer.call_args.args[1])
        self.assertNotIn("<emo", writer.call_args.args[1])
        self.assertNotIn("<emo", writer.call_args.args[2])
        self.assertEqual(fields["acting"], block)
        output = prompter.IAMCCS_Prompter().compose({"sections": fields}, "i2va", "global", "manual", "replace", 6800)["result"][1]
        self.assertIn(f"<Subject 2>: {body}", output)
        self.assertNotIn("panic..", output)
        self.assertNotIn("<emo", output)

    def test_evolving_restores_every_acting_block_in_its_timed_phase(self):
        block1 = '<emo subject="1">Her jaw tightens.</emo>'
        block2 = '<emo subject="2">His shoulders ease.</emo>'
        timeline = "0-4 seconds: [THEN SUSTAIN] Mara slows. __IAMCCS_ACTING_1__.\n4-8 seconds: [THEN SUSTAIN] Leo relaxes. __IAMCCS_ACTING_2__."
        with patch.object(prompter, "native_json_chat", return_value={"action": timeline, "shot_list": timeline}):
            fields, _ = prompter.rewrite_sections_with_ai(
                "qwen_native", "", "__workflow__", "", "fl2va", {}, user_direction="Extended Evolving",
                target_keys=["action", "shot_list"], request_text=f"0-4 seconds: {block1}\n4-8 seconds: {block2}",
            )
        self.assertEqual(fields["action"], fields["shot_list"])
        self.assertIn(block1, fields["action"].splitlines()[0])
        self.assertIn(block2, fields["action"].splitlines()[1])
        result = prompter.IAMCCS_Prompter().compose({"sections": fields, "extended_conditioning_policy": "evolving"},
                                                    "fl2va", "global", "manual", "replace", 6800)["result"]
        self.assertNotIn("Her jaw tightens", result[1])
        self.assertIn("<Subject 2>: His shoulders ease.", str(result[0]))

    def test_global_and_locals_restores_acting_only_in_the_returned_local(self):
        story = {"global_prompt": "A single fixed camera.", "shots": [
            {"slot": 1, "local_prompt": "He enters. __IAMCCS_ACTING_1__.", "h3_transition_prompt": ""},
        ]}
        block = '<emo subject="1" preset="fear" strength="1">His lips press together.</emo>'
        with patch.object(prompter, "_multimodal_json_chat", return_value=story):
            result, _ = prompter.build_visual_story_plan_with_ai(
                "qwen_native", "", "__workflow__", "", f"Prompt 1: he enters. {block}", "i2va", [],
            )
        self.assertEqual(result["shots"][0]["local_prompt"], "He enters. <Subject 1>: His lips press together.")
        self.assertNotIn("His lips", result["global_prompt"])

    def test_unstructured_evolving_reply_recovers_protected_cues_from_authored_times(self):
        first = '<emo subject="1">Her jaw tightens.</emo>'
        second = '<emo subject="1">Her shoulders ease.</emo>'
        brief = f"0-4 seconds: Mara slows. {first}\n4-8 seconds: Mara resumes walking. {second}"
        with patch.object(prompter, "native_json_chat", return_value={"action": "Mara slows and then resumes walking."}):
            fields, report = prompter.rewrite_sections_with_ai(
                "qwen_native", "", "__workflow__", "", "fl2va", {}, user_direction="Extended Evolving",
                target_keys=["action", "shot_list"], request_text=brief,
            )
        self.assertEqual(report["acting_timing_source"], "authored")
        self.assertIn(first, fields["action"].splitlines()[0])
        self.assertIn(second, fields["action"].splitlines()[1])

    def test_evolving_recovers_opening_scene_and_authored_timings(self):
        brief = (
            "<Subject 1> looks just past the camera. "
            "At 3 seconds: <Subject 1> got the following emotion: <emo>His eyes sharpen.</emo> then "
            "At 7 seconds: <Subject 1> got the following emotion: <emo>His eyes snap open.</emo>, then "
            "At 10 seconds: <Subject 1> got the following emotion: <emo>His mouth trembles.</emo>"
        )
        wrong = ("At 3 seconds: __IAMCCS_ACTING_3__.\nAt 7 seconds: __IAMCCS_ACTING_1__.\n"
                 "At 10 seconds: __IAMCCS_ACTING_2__.")
        for mode, scene_key, action_key in [
            ("fl2va", "identity_continuity_locks", "action"), ("t2va", "scene", "shot_list")
        ]:
            with self.subTest(mode=mode), patch.object(prompter, "native_json_chat", return_value={action_key: wrong, scene_key: "A close-up of a man."}):
                fields, report = prompter.rewrite_sections_with_ai(
                    "qwen_native", "", "__workflow__", "", mode, {}, user_direction="Extended Evolving",
                    target_keys=[scene_key, action_key], request_text=brief,
                )
                self.assertEqual(report["acting_timing_source"], "authored")
                self.assertEqual(fields[scene_key], "A close-up of a man.")
                beats = prompter.parse_evolving_timeline(prompter.render_acting(fields[action_key]), duration_seconds=12)
                self.assertEqual([beat["start_frame"] for beat in beats], [0, 72, 168, 240])
                self.assertIn("looks just past the camera", beats[0]["action"])
                self.assertEqual([beat["action"] for beat in beats[1:]],
                                 ["<Subject 1>: His eyes sharpen.", "<Subject 1>: His eyes snap open.", "<Subject 1>: His mouth trembles."])
                result = prompter.IAMCCS_Prompter().compose({"sections": fields, "extended_conditioning_policy": "evolving"},
                                                            mode, "global", "manual", "replace", 6800)["result"]
                self.assertNotIn("eyes snap open", result[1])
                self.assertIn("A close-up of a man.", result[1])
                self.assertNotIn("looks just past the camera", result[1])

    def test_open_ended_evolving_rewrite_is_independent_of_render_duration(self):
        text = "0-7.5 seconds: He waits.\n7.5-25 seconds: He starts walking.\nAt 25 seconds: He looks down."
        beats = prompter.parse_evolving_timeline(text, allow_open_end=True)
        self.assertEqual([beat["start_frame"] for beat in beats], [0, 180, 600])
        self.assertIsNone(beats[-1]["end_frame"])
        with self.assertRaisesRegex(ValueError, "outside"):
            prompter.parse_evolving_timeline(text, duration_seconds=12)
        self.assertEqual(prompter.parse_evolving_timeline(text, duration_seconds=30)[-1]["end_frame"], 720)

    def test_evolving_keeps_authored_eyeline_and_removes_spurious_global_duration(self):
        brief = (
            "<Subject 1> in <Picture 1> faces camera while looking just right of the lens. "
            "At 3 seconds the jaw tightens. At 7 seconds the eyes widen."
        )
        reply = {"boundary_frames": "0.00-7.00", "identity_continuity_locks": "<Subject 1> in <Picture 1>",
                 "action": "At 3 seconds: The jaw tightens.\nAt 7 seconds: The eyes widen."}
        with patch.object(prompter, "native_json_chat", return_value=reply):
            fields, _ = prompter.rewrite_sections_with_ai(
                "qwen_native", "", "__workflow__", "", "fl2va", {}, user_direction="Extended Evolving",
                target_keys=["boundary_frames", "identity_continuity_locks", "action"], request_text=brief,
            )
        self.assertFalse(fields["boundary_frames"])
        self.assertIn("looking just right of the lens", fields["action"])
        self.assertNotIn("looking just right of the lens", fields["identity_continuity_locks"])
        self.assertNotIn("jaw tightens", fields["identity_continuity_locks"])
        self.assertIn("At 3 seconds: The jaw tightens.", fields["action"])

    def test_acting_request_rejects_a_missing_duplicate_or_misplaced_reference(self):
        block = '<emo subject="1">His lips press together.</emo>'
        for answer in ({"acting": "He stops."}, {"acting": "__IAMCCS_ACTING_1__ __IAMCCS_ACTING_1__"},
                       {"acting": "He stops.", "production_sound": "__IAMCCS_ACTING_1__"}):
            with self.subTest(answer=answer), patch.object(prompter, "native_json_chat", return_value=answer):
                with self.assertRaisesRegex(ValueError, "acting reference"):
                    prompter.rewrite_sections_with_ai("qwen_native", "", "__workflow__", "", "i2va", {},
                        target_keys=["acting", "production_sound"], request_text=f"He stops. {block}")


if __name__ == "__main__":
    unittest.main()
