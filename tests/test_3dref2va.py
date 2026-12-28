"""Model-free regression tests for the 3DREF2VA authoring and media contract."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import iamccs_3dref2va_prompt as d

def face(count):
    defs = " ".join(f"<Subject {n}> is <Picture {n}>, initially on screen {'left' if n==1 else 'right'}." for n in range(1,count+1))
    detail = "Naturalistic portrait. [Shot 1] "+" ".join(f"<Subject {n}> turns toward the window." for n in range(1,count+1))
    return {"subject_definitions":defs,"detailed_description":detail,"overall_soundscape":"Room tone.", "non_diegetic_music":"N/A"}

def spatial():
    return {"subject_definitions":"<Video 1> provides motion. <Picture 1> defines the person.",
            "summary":"A continuous camera move.","retention_analysis":"Preserve blocking.",
            "detailed_description":"[Shot 1] A woman crosses the station.", "overall_soundscape":"Footsteps.", "non_diegetic_music":"N/A"}

class ThreeDContractTests(unittest.TestCase):
    def test_six_profiles_and_legacy_distinct_contracts(self):
        self.assertEqual(len(d.METHODS),7)
        self.assertEqual(len({d.writer_contract(m,["three_d_detailed_description"]) for m in d.METHODS}),7)
        for m in d.METHODS:
            p=d.compile_prompt(m,face(d.FACE[m]) if m in d.FACE else spatial())
            self.assertEqual(d.validate_caption(m,p),p)
            self.assertEqual(len(p.splitlines()),6 if m in d.FACE else 17)
    def test_existing_r49_fields_migrate_without_damaging_ref2va(self):
        s=spatial();p={"task_mode":d.MODE,"sections":s.copy()}
        d.migrate(p)
        self.assertEqual(p["three_d_method"],d.LEGACY)
        self.assertEqual(p["sections"]["three_d_summary"],s["summary"])
        p["sections"]["three_d_summary"]="New"
        self.assertEqual(p["sections"]["summary"],s["summary"])
        d.migrate(p);self.assertEqual(p["sections"]["three_d_summary"],"New")
        q={"task_mode":"ref2va","sections":s.copy()};self.assertEqual(d.migrate(q),{"task_mode":"ref2va","sections":s})
    def test_face_caption_dialogue_and_identity_validation(self):
        f=face(2);f["detailed_description"]+=" <Subject 2> (S2) says: <d>[Italian] Aspetta qui.</d>"
        p=d.compile_prompt("multi_face_gnm",f);d.validate_caption("multi_face_gnm",p,"Aspetta qui.")
        with self.assertRaises(ValueError):d.validate_caption("multi_face_gnm",p)
        with self.assertRaises(ValueError):d.validate_caption("multi_face_gnm",p.replace("(S2)","(S1)"),"Aspetta qui.")
        with self.assertRaises(ValueError):d.validate_caption("multi_face_gnm",p.replace("<Picture 2>","<Picture 1>"),"Aspetta qui.")
        with self.assertRaises(ValueError):d.validate_caption("multi_face_gnm",p.replace("[Shot 1]","[Shot 1] [Shot 2]"),"Aspetta qui.")
    def test_media_routes_upload_and_backend_and_rejects_bad_modes(self):
        method="multi_face_gnm"
        p=d.compile_prompt(method,face(2))
        contract={"method":method,"prompt":p,"files":[{"path":"p1"},{"path":"p2"}],"video":{"path":"v.mp4"},"video_source":"prompter","guide_audio":False}
        plan={"task_mode":"ref2va","reference_roles":["subject_identity","subject_identity","disabled","disabled"],"reference_video_role":"motion_camera","fps":24,"effective_duration_seconds":5,"global_prompt":p}
        picture=Mock(side_effect=lambda item:item["path"])
        loader=Mock(return_value={"video":"loaded","audio":"sound"})
        def run(c=contract,b=plan,images=(None,None,None,None),video=None,audio=None):
            return d.prepare_media(c,b,"from_shotboard",images,["disabled"]*4,video,audio,lambda x:isinstance(x,str),picture,loader)
        ims,roles,v,a=run()
        self.assertEqual(ims,["p1","p2",None,None]);self.assertEqual(v,"loaded");self.assertIsNone(a)
        loader.assert_called_once_with({"path":"v.mp4"},duration=5.0)
        loader.reset_mock()
        _,_,v,a=run({**contract,"video_source":"backend","guide_audio":True},video="socket",audio="audio")
        self.assertEqual((v,a),("socket","audio"));loader.assert_not_called()
        for bad in [{"task_mode":"fl2va_extended_av"},{"reference_video_role":"off"},{"reference_roles":["subject_identity","style","disabled","disabled"]},{"global_prompt":"invalid"}]:
            with self.subTest(bad=bad),self.assertRaises(ValueError): run(b={**plan,**bad})
        with self.assertRaises(ValueError):run(c={**contract,"video_source":"backend"})
        with self.assertRaises(ValueError):run(c={**contract,"video":None})
        with self.assertRaises(ValueError):run(c={**contract,"files":[{"path":"p1"}]})
    def test_model_free_reference_limits(self):
        with self.assertRaises(ValueError):d.resource_contract({"three_d_method":"facial_3d_gnm","ai_visual_files":[{"path":"one"},{"path":"two"}]},"p")
        with self.assertRaises(ValueError):d.resource_contract({"three_d_method":"clay","ai_visual_files":[{"path":str(i)} for i in range(5)]},"p")

if __name__=="__main__":unittest.main()
