"""Pixel, timing and audio regression checks for the standalone grading node."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import av
import imageio_ffmpeg
import numpy as np

spec = importlib.util.spec_from_file_location('postcorrect_core',Path(__file__).resolve().parents[1]/'iamccs_postcorrect_core.py')
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def media(path):
    with av.open(str(path)) as c:
        pts=[float(f.pts*f.time_base) for f in c.decode(video=0)]
    with av.open(str(path)) as c:
        packets=[bytes(p) for p in c.demux(audio=0) if p.size]
    return pts,hashlib.sha256(b''.join(packets)).hexdigest(),len(packets)


class PostCorrectTests(unittest.TestCase):
    def test_bezier_soft_custom_and_serialization(self):
        self.assertAlmostEqual(pc.bezier_ease(.25),.15625,places=7)
        rows=pc.parse_timeline({'version':1,'keyframes':[{'time':0,'curve':[.42,0,1,1]},{'time':10,'contrast':.8}]})
        self.assertEqual(rows[0]['curve'],[.42,0,1,1])
        self.assertGreater(pc.grade_at(rows,5,'bezier')['contrast'],.9)
        self.assertAlmostEqual(pc.grade_at(rows,0,'bezier')['contrast'],1)
        self.assertAlmostEqual(pc.grade_at(rows,10,'bezier')['contrast'],.8)
        with self.assertRaises(ValueError):pc.parse_timeline({'version':1,'keyframes':[{'time':0,'curve':[2,0,1,1]}]})
    def test_independent_sparse_lanes(self):
        rows=pc.parse_timeline({'version':2,'keyframes':[
            {'time':0,**pc.NEUTRAL,'curves':{'contrast':[.42,0,1,1],'tint':[0,0,.58,1]}},
            {'time':5,'tint':.4},
            {'time':10,'contrast':.8},
            {'time':20,'microcontrast':-.2},
        ]})
        self.assertNotIn('contrast',rows[1])
        self.assertAlmostEqual(pc.grade_at(rows,5,'linear')['contrast'],.9)
        self.assertAlmostEqual(pc.grade_at(rows,5,'linear')['microcontrast'],-.05)
        self.assertEqual(pc.grade_at(rows,8,'linear')['tint'],.4)
        self.assertGreater(pc.grade_at(rows,5,'bezier')['contrast'],.9)
        self.assertGreater(pc.grade_at(rows,2.5,'bezier')['tint'],.2)
        self.assertEqual(pc.grade_at(rows,100)['saturation'],1)
        restored=pc.parse_timeline({'version':2,'keyframes':json.loads(json.dumps(rows))})
        self.assertEqual(rows,restored)
        with self.assertRaises(ValueError):pc.parse_timeline({'version':2,'keyframes':[{'time':0,'curves':{'unknown':[0,0,1,1]}}]})

    def test_neutral_and_input_ownership(self):
        rgb=np.random.default_rng(31).integers(0,256,(64,96,3),dtype=np.uint8)
        before=rgb.copy()
        corrected,clipped=pc.correct_rgb(rgb,pc.NEUTRAL)
        np.testing.assert_array_equal(rgb,corrected)
        self.assertFalse(np.shares_memory(rgb,corrected))
        pc.correct_rgb(rgb,dict(pc.NEUTRAL,microcontrast=-.3,contrast=.92,tint=.1))
        np.testing.assert_array_equal(rgb,before)
        self.assertEqual(clipped,0)

    def test_interpolation_and_validation(self):
        rows=pc.parse_timeline({'version':1,'keyframes':[{'time':10,'contrast':.8},{'time':0}]})
        self.assertAlmostEqual(pc.grade_at(rows,5)['contrast'],.9)
        self.assertEqual(pc.grade_at(rows,-1),pc.NEUTRAL)
        self.assertAlmostEqual(pc.grade_at(rows,100)['contrast'],.8)
        with self.assertRaises(ValueError):pc.parse_timeline({'version':1,'keyframes':[{'time':0},{'time':0}]})
        with self.assertRaises(ValueError):pc.parse_timeline({'version':1,'keyframes':[{'time':float('nan')}]})
        with self.assertRaises(ValueError):pc.parse_timeline({'version':1,'keyframes':[{'time':0,'contrast':100}]})

    def test_microcontrast_band_and_tint(self):
        x=np.arange(320,dtype=np.float32)
        y=.5+.15*np.sin(x/8)+.03*np.sin(x*2)
        rgb=np.repeat(np.repeat((y[None,:,None]*255).astype(np.uint8),3,axis=2),128,axis=0)
        a=pc.frame_metrics(rgb)
        b=pc.frame_metrics(pc.correct_rgb(rgb,dict(pc.NEUTRAL,microcontrast=-.5))[0])
        self.assertLess(b['mid_band'],a['mid_band'])
        self.assertGreater(b['fine_band']/a['fine_band'],.65)
        c=pc.correct_rgb(np.full((32,32,3),128,np.uint8),dict(pc.NEUTRAL,tint=.5))[0]
        self.assertGreater(int(c[0,0,0]),int(c[0,0,1]))
        self.assertLess(abs(float(c[0,0]@pc.LUMA)-128),1)

    def test_streaming_render_audio_pts_preview_and_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.mp4';target=root/'graded.mp4';copy=root/'copy.mp4'
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','lavfi','-i','testsrc2=size=192x112:rate=24:duration=2','-f','lavfi','-i','sine=frequency=310:sample_rate=48000:duration=2','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-shortest',str(source)],check=True)
            rows=pc.parse_timeline({'version':1,'keyframes':[{'time':0},{'time':1,'contrast':.9,'microcontrast':-.25}]})
            report=pc.render(source,target,rows)
            self.assertEqual(report['frames'],48)
            self.assertEqual(media(source),media(target))
            pc.render(source,copy,rows,enabled=False)
            self.assertEqual(source.read_bytes(),copy.read_bytes())
            preview=root/'preview.mp4'
            r=pc.render(source,preview,rows,preview_start=.5,preview_duration=.5)
            self.assertEqual(r['frames'],12)
            with av.open(str(preview)) as c:
                self.assertFalse(c.streams.audio)
                times=[float(f.pts*f.time_base) for f in c.decode(video=0)]
                self.assertAlmostEqual(times[0],0)
            analysis=pc.analyze(source,interval=1)
            self.assertEqual(analysis['suggested_timeline']['keyframes'][0],dict(time=0,**pc.NEUTRAL))
            self.assertEqual(len(analysis['samples']),3)
            pc.parse_timeline(analysis['suggested_timeline'])


if __name__=='__main__':unittest.main()
