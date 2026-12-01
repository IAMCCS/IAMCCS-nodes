"""IAMCCS_PostCorrect node and local editor endpoints."""

import asyncio
import json
import os
from pathlib import Path
import time
import uuid

from aiohttp import web
import cv2
import folder_paths
from comfy_api.latest import io, InputImpl
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from server import PromptServer

from .iamccs_postcorrect_core import DEFAULT_TIMELINE, parse_timeline, grade_at, correct_rgb, probe, read_frame, analyze, render
from .iamccs_h3_final_finish import is_segment

# Only small job metadata lives here; frames and tensors stay inside each render.
_jobs = {}
_apply_lock = asyncio.Lock()


def export_video(video_path, enabled, keyframes, interpolation, filename_prefix, crf,
                 check_interrupt=lambda: None, progress=lambda i: None):
    path = resolve_video(video_path)
    rows = parse_timeline(keyframes)
    if interpolation not in ('smooth', 'linear', 'bezier'):
        raise ValueError('Choose smooth, linear or bezier interpolation.')
    if not isinstance(crf, int) or not 0 <= crf <= 30:
        raise ValueError('CRF must be an integer between 0 and 30.')
    info = probe(path)
    directory, name, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, settings()['export_directory'], info['width'], info['height'])
    suffix = '.mp4' if enabled else Path(path).suffix.lower()
    destination = Path(directory)/f'{name}_{counter:05}_{uuid.uuid4().hex[:6]}{suffix}'
    try:
        report = render(path, destination, rows, interpolation, enabled, crf,
                        check_interrupt=check_interrupt, progress=progress)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    report.update(source_path=path, output_path=str(destination))
    text = json.dumps(report, indent=2)
    destination.with_suffix('.postcorrect.json').write_text(text, encoding='utf-8')
    return str(destination), report


async def run_apply(job_id, inputs):
    job = _jobs[job_id]
    async with _apply_lock:
        job.update(status='running', started=time.time())
        def check_cancel():
            if job.get('cancelled'):
                raise RuntimeError('PostCorrect render cancelled.')
        try:
            path, report = await asyncio.to_thread(export_video, **inputs,
                check_interrupt=check_cancel, progress=lambda i: job.update(frames=i))
            job.update(status='complete', output_path=path, report=report)
        except Exception as error:
            job.update(status='error', error=str(error))
        job['finished'] = time.time()


def settings():
    config = Path(__file__).with_name('postcorrect_paths.json')
    data = json.loads(config.read_text(encoding='utf-8')) if config.is_file() else {}
    return dict(allowed_video_roots=data.get('allowed_video_roots', []),
                export_directory=data.get('export_directory') or folder_paths.get_output_directory(),
                temp_directory=data.get('temp_directory') or folder_paths.get_temp_directory())


def resolve_video(value):
    name, root = folder_paths.annotated_filepath(str(value).strip())
    path = os.path.abspath(os.path.join(root or folder_paths.get_input_directory(), name))
    config = settings()
    roots = [folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory(),
             config['export_directory'], config['temp_directory'], *config['allowed_video_roots']]
    if not any(folder_paths.is_within_directory(root, path) for root in roots):
        raise ValueError('Choose a video inside ComfyUI media folders or an explicitly configured PostCorrect video root.')
    if not Path(path).is_file():
        raise ValueError('Video file not found.')
    if Path(path).suffix.lower() not in ('.mp4', '.mov', '.mkv', '.webm', '.avi'):
        raise ValueError('Choose a supported video file.')
    return path


class IAMCCS_PostCorrect(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='IAMCCS_PostCorrect', display_name='IAMCCS PostCorrect · Timeline',
            category='IAMCCS/Postproduction', is_output_node=False,
            description='Streaming SDR master grading with editable keyframes. No generation changes or detail hallucination.',
            inputs=[
                io.String.Input('video_path', default='', tooltip='Input path or relative file with [output]. Media folders or configured PostCorrect video roots.'),
                io.Boolean.Input('enabled', default=False),
                io.String.Input('keyframes', default=DEFAULT_TIMELINE, multiline=True),
                io.Combo.Input('interpolation', options=['smooth', 'linear', 'bezier'], default='bezier'),
                io.String.Input('filename_prefix', default='IAMCCS/PostCorrect/master'),
                io.Int.Input('crf', default=16, min=0, max=30, tooltip='H.264 export quality. Lower is higher quality.'),
            ],
            outputs=[io.Video.Output(display_name='corrected_video'), io.String.Output(display_name='saved_path'), io.String.Output(display_name='report')])

    @classmethod
    def fingerprint_inputs(cls, video_path, **kwargs):
        path = resolve_video(video_path)
        stat = os.stat(path)
        return stat.st_size, stat.st_mtime_ns

    @classmethod
    def execute(cls, video_path, enabled, keyframes, interpolation, filename_prefix, crf):
        progress = ProgressBar(max(1, probe(resolve_video(video_path))['frames']))
        destination, report = export_video(video_path, enabled, keyframes, interpolation, filename_prefix, crf,
            check_interrupt=throw_exception_if_processing_interrupted,
            progress=lambda i: progress.update_absolute(i))
        text = json.dumps(report, indent=2)
        return io.NodeOutput(InputImpl.VideoFromFile(destination), destination, text,
                             ui={'postcorrect': [destination]})


async def editor_request(request, action):
    try:
        body = await request.json()
        path = resolve_video(body.get('video_path', ''))
        if action == 'probe':
            return web.json_response(await asyncio.to_thread(probe, path))
        if action == 'analyze':
            return web.json_response(await asyncio.to_thread(analyze, path))
        if action == 'delivery':
            return web.json_response(dict(ready=not is_segment(Path(path)), video_path=path))
        if action == 'apply':
            parse_timeline(body.get('keyframes', DEFAULT_TIMELINE))
            info = probe(path)
            job_id = uuid.uuid4().hex
            for key in list(_jobs):
                if len(_jobs) < 24:
                    break
                if _jobs[key]['status'] in ('complete', 'error'):
                    del _jobs[key]
            _jobs[job_id] = dict(status='waiting', frames=0, total_frames=info['frames'], created=time.time())
            inputs = dict(video_path=path, enabled=True, keyframes=body.get('keyframes', DEFAULT_TIMELINE),
                          interpolation=body.get('interpolation', 'bezier'),
                          filename_prefix=body.get('filename_prefix', 'IAMCCS/PostCorrect/master'), crf=body.get('crf', 16))
            asyncio.create_task(run_apply(job_id, inputs))
            return web.json_response(dict(job_id=job_id, comfyui_queue=False))
        rows = parse_timeline(body.get('keyframes', DEFAULT_TIMELINE))
        interpolation = body.get('interpolation', 'smooth')
        seconds = float(body.get('time', 0))
        grade = grade_at(rows, seconds, interpolation)
        if action == 'frame':
            rgb = await asyncio.to_thread(read_frame, path, seconds)
            corrected, _ = await asyncio.to_thread(correct_rgb, rgb, grade)
            ok, encoded = cv2.imencode('.png', cv2.cvtColor(corrected, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError('Could not encode preview frame.')
            return web.Response(body=encoded.tobytes(), content_type='image/png', headers={'Cache-Control': 'no-store'})
        if action == 'preview':
            info = await asyncio.to_thread(probe, path)
            seconds = min(max(0, seconds), max(0, info['duration']-1/info['fps']))
            duration = min(4.0, info['duration']-seconds)
            filename = 'iamccs_postcorrect_' + uuid.uuid4().hex + '.mp4'
            destination = Path(settings()['temp_directory'])/filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                report = await asyncio.to_thread(render, path, destination, rows, interpolation, True, 16, seconds, duration)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
            return web.json_response(dict(video_path=str(destination), report=report))
    except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as error:
        return web.json_response({'error': str(error)}, status=400)


def register_routes():
    routes = PromptServer.instance.routes

    @routes.get('/iamccs/postcorrect/media')
    async def postcorrect_media(request):
        try:
            path = resolve_video(request.query.get('video_path', ''))
        except (ValueError, OSError) as error:
            return web.json_response({'error': str(error)}, status=400)
        return web.FileResponse(path)

    @routes.post('/iamccs/postcorrect/probe')
    async def postcorrect_probe(request):
        return await editor_request(request, 'probe')

    @routes.post('/iamccs/postcorrect/frame')
    async def postcorrect_frame(request):
        return await editor_request(request, 'frame')

    @routes.post('/iamccs/postcorrect/analyze')
    async def postcorrect_analyze(request):
        return await editor_request(request, 'analyze')

    @routes.post('/iamccs/postcorrect/preview')
    async def postcorrect_preview(request):
        return await editor_request(request, 'preview')

    @routes.post('/iamccs/postcorrect/apply')
    async def postcorrect_apply(request):
        return await editor_request(request, 'apply')

    @routes.post('/iamccs/postcorrect/delivery')
    async def postcorrect_delivery(request):
        return await editor_request(request, 'delivery')

    @routes.get('/iamccs/postcorrect/jobs/{job_id}')
    async def postcorrect_job(request):
        job = _jobs.get(request.match_info['job_id'])
        if job is None:
            return web.json_response({'error': 'Export job not found.'}, status=404)
        return web.json_response(job)

    @routes.post('/iamccs/postcorrect/jobs/{job_id}/cancel')
    async def postcorrect_cancel(request):
        job = _jobs.get(request.match_info['job_id'])
        if job is None:
            return web.json_response({'error': 'Export job not found.'}, status=404)
        job['cancelled'] = True
        return web.json_response({'cancelled': True})


NODE_CLASS_MAPPINGS = {'IAMCCS_PostCorrect': IAMCCS_PostCorrect}
NODE_DISPLAY_NAME_MAPPINGS = {'IAMCCS_PostCorrect': 'IAMCCS PostCorrect · Timeline'}
