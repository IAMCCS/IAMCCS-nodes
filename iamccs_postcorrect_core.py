"""Deterministic, streaming SDR grading. No model, latent or motion processing."""

from fractions import Fraction
from pathlib import Path
import json
import math
import shutil
import time

import av
import cv2
import numpy as np


NEUTRAL = dict(exposure=0.0, contrast=1.0, microcontrast=0.0,
               tint=0.0, temperature=0.0, saturation=1.0)
LIMITS = dict(exposure=(-4, 4), contrast=(0.25, 2), microcontrast=(-1, 1),
              tint=(-1, 1), temperature=(-1, 1), saturation=(0, 2))
DEFAULT_TIMELINE = json.dumps({'version': 1, 'keyframes': [dict(time=0, **NEUTRAL)]})
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
DEFAULT_CURVE = (1/3, 0.0, 2/3, 1.0)


def bezier_ease(position, curve=DEFAULT_CURVE):
    x1, y1, x2, y2 = curve
    def coordinate(t, a, b):
        return 3*(1-t)**2*t*a + 3*(1-t)*t*t*b + t**3
    low, high = 0.0, 1.0
    for _ in range(28):
        t = (low+high)/2
        if coordinate(t, x1, x2) < position:
            low = t
        else:
            high = t
    return coordinate((low+high)/2, y1, y2)


def parse_timeline(value):
    data = json.loads(value) if isinstance(value, str) else value
    if not isinstance(data, dict) or data.get('version') not in (1, 2):
        raise ValueError('Timeline must use version 1 or 2.')
    rows = data.get('keyframes')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Add at least one keyframe.')
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) - {'time', 'curve', 'curves', *NEUTRAL}:
            raise ValueError('Unknown keyframe control.')
        t = float(row['time'])
        if not math.isfinite(t) or t < 0:
            raise ValueError('Keyframe time must be finite and nonnegative.')
        grade = dict(time=t)
        for name, neutral in NEUTRAL.items():
            if data['version'] == 2 and name not in row:
                continue
            v = float(row.get(name, neutral))
            low, high = LIMITS[name]
            if not math.isfinite(v) or not low <= v <= high:
                raise ValueError(f'{name} must be between {low} and {high}.')
            grade[name] = v
        curves = row.get('curves', {})
        if not isinstance(curves, dict) or set(curves) - NEUTRAL.keys():
            raise ValueError('Unknown Bezier lane.')
        validated = {}
        for name, curve in {**curves, **({'curve': row['curve']} if 'curve' in row else {})}.items():
            if not isinstance(curve, (list, tuple)) or len(curve) != 4:
                raise ValueError('Bezier curve needs four normalized control coordinates.')
            curve = [float(x) for x in curve]
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in curve):
                raise ValueError('Bezier control coordinates must be between 0 and 1.')
            validated[name] = curve
        if 'curve' in validated:
            grade['curve'] = validated.pop('curve')
        if validated:
            grade['curves'] = validated
        result.append(grade)
    result.sort(key=lambda k: k['time'])
    if any(a['time'] == b['time'] for a, b in zip(result, result[1:])):
        raise ValueError('Merge keyframes with identical times.')
    return result


def grade_at(rows, seconds, interpolation='smooth'):
    if not math.isfinite(seconds):
        raise ValueError('Preview time must be finite.')
    if interpolation not in ('linear', 'smooth', 'bezier'):
        raise ValueError('Choose linear, smooth or bezier interpolation.')
    result = {}
    for name, neutral in NEUTRAL.items():
        keys = [row for row in rows if name in row]
        if not keys:
            result[name] = neutral
            continue
        result[name] = keys[-1][name]
        if seconds <= keys[0]['time']:
            result[name] = keys[0][name]
            continue
        for left, right in zip(keys, keys[1:]):
            if seconds <= right['time']:
                t = (seconds-left['time'])/(right['time']-left['time'])
                if interpolation == 'smooth':
                    t = t*t*(3-2*t)
                elif interpolation == 'bezier':
                    curve = left.get('curves', {}).get(name, left.get('curve', DEFAULT_CURVE))
                    t = bezier_ease(t, curve)
                result[name] = left[name]*(1-t)+right[name]*t
                break
    return result


def bands(y):
    # Radii scale with the image, rather than a workstation or a chosen model.
    radius = max(0.6, min(y.shape)/544.0)
    fine_base = cv2.GaussianBlur(y, (0, 0), radius)
    broad_base = cv2.GaussianBlur(y, (0, 0), 5*radius)
    return y-fine_base, fine_base-broad_base


def correct_rgb(rgb, grade):
    """Input/output uint8 RGB. Neutral is bit-exact before video encoding."""
    if all(grade[k] == v for k,v in NEUTRAL.items()):
        return rgb.copy(), 0.0
    x = rgb.astype(np.float32)/255
    y = x @ LUMA
    if grade['microcontrast']:
        _, mid = bands(y)
        # Only the mid band is adjusted. No temporal averaging or optical flow.
        x += (grade['microcontrast']*mid)[..., None]
    if grade['exposure']:
        x *= 2**grade['exposure']
    y = x @ LUMA
    if grade['contrast'] != 1:
        bounded = np.clip(y, 1e-6, 1-1e-6)
        logit = np.log(bounded)-np.log1p(-bounded)
        target = 1/(1+np.exp(-grade['contrast']*logit))
        target = np.where(y <= 0, y, np.where(y >= 1, y, target))
        x += (target-y)[..., None]
    if grade['tint'] or grade['temperature']:
        y = x @ LUMA
        gains = np.exp(np.array([0.12*grade['temperature'] + 0.06*grade['tint'],
                                 -0.06*grade['tint'],
                                 -0.12*grade['temperature'] + 0.06*grade['tint']], dtype=np.float32))
        x *= gains
        x *= (y/np.maximum(x @ LUMA, 1e-6))[..., None]
    y = x @ LUMA
    x = y[..., None] + grade['saturation']*(x-y[..., None])
    clipped = float(np.mean(np.any((x < 0) | (x > 1), axis=-1)))
    return np.rint(np.clip(x, 0, 1)*255).astype(np.uint8), clipped


def probe(path):
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError('The file has no video stream.')
        s = c.streams.video[0]
        rate = s.average_rate or s.guessed_rate
        if rate is None:
            raise ValueError('Video frame rate is unavailable; supply a master with valid timing metadata.')
        if s.codec_context.color_trc in (16, 18) or s.codec_context.format and any(p.bits > 8 for p in s.codec_context.format.components):
            raise ValueError('PostCorrect currently supports 8-bit SDR video; HDR/high-bit-depth needs a dedicated color-managed path.')
        duration = float(s.duration*s.time_base) if s.duration is not None else float(c.duration or 0)/av.time_base
        return dict(width=s.width, height=s.height, duration=duration,
                    fps=float(rate), frames=s.frames,
                    audio=bool(c.streams.audio), color_range=s.codec_context.color_range,
                    color_primaries=s.codec_context.color_primaries, color_trc=s.codec_context.color_trc)


def read_frame(path, seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Choose a finite nonnegative preview time.')
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        origin = float((s.start_time or 0)*s.time_base)
        c.seek(max(0, int((seconds+origin)/s.time_base)), stream=s, backward=True)
        last = None
        for f in c.decode(s):
            last = f
            if float(f.pts*f.time_base)-origin >= seconds-1e-5:
                return f.to_ndarray(format='rgb24')
        if last is not None:
            return last.to_ndarray(format='rgb24')
    raise ValueError('No frame is available at this time.')


def frame_metrics(rgb):
    x = rgb.astype(np.float32)/255
    y = x @ LUMA
    fine, mid = bands(y)
    p5, median, p95 = np.percentile(y, [5, 50, 95])
    return dict(median_luma=float(median), tonal_span=float(p95-p5),
                mid_band=float(np.sqrt(np.mean(mid**2))), fine_band=float(np.sqrt(np.mean(fine**2))),
                green_magenta=float(np.median(np.log((x[...,1]+.02)/np.sqrt((x[...,0]+.02)*(x[...,2]+.02))))),
                warm_cool=float(np.median(np.log((x[...,0]+.02)/(x[...,2]+.02)))))


def analyze(path, interval=3.0, check_interrupt=lambda: None):
    info = probe(path)
    refs = []
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            refs.append(frame_metrics(f.to_ndarray(format='rgb24')))
            if i == 9:
                break
    baseline = {k: float(np.median([r[k] for r in refs])) for k in refs[0]}
    samples, suggested = [], []
    times = np.unique(np.append(np.arange(0, info['duration'], interval), max(0, info['duration']-1/info['fps'])))
    previous = dict(NEUTRAL)
    for t in times:
        check_interrupt()
        metrics = frame_metrics(read_frame(path, float(t)))
        ratio = metrics['mid_band']/max(baseline['mid_band'], 1e-6)
        span = metrics['tonal_span']/max(baseline['tonal_span'], 1e-6)
        fine_ratio = metrics['fine_band']/max(baseline['fine_band'], 1e-6)
        # Conservative candidates, never an automatic restoration claim.
        candidate = dict(NEUTRAL,
            contrast=float(np.clip(1/max(span, 1e-6), .85, 1.08)),
            microcontrast=float(np.clip(1/max(ratio, 1e-6)-1, -.35, 0)),
            tint=float(np.clip((metrics['green_magenta']-baseline['green_magenta'])/.12, -.25, .25)),
            temperature=float(np.clip((baseline['warm_cool']-metrics['warm_cool'])/.24, -.25, .25)))
        if t == 0:
            candidate = dict(NEUTRAL)
        else:
            candidate = {k: .5*previous[k]+.5*candidate[k] for k in NEUTRAL}
        previous = candidate
        samples.append(dict(time=float(t), **metrics, tonal_span_ratio=span, mid_band_ratio=ratio,
                            fine_band_ratio=fine_ratio, review='Composition, motion and lighting can change these indices.'))
        suggested.append(dict(time=float(t), **candidate))
    return dict(reference='Median statistics of the first 10 decoded frames; full image, no face/feature tracking.',
                baseline=baseline, source=info, samples=samples,
                suggested_timeline=dict(version=1, keyframes=suggested),
                limitation='Indices describe image statistics, not recovered detail or a measured percentage of resolution loss. Review suggestions before applying them.')


def render(path, destination, rows, interpolation='smooth', enabled=True, crf=16,
           preview_start=None, preview_duration=4.0, check_interrupt=lambda: None, progress=lambda i: None):
    info = probe(path)
    started = time.perf_counter()
    if not enabled:
        if preview_start is not None:
            raise ValueError('Use the original player for a bypass motion preview.')
        shutil.copyfile(path, destination)
        return dict(source=info, bypass=True, bit_exact_file=True, elapsed_seconds=time.perf_counter()-started)
    count = 0
    clipping = 0.0
    preview = preview_start is not None
    with av.open(str(path)) as source, av.open(str(destination), 'w', options={'movflags': '+faststart'}) as target:
        iv = source.streams.video[0]
        if iv.width % 2 or iv.height % 2:
            raise ValueError('H.264 4:2:0 needs even width and height; no automatic resize is applied.')
        ov = target.add_stream('libx264', rate=iv.average_rate or iv.guessed_rate)
        ov.width, ov.height, ov.pix_fmt = iv.width, iv.height, 'yuv420p'
        ov.time_base = iv.time_base
        ov.options = {'crf': str(crf), 'preset': 'fast'}
        ov.codec_context.thread_count = 2
        for name in ('color_primaries','color_trc'):
            setattr(ov.codec_context, name, getattr(iv.codec_context, name))
        ov.codec_context.sample_aspect_ratio = iv.codec_context.sample_aspect_ratio or Fraction(1)
        ov.codec_context.color_range = 1
        ov.codec_context.colorspace = 1
        reformatter = av.video.reformatter.VideoReformatter()
        audio = {}
        if not preview:
            for stream in source.streams.audio:
                if stream.codec_context.name not in ('aac','mp3','alac'):
                    raise ValueError('MP4 audio copy supports AAC, MP3 or ALAC here. Convert other audio before grading.')
                audio[stream.index] = target.add_stream_from_template(stream)
        target.metadata.update(source.metadata)
        origin = float((iv.start_time or 0)*iv.time_base)
        if preview:
            source.seek(max(0, int((preview_start+origin)/iv.time_base)), stream=iv, backward=True)
        for packet in source.demux([iv, *source.streams.audio] if not preview else [iv]):
            check_interrupt()
            if packet.stream.index in audio and packet.dts is not None:
                packet.stream = audio[packet.stream.index]
                target.mux(packet)
            elif packet.stream.index == iv.index:
                for frame in packet.decode():
                    seconds = float(frame.pts*frame.time_base)-origin
                    if preview and seconds < preview_start-1e-5:
                        continue
                    if preview and seconds >= preview_start+preview_duration-1e-5:
                        break
                    rgb, fraction = correct_rgb(frame.to_ndarray(format='rgb24'), grade_at(rows, seconds, interpolation))
                    output = av.VideoFrame.from_ndarray(rgb, format='rgb24')
                    output = reformatter.reformat(output, format='yuv420p', src_colorspace='ITU709', dst_colorspace='ITU709',
                                                  src_color_range=2, dst_color_range=1)
                    output.time_base = frame.time_base
                    output.pts = round((seconds-preview_start)/float(frame.time_base)) if preview else frame.pts
                    target.mux(ov.encode(output))
                    clipping += fraction
                    count += 1
                    progress(count)
                if preview and count and seconds >= preview_start+preview_duration-1e-5:
                    break
        target.mux(ov.encode())
    return dict(source=info, bypass=False, frames=count, audio_packet_copy=not preview,
                silent_preview=preview, mean_clipped_pixel_fraction=clipping/max(count, 1),
                elapsed_seconds=time.perf_counter()-started, interpolation=interpolation,
                timeline=dict(version=2, keyframes=rows),
                limitation='Grading changes tone and color. It does not synthesize missing texture or change motion.')
