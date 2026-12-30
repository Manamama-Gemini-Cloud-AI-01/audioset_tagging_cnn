#!/usr/bin/env python3
"""Live microphone sound-event monitor for PANNs Cnn14_DecisionLevelMax.

This is a small companion to audioset_tagging_cnn_inference_6.py, not a
replacement: it reuses the same checkpoint loader, model, label table and
3.125 Hz decision clock, but runs on a rolling window and serves a lightweight
browser graph instead of writing HDF5/PNG/Plotly/CSV/JSON artifacts.

Inputs
------
* --input PATH   Live WAV or raw PCM stream. PATH may be a FIFO (preferred) or
                 a growing WAV file; the format is auto-detected from its RIFF
                 header unless --input-format says otherwise.
* --cmd "CMD"    Run a command whose stdout is a WAV or raw PCM stream.
* --termux-mic   Termux only: loops short termux-microphone-record segments and
                 decodes them with ffmpeg. This is not sample-continuous (tiny
                 gaps at segment boundaries) and adds one segment of latency;
                 prefer a WAV FIFO if you have one. Chosen automatically on
                 Termux, so you rarely pass it.
* --replay FILE  Decode any media file with ffmpeg and feed it through the
                 exact same live pipeline at real-time speed (for testing or
                 demoing without a microphone).

With no source flag at all, the microphone is chosen for you: Termux uses
termux-microphone-record; other Linux boxes use pw-record (PipeWire), parec
(PulseAudio) or arecord (ALSA), whichever exists. Capture runs at the model's
own rate (32 kHz) unless --input-rate says otherwise, so nothing is resampled.

Output
------
A tiny HTTP server (default http://127.0.0.1:8787/) serves a canvas page with
the current top events and a scrolling eventogram over the last --history
seconds. No external JS library is loaded; the browser polls /updates.

Live microphone, no flags needed (Termux mic, or PipeWire/PulseAudio/ALSA here).
The graph is served at the URL it prints; open that in any browser (or not):
  python3 pytorch/audioset_tagging_cnn_live.py

Example WAV-over-FIFO mic (if you have a PCM/WAV streaming recorder):
  mkfifo /tmp/mic.wav
  my-wav-recorder /tmp/mic.wav &          # writes 32 kHz mono PCM WAV
  python3 pytorch/audioset_tagging_cnn_live.py --input /tmp/mic.wav

Quick check with a file:
  python3 pytorch/audioset_tagging_cnn_live.py --replay resources/R9_ZSCveAHg_7s.wav
"""

import argparse
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

# Same repo-relative anchoring as the batch script: runnable from any CWD and
# through symlinks/aliases.
SCRIPT_FILE = os.path.realpath(__file__)
SCRIPT_DIR = os.path.dirname(SCRIPT_FILE)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(1, os.path.join(SCRIPT_DIR, '..', 'utils'))

import config                                                        # noqa: E402
import audioset_tagging_cnn_inference_6 as batch                     # noqa: E402

try:
    import torchaudio
except (OSError, ImportError) as exc:                                # pragma: no cover
    print(f"ERROR: torchaudio and torch are not compatible ({exc}).\n"
          "Fix with: python -m pip install -U torch torchaudio torchcodec "
          "--extra-index-url https://download.pytorch.org/whl/cpu")
    sys.exit(1)


class _CaptureDone(threading.Event):
    def __init__(self):
        super().__init__()
        self.error = False


# ---------------------------------------------------------------------------
# Ring buffer + live hub
# ---------------------------------------------------------------------------
class AudioRing:
    """Fixed-size mono float32 ring buffer addressed by absolute sample index."""

    def __init__(self, capacity, rate):
        self.rate = rate
        self.cap = max(1, int(capacity))
        self.buf = np.zeros(self.cap, dtype=np.float32)
        self.total = 0          # absolute count of samples ever appended
        self.lock = threading.Lock()

    def append(self, samples):
        samples = np.asarray(samples, dtype=np.float32).ravel()
        if samples.size == 0:
            return
        if samples.size > self.cap:
            samples = samples[-self.cap:]
        with self.lock:
            n = samples.size
            pos = self.total % self.cap
            first = min(n, self.cap - pos)
            self.buf[pos:pos + first] = samples[:first]
            if n > first:
                self.buf[:n - first] = samples[first:]
            self.total += n

    def read_range(self, start, end):
        """Copy absolute samples [start, end), or None if unavailable/overwritten."""
        with self.lock:
            if start < 0 or end > self.total or start > end or end - start > self.cap:
                return None
            if start < self.total - self.cap:
                return None
            n = end - start
            if n == 0:
                return np.empty(0, dtype=np.float32)
            pos = start % self.cap
            first = min(n, self.cap - pos)
            out = np.empty(n, dtype=np.float32)
            out[:first] = self.buf[pos:pos + first]
            if n > first:
                out[first:] = self.buf[:n - first]
            return out


class LiveHub:
    """Thread-safe rolling history and update feed for the browser page."""

    def __init__(self, labels, history_seconds, top_k, decision_hz):
        self.labels = list(labels)
        self.history_seconds = float(history_seconds)
        self.top_k = int(top_k)
        self.decision_hz = float(decision_hz)
        self.rows = deque()     # (seq, t, probs int array 0..1000)
        self.seq = 0
        self.lock = threading.Lock()

    def publish(self, t, probs):
        # Round to 0..1000 so JSON is compact and the browser graph stays quick.
        packed = [int(round(float(v) * 1000.0)) for v in probs]
        with self.lock:
            seq = self.seq
            self.seq += 1
            self.rows.append((seq, float(t), packed))
            cutoff = float(t) - self.history_seconds - 1.0
            while self.rows and self.rows[0][1] < cutoff:
                self.rows.popleft()

    def updates(self, since_seq):
        with self.lock:
            rows = [[t, p] for s, t, p in self.rows if s > since_seq]
            return {
                'seq': self.seq - 1,
                'labels': self.labels,
                'decision_hz': self.decision_hz,
                'history_seconds': self.history_seconds,
                'top_k': self.top_k,
                'rows': rows,
            }


# ---------------------------------------------------------------------------
# Input decoding: raw PCM / WAV stream over a FIFO, growing file, or stdout
# ---------------------------------------------------------------------------
_PCM_FORMATS = {
    'u8': (1, 'u8'),
    's16le': (2, 's16'),
    's24le': (3, 's24'),
    's32le': (4, 's32'),
    'f32le': (4, 'f32'),
    'f64le': (8, 'f64'),
}


def _pcm_cfg(sample_format, channels, rate):
    if sample_format not in _PCM_FORMATS:
        raise ValueError(f'unsupported PCM format: {sample_format}')
    bps = _PCM_FORMATS[sample_format][0]
    if channels < 1:
        raise ValueError('channels must be >= 1')
    return {'sample_format': sample_format, 'channels': int(channels),
            'rate': int(rate), 'bytes_per_sample': bps,
            'frame_bytes': bps * int(channels)}


def _wav_frame_format(tag, bits):
    if tag == 1:            # PCM
        return {8: 'u8', 16: 's16le', 24: 's24le', 32: 's32le'}.get(bits)
    if tag == 3:            # IEEE float
        return {32: 'f32le', 64: 'f64le'}.get(bits)
    return None


def _read_exact_stream(f, n, follow, stop):
    buf = bytearray()
    while len(buf) < n and not stop.is_set():
        chunk = f.read(n - len(buf))
        if chunk:
            buf.extend(chunk)
        elif follow:
            time.sleep(0.02)
        else:
            break
    return bytes(buf)


def _skip_stream(f, n, follow, stop):
    left = n
    while left > 0 and not stop.is_set():
        chunk = f.read(min(left, 65536))
        if chunk:
            left -= len(chunk)
        elif follow:
            time.sleep(0.02)
        else:
            break


def _parse_wav_header(f, first12, follow, stop):
    if first12[:4] not in (b'RIFF', b'RF64') or first12[8:12] != b'WAVE':
        raise ValueError('not a RIFF/WAVE stream')
    cfg = None
    while not stop.is_set():
        hdr = _read_exact_stream(f, 8, follow, stop)
        if len(hdr) < 8:
            raise ValueError('truncated WAV header')
        cid = hdr[:4]
        size = struct.unpack('<I', hdr[4:])[0]
        if cid == b'fmt ':
            body = _read_exact_stream(f, size, follow, stop)
            if len(body) < 16:
                raise ValueError('short WAV fmt chunk')
            tag, channels, rate, _byte_rate, _align, bits = struct.unpack(
                '<HHIIHH', body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack('<H', body[24:26])[0]
            sample_format = _wav_frame_format(tag, bits)
            if sample_format is None:
                raise ValueError(f'unsupported WAV format tag={tag}, bits={bits}')
            cfg = _pcm_cfg(sample_format, channels, rate)
            if size & 1:
                _skip_stream(f, 1, follow, stop)
        elif cid == b'data':
            if cfg is None:
                raise ValueError('WAV data chunk before fmt chunk')
            return cfg
        else:
            _skip_stream(f, size + (size & 1), follow, stop)
    raise ValueError('stopped while reading WAV header')


def _decode_pcm(data, sample_format, channels):
    if sample_format == 'u8':
        x = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_format == 's16le':
        x = np.frombuffer(data, dtype='<i2').astype(np.float32) / 32768.0
    elif sample_format == 's24le':
        a = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        v = (a[:, 0].astype(np.int32) |
             (a[:, 1].astype(np.int32) << 8) |
             (a[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 0x800000, v - 0x1000000, v).astype(np.float32)
        x = v / 8388608.0
    elif sample_format == 's32le':
        x = np.frombuffer(data, dtype='<i4').astype(np.float32) / 2147483648.0
    elif sample_format == 'f32le':
        x = np.frombuffer(data, dtype='<f4').astype(np.float32)
    elif sample_format == 'f64le':
        x = np.frombuffer(data, dtype='<f8').astype(np.float32)
    else:                   # pragma: no cover - guarded by _pcm_cfg
        raise ValueError(sample_format)
    if channels > 1:
        n = (x.size // channels) * channels
        x = x[:n].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


def _feed_pcm(f, args, ring, stop, done, cfg, pending=b'', follow=False):
    frame_bytes = cfg['frame_bytes']
    frame_limit = None
    if args.duration and args.duration > 0:
        frame_limit = int(round(args.duration * cfg['rate']))
    frames_written = 0
    pending = bytearray(pending)
    block_frames = 2048
    try:
        while not stop.is_set():
            if len(pending) < frame_bytes:
                want = frame_bytes * block_frames - len(pending)
                chunk = f.read(max(want, frame_bytes))
                if chunk:
                    pending.extend(chunk)
                elif follow:
                    time.sleep(0.02)
                    continue
                else:
                    break
            n_frames = len(pending) // frame_bytes
            if n_frames == 0:
                continue
            n_frames = min(n_frames, block_frames)
            nbytes = n_frames * frame_bytes
            data = bytes(pending[:nbytes])
            del pending[:nbytes]
            samples = _decode_pcm(data, cfg['sample_format'], cfg['channels'])
            if frame_limit is not None:
                remaining = frame_limit - frames_written
                if remaining <= 0:
                    break
                if samples.size > remaining:
                    samples = samples[:remaining]
            ring.append(samples)
            frames_written += samples.size
            if frame_limit is not None and frames_written >= frame_limit:
                break
    finally:
        done.set()


def _raw_cfg_from_args(args, sample_format=None):
    # 'auto' means "no RIFF header, therefore raw PCM". Assume signed 16-bit LE,
    # which is what the pw-record/parec/arecord commands and the ffmpeg
    # fallbacks emit; without this, a raw stream under --input-format auto (the
    # default) died on "unsupported PCM format: auto".
    fmt = sample_format or args.input_format
    if fmt == 'auto':
        fmt = 's16le'
    return _pcm_cfg(fmt, args.input_channels, args.input_rate)


def _capture_stream(f, args, ring, stop, done, follow=False):
    """Decode a WAV or raw PCM byte stream from f into ring."""
    try:
        pending = b''
        if args.input_format == 'auto':
            head = _read_exact_stream(f, 12, follow, stop)
            if len(head) >= 12 and head[:4] in (b'RIFF', b'RF64') and head[8:12] == b'WAVE':
                cfg = _parse_wav_header(f, head, follow, stop)
            else:
                if stop.is_set():
                    return
                if not head:
                    raise ValueError('stream ended before any audio arrived')
                cfg = _raw_cfg_from_args(args)
                pending = head
        elif args.input_format == 'wav':
            head = _read_exact_stream(f, 12, follow, stop)
            cfg = _parse_wav_header(f, head, follow, stop)
        else:
            cfg = _raw_cfg_from_args(args)
        _feed_pcm(f, args, ring, stop, done, cfg, pending, follow)
    except Exception as exc:
        print(f"ERROR reading audio stream: {exc}", flush=True)
        done.error = True
        done.set()


def capture_input_path(path, args, ring, stop, done):
    try:
        f = open(path, 'rb', buffering=0)
    except OSError as exc:
        print(f"ERROR: cannot open input '{path}': {exc}", flush=True)
        done.error = True
        done.set()
        return
    try:
        follow = stat.S_ISREG(os.fstat(f.fileno()).st_mode)
        _capture_stream(f, args, ring, stop, done, follow=follow)
    finally:
        try:
            f.close()
        except OSError:
            pass


def capture_cmd(cmd, args, ring, stop, done):
    try:
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                                bufsize=0)
    except OSError as exc:
        print(f"ERROR: cannot start command: {exc}", flush=True)
        done.error = True
        done.set()
        return
    try:
        _capture_stream(proc.stdout, args, ring, stop, done, follow=False)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
        done.set()


def capture_replay(path, args, ring, stop, done):
    if not os.path.isfile(path):
        print(f"ERROR: replay file not found: {path}", flush=True)
        done.error = True
        done.set()
        return
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-vn',
           '-ac', '1', '-ar', str(args.input_rate), '-f', 'f32le', '-']
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    except OSError as exc:
        print(f"ERROR: cannot start ffmpeg: {exc}", flush=True)
        done.error = True
        done.set()
        return
    frame_limit = int(round(args.duration * args.input_rate)) if args.duration else None
    written = 0
    t0 = time.monotonic()
    speed = max(args.speed, 0.01)
    leftover = bytearray()
    try:
        while not stop.is_set():
            chunk = proc.stdout.read(4096 * 4)
            if not chunk:
                break
            leftover.extend(chunk)
            n_samp = len(leftover) // 4
            if n_samp == 0:
                continue
            nbytes = n_samp * 4
            arr = np.frombuffer(bytes(leftover[:nbytes]), dtype='<f4').astype(np.float32)
            del leftover[:nbytes]
            if frame_limit is not None:
                remaining = frame_limit - written
                if remaining <= 0:
                    break
                if arr.size > remaining:
                    arr = arr[:remaining]
            written += arr.size
            target = t0 + written / (args.input_rate * speed)
            wait = target - time.monotonic()
            if wait > 0 and stop.wait(wait):
                break
            ring.append(arr)
            if frame_limit is not None and written >= frame_limit:
                break
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
        if written == 0 and proc.returncode not in (0, None):
            print(f"ERROR: ffmpeg failed to decode '{path}' (exit {proc.returncode})", flush=True)
            done.error = True
        done.set()


def _mp4_has_moov(path):
    """True once the M4A/MP4 has a complete top-level moov box (finalised)."""
    try:
        with open(path, 'rb') as f:
            size = os.fstat(f.fileno()).st_size
            pos = 0
            while pos + 8 <= size:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    return False
                box_size = int.from_bytes(hdr[:4], 'big')
                box_type = hdr[4:8]
                header = 8
                if box_size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        return False
                    box_size = int.from_bytes(ext, 'big')
                    header = 16
                elif box_size == 0:
                    return False
                if box_size < header or pos + box_size > size:
                    return False
                if box_type == b'moov':
                    return True
                pos += box_size
            return False
    except OSError:
        return False


def _wait_for_moov(path, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not _mp4_has_moov(path):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def capture_termux_mic(args, ring, stop, done):
    exe = shutil.which('termux-microphone-record')
    if not exe:
        print("ERROR: termux-microphone-record not found. Install Termux:API "
              "(pkg install termux-api + the Termux:API app), or use --input "
              "with a WAV FIFO / --cmd.", flush=True)
        done.error = True
        done.set()
        return
    if not shutil.which('ffmpeg'):
        print("ERROR: ffmpeg not found; install it with: pkg install ffmpeg",
              flush=True)
        done.error = True
        done.set()
        return
    # Termux:API writes as its own app uid, so private $TMPDIR may not be
    # writable by it. Shared storage is the usual working location.
    base = None
    for cand in (os.path.expanduser('~/storage/shared'),
                 '/storage/emulated/0', tempfile.gettempdir()):
        if os.path.isdir(cand) and os.access(cand, os.W_OK):
            base = cand
            break
    try:
        tmpdir = tempfile.mkdtemp(prefix='audioset_live_', dir=base)
    except OSError as exc:
        print(f"ERROR: no writable directory for termux mic segments: {exc}", flush=True)
        done.error = True
        done.set()
        return
    frame_limit = int(round(args.duration * args.input_rate)) if args.duration else None
    written = 0
    seg_i = 0
    if not args.quiet:
        print(f"Termux mic fallback: recording in {args.segment_seconds:g}s "
              f"segments (small gaps at boundaries); prefer a WAV FIFO for "
              f"seamless capture.", flush=True)
    try:
        while not stop.is_set():
            seg_path = os.path.join(tmpdir, f'seg_{seg_i}.m4a')
            seg_i += 1
            started = False
            for rate in dict.fromkeys((args.input_rate, 44100, 16000, 8000)):
                bitrate = max(24, min(192, rate // 250))
                r = subprocess.run(
                    [exe, '-f', seg_path, '-r', str(rate), '-b', str(bitrate), '-c', '1'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                if r.returncode == 0:
                    started = True
                    break
            if not started:
                print(f"ERROR: termux-microphone-record could not start: {(r.stderr or '').strip()}",
                      flush=True)
                done.error = True
                break
            if stop.wait(args.segment_seconds):
                subprocess.run([exe, '-q'], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                break
            subprocess.run([exe, '-q'], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            # MediaRecorder writes the moov atom only when stopping finishes;
            # -q can return and the file size can pause before that write, so
            # wait for moov itself instead of trusting a stable size.
            _wait_for_moov(seg_path, 3.0)
            dec = None
            for _ in range(3):
                dec = subprocess.run(
                    ['ffmpeg', '-v', 'error', '-nostdin', '-i', seg_path,
                     '-ac', '1', '-ar', str(args.input_rate), '-f', 'f32le', '-'],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if dec.returncode == 0 and dec.stdout:
                    break
                time.sleep(0.1)
            if dec.returncode == 0 and dec.stdout:
                arr = np.frombuffer(dec.stdout, dtype='<f4').astype(np.float32)
                if frame_limit is not None:
                    remaining = frame_limit - written
                    arr = arr[:max(0, remaining)]
                if arr.size:
                    ring.append(arr)
                    written += arr.size
                    if frame_limit is not None and written >= frame_limit:
                        break
            elif not args.quiet:
                err = dec.stderr.decode('utf-8', 'replace').strip().splitlines()
                detail = f": {err[-1]}" if err else ''
                print(f"Warning: skipping empty mic segment "
                      f"{os.path.basename(seg_path)} "
                      f"(ffmpeg exit {dec.returncode}{detail})", flush=True)
            try:
                os.remove(seg_path)
            except OSError:
                pass
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        done.set()


# ---------------------------------------------------------------------------
# Recorder / inference engine
# ---------------------------------------------------------------------------
def _fmt_clock(seconds):
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def run_engine(args, model, device, ring, hub, stop, done):
    ratio = max(1, int(getattr(model, 'interpolate_ratio', 32)))
    decision_sec = ratio * args.hop_size / float(args.sample_rate)
    win_seg = max(1, int(round(args.window / decision_sec)))
    win_sec = win_seg * decision_sec
    edge_seg = max(0, int(round(args.edge / decision_sec)))
    dec_samples_in = int(round(decision_sec * args.input_rate))
    if dec_samples_in <= 0:
        raise ValueError('input_rate too low for a decision')
    out_per_decision = int(round(decision_sec * args.sample_rate))
    expected_out = win_seg * out_per_decision

    if not args.quiet:
        print(f"Decision clock: {1 / decision_sec:.4f} Hz ({decision_sec:.2f}s) | "
              f"window {win_sec:.2f}s ({win_seg} decisions) | "
              f"edge {edge_seg * decision_sec:.2f}s | step {args.step:.2f}s",
              flush=True)

    next_decision = 0
    last_run = None
    # Segmented Termux capture delivers a whole segment at once; allow that
    # burst to be drained from the ring instead of dropping its first rows.
    max_lag_seg = win_seg
    if getattr(args, 'termux_mic', False):
        max_lag_seg += int(np.ceil(args.segment_seconds / decision_sec))

    def infer_window(avail_dec, emit_from, emit_to):
        start_dec = avail_dec - win_seg
        start_sample = start_dec * dec_samples_in
        end_sample = avail_dec * dec_samples_in
        raw = ring.read_range(start_sample, end_sample)
        if raw is None or raw.size != end_sample - start_sample:
            return None
        x = torch.from_numpy(np.ascontiguousarray(raw)).to(device)
        if args.input_rate != args.sample_rate:
            x = torchaudio.functional.resample(x, args.input_rate, args.sample_rate)
        if x.numel() < expected_out:
            x = torch.nn.functional.pad(x, (0, expected_out - x.numel()))
        elif x.numel() > expected_out:
            x = x[:expected_out]
        with torch.inference_mode():
            out = model(x.unsqueeze(0), None)['framewise_output'][0]
        probs = out.detach().cpu().numpy()
        rows = []
        for k in range(emit_from, emit_to + 1):
            idx = (k - start_dec) * ratio
            block = probs[idx:idx + ratio]
            if block.size:
                # Same peak-preserving max pool as the batch script's 3.125 Hz grid.
                rows.append((k * decision_sec, block.max(axis=0)))
        return rows

    def emit_rows(rows):
        for t, probs in rows:
            hub.publish(t, probs)
            if not args.quiet:
                top = np.argsort(probs)[::-1][:5]
                line = '  '.join(f"{config.labels[i]} {float(probs[i]):.2f}"
                                 for i in top if probs[i] >= 0.01)
                print(f"[{_fmt_clock(t)}] {line or '(silence)'}", flush=True)

    while not stop.is_set():
        avail = ring.total // dec_samples_in
        latest = avail - 1 - edge_seg
        if avail >= win_seg and latest >= next_decision:
            now = time.monotonic()
            if last_run is not None:
                wait = last_run + args.step - now
                if wait > 0:
                    if stop.wait(wait):
                        break
                    continue
            oldest_sample = max(0, ring.total - ring.cap)
            oldest_dec = (oldest_sample + dec_samples_in - 1) // dec_samples_in
            floor_dec = max(oldest_dec, avail - max_lag_seg)
            if next_decision < floor_dec:
                if not args.quiet:
                    print(f"Note: inference is behind; skipping "
                          f"{floor_dec - next_decision} expired decision(s).",
                          flush=True)
                next_decision = floor_dec
            end = min(avail, next_decision + win_seg)
            emit_to = end - 1 - edge_seg
            rows = infer_window(end, next_decision, emit_to)
            if rows is None:
                stop.wait(0.02)
                continue
            emit_rows(rows)
            next_decision = emit_to + 1
            last_run = time.monotonic()
            continue
        if done.is_set():
            break
        stop.wait(0.03)
    # Decisions in the final edge window are deliberately not flushed: without
    # right-hand audio context they are less reliable than the batch script's
    # interior rows.


# ---------------------------------------------------------------------------
# Browser UI
# ---------------------------------------------------------------------------
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live Sound Events</title>
<style>
  :root {
    color-scheme: light;
    --bg: #fff;
    --fg: #000;
    --muted: #475569;
    --border: #000;
    --plot-bg: #fff;
    --frame: #000;
    --track: #ddd;
    --grid: rgba(0, 0, 0, 0.12);
    --now-line: rgba(0, 0, 0, 0.5);
    --class-lightness: 38%;
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --bg: #000;
    --fg: #fff;
    --muted: #a3a3a3;
    --border: #d4d4d4;
    --plot-bg: #000;
    --frame: #525252;
    --track: #262626;
    --grid: rgba(255, 255, 255, 0.12);
    --now-line: rgba(255, 255, 255, 0.7);
    --class-lightness: 65%;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 14px/1.35 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px;
           padding: 10px 14px; border-bottom: 1px solid var(--border); }
  h1 { font-size: 16px; margin: 0; }
  #clock { font-variant-numeric: tabular-nums; font-weight: 600; }
  #status { font-size: 12px; padding: 2px 8px; border: 1px solid var(--border); }
  #status.bad { background: var(--fg); color: var(--bg); border-color: var(--fg); }
  main { padding: 10px 14px 16px; display: grid; gap: 10px; }
  #bars { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
          gap: 4px 12px; min-height: 26px; }
  .barRow { display: grid; grid-template-columns: minmax(0, 1fr) 38px;
            gap: 2px 6px; align-items: center; }
  .barName { white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
             font-size: 12px; }
  .barVal { text-align: right; font-variant-numeric: tabular-nums; font-size: 12px; }
  .barTrack { grid-column: 1 / -1; height: 4px; background: var(--track); }
  .barFill { height: 100%; }
  canvas { width: 100%; height: clamp(250px, 46vh, 420px); display: block;
           border: 1px solid var(--border); background: var(--plot-bg); }
  .hint { font-size: 11px; margin: 0; color: var(--muted); }
</style>

</head>
<body>
<header>
  <h1>Live Sound Events</h1>
  <span id="clock">--:--</span>
  <span id="status">connecting…</span>
</header>
<main>
  <canvas id="heat"></canvas>
  <div id="bars"><span class="hint">Waiting for the first 3.125 Hz decisions…</span></div>
  
  <p class="hint">Scrolling eventogram (rolling window, 3.125 decisions/s). Version: ${server_version}. Top rows are the strongest classes in the visible history. </p>
</main>
<script>
const barsEl = document.getElementById('bars');
const canvas = document.getElementById('heat');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const clockEl = document.getElementById('clock');
const labels = [];
let rows = [];              // {t, p: Array(527) ints 0..1000}
let meta = {history: 60, topK: 10, hz: 3.125};
let lastSeq = -1;

function cssVar(name, fallback) {
  const value = getComputedStyle(document.documentElement)
    .getPropertyValue(name).trim();
  return value || fallback;
}

function classColor(i) {
  const lightness = cssVar('--class-lightness', '38%');
  return `hsl(${(i * 137.508) % 360} 72% ${lightness})`;
}

// Sequential multi-hue ramps with monotonic luminance (ColorBrewer YlOrRd):
// light theme runs white -> yellow -> orange -> dark maroon (darkens on white
// paper/eInk); dark theme is the reversed ramp anchored at pure black, so it
// brightens from black -> maroon -> orange -> pale yellow on the black page.
const heatStopsLight = [
  [0.000, [255, 255, 255]],
  [0.111, [255, 255, 204]],
  [0.222, [255, 237, 160]],
  [0.333, [254, 217, 118]],
  [0.444, [254, 178, 76]],
  [0.556, [253, 141, 60]],
  [0.667, [252, 78, 42]],
  [0.778, [227, 26, 28]],
  [0.889, [189, 0, 38]],
  [1.000, [128, 0, 38]],
];

const heatStopsDark = [
  [0.000, [0, 0, 0]],
  [0.111, [128, 0, 38]],
  [0.222, [189, 0, 38]],
  [0.333, [227, 26, 28]],
  [0.444, [252, 78, 42]],
  [0.556, [253, 141, 60]],
  [0.667, [254, 178, 76]],
  [0.778, [254, 217, 118]],
  [0.889, [255, 237, 160]],
  [1.000, [255, 255, 204]],
];

function heatColor(v) {
  v = Math.max(0, Math.min(1, v));
  const stops = document.documentElement.dataset.theme === 'dark'
    ? heatStopsDark : heatStopsLight;
  for (let k = 1; k < stops.length; k++) {
    const [p1, c1] = stops[k];
    const [p0, c0] = stops[k - 1];
    if (v <= p1) {
      const a = (v - p0) / Math.max(1e-9, p1 - p0);
      const c = c0.map((x, j) => Math.round(x + (c1[j] - x) * a));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  const c = stops[stops.length - 1][1];
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function fitText(text, maxW) {
  if (ctx.measureText(text).width <= maxW) return text;
  let s = text;
  while (s.length > 1 && ctx.measureText(s + '…').width > maxW) s = s.slice(0, -1);
  return s + '…';
}

function updateBars(latest) {
  barsEl.replaceChildren();
  if (!latest || !labels.length) return;
  const p = latest.p;
  const idxs = [];
  for (let i = 0; i < p.length; i++) if (p[i] >= 5) idxs.push(i);
  idxs.sort((a, b) => p[b] - p[a] || labels[a].localeCompare(labels[b]));
  const top = idxs.slice(0, 8);
  if (!top.length) {
    const s = document.createElement('span');
    s.className = 'hint';
    s.textContent = '(below 0.005 — silence)';
    barsEl.appendChild(s);
    return;
  }
  for (const idx of top) {
    const v = p[idx] / 1000;
    const row = document.createElement('div');
    row.className = 'barRow';
    const name = document.createElement('div');
    name.className = 'barName';
    name.textContent = labels[idx];
    name.style.color = classColor(idx);
    const val = document.createElement('div');
    val.className = 'barVal';
    val.textContent = v.toFixed(2);
    const track = document.createElement('div');
    track.className = 'barTrack';
    const fill = document.createElement('div');
    fill.className = 'barFill';
    fill.style.width = Math.min(100, v * 100) + '%';
    fill.style.background = classColor(idx);
    track.appendChild(fill);
    row.append(name, val, track);
    barsEl.appendChild(row);
  }
}

function draw() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.max(1, Math.round(rect.width * dpr));
  const ch = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw; canvas.height = ch;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  if (!rows.length || !labels.length) {
    ctx.fillStyle = cssVar('--muted', '#475569');
    ctx.font = '13px system-ui, sans-serif';
    ctx.fillText('Waiting for audio…', 14, 28);
    return;
  }
  const dt = 1 / meta.hz;
  const nowT = rows[rows.length - 1].t;
  const windowEnd = nowT + dt;
  const windowStart = Math.max(0, windowEnd - meta.history);
  const span = Math.max(1e-6, windowEnd - windowStart);
  const visible = rows.filter(r => r.t >= windowStart);

  // Top K classes by peak probability inside the visible window.
  const peak = new Float32Array(labels.length);
  for (const r of visible) {
    const p = r.p;
    for (let i = 0; i < p.length; i++) if (p[i] > peak[i]) peak[i] = p[i];
  }
  const order = Array.from({ length: labels.length }, (_, i) => i);
  order.sort((a, b) => peak[b] - peak[a] || labels[a].localeCompare(labels[b]));
  const k = Math.min(meta.topK, order.length);
  const chosen = order.slice(0, k);

  ctx.font = '12px system-ui, sans-serif';
  let maxLabel = 62;
  for (const i of chosen) maxLabel = Math.max(maxLabel,
    ctx.measureText(labels[i]).width);
  const left = Math.min(W * 0.46, maxLabel + 10);
  const bottom = 22, topPad = 6, rightPad = 6;
  const plotW = Math.max(10, W - left - rightPad);
  const plotH = Math.max(10, H - topPad - bottom);
  const rowH = plotH / Math.max(1, k);

  // Heatmap cells, clipped to the plot area.
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, topPad, plotW, plotH);
  ctx.clip();
  const cellW = Math.max(1, plotW * dt / span);
  for (const r of visible) {
    const x = left + ((r.t - windowStart) / span) * plotW;
    if (x + cellW < left || x > left + plotW) continue;
    for (let j = 0; j < k; j++) {
      // const v = r.p[chosen[j]] / 1000;
      // The current scores are low and the colour scale is linear, so almost everything is dark blue. In draw(), this boosts weak events (the bar numbers stay unchanged):
      const v = Math.sqrt(r.p[chosen[j]] / 1000);
      if (v <= 0.002) continue;
      ctx.fillStyle = heatColor(v);
      ctx.fillRect(x, topPad + j * rowH, cellW + 0.6, rowH + 0.6);
    }
  }
  // current-time line
  ctx.fillStyle = cssVar('--now-line', 'rgba(0,0,0,0.5)');
  ctx.fillRect(left + plotW - 1.5, topPad, 1.5, plotH);
  ctx.restore();

  // Row separators + labels.
  for (let j = 0; j < k; j++) {
    const y = topPad + j * rowH;
    ctx.strokeStyle = cssVar('--grid', 'rgba(0,0,0,0.12)');
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + plotW, y); ctx.stroke();
    const idx = chosen[j];
    ctx.fillStyle = classColor(idx);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(fitText(labels[idx], Math.max(10, left - 8)),
                 left - 5, y + rowH / 2);
  }
  ctx.strokeStyle = cssVar('--frame', '#000');
  ctx.strokeRect(left, topPad, plotW, plotH);

  // Time ticks (relative seconds, ending at 'now').
  ctx.fillStyle = cssVar('--muted', '#475569');
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const tickStep = span > 35 ? 10 : (span > 12 ? 5 : 2);
  const firstTick = Math.ceil(windowStart / tickStep) * tickStep;
  for (let tt = firstTick; tt <= windowEnd + 1e-6; tt += tickStep) {
    const x = left + ((tt - windowStart) / span) * plotW;
    if (x < left || x > left + plotW) continue;
    const ago = Math.round(windowEnd - tt);
    ctx.fillText(ago === 0 ? 'now' : `-${ago}s`, x, topPad + plotH + 4);
  }
}

function setStatus(ok, detail) {
  statusEl.textContent = ok ? 'live' : 'reconnecting…';
  statusEl.className = ok ? 'ok' : 'bad';
  statusEl.title = detail || '';
}

function fmtClock(t) {
  const s = Math.max(0, Math.floor(t));
  const m = Math.floor(s / 60);
  const ss = String(s % 60).padStart(2, '0');
  return `${String(m).padStart(2, '0')}:${ss}`;
}

let pollTimer = null;
async function poll() {
  try {
    const resp = await fetch('/updates?since=' + lastSeq, {cache: 'no-store'});
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const j = await resp.json();
    meta.history = j.history_seconds;
    meta.topK = j.top_k;
    meta.hz = j.decision_hz || meta.hz;
    if (!labels.length && j.labels) labels.push(...j.labels);
    let added = false;
    for (const item of j.rows) {
      rows.push({t: item[0], p: item[1]});
      added = true;
    }
    if (typeof j.seq === 'number' && j.seq >= 0) lastSeq = j.seq;
    if (rows.length) {
      const nowT = rows[rows.length - 1].t;
      while (rows.length && rows[0].t < nowT - meta.history - 2) rows.shift();
      if (added) {
        updateBars(rows[rows.length - 1]);
        clockEl.textContent = fmtClock(nowT);
        draw();
      }
    } else if (added) {
      draw();
    }
    setStatus(true);
  } catch (e) {
    setStatus(false, String(e));
  }
  pollTimer = setTimeout(poll, 250);
}

const isAndroid = /Android/i.test(navigator.userAgent);
const darkQuery = window.matchMedia('(prefers-color-scheme: dark)');

function applyTheme() {
  document.documentElement.dataset.theme =
    (!isAndroid && darkQuery.matches) ? 'dark' : 'light';
  if (rows.length) updateBars(rows[rows.length - 1]);
  draw();
}
if (!isAndroid) {
  if (darkQuery.addEventListener) darkQuery.addEventListener('change', applyTheme);
  else if (darkQuery.addListener) darkQuery.addListener(applyTheme);
}

window.addEventListener('resize', draw);
applyTheme();
poll();
</script>
</body>
</html>
"""


class LiveHandler(BaseHTTPRequestHandler):
    server_version = 'AudiosetLive 1.1.3'

    def log_message(self, fmt, *args):
        pass

    def _send_bytes(self, status, content_type, body):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ('/', '/index.html'):
            page = PAGE_HTML.replace('${server_version}', self.server_version)
            self._send_bytes(200, 'text/html; charset=utf-8', page.encode('utf-8'))
            return
        if parsed.path == '/updates':
            try:
                since = int(parse_qs(parsed.query).get('since', ['-1'])[0])
            except (TypeError, ValueError):
                since = -1
            payload = json.dumps(self.server.hub.updates(since),
                                 separators=(',', ':')).encode('utf-8')
            self._send_bytes(200, 'application/json; charset=utf-8', payload)
            return
        if parsed.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        self._send_bytes(404, 'text/plain; charset=utf-8', b'not found\n')
        
def start_server(host, port, hub):
    server = ThreadingHTTPServer((host, port), LiveHandler)
    server.daemon_threads = True
    server.hub = hub
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': 0.2}, daemon=True)
    thread.start()
    return server, thread


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
# Capture at the model's own rate. The model is 32 kHz, so capturing at the
# device's combined 48 kHz only made torchaudio resample every window back down.
DEFAULT_INPUT_RATE = 32000


def _is_termux():
    """True when running under Termux (its mic is termux-microphone-record)."""
    return 'com.termux' in os.environ.get('PREFIX', '')


def _linux_capture_command(rate, channels):
    """First available live-capture command on a Linux desktop, or None.

    Ordered by how modern the audio server is: PipeWire, then PulseAudio, then
    bare ALSA. All three write raw PCM to stdout, which is what the 'auto' input
    format assumes for a stream that does not start with a RIFF header.
    """

    # This seems to be the right sequence, universal:         
    if shutil.which('arecord'):
        return f'arecord -q -f S16_LE -r {rate} -c {channels} -t raw -'
        
    if shutil.which('parec'):
        return f'parec --format=s16le --rate={rate} --channels={channels}'
        
    if shutil.which('pw-record'):
     # This errors:  --raw , on Compiled with libpipewire 1.0.5, so we put it at the end: 
        return f'pw-record --format s16 --raw --rate {rate} --channels {channels} -'

        
        
    return None


def pick_default_source(args):
    """(kind, value) for the microphone when no source flag was given, else None.

    kind is 'termux' (use the segmented fallback) or 'cmd' (a shell command).
    """
    if _is_termux() and shutil.which('termux-microphone-record'):
        return ('termux', None)
    cmd = _linux_capture_command(args.input_rate, args.input_channels)
    return ('cmd', cmd) if cmd else None


def build_parser():
    p = argparse.ArgumentParser(
        description='Live microphone sound-event graph (rolling-window PANNs SED).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument('--input', metavar='PATH',
                     help='WAV or raw PCM stream: FIFO (preferred) or growing file.')
    src.add_argument('--cmd', metavar='CMD',
                     help='Command whose stdout is a WAV or raw PCM stream.')
    src.add_argument('--replay', metavar='FILE',
                     help='Replay any media file through the live pipeline (ffmpeg).')
    src.add_argument('--termux-mic', action='store_true',
                     help='Loop termux-microphone-record segments (chosen automatically '
                          'on Termux; has small gaps and one segment of latency).')

    p.add_argument('--input-format', default='auto',
                   choices=['auto', 'wav', 'u8', 's16le', 's24le', 's32le', 'f32le', 'f64le'],
                   help='Format of --input/--cmd (auto detects RIFF/WAVE, else raw PCM).')
    p.add_argument('--input-rate', type=int, default=DEFAULT_INPUT_RATE,
                   help='Capture sample rate in Hz; 32000 is the model rate, so the '
                        'default needs no resampling (raw PCM, termux mic or ffmpeg).')
    p.add_argument('--input-channels', type=int, default=1,
                   help='Channel count for raw PCM streams (WAV carries its own).')
    p.add_argument('--speed', type=float, default=1.0,
                   help='Replay speed multiplier (1 = real time).')
    p.add_argument('--duration', type=float, default=0.0,
                   help='Stop after this many seconds of audio (0 = unlimited).')

    p.add_argument('--window', type=float, default=2.56,
                   help='Rolling model window in seconds (snapped to 0.32 s decisions).')
    p.add_argument('--step', type=float, default=0.32,
                   help='Minimum wall time between inference runs in seconds.')
    p.add_argument('--edge', type=float, default=0.32,
                   help='Future context margin withheld from emitted decisions (seconds).')
    p.add_argument('--history', type=float, default=60.0,
                   help='Visible rolling history in the graph (seconds).')
    p.add_argument('--top-k', type=int, default=10,
                   help='Number of class rows in the scrolling heatmap.')

    p.add_argument('--host', default='127.0.0.1', help='HTTP bind address.')
    p.add_argument('--port', type=int, default=8787, help='HTTP port (0 = ephemeral).')
    p.add_argument('--segment-seconds', type=float, default=3.0,
                   help='Segment length for the --termux-mic fallback.')
    p.add_argument('-q', '--quiet', action='store_true',
                   help='Suppress row-by-row terminal output and notes.')

    p.add_argument('--model_type', default=batch.DEFAULT_MODEL_TYPE,
                   help='Model architecture type (SED decision-level model).')
    p.add_argument('--checkpoint_path', default=None,
                   help='Path to pretrained .pth (default: standard checkpoint search).')
    p.add_argument('--sample_rate', type=int, default=32000)
    p.add_argument('--window_size', type=int, default=1024)
    p.add_argument('--hop_size', type=int, default=320)
    p.add_argument('--mel_bins', type=int, default=64)
    p.add_argument('--fmin', type=int, default=50)
    p.add_argument('--fmax', type=int, default=14000)
    p.add_argument('--no_cuda', '--cpu', dest='cuda', action='store_false', default=True,
                   help='Force CPU inference.')
    return p


def main(argv=None):
    print()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not any((args.input, args.cmd, args.replay, args.termux_mic)):
        source = pick_default_source(args)
        if source is None:
            parser.print_help()
            print("\nNo microphone backend found: install PipeWire (pw-record), "
                  "PulseAudio (parec) or ALSA (arecord), or pass --input/--cmd.",
                  flush=True)
            return 2
        kind, value = source
        if kind == 'termux':
            args.termux_mic = True
        else:
            args.cmd = value
    if args.duration < 0:
        parser.error('--duration must be >= 0')
    if args.window <= 0 or args.step <= 0 or args.edge < 0:
        parser.error('--window and --step must be > 0, and --edge must be >= 0')
    if args.input_rate <= 0 or args.input_channels <= 0:
        parser.error('--input-rate and --input-channels must be > 0')
    if args.history <= 0 or args.top_k < 1 or args.segment_seconds <= 0:
        parser.error('--history, --top-k and --segment-seconds must be positive')

    checkpoint = batch.resolve_checkpoint(args.checkpoint_path, args.model_type)
    if checkpoint is None:
        return 1
    if args.checkpoint_path and os.path.abspath(args.checkpoint_path) != checkpoint:
        print(f"Using {checkpoint}", flush=True)
    args.checkpoint_path = checkpoint

    device = torch.device('cuda' if (args.cuda and torch.cuda.is_available()) else 'cpu')
    if not args.quiet:
        print(f"Model: {args.model_type} | checkpoint: {os.path.basename(checkpoint)} | device: {device}",
              flush=True)
        src_desc = (args.input or args.cmd or args.replay or
                    ('termux-microphone-record segments' if args.termux_mic else '?'))
        print(f"Source: {src_desc}", flush=True)
        print("Loading model…", flush=True)
    model = batch.load_model_cached(args, device)
    model.eval()

    ratio = max(1, int(getattr(model, 'interpolate_ratio', 32)))
    decision_sec = ratio * args.hop_size / float(args.sample_rate)
    decision_hz = 1.0 / decision_sec
    win_seg = max(1, int(round(args.window / decision_sec)))
    if int(round(args.edge / decision_sec)) >= win_seg:
        parser.error('--edge must be smaller than --window')
    window_sec = win_seg * decision_sec
    ring_seconds = window_sec + 1.5
    ring = AudioRing(int(np.ceil(ring_seconds * args.input_rate)) + 4 * args.input_rate,
                     args.input_rate)
    hub = LiveHub(config.labels, args.history, args.top_k, decision_hz)

    server, server_thread = start_server(args.host, args.port, hub)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    if host in ('0.0.0.0', ''):
        url = f"http://127.0.0.1:{port}/"
    if not args.quiet:
        print()
        print(f"Live graph: {url}", flush=True)
        print()
    stop = threading.Event()
    done = _CaptureDone()
    if args.input:
        capture_fn = lambda: capture_input_path(args.input, args, ring, stop, done)
    elif args.cmd:
        capture_fn = lambda: capture_cmd(args.cmd, args, ring, stop, done)
    elif args.replay:
        capture_fn = lambda: capture_replay(args.replay, args, ring, stop, done)
    else:
        capture_fn = lambda: capture_termux_mic(args, ring, stop, done)
    capture_thread = threading.Thread(target=capture_fn, daemon=True)
    capture_thread.start()

    try:
        run_engine(args, model, device, ring, hub, stop, done)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        stop.set()
        capture_thread.join(timeout=1.5)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=1.0)
    return 1 if done.error else 0


if __name__ == '__main__':
    sys.exit(main())
