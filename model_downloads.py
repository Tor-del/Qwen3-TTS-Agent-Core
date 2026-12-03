import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from time import monotonic

from engine import REQUIRED, VOICE_MODELS, download_cache_path, snapshot_complete


class DownloadConflict(Exception):
    pass


class ModelDownloads:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}
        self.thread = None
        self.process = None
        self.closed = False

    def start(self, alias, on_complete):
        with self.lock:
            if self.closed or (self.thread and self.thread.is_alive()):
                raise DownloadConflict('A model download is already running or the core is stopping.')
            self.jobs[alias] = {'state': 'downloading', 'bytes': 0, 'total_bytes': 0}
            self.thread = threading.Thread(target=self.run, args=(alias, on_complete), name='model-download', daemon=True)
            self.thread.start()

    def snapshot(self):
        with self.lock:
            return {alias: dict(job) for alias, job in self.jobs.items()}

    def run(self, alias, on_complete):
        error = None
        try:
            cache = download_cache_path()
            cache.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, 'HF_HUB_OFFLINE': '0', 'HF_HUB_DISABLE_PROGRESS_BARS': '0',
                   'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_XET_CACHE': str(cache / 'xet')}
            with self.lock:
                if self.closed:
                    return
                self.process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), alias, str(cache)], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding='utf-8',
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                )
                process = self.process
            with process.stdout:
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if 'error' in event:
                        error = event['error']
                    elif 'bytes' in event:
                        with self.lock:
                            self.jobs[alias].update(bytes=event['bytes'], total_bytes=event['total_bytes'])
            if process.wait():
                raise RuntimeError(error or 'Hugging Face download failed.')
            on_complete()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            logging.warning('Model download failed for %s: %s', alias, error)
            with self.lock:
                self.jobs[alias].update(state='error', detail=error)
        else:
            with self.lock:
                self.jobs[alias].update(state='complete')
        finally:
            with self.lock:
                self.process = None

    def close(self):
        with self.lock:
            self.closed = True
            process, thread = self.process, self.thread
        if process and process.poll() is None:
            process.terminate()
        if thread:
            thread.join(timeout=5)
        if process and process.poll() is None:
            process.kill()
            process.wait()


def emit(**event):
    print(json.dumps(event), flush=True)


def download(alias, cache):
    # This function runs in a separate interpreter. Importing engine above sets offline defaults.
    os.environ['HF_HUB_OFFLINE'] = '0'
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm

    options = dict(cache_dir=cache, repo_id=VOICE_MODELS[alias], allow_patterns=list(REQUIRED),
                   endpoint='https://huggingface.co', token=False, max_workers=4)
    files = snapshot_download(**options, dry_run=True)
    if {file.filename for file in files} != set(REQUIRED):
        raise ValueError('Hugging Face snapshot is missing required model files.')
    total = sum(file.file_size or 0 for file in files if file.will_download)
    emit(bytes=0, total_bytes=total)

    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            self.report_bytes = kwargs.get('name') == 'huggingface_hub.snapshot_download' and kwargs.get('unit') == 'B'
            self.reported_at = float('-inf')
            super().__init__(*args, **kwargs)

        def display(self, *args, **kwargs):
            now = monotonic()
            if self.report_bytes and now - self.reported_at >= 0.25:
                self.reported_at = now
                emit(bytes=min(int(self.n), total), total_bytes=total)

    snapshot = Path(snapshot_download(**options, tqdm_class=Progress))
    if not snapshot_complete(snapshot):
        raise ValueError('The downloaded snapshot is incomplete.')
    emit(bytes=total, total_bytes=total)


if __name__ == '__main__':
    try:
        download(sys.argv[1], sys.argv[2])
    except Exception as exc:
        response = getattr(exc, 'response', None)
        if response is not None:
            emit(error=f'Hugging Face returned HTTP {response.status_code}.')
        elif type(exc) in (OSError, PermissionError, ValueError):
            emit(error=str(exc))
        else:
            emit(error=f'Download failed ({type(exc).__name__}). Check the core network connection and cache.')
        sys.exit(1)
