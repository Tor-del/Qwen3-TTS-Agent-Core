import logging
import os
import threading
from contextlib import closing
from pathlib import Path
from time import monotonic, perf_counter

from voices import decode_audio

# Set before importing Hugging Face, including in the dependency stack.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

MODELS = {size: f'Qwen/Qwen3-TTS-12Hz-{size}-Base' for size in ('1.7B', '0.6B')}
MODEL = MODELS['1.7B']
VOICE_MODELS = {
    'qwen3-tts-clone': MODELS['1.7B'],
    'qwen3-tts-clone-0.6b': MODELS['0.6B'],
    'qwen3-tts-custom-voice': 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    'qwen3-tts-custom-voice-0.6b': 'Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice',
    'qwen3-tts-voice-design': 'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign',
}
SPEAKERS = ('Vivian', 'Serena', 'Uncle_Fu', 'Dylan', 'Eric', 'Ryan', 'Aiden', 'Ono_Anna', 'Sohee')
REQUIRED = (
    'config.json', 'model.safetensors', 'generation_config.json', 'merges.txt',
    'vocab.json', 'tokenizer_config.json', 'preprocessor_config.json',
    'speech_tokenizer/config.json', 'speech_tokenizer/model.safetensors',
    'speech_tokenizer/preprocessor_config.json',
)


class ModelLoadError(RuntimeError):
    pass


def hub_cache_path():
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE).expanduser().absolute()


def download_cache_path():
    override = os.environ.get('QWEN3_TTS_DOWNLOAD_CACHE')
    return Path(override).expanduser().absolute() if override else hub_cache_path()


def file_complete(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def snapshot_complete(snapshot):
    return all(file_complete(snapshot / name) for name in REQUIRED)


class Engine:
    def __init__(self, chunk_size, model_id=MODEL, model_dir=None):
        self.lock = threading.Lock()
        self.chunk_size = chunk_size
        self.model = None
        self.primed = False
        self.model_id = model_id
        self.model_dir = model_dir
        self.availability = (float('-inf'), False)
        self.status = {'state': 'idle', 'ready': False, 'model': model_id,
                       'engine': 'faster-qwen3-tts / CUDA', 'missing': []}

    def update(self, **fields):
        self.status = {**self.status, **fields}

    def load(self):
        start = perf_counter()
        self.update(state='loading', ready=False, detail='')
        try:
            with self.lock:
                self._load()
        except Exception as error:
            logging.exception('Could not load model %s', self.model_id)
            self.update(state='error', detail=f'{type(error).__name__}: {error}',
                        startup_ms=round((perf_counter() - start) * 1000))
        else:
            self.update(state='ready', ready=True, startup_ms=round((perf_counter() - start) * 1000))

    def cache_repos(self):
        repository = 'models--' + self.model_id.replace('/', '--')
        return [cache / repository for cache in dict.fromkeys((hub_cache_path(), download_cache_path()))]

    @staticmethod
    def repo_snapshot(repo):
        try:
            commit = (repo / 'refs' / 'main').read_text(encoding='ascii').strip()
        except (OSError, UnicodeError):
            return None
        if len(commit) == 40 and all(char in '0123456789abcdef' for char in commit):
            return repo / 'snapshots' / commit
        return None

    def cached_snapshot(self):
        repos = self.cache_repos()
        candidates = [snapshot for repo in repos if (snapshot := self.repo_snapshot(repo))]
        for snapshot in candidates:
            if snapshot_complete(snapshot):
                self.update(cache=str(snapshot.parents[2]))
                return snapshot
        checked = candidates[0] if candidates else repos[0]
        missing = ([name for name in REQUIRED if not file_complete(checked / name)]
                   if candidates else ['refs/main', *REQUIRED])
        self.update(checked_path=str(checked), missing=missing)
        raise FileNotFoundError('Model snapshot not found or incomplete in the local Hugging Face caches.')

    def files_available(self):
        checked, available = self.availability
        now = monotonic()
        if now - checked >= 2:
            available = self.check_files()
            self.availability = now, available
        return available

    def check_files(self):
        if self.model_dir and snapshot_complete(self.model_dir.expanduser()):
            return True
        return any(snapshot_complete(snapshot) for repo in self.cache_repos()
                   if (snapshot := self.repo_snapshot(repo)))

    def _load(self):
        snapshot = self.model_dir.expanduser().absolute() if self.model_dir else None
        if snapshot is None or not snapshot_complete(snapshot):
            try:
                snapshot = self.cached_snapshot()
            except FileNotFoundError:
                if snapshot is None:
                    raise
        missing = []
        for name in REQUIRED:
            try:
                with (snapshot / name).open('rb') as file:
                    if not file.read(1):
                        missing.append(name)
            except OSError:
                missing.append(name)
        revision = snapshot.name if len(snapshot.name) == 40 and all(c in '0123456789abcdef' for c in snapshot.name) else None
        self.update(revision=revision, snapshot=str(snapshot), checked_path=str(snapshot), missing=missing)
        if missing:
            raise FileNotFoundError('The local snapshot contains missing, empty, or unreadable files.')

        import torch
        from faster_qwen3_tts import FasterQwen3TTS

        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch cannot access NVIDIA CUDA.')
        self.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, state='warming')
        model = FasterQwen3TTS.from_pretrained(str(snapshot), device='cuda', dtype=torch.bfloat16,
                                              attn_implementation='sdpa', local_files_only=True)
        model.warmup()
        self.model = model

    def profile(self, audio, transcript):
        import numpy as np

        wave = np.frombuffer(decode_audio(audio), dtype='<f4').copy()
        with self.lock:
            return self.model.model.create_voice_clone_prompt(
                ref_audio=(wave, 24000), ref_text=transcript, x_vector_only_mode=False)

    def prime(self, profile):
        if self.primed:
            return
        with closing(self.pcm('The model is warming up.', profile, lambda: False)) as stream:
            if next(stream, None) is None:
                raise RuntimeError('The engine returned no PCM during voice warmup.')
        self.primed = True

    def pcm(self, text, profile, cancelled, *, language='Auto'):
        import numpy as np
        import torch

        while not cancelled():
            if self.lock.acquire(timeout=0.05):
                break
        else:
            return
        try:
            if cancelled():
                return
            options = dict(text=text, language=language, chunk_size=self.chunk_size, non_streaming_mode=True)
            if self.model_id.endswith('-CustomVoice'):
                stream = self.model.generate_custom_voice_streaming(**options, **profile)
            elif self.model_id.endswith('-VoiceDesign'):
                stream = self.model.generate_voice_design_streaming(**options, **profile)
            else:
                stream = self.model.generate_voice_clone_streaming(**options, voice_clone_prompt=profile, xvec_only=False)
            try:
                while not cancelled():
                    try:
                        with torch.inference_mode():
                            audio, rate, _ = next(stream)
                    except StopIteration:
                        break
                    if rate != 24000:
                        raise RuntimeError(f'Expected 24000 Hz from the engine, received {rate} Hz.')
                    if audio.size:
                        yield (np.clip(audio, -1.0, 32767 / 32768) * 32768).astype('<i2').tobytes()
            finally:
                stream.close()
        finally:
            self.lock.release()
