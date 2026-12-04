import argparse
import gc
import json
import logging
import os
import signal
import ssl
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from engine import Engine, MODEL, MODELS, SPEAKERS, VOICE_MODELS, ModelLoadError
from diagnostics import configure_logs
from management import ManagementServer
from model_downloads import DownloadConflict, ModelDownloads
from protocol import APP_NAME, PUBLIC_MODEL, model_language
from server import Api, SynthesisQueue
from settings import DEFAULT, load_settings, new_key, save_settings, validate_settings
from voices import MountedVoiceLibrary, VoiceLibrary, reference_revision, voice_id_from, voice_kind, voice_options


@dataclass(frozen=True)
class CloneReference:
    audio: Path
    transcript: str
    revision: tuple


def voice_model(data):
    kind = voice_kind(data)
    if kind == 'VoiceDesign':
        return 'qwen3-tts-voice-design'
    prefix = 'qwen3-tts-custom-voice' if kind == 'CustomVoice' else 'qwen3-tts-clone'
    return prefix + ('-0.6b' if (data.get('Synthesis') or {}).get('Compact') else '')


class Application:
    def __init__(self, path, chunk_size, queue_size, model_id=MODEL, *, model_dir=None,
                 library=None, api_config=None):
        self.library = library if library is not None else VoiceLibrary(path / 'voices')
        self.settings_path = path / 'settings.json' if api_config is None else None
        self.settings_error = ''
        if api_config is not None:
            self.settings, self.key = api_config
        else:
            try:
                self.settings, self.key = load_settings(self.settings_path)
            except (OSError, ValueError, KeyError) as error:
                self.settings, self.key = dict(DEFAULT), new_key()
                self.settings_error = f'Could not read the public API settings ({type(error).__name__}). Apply them again.'
        self.engine = Engine(chunk_size, model_id, model_dir)
        self.engine.update(state='loading')
        self.engines = {model: self.engine if model == model_id else Engine(chunk_size, model)
                        for model in VOICE_MODELS.values()}
        for engine in self.engines.values():
            engine.lock = self.engine.lock
        self.auxiliary = None
        self.auxiliary_profiles = {}
        self.queue = SynthesisQueue(queue_size + 1)
        self.downloads = ModelDownloads()
        self.api = Api(self)
        self.voices = {voice_id: (data, None, '') for voice_id, data in self.library.list().items()}
        self.voice_revisions = {}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='voice')

    def initialize(self):
        self.engine.load()
        logging.info('Engine status %s', json.dumps(self.engine.status, ensure_ascii=False))
        for voice_id, (data, _, _) in self.voices.copy().items():
            self.prepare(voice_id, data)

    def prepare(self, voice_id, data):
        self.voice_revisions[voice_id] = self.library.revision(voice_id, data)
        self.voices[voice_id] = self.prepare_record(voice_id, data)

    def prepare_record(self, voice_id, data):
        kind = voice_kind(data)
        if kind != 'Clone':
            options = voice_options(data, kind)
            speaker = options.get('speaker')
            if speaker and speaker.casefold() not in {name.casefold() for name in SPEAKERS}:
                return data, None, 'Unknown speaker preset'
            return data, options, 'Ready' if self.has_model(voice_model(data)) else 'Model files unavailable'
        transcript = data.get('Transcript') or ''
        profile = None
        if not transcript.strip():
            state = 'Transcript required'
        elif not self.engine.status['ready']:
            state = 'Waiting for model'
        else:
            try:
                profile = self.engine.profile(self.library.audio(voice_id, data), transcript)
                self.engine.prime(profile)
                state = 'Ready'
            except Exception as error:
                profile = None
                state = f'Voice preparation failed ({type(error).__name__}).'
                logging.error('Profile preparation failed for %s (%s)', voice_id, type(error).__name__)
        return data, profile, state

    def refresh_voices(self):
        records, revisions = {}, {}
        for voice_id, data in self.library.refresh().items():
            revision = self.library.revision(voice_id, data)
            existing = self.voices.get(voice_id)
            if (existing and existing[1] is not None and existing[0] == data
                    and self.voice_revisions.get(voice_id) == revision):
                records[voice_id] = existing
            else:
                records[voice_id] = self.prepare_record(voice_id, data)
            revisions[voice_id] = revision
        self.voices, self.voice_revisions = records, revisions

    def delete_voice(self, voice_id):
        if voice_id not in self.voices:
            raise KeyError(voice_id)
        self.library.remove(voice_id)
        del self.voices[voice_id]
        self.voice_revisions.pop(voice_id, None)

    def voice_catalog(self):
        catalog = {}
        for voice_id, (data, profile, state) in self.voices.copy().items():
            model = voice_model(data)
            ready = self.voice_ready(data, profile)
            if ready:
                state = 'Ready'
            elif state == 'Ready':
                state = 'Model files unavailable'
            catalog[voice_id] = {'metadata': data, 'ready': ready, 'state': state,
                                 'kind': voice_kind(data), 'model': model}
        return catalog

    def has_model(self, model):
        engine = self.engines.get(VOICE_MODELS.get(model, model))
        return bool(engine and (engine.status['ready'] or engine.files_available()))

    def voice_ready(self, data, profile):
        model = voice_model(data)
        if voice_kind(data) != 'Clone':
            return profile is not None and self.has_model(model)
        target = self.engines[VOICE_MODELS[model]]
        if target is self.engine:
            return profile is not None
        return bool((data.get('Transcript') or '').strip() and self.has_model(model))

    def model_catalog(self):
        return [self.engine.model_id, *(model for model in VOICE_MODELS if self.has_model(model))]

    def model_statuses(self):
        models = {}
        downloads = self.downloads.snapshot()
        for alias, model_id in VOICE_MODELS.items():
            engine = self.engines[model_id]
            state = engine.status['state']
            cached = engine.status['ready'] or engine.files_available()
            if state == 'idle':
                state = 'available' if cached else 'missing'
            models[alias] = {'model': model_id, 'state': state, 'downloadable': not cached,
                             'download': downloads.get(alias)}
        return models

    def download_model(self, alias):
        if alias not in VOICE_MODELS:
            raise ValueError('Select a supported model.')
        if self.has_model(alias):
            raise DownloadConflict('The model files are already available.')
        engine = self.engines[VOICE_MODELS[alias]]

        def finish():
            engine.availability = (float('-inf'), False)
            if not engine.files_available():
                raise RuntimeError('The downloaded model is missing from the configured cache.')
            if engine is self.engine:
                self.worker.submit(self.initialize_downloaded_base)

        self.downloads.start(alias, finish)

    def initialize_downloaded_base(self):
        if not self.engine.status['ready']:
            self.initialize()

    def custom_speaker_model(self):
        return next((alias for alias in ('qwen3-tts-custom-voice', 'qwen3-tts-custom-voice-0.6b')
                     if self.has_model(alias)), None)

    def custom_speakers(self):
        return SPEAKERS if self.custom_speaker_model() else ()

    def stream_speech(self, target, text, profile, cancelled, *, language):
        if cancelled():
            return
        engine = self.engines[target]
        if engine is not self.engine and engine is not self.auxiliary:
            if self.auxiliary is not None:
                self.auxiliary_profiles.clear()
                self.auxiliary.update(ready=False, state='idle')
                self.auxiliary.model = None
                self.auxiliary.primed = False
                self.auxiliary = None
                gc.collect()
            engine.load()
            if not engine.status['ready']:
                raise ModelLoadError('Could not load the requested model.')
            self.auxiliary = engine
        if cancelled():
            return
        if target.endswith('-Base') and isinstance(profile, CloneReference):
            if reference_revision(profile.audio) != profile.revision:
                raise RuntimeError('The voice reference changed while the request was queued.')
            cached = self.auxiliary_profiles.get(profile.audio)
            if not cached or cached[0] != profile:
                cached = profile, engine.profile(profile.audio, profile.transcript)
                self.auxiliary_profiles[profile.audio] = cached
            profile = cached[1]
        yield from engine.pcm(text, profile, cancelled, language=language)

    def import_voice(self, source):
        voice_id, data = self.library.import_voice(source)
        self.prepare(voice_id, data)
        return voice_id

    def edit_transcript(self, voice_id, text):
        data, _, _ = self.voices[voice_id]
        if voice_kind(data) != 'Clone':
            raise ValueError('Only clone voices have a reference transcript.')
        updated = self.library.edit_transcript(voice_id, data, text)
        self.voices[voice_id] = (updated, None, 'Preparing voice')
        self.prepare(voice_id, updated)
        return voice_id

    def reload_voice(self, voice_id):
        data, _, _ = self.voices[voice_id]
        self.voices[voice_id] = (data, None, 'Preparing voice')
        try:
            data = self.library.read(voice_id)
        except Exception:
            self.voices[voice_id] = (data, None, 'Could not read voice')
            raise
        self.prepare(voice_id, data)
        return voice_id

    def replace_reference(self, voice_id, source):
        data, profile, state = self.voices[voice_id]
        self.voices[voice_id] = (data, None, 'Preparing voice')
        try:
            self.library.replace_reference(voice_id, data, source)
        except Exception:
            self.voices[voice_id] = (data, profile, state)
            raise
        self.prepare(voice_id, data)
        return voice_id

    def profile_for(self, voice_id, *, api=False):
        record = self.voices.get(voice_id)
        if record and (not api or record[0].get('ApiAvailable', True)):
            return record[1]
        return None

    def api_voices(self):
        voices = [{'id': voice_id, 'name': data['Name'], 'description': data.get('Description') or '',
                   'model': PUBLIC_MODEL, 'type': voice_kind(data)}
                  for voice_id, (data, profile, _) in self.voices.copy().items()
                  if data.get('ApiAvailable', True) and self.voice_ready(data, profile)]
        return voices + [{'id': name, 'name': name, 'description': '', 'model': PUBLIC_MODEL, 'type': 'CustomVoice'}
                         for name in self.custom_speakers()]

    def model_for_voice(self, voice, *, public):
        record = self.voices.get(voice_id_from(voice) or voice)
        if record:
            data, _, _ = record
            return voice_model(data) if not public or data.get('ApiAvailable', True) else None
        if voice == 'voice-design':
            return 'qwen3-tts-voice-design'
        if any(name.casefold() == voice.casefold() for name in SPEAKERS):
            return self.custom_speaker_model()
        return None

    def target_profile(self, target, voice, *, public):
        voice = voice_id_from(voice) or voice
        record = self.voices.get(voice)
        if not record or (public and not record[0].get('ApiAvailable', True)):
            return None
        data, profile, _ = record
        kind = voice_kind(data)
        if kind == 'Clone' and target.endswith('-Base'):
            if self.engines[target] is self.engine:
                return profile
            transcript = data.get('Transcript') or ''
            if transcript.strip():
                audio = self.library.audio(voice, data)
                revision = reference_revision(audio)
                return CloneReference(audio, transcript, revision) if revision else None
            return None
        suffix = {'CustomVoice': '-CustomVoice', 'VoiceDesign': '-VoiceDesign'}.get(kind)
        return profile if suffix and target.endswith(suffix) else None

    def health(self):
        return {**self.engine.status, 'api': self.api.server is not None,
                'voices_ready': len(self.api_voices())}

    def apply_settings(self, data, key):
        validate_settings(data, key)
        previous = self.settings
        self.api.apply(data)
        try:
            save_settings(self.settings_path, data, key)
        except Exception:
            self.api.apply(previous)
            raise
        self.settings, self.key = data, key
        self.settings_error = ''


def key_from_env(name):
    secret_file = os.environ.get(name + '_FILE')
    key = os.environ.get(name)
    if secret_file and key:
        raise ValueError('Specify only one source for the API key.')
    if secret_file:
        key = Path(secret_file).read_text(encoding='utf-8-sig').rstrip('\r\n')
    if not key:
        raise ValueError(f'Set {name} or {name}_FILE.')
    return key


def server_config(host, port):
    key = key_from_env('QWEN3_TTS_API_KEY')
    settings = {'enabled': True, 'host': host, 'port': port}
    return validate_settings(settings, key), key


def stop_event():
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stopped.set())
    return stopped


@contextmanager
def management(args, app, stopped):
    if args.admin_port is None:
        yield
        return
    if (args.local_admin_key and app.settings_path and args.admin_host == '127.0.0.1'
            and not (os.environ.get('QWEN3_TTS_ADMIN_KEY') or os.environ.get('QWEN3_TTS_ADMIN_KEY_FILE'))):
        path = app.settings_path.parent / 'management-key.txt'
        try:
            with path.open('x', encoding='ascii') as file:
                file.write(new_key() + '\n')
        except FileExistsError:
            pass
        key = path.read_text(encoding='ascii').strip()
        logging.info('Local management key file: %s', path)
    else:
        key = key_from_env('QWEN3_TTS_ADMIN_KEY')
    if key == app.key:
        raise ValueError('Management and public API keys must be different.')
    if not 1 <= len(key) <= 512 or not all(33 <= ord(c) <= 126 for c in key):
        raise ValueError('Invalid management key.')
    tls = None
    if args.admin_tls_cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(args.admin_tls_cert, args.admin_tls_key)
    with ManagementServer((args.admin_host, args.admin_port), app, key, stopped, log_dir=args.log_dir,
                          tls=tls, monitor=True) as server:
        scheme = 'https' if tls else 'http'
        logging.info('Management API listening at %s://%s:%d', scheme, args.admin_host, server.server_port)
        yield


def serve(args):
    args.log_dir = args.log_dir or Path(tempfile.gettempdir()) / 'qwen3-tts-logs'
    configure_logs(args.log_dir, console=True)
    stopped = stop_event()
    try:
        api_config = server_config(args.host, args.port)
        with tempfile.TemporaryDirectory(prefix='qwen3-tts-') as scratch:
            library = MountedVoiceLibrary(args.voices_dir, Path(scratch))
            app = Application(None, args.chunk_frames, args.queue_size, MODELS[args.model_size],
                              model_dir=args.model_dir, library=library, api_config=api_config)
            try:
                with management(args, app, stopped):
                    app.worker.submit(app.initialize).result()
                    if stopped.is_set():
                        return 0
                    if not app.engine.status['ready'] and args.admin_port is None:
                        return 1
                    app.api.apply(app.settings)
                    logging.info('Public API listening on %s:%d with %d available voices',
                                 args.host, args.port, len(app.api_voices()))
                    stopped.wait()
            finally:
                app.api.stop()
                app.downloads.close()
                app.worker.shutdown(cancel_futures=True)
    except (OSError, ValueError) as error:
        logging.error('Could not start the public API: %s', error)
        return 1
    return 0


def probe(app, args):
    app.initialize()
    if not app.engine.status['ready']:
        print(json.dumps(app.health(), ensure_ascii=False))
        return 1
    if not args.archive:
        print(json.dumps(app.health(), ensure_ascii=False))
        return 0
    start = perf_counter()
    voice = app.import_voice(args.archive)
    if app.profile_for(voice, api=True) is None:
        print(f'{voice}: {app.voices[voice][2]}')
        return 1
    print(f'{voice}: ICL profile in {(perf_counter() - start) * 1000:.1f} ms')
    from measure import TEST_TEXT, measure_runs

    app.api.start(('127.0.0.1', 0))
    try:
        port = app.api.server.server_port
        reports = []
        for frames in args.compare_chunks or [args.chunk_frames]:
            app.engine.chunk_size = frames
            for parallel in args.probe_parallel:
                result = measure_runs(f'http://127.0.0.1:{port}', app.key, voice,
                                      args.probe_runs, parallel,
                                      model=app.engine.model_id, language=args.language,
                                      text=TEST_TEXT if args.text is None else args.text)
                reports.append({'chunk_frames': frames, 'parallel': parallel, **result})
        print(json.dumps({'startup_ms': app.engine.status['startup_ms'], 'reports': reports}, indent=2))
        return int(any(run['bytes'] <= run['first_engine_chunk_bytes'] or run['first_pcm_ms'] >= run['total_ms']
                       for result in reports for run in result['runs']))
    finally:
        app.api.stop()


def main():
    parser = argparse.ArgumentParser(description=APP_NAME)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--probe', action='store_true', help='load and warm up the model, then exit')
    modes.add_argument('--headless', action='store_true', help='run the core using saved Windows settings')
    modes.add_argument('--serve', action='store_true', help='serve the mounted voice library')
    parser.add_argument('--admin-host', choices=('127.0.0.1', '0.0.0.0'), default='127.0.0.1')
    parser.add_argument('--admin-port', type=int, help='enable the separate management listener')
    parser.add_argument('--admin-tls-cert', type=Path, help='PEM certificate for the management API')
    parser.add_argument('--admin-tls-key', type=Path, help='PEM private key for the management API')
    parser.add_argument('--local-admin-key', action='store_true', help='create or use a key file for Windows loopback management')
    parser.add_argument('--log-dir', type=Path, default=os.environ.get('QWEN3_TTS_LOG_DIR') or None)
    parser.add_argument('--archive', type=Path, help='Forge archive for an end-to-end probe')
    parser.add_argument('--probe-runs', type=int, default=1)
    parser.add_argument('--probe-parallel', type=int, nargs='+', default=[1])
    parser.add_argument('--model-size', choices=MODELS, default='1.7B')
    parser.add_argument('--language', type=model_language, default='auto', help='language for --probe')
    parser.add_argument('--text', help='text for --probe')
    parser.add_argument('--compare-chunks', type=int, nargs='+', choices=range(1, 25), metavar='1–24')
    parser.add_argument('--voices-dir', type=Path, help='voice archive and folder directory for --serve')
    parser.add_argument('--host', choices=('127.0.0.1', '0.0.0.0'), default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8880)
    parser.add_argument('--model-dir', type=Path, default=os.environ.get('QWEN3_TTS_MODEL_DIR') or None,
                        help='local model snapshot in place of the Hub cache')
    parser.add_argument('--chunk-frames', type=int, default=4, choices=range(1, 25), metavar='1–24')
    parser.add_argument('--queue-size', type=int, default=3, choices=range(0, 33), metavar='0–32')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data',
                        help='Windows settings and voice directory (defaults to data beside the application)')
    args = parser.parse_args()
    if sys.maxsize <= 2**32:
        parser.error('64-bit Python is required.')
    if args.admin_port is not None and not 0 <= args.admin_port <= 65535:
        parser.error('Management port must be between 0 and 65535.')
    if bool(args.admin_tls_cert) != bool(args.admin_tls_key) or (args.admin_tls_cert and args.admin_port is None):
        parser.error('Management TLS requires --admin-port, --admin-tls-cert and --admin-tls-key.')
    if args.serve:
        if args.voices_dir is None:
            parser.error('--serve requires --voices-dir.')
        return serve(args)
    if sys.platform != 'win32':
        parser.error('Use --serve on Linux.')
    if args.probe_runs < 1 or any(not 1 <= value <= args.queue_size + 1 for value in args.probe_parallel):
        parser.error('Use at least one request and keep concurrency within the queue limit.')
    if args.language is None:
        parser.error('Unsupported language.')
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir = args.log_dir or args.data_dir
    configure_logs(args.log_dir, console=not args.probe)
    app = Application(args.data_dir, args.chunk_frames, args.queue_size, MODELS[args.model_size],
                      model_dir=args.model_dir)
    if args.probe:
        return probe(app, args)
    try:
        app.api.apply(app.settings)
    except OSError as error:
        app.settings_error = f'Could not bind the public API ({error}).'
    stopped = stop_event()
    try:
        if app.api.server is None and args.admin_port is None:
            parser.error(app.settings_error or 'Enable the public API or specify a management port.')
        with management(args, app, stopped):
            app.worker.submit(app.initialize)
            stopped.wait()
    except (OSError, ValueError) as error:
        logging.error('Could not start the service: %s', error)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        app.api.stop()
        app.downloads.close()
        app.worker.shutdown(cancel_futures=True)
    return 0


if __name__ == '__main__':
    # pythonw.exe leaves these unset, but model dependencies still write to them.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    raise SystemExit(main())
