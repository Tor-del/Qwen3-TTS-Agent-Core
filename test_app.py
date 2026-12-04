import http.client
import io
import json
import os
import socket
import tempfile
import threading
import unittest
import wave
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile
from unittest.mock import patch

from app import Application, server_config
from engine import Engine, MODEL, REQUIRED, VOICE_MODELS
from management import ManagementServer
from measure import request_once
from protocol import PUBLIC_MODEL
from server import SynthesisQueue
from settings import load_settings, new_key
from voices import MountedVoiceLibrary, decode_audio

SOURCE_ID = 'studio-' + '0' * 32


class ManagementApi:
    def __init__(self, origin, key):
        self.base = origin + '/admin/v1'
        self.headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
        self.opener = build_opener(ProxyHandler({}))

    def request(self, route, method='GET', *, data=None, payload=None):
        if payload is not None:
            data = json.dumps(payload).encode('utf-8')
        request = Request(self.base + route, data=data, headers=self.headers, method=method)
        try:
            return self.opener.open(request, timeout=5)
        except HTTPError as error:
            with error:
                raise RuntimeError(f'HTTP {error.code}') from None

    def json(self, route, method='GET', **body):
        with self.request(route, method, **body) as response:
            return json.load(response)

    def state(self):
        return self.json('/state')

    def cancel_request(self, number):
        self.json(f'/queue/{number}', 'DELETE')

    def import_voice(self, path):
        return self.json('/voices', 'POST', data=path.read_bytes())['voice_id']

    def voices(self):
        return self.json('/voices')['voices']

    def edit_transcript(self, voice_id, transcript):
        self.json(f'/voices/{voice_id}/transcript', 'PUT', payload={'transcript': transcript})

    def preview(self, model, voice, text, language):
        return self.request('/speech', 'POST', payload={'model': model, 'voice': voice, 'input': text,
                                                          'language': language, 'response_format': 'pcm'})

    def settings(self, settings, key):
        self.json('/settings', 'PUT', payload={**settings, 'key': key})

    def refresh_voices(self):
        self.json('/voices/refresh', 'POST', data=b'')

    def delete_voice(self, voice_id):
        self.json(f'/voices/{voice_id}', 'DELETE')


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        offline = patch.object(Engine, 'files_available', return_value=False)
        offline.start()
        self.addCleanup(offline.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.app = Application(self.root, 4, 0)
        self.addCleanup(self.app.worker.shutdown)
        self.addCleanup(self.app.api.stop)
        self.wav = self.root / 'sample.wav'
        with wave.open(str(self.wav), 'wb') as fixture:
            fixture.setparams((1, 2, 24000, 0, 'NONE', ''))
            fixture.writeframes(b'\x11\x55' * 4000)

    def make_archive(self, version, *, transcript=None, available=True, extra=False, audio=None, compact=False):
        archive = self.root / f'voice{version}.q3fv'
        data = {'Version': version, 'Name': 'Тест', 'Extension': '.wav', 'ApiAvailable': available,
                'Transcript': transcript, 'SourceId': SOURCE_ID, 'Description': 'Проверка формата'}
        if version == 2:
            data['Synthesis'] = {'Language': 'Russian', 'Speed': 1.25, 'Compact': compact}
        with ZipFile(archive, 'w') as bundle:
            bundle.writestr('voice.json', json.dumps(data))
            bundle.writestr('audio', self.wav.read_bytes() if audio is None else audio)
            if extra:
                bundle.writestr('unexpected', b'invalid entry')
        return archive, data

    def test_import_v2_archive_and_folder_and_reject_v1(self):
        old, _ = self.make_archive(1)
        with self.assertRaisesRegex(ValueError, 'Version 2'):
            self.app.import_voice(old)
        archive, original = self.make_archive(2)
        self.assertEqual(self.app.import_voice(archive), SOURCE_ID)
        self.assertEqual(self.app.library.read(SOURCE_ID), original)
        self.assertIsNone(self.app.profile_for(SOURCE_ID))
        v2, second = self.make_archive(2, transcript='за́мок', available=False, compact=True)
        collision_id = self.app.import_voice(v2)
        self.assertNotEqual(collision_id, SOURCE_ID)
        self.assertEqual(self.app.library.read(collision_id), second)
        self.assertEqual(self.app.library.read(SOURCE_ID), original)
        folder = self.root / 'folder'
        folder.mkdir()
        (folder / 'voice.json').write_text(json.dumps(second), encoding='utf-8')
        (folder / 'sample.wav').write_bytes(self.wav.read_bytes())
        folder_id = self.app.import_voice(folder)
        self.assertEqual(self.app.library.read(folder_id), second)
        self.app.edit_transcript(SOURCE_ID, 'замо́к')
        self.assertEqual(self.app.library.read(SOURCE_ID)['Transcript'], 'замо́к')

    def test_bad_zip_and_bad_audio(self):
        for kwargs in ({'extra': True}, {'audio': b'bad audio'}, {'audio': b'0' * (20 * 1024 * 1024 + 1)}):
            archive, _ = self.make_archive(2, **kwargs)
            with self.assertRaises(ValueError):
                self.app.import_voice(archive)
        self.assertFalse(self.app.library.list())

    def test_typed_voice_archives_and_shared_speech_api(self):
        app = self.app
        app.engine.update(ready=True)
        app.engine.profile = lambda *_: 'base profile'
        app.engine.prime = lambda *_: None
        clone, _ = self.make_archive(2, transcript='Reference transcript', compact=True)
        clone_id = app.import_voice(clone)
        calls = []

        def fake_engine(alias):
            engine = app.engines[VOICE_MODELS[alias]]
            engine.files_available = lambda: True
            engine.load = lambda: engine.update(ready=True, state='ready')

            def pcm(text, profile, cancelled, *, language):
                calls.append((alias, profile, language))
                yield b'\x11\x55' * 40

            engine.pcm = pcm
            return engine

        compact = fake_engine('qwen3-tts-clone-0.6b')
        compact.profile = lambda *_: 'compact profile'
        fake_engine('qwen3-tts-custom-voice')
        fake_engine('qwen3-tts-voice-design')
        preset = self.root / 'preset.q3fv'
        with ZipFile(preset, 'w') as archive:
            archive.writestr('voice.json', json.dumps({'Version': 2, 'Name': 'Readout', 'Type': 'CustomVoice',
                                                      'Speaker': 'Ryan', 'Synthesis': {'Language': 'en'}}))
            archive.writestr('audio', b'')
        preset_id = app.import_voice(preset)
        self.assertEqual(app.library.read(preset_id)['Synthesis'], {'Language': 'English', 'Speed': 1, 'Compact': False})
        folder = self.root / 'designed'
        folder.mkdir()
        (folder / 'voice.json').write_text(json.dumps({'Version': 2, 'Name': 'Narrator', 'Type': 'VoiceDesign',
                                                      'Instruct': 'A calm voice', 'ApiAvailable': False}), encoding='utf-8')
        design_id = app.import_voice(folder)
        app.api.start(('127.0.0.1', 0))
        origin = f'http://127.0.0.1:{app.api.server.server_port}'
        key = new_key()
        opener = build_opener(ProxyHandler({}))

        def speak(url, token, model, voice, **extra):
            payload = json.dumps({'model': model, 'voice': voice, 'input': 'Hello', **extra}).encode()
            request = Request(url, data=payload, headers={'Authorization': f'Bearer {token}'})
            with opener.open(request, timeout=5) as response:
                self.assertEqual(response.read(), b'\x11\x55' * 40)

        public = origin + '/v1/audio/speech'
        auth = {'Authorization': f'Bearer {app.key}'}
        with opener.open(Request(origin + '/v1/models', headers=auth), timeout=5) as response:
            self.assertEqual([model['id'] for model in json.load(response)['data']], [PUBLIC_MODEL])
        with opener.open(Request(origin + '/v1/audio/voices', headers=auth), timeout=5) as response:
            catalog = {voice['id']: voice['model'] for voice in json.load(response)['voices']}
            self.assertEqual(catalog[clone_id], PUBLIC_MODEL)
            self.assertEqual(catalog[preset_id], PUBLIC_MODEL)
            self.assertEqual(catalog['Ryan'], PUBLIC_MODEL)
            self.assertNotIn(design_id, catalog)
        custom = 'qwen3-tts-custom-voice'
        design = 'qwen3-tts-voice-design'
        with ManagementServer(('127.0.0.1', 0), app, key, threading.Event()) as server:
            management_origin = f'http://127.0.0.1:{server.server_port}'
            control = ManagementApi(management_origin, key)
            preview = management_origin + '/admin/v1/speech'
            self.assertEqual(control.state()['model_statuses'][custom]['state'], 'available')
            ticket = app.queue.reserve('active', 'Auto')
            try:
                with self.assertRaises(HTTPError) as full:
                    speak(preview, key, design, 'voice-design', instruct='A deep voice')
                self.assertEqual(full.exception.code, 429)
            finally:
                app.queue.release(ticket)
            speak(public, app.key, PUBLIC_MODEL, preset_id)
            self.assertEqual(control.state()['model_statuses'][custom]['state'], 'ready')
            speak(preview, key, custom, 'Ryan', language='en')
            speak(preview, key, design, design_id)
            statuses = control.state()['model_statuses']
            self.assertEqual(statuses[custom]['state'], 'available')
            self.assertEqual(statuses[design]['state'], 'ready')
            with self.assertRaises(HTTPError) as private:
                speak(public, app.key, PUBLIC_MODEL, design_id)
            self.assertEqual(private.exception.code, 404)
            speak(public, app.key, PUBLIC_MODEL, 'ryan')
            speak(public, app.key, PUBLIC_MODEL, 'voice-design', instruct='A deep voice')
            speak(public, app.key, PUBLIC_MODEL, clone_id, language='Russian')
            speak(public, app.key, 'qwen3-tts-clone', clone_id, base_model='qwen3-tts-clone-0.6b', language='Russian')
        self.assertEqual(calls, [
            (custom, {'speaker': 'Ryan', 'instruct': None}, 'Auto'),
            (custom, {'speaker': 'Ryan', 'instruct': None}, 'English'),
            (design, {'instruct': 'A calm voice'}, 'Auto'),
            (custom, {'speaker': 'Ryan', 'instruct': None}, 'Auto'),
            (design, {'instruct': 'A deep voice'}, 'Auto'),
            ('qwen3-tts-clone-0.6b', 'compact profile', 'Russian'),
            ('qwen3-tts-clone-0.6b', 'compact profile', 'Russian'),
        ])

    def test_management_download_progress_and_writable_cache(self):
        alias = 'qwen3-tts-voice-design'
        model_id = VOICE_MODELS[alias]
        downloads = self.root / 'downloads'
        hub = self.root / 'mounted'
        worker = self.root / 'fake_download.py'
        finish = self.root / 'allow_completion'
        worker.write_text(
            'import json, sys, time\n'
            'from pathlib import Path\n'
            f'finish = Path({str(finish)!r})\n'
            f'required = {REQUIRED!r}\n'
            f'repo = Path(sys.argv[2]) / {("models--" + model_id.replace("/", "--"))!r}\n'
            'print(json.dumps({"bytes": 25, "total_bytes": 100}), flush=True)\n'
            'for _ in range(250):\n'
            '    if finish.is_file():\n'
            '        break\n'
            '    time.sleep(0.02)\n'
            'else:\n'
            '    sys.exit(1)\n'
            'revision = "a" * 40\n'
            'snapshot = repo / "snapshots" / revision\n'
            'for filename in required:\n'
            '    file = snapshot / filename\n'
            '    file.parent.mkdir(parents=True, exist_ok=True)\n'
            '    file.write_bytes(b"fixture")\n'
            '(repo / "refs").mkdir()\n'
            '(repo / "refs" / "main").write_text(revision)\n'
            'print(json.dumps({"bytes": 100, "total_bytes": 100}), flush=True)\n',
            encoding='utf-8',
        )
        engine = self.app.engines[model_id]
        engine.files_available = engine.check_files
        token = new_key()
        self.addCleanup(self.app.downloads.close)
        with patch.dict(os.environ, {'QWEN3_TTS_DOWNLOAD_CACHE': str(downloads)}), \
                patch('engine.hub_cache_path', return_value=hub), patch('model_downloads.__file__', str(worker)), \
                ManagementServer(('127.0.0.1', 0), self.app, token, threading.Event()) as server:
            control = ManagementApi(f'http://127.0.0.1:{server.server_port}', token)
            route = '/models/download'
            self.assertTrue(control.state()['model_statuses'][alias]['downloadable'])
            with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
                control.json(route, 'POST', payload={'model': 'unrecognized'})
            with control.request(route, 'POST', payload={'model': alias}) as response:
                self.assertEqual(response.status, 202)
            deadline = monotonic() + 4
            while monotonic() < deadline:
                status = control.state()['model_statuses'][alias]['download']
                if status['bytes']:
                    break
                sleep(0.02)
            self.assertEqual(status['bytes'], 25)
            self.assertEqual(status['total_bytes'], 100)
            self.assertEqual(self.app.queue.snapshot(), [])
            with self.assertRaisesRegex(RuntimeError, 'HTTP 409'):
                control.json(route, 'POST', payload={'model': alias})
            finish.touch()
            deadline = monotonic() + 4
            while monotonic() < deadline:
                status = control.state()['model_statuses'][alias]
                if status['download']['state'] == 'complete':
                    break
                sleep(0.02)
            self.assertEqual(status['download']['state'], 'complete')
            self.assertEqual(status['state'], 'available')
            self.assertFalse(status['downloadable'])
            self.assertTrue(engine.cached_snapshot().is_relative_to(downloads))
            self.assertFalse(hub.exists())

    def test_http_and_dpapi(self):
        with closing(socket.socket()) as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        settings = {'enabled': True, 'port': port, 'host': '127.0.0.1'}
        old_key, active_key = new_key(), new_key()
        self.app.apply_settings(settings, old_key)
        listener = self.app.api.server
        self.app.apply_settings(settings, active_key)
        self.assertIs(self.app.api.server, listener)
        self.assertEqual(load_settings(self.app.settings_path), (settings, active_key))
        self.assertNotIn(active_key, self.app.settings_path.read_text())
        url = f'http://127.0.0.1:{port}'
        opener = build_opener(ProxyHandler({}))
        for key in ('', old_key):
            headers = {'Authorization': 'Bearer ' + key} if key else {}
            with self.assertRaises(HTTPError) as error:
                opener.open(Request(url + '/v1/models', headers=headers))
            self.assertEqual(error.exception.code, 401)
        headers = {'Authorization': 'Bearer ' + active_key}
        with opener.open(Request(url + '/v1/models', headers=headers)) as response:
            self.assertEqual(json.load(response)['data'][0]['id'], PUBLIC_MODEL)
        with opener.open(url + '/health') as response:
            self.assertFalse(json.load(response)['ready'])
        with self.assertRaises(HTTPError) as error:
            request_once(url, active_key, SOURCE_ID, 'за́мок')
        self.assertEqual(error.exception.code, 503)
        self.app.engine.update(ready=True)
        profile = object()
        self.app.voices[SOURCE_ID] = ({'Name': 'Голос', 'ApiAvailable': False,
                                      'Synthesis': {'Language': 'Russian'}}, profile, 'Готов')
        with opener.open(Request(url + '/v1/audio/voices', headers=headers)) as response:
            self.assertEqual(json.load(response)['voices'], [])
        with self.assertRaises(HTTPError) as error:
            request_once(url, active_key, SOURCE_ID, 'за́мок')
        self.assertEqual(error.exception.code, 404)
        self.assertEqual(json.load(error.exception)['error']['code'], 'voice_not_found')
        self.app.voices[SOURCE_ID][0]['ApiAvailable'] = True

        def fake_pcm(text, selected_profile, cancelled, *, language):
            self.assertEqual(text, 'Good morning.')
            self.assertEqual(language, 'English')
            self.assertIs(selected_profile, profile)
            yield b'\x01\x02' * 400
            if not cancelled():
                sleep(0.1)
                yield b'\x03\x04' * 400

        self.app.engine.pcm = fake_pcm
        ticket = self.app.queue.reserve(SOURCE_ID, 'Russian')
        try:
            with self.assertRaises(HTTPError) as error:
                request_once(url, active_key, SOURCE_ID, 'за́мок')
            self.assertEqual(error.exception.code, 429)
        finally:
            self.app.queue.release(ticket)
        with self.assertRaises(HTTPError) as error:
            request_once(url, active_key, SOURCE_ID, 'Good morning.', language='Unknown')
        self.assertEqual(error.exception.code, 400)
        data = request_once(url, active_key, SOURCE_ID, 'Good morning.', language='English')
        self.assertEqual(data['reads'], 2)
        self.assertEqual(data['first_engine_chunk_bytes'], 800)
        self.assertEqual(data['first_pcm_bytes'], 800)
        self.assertGreater(data['total_ms'] - data['first_pcm_ms'], 80)

        disconnected = threading.Event()

        def cancellable_pcm(text, profile, cancelled, *, language):
            self.assertEqual(language, 'Auto')
            yield b'\x01\x02' * 400
            for attempt in range(100):
                if cancelled():
                    disconnected.set()
                    return
                sleep(0.02)

        self.app.engine.pcm = cancellable_pcm
        with closing(socket.create_connection(('127.0.0.1', port))) as connection:
            body = json.dumps({'model': MODEL, 'voice': SOURCE_ID, 'input': 'Проверка'}).encode()
            connection.sendall((f'POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n'
                                f'Authorization: Bearer {active_key}\r\nContent-Length: {len(body)}\r\n\r\n'
                                ).encode() + body)
            with connection.makefile('rb') as response:
                self.assertIn(b'200 OK', response.readline())
        self.assertTrue(disconnected.wait(2))
        self.app.api.stop()
        restarted = Application(self.root, 4, 0)
        try:
            self.assertEqual(restarted.settings, settings)
            restarted.api.apply(restarted.settings)
            with opener.open(Request(url + '/v1/models', headers=headers)) as response:
                self.assertEqual(json.load(response)['data'][0]['id'], PUBLIC_MODEL)
        finally:
            restarted.api.stop()
            restarted.worker.shutdown()

    def test_speech_preview_routes_and_formats(self):
        self.app.api.start(('127.0.0.1', 0))
        url = f'http://127.0.0.1:{self.app.api.server.server_port}'
        self.app.engine.update(ready=True)
        self.app.voices[SOURCE_ID] = ({'Name': 'Голос', 'ApiAvailable': True}, object(), 'Готов')
        pcm = b'\x11\x55' * 24000
        self.app.engine.pcm = lambda *args, **kwargs: (block for block in (pcm[:24000], pcm[24000:]))
        opener = build_opener(ProxyHandler({}))
        auth = {'Authorization': 'Bearer ' + self.app.key, 'Content-Type': 'application/json'}

        for route in ('/v1/models/?preview=1', '/v1/audio/voices?preview=1'):
            with opener.open(Request(url + route, headers=auth)) as response:
                self.assertEqual(response.status, 200)
        for route, audio_format, speed, content_type in (
            ('/v1/audio/speech/?preview=1', 'wav', 1, 'audio/wav'),
            ('/v1/audio/speech?preview=1', 'wav', 1.3, 'audio/wav'),
            ('/v1/audio/speech/', 'mp3', 0.9, 'audio/mpeg'),
        ):
            body = json.dumps({'model': PUBLIC_MODEL if audio_format == 'wav' else MODEL,
                               'voice': SOURCE_ID, 'input': 'Проверка',
                               'response_format': audio_format, 'speed': speed}).encode()
            with opener.open(Request(url + route, data=body, headers=auth)) as response:
                self.assertEqual(response.headers.get_content_type(), content_type)
                audio = response.read()
            if audio_format == 'wav':
                with wave.open(io.BytesIO(audio), 'rb') as wav:
                    self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (24000, 1, 2))
                    if speed == 1:
                        self.assertEqual(wav.readframes(wav.getnframes()), pcm)
                    else:
                        self.assertLess(wav.getnframes(), 24000)
            else:
                sample = self.root / 'preview.mp3'
                sample.write_bytes(audio)
                self.assertTrue(decode_audio(sample))

        with self.assertRaises(HTTPError) as error:
            opener.open(Request(url + '/v1/audio/speech/?preview=1', data=body))
        self.assertEqual(error.exception.code, 401)
        with self.assertRaises(HTTPError) as error:
            opener.open(Request(url + '/v1/models', data=body, headers=auth))
        self.assertEqual(json.load(error.exception)['error']['code'], 'route_not_found')

    def test_chunked_speech_request(self):
        self.app.api.start(('127.0.0.1', 0))
        self.app.engine.update(ready=True)
        self.app.voices[SOURCE_ID] = ({'Name': 'Голос', 'ApiAvailable': True}, object(), 'Готов')
        pcm = b'\x11\x55' * 1000
        self.app.engine.pcm = lambda *a, **k: (block for block in (pcm,))
        connection = http.client.HTTPConnection('127.0.0.1', self.app.api.server.server_port, timeout=3)
        self.addCleanup(connection.close)
        headers = {'Authorization': f'Bearer {self.app.key}', 'Content-Type': 'application/json'}
        route = '/v1/audio/speech'
        body = json.dumps({'model': MODEL, 'voice': SOURCE_ID, 'input': 'Проверка',
                           'response_format': 'wav'}, ensure_ascii=False).encode()
        # Split within the first Cyrillic character, as framing is independent of UTF-8.
        split_at = body.index('П'.encode()) + 1
        connection.request('POST', route, iter((body[:split_at], body[split_at:])), headers, encode_chunked=True)
        with connection.getresponse() as response:
            self.assertEqual(response.status, 200)
            with wave.open(io.BytesIO(response.read()), 'rb') as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), pcm)

        for invalid_headers, framing in (
            ({'Content-Length': '1'}, b'0\r\n\r\n'),
            ({}, b'10001\r\n'),
            ({}, b'1\r\nX!\r\n0\r\n\r\n'),
        ):
            connection.request('POST', route, framing,
                               {**headers, 'Transfer-Encoding': 'chunked', **invalid_headers})
            with connection.getresponse() as response:
                self.assertEqual(response.status, 400)
                self.assertEqual(json.load(response)['error']['code'], 'invalid_body')

    def test_queue_snapshot_preserves_fifo(self):
        queue = SynthesisQueue(3)
        first = queue.reserve(SOURCE_ID, 'English')
        second = queue.reserve(SOURCE_ID, 'French')
        third = queue.reserve(SOURCE_ID, 'Russian')
        self.assertIsNone(queue.reserve(SOURCE_ID, 'German'))
        self.assertTrue(queue.wait(first, lambda: False))
        self.assertEqual([(job[2], job[3]) for job in queue.snapshot()],
                         [('English', True), ('French', False), ('Russian', False)])
        self.assertFalse(queue.wait(second, lambda: True))
        queue.release(second)
        queue.release(first)
        self.assertTrue(queue.wait(third, lambda: False))
        self.assertEqual([(job[2], job[3]) for job in queue.snapshot()], [('Russian', True)])

    def test_management_cancels_waiting_and_streaming_requests(self):
        app = self.app
        app.queue = SynthesisQueue(3)
        app.engine.update(ready=True)
        app.voices[SOURCE_ID] = ({'Name': 'Voice', 'ApiAvailable': True}, object(), 'Ready')
        app.api.start(('127.0.0.1', 0))
        origin = f'http://127.0.0.1:{app.api.server.server_port}'
        opener = build_opener(ProxyHandler({}))
        headers = {'Authorization': f'Bearer {app.key}', 'Content-Type': 'application/json'}
        calls = []
        cancelled = threading.Event()
        audio = b'\x11\x55' * 480

        def pcm(text, profile, should_stop, *, language):
            calls.append(text)
            yield audio
            if text == 'Active':
                deadline = monotonic() + 8
                while not should_stop() and monotonic() < deadline:
                    sleep(0.01)
                if should_stop():
                    cancelled.set()

        app.engine.pcm = pcm

        def request(text):
            body = json.dumps({'model': MODEL, 'voice': SOURCE_ID, 'input': text, 'response_format': 'pcm'}).encode()
            return opener.open(Request(origin + '/v1/audio/speech', headers=headers, data=body), timeout=5)

        def finish(text):
            try:
                with request(text) as response:
                    return response.read()
            except HTTPError as error:
                with error:
                    return error.code, json.load(error)['error']['code']

        key = new_key()
        with ManagementServer(('127.0.0.1', 0), app, key, threading.Event()) as server:
            client = ManagementApi(f'http://127.0.0.1:{server.server_port}', key)

            def wait_for_jobs(count):
                deadline = monotonic() + 3
                while monotonic() < deadline:
                    jobs = client.state()['jobs']
                    if len(jobs) == count:
                        return jobs
                    sleep(0.01)
                self.fail(f'Expected {count} jobs, found {jobs}')

            with request('Active') as stream, ThreadPoolExecutor(2) as executor:
                self.assertEqual(stream.read1(), audio)
                active = wait_for_jobs(1)[0][0]
                waiting = executor.submit(finish, 'Cancel before synthesis')
                removed = wait_for_jobs(2)[1][0]
                survivor = executor.submit(finish, 'Keep')
                keep = wait_for_jobs(3)[2][0]
                client.cancel_request(removed)
                self.assertEqual(waiting.result(), (409, 'request_cancelled'))
                self.assertEqual([job[0] for job in wait_for_jobs(2)], [active, keep])
                client.cancel_request(active)
                self.assertTrue(cancelled.wait(3))
                with self.assertRaises(http.client.IncompleteRead):
                    stream.read1()
                self.assertEqual(survivor.result(), audio)
            self.assertEqual(calls, ['Active', 'Keep'])
            self.assertEqual(wait_for_jobs(0), [])
            with self.assertRaisesRegex(RuntimeError, 'HTTP 404'):
                client.cancel_request(active)

    def test_management_preview_shares_public_queue(self):
        app = self.app
        app.queue = SynthesisQueue(3)
        app.engine.update(ready=True)
        app.engine.profile = lambda *_: object()
        app.engine.prime = lambda *_: None
        app.api.start(('127.0.0.1', 0))
        public = f'http://127.0.0.1:{app.api.server.server_port}'
        admin_key = new_key()
        entered = threading.Event()
        release = threading.Event()
        stop = threading.Event()
        output = b'\x11\x55' * 4000
        with ManagementServer(('127.0.0.1', 0), app, admin_key, stop) as management:
            origin = f'http://127.0.0.1:{management.server_port}'
            control = ManagementApi(origin, admin_key)
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401'):
                ManagementApi(origin, app.key).state()
            with self.assertRaisesRegex(RuntimeError, 'HTTP 404'):
                ManagementApi(public, admin_key).state()
            archive, _ = self.make_archive(2, available=False)
            private_id = control.import_voice(archive)
            self.assertEqual(private_id, SOURCE_ID)
            self.assertFalse(control.state()['voices'][private_id]['ready'])
            control.edit_transcript(private_id, 'Reference transcript')
            self.assertTrue(control.state()['voices'][private_id]['ready'])
            self.assertEqual(app.api_voices(), [])
            published_id = 'studio-' + '1' * 32
            app.voices[published_id] = ({'Name': 'Public', 'ApiAvailable': True}, object(), 'Ready')

            def pcm(text, profile, cancelled, *, language):
                if text == 'Preview':
                    entered.set()
                    self.assertTrue(release.wait(5))
                    self.assertEqual(language, 'Russian')
                else:
                    self.assertEqual(language, 'English')
                yield output

            def preview():
                with control.preview(MODEL, private_id, 'Preview', 'ru-RU') as response:
                    return response.read()

            app.engine.pcm = pcm
            with ThreadPoolExecutor(2) as executor:
                first = executor.submit(preview)
                try:
                    self.assertTrue(entered.wait(3))
                    second = executor.submit(request_once, public, app.key, published_id, 'Public', language='en-GB')
                    deadline = monotonic() + 3
                    while len(jobs := control.state()['jobs']) < 2 and monotonic() < deadline:
                        sleep(0.01)
                    self.assertEqual([(job[2], job[3], job[5]) for job in jobs],
                                     [('Russian', True, 'Preview'), ('English', False, 'API')])
                finally:
                    release.set()
                self.assertEqual(first.result(), output)
                self.assertEqual(second.result()['bytes'], len(output))
            with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
                control.settings(dict(app.settings), admin_key)
            control.edit_transcript(private_id, '')
            self.assertFalse(control.state()['voices'][private_id]['ready'])

    def test_mounted_catalog_uses_stable_ids_and_reads_folder_audio_in_place(self):
        mount = self.root / 'mount'
        folder = mount / SOURCE_ID
        folder.mkdir(parents=True)
        archive, data = self.make_archive(2, transcript='Точная расшифровка')
        (folder / 'voice.json').write_text(json.dumps({**data, 'Extension': '.WAV'}), encoding='utf-8')
        (folder / 'sample.wav').write_bytes(self.wav.read_bytes())
        (mount / 'archive.q3fv').write_bytes(archive.read_bytes())
        (mount / 'bad.q3fv').write_text('invalid zip', encoding='utf-8')
        scratch = self.root / 'scratch'
        scratch.mkdir()
        with self.assertLogs(level='WARNING'):
            library = MountedVoiceLibrary(mount, scratch)
            repeated = MountedVoiceLibrary(mount, scratch)
        self.assertEqual(set(library.list()), set(repeated.list()))
        self.assertEqual(len(library.list()), 2)
        self.assertEqual(library.audio(SOURCE_ID, data), folder / 'sample.wav')
        archive_id = next(voice_id for voice_id in library.list() if voice_id != SOURCE_ID)
        self.assertEqual(library.audio(archive_id, data).parent, scratch)
        self.assertEqual(library.audio(archive_id, data).read_bytes(), self.wav.read_bytes())
        folder.rename(self.root / 'removed-voice')
        with self.assertLogs(level='WARNING'):
            self.assertEqual(set(library.refresh()), {archive_id})

    def test_management_refresh_and_delete_update_the_public_catalog(self):
        app = self.app
        app.engine.update(ready=True)
        prepared = []
        def prepare(path, transcript):
            prepared.append(path)
            return object()

        app.engine.profile = prepare
        app.engine.prime = lambda *_: None
        app.api.start(('127.0.0.1', 0))
        origin = f'http://127.0.0.1:{app.api.server.server_port}'
        auth = {'Authorization': f'Bearer {app.key}'}
        opener = build_opener(ProxyHandler({}))
        token = new_key()
        with ManagementServer(('127.0.0.1', 0), app, token, threading.Event()) as server:
            control = ManagementApi(f'http://127.0.0.1:{server.server_port}', token)
            archive, data = self.make_archive(2, transcript='Reference transcript')
            voice_id, _ = app.library.import_voice(archive)
            self.assertEqual(control.voices(), {})
            control.refresh_voices()
            self.assertTrue(control.voices()[voice_id]['ready'])
            control.refresh_voices()
            self.assertEqual(len(prepared), 1)
            app.library.audio(voice_id, data).write_bytes(self.wav.read_bytes() + b'new bytes')
            control.refresh_voices()
            self.assertEqual(len(prepared), 2)
            with opener.open(Request(origin + '/v1/audio/voices', headers=auth)) as response:
                self.assertEqual(json.load(response)['voices'][0]['id'], voice_id)
            control.delete_voice(voice_id)
            self.assertEqual(control.voices(), {})
            self.assertFalse((app.library.path / voice_id).exists())
            with opener.open(Request(origin + '/v1/audio/voices', headers=auth)) as response:
                self.assertEqual(json.load(response)['voices'], [])

    def test_portable_key_sources(self):
        key_file = self.root / 'key'
        key = new_key()
        key_file.write_text(key + '\n', encoding='utf-8-sig')
        with patch.dict(os.environ, {'QWEN3_TTS_API_KEY_FILE': str(key_file)}, clear=True):
            self.assertEqual(server_config('0.0.0.0', 8880),
                             ({'enabled': True, 'host': '0.0.0.0', 'port': 8880}, key))
            with patch.dict(os.environ, {'QWEN3_TTS_API_KEY': key}):
                with self.assertRaises(ValueError):
                    server_config('0.0.0.0', 8880)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                server_config('127.0.0.1', 8880)


if __name__ == '__main__':
    unittest.main()
