import json
import logging
import re
import tempfile
import threading
from pathlib import Path
from zipfile import BadZipFile

from diagnostics import API_LOGS, ResourceMonitor, tail_log
from model_downloads import DownloadConflict
from server import Handler, SpeechServer, addresses
from voices import AUDIO_LIMIT, ID, voice_kind

ARCHIVE_LIMIT = AUDIO_LIMIT + 128 * 1024
PREFIX = '/admin/v1'


class ManagementHandler(Handler):
    api_log = logging.getLogger('qwen3.api.management')

    def log_route(self):
        route = self.route
        if route in {PREFIX + suffix for suffix in ('/state', '/voices', '/voices/refresh', '/speech',
                                                    '/settings', '/shutdown', '/logs/public', '/logs/management',
                                                    '/models/download')}:
            return route
        if re.fullmatch(PREFIX + r'/queue/[0-9]+', route):
            return PREFIX + '/queue/{number}'
        voice = re.fullmatch(PREFIX + r'/voices/studio-[0-9a-f]{32}(/transcript|/reload|/reference)?', route)
        return PREFIX + '/voices/{id}' + (voice[1] or '') if voice else '(unmatched)'

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        if not self.authorized(self.server.admin_key):
            return
        service = self.server.service
        logs = PREFIX + '/logs/'
        if self.route.startswith(logs):
            filename = API_LOGS.get(self.route[len(logs):])
            if not filename or self.server.log_dir is None:
                self.error(404, 'Log not available.')
            else:
                try:
                    self.send_json(200, {'text': tail_log(self.server.log_dir / filename)})
                except OSError:
                    self.error(500, 'Could not read the API log.', 'server_error')
            return
        if self.route == PREFIX + '/voices':
            self.send_json(200, {'voices': service.voice_catalog()})
            return
        if self.route != PREFIX + '/state':
            self.error(404, 'Management route not found.')
            return
        self.send_json(200, {'engine': service.health(), 'settings': service.settings,
                             'public_key': service.key, 'settings_error': service.settings_error,
                             'editable': service.settings_path is not None,
                             'voices': service.voice_catalog(), 'jobs': service.queue.snapshot(), 'queue_limit': service.queue.limit,
                             'network_hosts': self.server.network_hosts,
                             'models': service.model_catalog(), 'model_statuses': service.model_statuses(),
                             'speakers': list(service.custom_speakers()),
                             'resources': self.server.resources.snapshot if self.server.resources else {}})

    def do_POST(self):
        if not self.authorized(self.server.admin_key):
            return
        if self.route == PREFIX + '/speech':
            self.synthesize(public=False)
            return
        if self.route == PREFIX + '/models/download':
            try:
                payload = json.loads(self.read_body())
                alias = payload.get('model') if isinstance(payload, dict) else None
                if not isinstance(alias, str):
                    raise ValueError('Specify a model ID.')
                self.server.service.download_model(alias)
            except (ValueError, RecursionError) as error:
                self.error(400, str(error), code='invalid_model')
            except DownloadConflict as error:
                self.error(409, str(error), code='download_conflict')
            else:
                self.send_json(202, {'model': alias})
            return
        if self.route == PREFIX + '/shutdown':
            self.send_json(200, {})
            self.server.stopped.set()
            return
        self.change('POST')

    def do_PUT(self):
        if self.authorized(self.server.admin_key):
            self.change('PUT')

    def do_DELETE(self):
        if not self.authorized(self.server.admin_key):
            return
        prefix = PREFIX + '/queue/'
        if self.route.startswith(prefix):
            number = self.route[len(prefix):]
            if not number.isascii() or not number.isdecimal() or len(number) > 20:
                self.error(400, 'Invalid request number.')
            elif self.server.service.queue.cancel(int(number)):
                self.send_json(200, {})
            else:
                self.error(404, 'The request has already left the queue.', code='request_not_found')
            return
        self.change('DELETE')

    def change(self, method):
        service = self.server.service
        refresh = method == 'POST' and self.route == PREFIX + '/voices/refresh'
        if service.settings_path is None and not refresh:
            self.error(409, 'This server uses a read-only voice library and deployment settings.')
            return
        try:
            voice_id = self.update_voice_or_settings(method)
        except KeyError:
            self.error(404, 'Voice not found.')
        except (OSError, ValueError, BadZipFile) as error:
            self.error(400, str(error))
        except Exception as error:
            self.api_log.error('Management request failed exception=%s', type(error).__name__)
            self.error(500, 'Management request failed.', 'server_error')
        else:
            self.send_json(200, {'voice_id': voice_id})

    def update_voice_or_settings(self, method):
        service = self.server.service
        route = self.route
        if method == 'PUT' and route == PREFIX + '/settings':
            payload = json.loads(self.read_body())
            if not isinstance(payload, dict) or not isinstance(payload.get('key'), str):
                raise ValueError('Expected settings and a Bearer key.')
            if payload['key'] == self.server.admin_key:
                raise ValueError('Management and public API keys must be different.')
            settings = {name: payload.get(name) for name in ('enabled', 'host', 'port')}
            with self.server.settings_lock:
                service.apply_settings(settings, payload['key'])
            return None
        if method == 'POST' and route == PREFIX + '/voices':
            return self.upload('voice.q3fv', ARCHIVE_LIMIT, service.import_voice)
        if method == 'POST' and route == PREFIX + '/voices/refresh':
            return service.worker.submit(service.refresh_voices).result()
        prefix = PREFIX + '/voices/'
        if route.startswith(prefix):
            voice_id, _, action = route[len(prefix):].partition('/')
            if not ID.fullmatch(voice_id) or voice_id not in service.voices:
                raise KeyError(voice_id)
            if method == 'DELETE' and not action:
                return service.worker.submit(service.delete_voice, voice_id).result()
            if method == 'POST' and action == 'reload':
                return service.worker.submit(service.reload_voice, voice_id).result()
            if method == 'PUT' and action == 'transcript':
                payload = json.loads(self.read_body())
                if not isinstance(payload, dict) or not isinstance(payload.get('transcript'), str):
                    raise ValueError('Expected a transcript string.')
                return service.worker.submit(service.edit_transcript, voice_id, payload['transcript']).result()
            if method == 'PUT' and action == 'reference':
                data = service.voices[voice_id][0]
                if voice_kind(data) != 'Clone':
                    raise ValueError('Only clone voices have reference audio.')
                return self.upload('sample' + data['Extension'].lower(), AUDIO_LIMIT,
                                   lambda path: service.replace_reference(voice_id, path))
        raise ValueError('Unknown management action.')

    def upload(self, name, limit, consume):
        body = self.read_body(limit)
        with tempfile.TemporaryDirectory(prefix='qwen3-tts-upload-') as scratch:
            path = Path(scratch) / name
            path.write_bytes(body)
            return self.server.service.worker.submit(consume, path).result()


class ManagementServer(SpeechServer):
    def __init__(self, address, service, key, stopped, *, log_dir=None, tls=None, monitor=False):
        self.admin_key = key
        self.stopped = stopped
        self.settings_lock = threading.Lock()
        self.log_dir = log_dir
        self.tls = tls
        self.resources = ResourceMonitor() if monitor else None
        self.network_hosts = [url.removeprefix('http://').rsplit(':', 1)[0]
                              for url in addresses('0.0.0.0', 8880)]
        super().__init__(address, service, ManagementHandler)

    def get_request(self):
        connection, address = super().get_request()
        if self.tls:
            try:
                connection = self.tls.wrap_socket(connection, server_side=True, do_handshake_on_connect=False)
            except Exception:
                connection.close()
                raise
        return connection, address

    def __enter__(self):
        if self.resources:
            self.resources.__enter__()
        threading.Thread(target=self.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.shutdown()
        self.server_close()
        if self.resources:
            self.resources.__exit__()
