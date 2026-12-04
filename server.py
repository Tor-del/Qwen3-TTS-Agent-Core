import io
import json
import logging
import re
import select
import socket
import ssl
import subprocess
import threading
import wave
from collections import deque
from dataclasses import dataclass, field
from secrets import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter

from ipaddress import IPv4Address

from engine import SPEAKERS, VOICE_MODELS, ModelLoadError
from protocol import LANGUAGE_NAMES, PUBLIC_MODEL, model_language

MAX_BODY_SIZE = 64 * 1024
MAX_CHUNK_LINE = 1024


def encode_audio(pcm, audio_format, speed):
    if audio_format == 'mp3' or speed != 1:
        output_format = 'mp3' if audio_format == 'mp3' else 's16le'
        args = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                '-f', 's16le', '-ar', '24000', '-ac', '1', '-i', 'pipe:0']
        if speed != 1:
            args.extend(['-af', f'atempo={speed}'])
        if audio_format == 'mp3':
            args.extend(['-c:a', 'libmp3lame'])
        pcm = subprocess.run([*args, '-f', output_format, 'pipe:1'], input=pcm, capture_output=True,
                             check=True, timeout=30,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout
    if not pcm:
        raise ValueError('The encoder returned no audio.')
    if audio_format == 'mp3':
        return pcm, 'audio/mpeg'
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setparams((1, 2, 24000, 0, 'NONE', ''))
        wav.writeframes(pcm)
    return output.getvalue(), 'audio/wav'


@dataclass(eq=False)
class SpeechTicket:
    number: int
    voice: str
    language: str
    queued_at: float
    active: bool = False
    source: str = 'API'
    cancellation: threading.Event = field(default_factory=threading.Event)


class SynthesisQueue:
    def __init__(self, limit):
        self.limit = limit
        self.tickets = deque()
        self.changed = threading.Condition()
        self.next_number = 1

    def reserve(self, voice, language, *, source='API'):
        with self.changed:
            if len(self.tickets) >= self.limit:
                return None
            ticket = SpeechTicket(self.next_number, voice, language, perf_counter(), source=source)
            self.next_number += 1
            self.tickets.append(ticket)
            return ticket

    def wait(self, ticket, cancelled):
        with self.changed:
            while not ticket.cancellation.is_set() and not cancelled():
                if self.tickets[0] is ticket:
                    ticket.active = True
                    return True
                self.changed.wait(timeout=0.05)
            return False

    def release(self, ticket):
        with self.changed:
            if ticket in self.tickets:
                self.tickets.remove(ticket)
                self.changed.notify_all()

    def cancel(self, number):
        with self.changed:
            ticket = next((job for job in self.tickets if job.number == number), None)
            if ticket is None:
                return False
            ticket.cancellation.set()
            if not ticket.active:
                self.tickets.remove(ticket)
            self.changed.notify_all()
            return True

    def snapshot(self):
        with self.changed:
            now = perf_counter()
            return [(ticket.number, ticket.voice, ticket.language, ticket.active, int(now - ticket.queued_at),
                     ticket.source, ticket.cancellation.is_set())
                    for ticket in self.tickets]


class SpeechServer(ThreadingHTTPServer):
    def __init__(self, address, service, handler=None):
        self.service = service
        super().__init__(address, handler or Handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return connection, address


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    api_log = logging.getLogger('qwen3.api.public')

    def handle_one_request(self):
        started = perf_counter()
        self.api_status = None
        self.api_error = '-'
        self.api_job = '-'
        self.api_first_pcm = '-'
        self.api_bytes = 0
        self.api_outcome = 'completed'
        try:
            super().handle_one_request()
        except ConnectionError:
            self.api_outcome = 'disconnected'
        finally:
            if self.api_status is not None or self.api_job != '-':
                method = self.command if self.command in ('GET', 'POST', 'PUT', 'DELETE', 'HEAD', 'OPTIONS') else 'OTHER'
                route = self.log_route()
                level = logging.DEBUG if route == '/admin/v1/state' and self.api_status == 200 else logging.INFO
                self.api_log.log(level, 'method=%s route=%s status=%s client=%s duration_ms=%.1f '
                                 'bytes=%d job=%s first_pcm_ms=%s result=%s code=%s',
                                 method, route, self.api_status or '-', self.client_address[0],
                                 (perf_counter() - started) * 1000, self.api_bytes, self.api_job,
                                 self.api_first_pcm, self.api_outcome, self.api_error)

    def log_route(self):
        route = self.route
        return route if route in ('/health', '/v1/models', '/v1/audio/voices', '/v1/audio/speech') else '(unmatched)'

    def send_response(self, code, message=None):
        self.api_status = code
        super().send_response(code, message)

    def log_message(self, *_):
        pass

    @property
    def route(self):
        return getattr(self, 'path', '').partition('?')[0].rstrip('/')

    def send_json(self, status, payload):
        self.send_body(status, 'application/json; charset=utf-8', json.dumps(payload, ensure_ascii=False).encode('utf-8'))

    def send_body(self, status, content_type, data):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)
        self.api_bytes += len(data)

    def error(self, status, message, kind='invalid_request_error', *, code=None):
        error = {'message': message, 'type': kind}
        self.api_error = code or kind
        if code:
            error['code'] = code
        self.send_json(status, {'error': error})

    def authorized(self, key=None):
        supplied = self.headers.get_all('Authorization') or []
        expected = 'Bearer ' + (self.server.service.key if key is None else key)
        if len(supplied) == 1 and compare_digest(supplied[0].encode('latin-1'), expected.encode('ascii')):
            return True
        self.error(401, 'A valid Bearer key is required.', 'authentication_error')
        return False

    def read_body(self, maximum=MAX_BODY_SIZE):
        lengths = self.headers.get_all('Content-Length') or []
        encodings = self.headers.get_all('Transfer-Encoding') or []
        if encodings:
            if lengths or [value.strip().lower() for value in encodings] != ['chunked']:
                raise ValueError('Unsupported request framing.')
            return self.read_chunked_body(maximum)
        if len(lengths) != 1 or not re.fullmatch(r'[0-9]+', lengths[0].strip()):
            raise ValueError('A valid Content-Length is required.')
        size = int(lengths[0])
        if not 1 <= size <= maximum:
            raise ValueError('Invalid request body size.')
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError('Incomplete request body.')
        return body

    def read_chunked_body(self, maximum):
        body = bytearray()
        metadata_size = 0

        def read_line():
            nonlocal metadata_size
            line = self.rfile.readline(MAX_CHUNK_LINE + 1)
            metadata_size += len(line)
            if len(line) > MAX_CHUNK_LINE or not line.endswith(b'\r\n') or metadata_size > MAX_BODY_SIZE:
                raise ValueError('Invalid chunk boundaries.')
            return line[:-2]

        while True:
            size_hex = read_line().partition(b';')[0]
            if not re.fullmatch(rb'[0-9A-Fa-f]+', size_hex):
                raise ValueError('Invalid chunk length.')
            size = int(size_hex, 16)
            if size > maximum - len(body):
                raise ValueError('Request body too large.')
            if size == 0:
                while trailer := read_line():
                    if b':' not in trailer:
                        raise ValueError('Invalid trailing header.')
                return body
            chunk = self.rfile.read(size + 2)
            if len(chunk) != size + 2 or not chunk.endswith(b'\r\n'):
                raise ValueError('Incomplete chunk.')
            body.extend(chunk[:-2])

    def do_GET(self):
        service = self.server.service
        route = self.route
        if route == '/health':
            health = service.health()
            self.send_json(200, {field: health[field] for field in
                                 ('state', 'ready', 'model', 'api', 'voices_ready', 'missing')})
            return
        if route.startswith('/v1/') and not self.authorized():
            return
        if route == '/v1/models':
            self.send_json(200, {'object': 'list', 'data': [
                {'id': PUBLIC_MODEL, 'object': 'model', 'created': 0, 'owned_by': 'local'}]})
        elif route == '/v1/audio/voices':
            self.send_json(200, {'voices': service.api_voices()})
        else:
            self.error(404, 'Route not found.', code='route_not_found')

    def do_POST(self):
        route = self.route
        if route.startswith('/v1/') and not self.authorized():
            return
        if route != '/v1/audio/speech':
            self.error(404, 'Use POST /v1/audio/speech for synthesis.', code='route_not_found')
            return
        self.synthesize(public=True)

    def synthesize(self, *, public):
        start = perf_counter()
        service = self.server.service
        try:
            request = json.loads(self.read_body())
            if not isinstance(request, dict):
                raise ValueError()
        except (ValueError, RecursionError, OSError):
            self.error(400, 'Expected valid JSON up to 64 KiB.', code='invalid_body')
            return
        voice = request.get('voice')
        text = request.get('input')
        model = request.get('model')
        base_model = request.get('base_model')
        instruct = request.get('instruct', request.get('instructions'))
        speed = request.get('speed', 1)
        audio_format = request.get('response_format', 'pcm')
        if (not isinstance(model, str) or not isinstance(voice, str)
                or not isinstance(text, str) or not text.strip() or len(text) > 4000):
            self.error(400, 'Specify a model from /v1/models, a voice ID and up to 4000 characters of text.',
                       code='invalid_speech_parameters')
            return
        target = None if model == PUBLIC_MODEL else VOICE_MODELS.get(model, model)
        if model != PUBLIC_MODEL and target not in service.engines:
            self.error(400, 'Specify a supported model from /v1/models.', code='invalid_model')
            return
        if base_model is not None:
            if (not isinstance(base_model, str) or base_model not in ('qwen3-tts-clone', 'qwen3-tts-clone-0.6b')
                    or target is None or not target.endswith('-Base')):
                self.error(400, 'base_model requires an explicit Base model and must be '
                           'qwen3-tts-clone or qwen3-tts-clone-0.6b.',
                           code='invalid_base_model')
                return
            target = VOICE_MODELS[base_model]
        if instruct is not None and (not isinstance(instruct, str) or not instruct.strip() or len(instruct) > 4000):
            self.error(400, 'Specify up to 4000 characters of voice instructions.', code='invalid_instructions')
            return
        if audio_format not in ('pcm', 'wav', 'mp3'):
            self.error(400, 'Supported formats are pcm, wav and mp3.', code='invalid_audio_format')
            return
        if type(speed) not in (int, float) or not 0.5 <= speed <= 2 or (audio_format == 'pcm' and speed != 1):
            self.error(400, 'Speed must be 0.5–2 for wav/mp3 and 1 for pcm.', code='invalid_speed')
            return
        language = model_language(request.get('language', 'auto'))
        if language is None:
            self.error(400, 'Supported language codes: ' + ', '.join(LANGUAGE_NAMES) + '.', code='invalid_language')
            return
        try:
            text.encode('utf-8')
            if instruct:
                instruct.encode('utf-8')
        except UnicodeError:
            self.error(400, 'Invalid Unicode in input text.', code='invalid_text')
            return
        if model == PUBLIC_MODEL:
            alias = service.model_for_voice(voice, public=public)
            if alias is None:
                self.error(404, 'Voice unavailable. Select a ready voice.', code='voice_not_found')
                return
            target = VOICE_MODELS[alias]
        if not service.has_model(target) or (target == service.engine.model_id and not service.engine.status['ready']):
            self.error(503, 'The requested model is not ready or its local files are unavailable.',
                       'service_unavailable', code='model_unavailable')
            return
        profile = service.target_profile(target, voice, public=public)
        if target.endswith('-CustomVoice'):
            speaker = next((name for name in SPEAKERS if name.casefold() == voice.casefold()), None)
            if speaker:
                profile = {'speaker': speaker, 'instruct': instruct}
            elif profile and instruct:
                profile = {**profile, 'instruct': instruct}
        elif target.endswith('-VoiceDesign'):
            if voice == 'voice-design' and instruct:
                profile = {'instruct': instruct}
            elif voice == 'voice-design':
                self.error(400, 'VoiceDesign requires a voice description in instruct.', code='invalid_instructions')
                return
        if profile is None:
            self.error(404, 'Voice unavailable. Select a ready voice.', code='voice_not_found')
            return
        ticket = service.queue.reserve(voice, language, source='API' if public else 'Preview')
        if ticket is None:
            self.error(429, 'The synthesis queue is full.', 'rate_limit_error')
            return
        self.api_job = ticket.number
        try:
            if service.queue.wait(ticket, self.disconnected):
                stream = service.stream_speech(target, text, profile,
                                               lambda: ticket.cancellation.is_set() or self.disconnected(),
                                               language=language)
                try:
                    if audio_format == 'pcm':
                        self.stream_pcm(stream, start, ticket)
                    else:
                        self.send_encoded_speech(stream, audio_format, speed, ticket)
                finally:
                    stream.close()
            elif ticket.cancellation.is_set():
                self.send_cancelled()
        finally:
            if ticket.cancellation.is_set():
                self.api_outcome = 'cancelled'
            service.queue.release(ticket)

    def send_cancelled(self):
        if not self.disconnected():
            try:
                self.error(409, 'Synthesis request cancelled.', code='request_cancelled')
            except OSError:
                pass

    def send_encoded_speech(self, stream, audio_format, speed, ticket):
        try:
            pcm = b''.join(stream)
            if ticket.cancellation.is_set():
                self.send_cancelled()
                return
            if self.disconnected():
                return
            if not pcm:
                raise ValueError('The engine returned no audio.')
            data, content_type = encode_audio(pcm, audio_format, speed)
        except Exception as error:
            if ticket.cancellation.is_set():
                self.send_cancelled()
                return
            self.api_log.error('Synthesis or encoding failed job=%s exception=%s', self.api_job, type(error).__name__)
            self.api_outcome = 'failed'
            if not self.disconnected():
                self.send_synthesis_failure(error)
            return
        if ticket.cancellation.is_set():
            self.send_cancelled()
        elif not self.disconnected():
            try:
                self.send_body(200, content_type, data)
            except (ConnectionError, TimeoutError):
                self.api_outcome = 'disconnected'
                return

    def disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            if isinstance(self.connection, ssl.SSLSocket):
                timeout = self.connection.gettimeout()
                self.connection.setblocking(False)
                try:
                    data = self.connection.recv(1)
                except (ssl.SSLWantReadError, ssl.SSLWantWriteError, BlockingIOError):
                    return False
                finally:
                    self.connection.settimeout(timeout)
            else:
                data = self.connection.recv(1, socket.MSG_PEEK)
            if data:
                return False
        except OSError:
            pass
        self.api_outcome = 'disconnected'
        return True

    def stream_pcm(self, stream, start, ticket):
        self.close_connection = True
        sent = False
        try:
            for block in stream:
                if ticket.cancellation.is_set():
                    break
                if self.disconnected():
                    return
                if not sent:
                    self.send_response(200)
                    self.send_header('Content-Type', 'audio/pcm')
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.send_header('X-PCM-First-Chunk-Bytes', str(len(block)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    sent = True
                    self.api_first_pcm = f'{(perf_counter() - start) * 1000:.1f}'
                self.wfile.write(f'{len(block):x}\r\n'.encode() + block + b'\r\n')
                self.api_bytes += len(block)
            if ticket.cancellation.is_set():
                # Once audio headers are on the wire, closing without the final chunk marks the stream interrupted.
                if not sent:
                    self.send_cancelled()
            elif sent and not self.disconnected():
                self.wfile.write(b'0\r\n\r\n')
            elif not self.disconnected():
                self.error(500, 'The engine returned no audio.', 'server_error')
        except OSError:
            self.api_outcome = 'disconnected'
            return
        except Exception as error:
            if ticket.cancellation.is_set():
                if not sent:
                    self.send_cancelled()
                return
            self.api_log.error('Synthesis failed job=%s exception=%s', self.api_job, type(error).__name__)
            self.api_outcome = 'failed'
            if not sent and not self.disconnected():
                self.send_synthesis_failure(error)

    def send_synthesis_failure(self, error):
        if isinstance(error, ModelLoadError):
            self.error(503, 'The requested model failed to load. Check the core log.', 'service_unavailable',
                       code='model_load_failed')
        else:
            self.error(500, 'Synthesis or encoding failed. Check the core log.', 'server_error')


class Api:
    def __init__(self, service):
        self.service = service
        self.server = None

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def apply(self, settings):
        address = (settings['host'], settings['port'])
        if settings['enabled'] and self.server and self.server.server_address == address:
            return
        previous = self.server.server_address if self.server else None
        self.stop()
        if settings['enabled']:
            try:
                self.start(address)
            except OSError:
                if previous:
                    self.start(previous)
                raise

    def start(self, address):
        self.server = SpeechServer(address, self.service)
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True).start()


def addresses(host, port):
    if host == '127.0.0.1':
        return [f'http://127.0.0.1:{port}']
    candidates = set()
    primary = None
    try:
        candidates.update(IPv4Address(ip) for ip in socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(('192.0.2.1', 9))
            primary = IPv4Address(probe.getsockname()[0])
            candidates.add(primary)
    except OSError:
        pass
    network_ips = (ip for ip in candidates if not ip.is_loopback and not ip.is_unspecified)
    return [f'http://{ip}:{port}' for ip in sorted(network_ips, key=lambda ip: (ip != primary, ip))]
