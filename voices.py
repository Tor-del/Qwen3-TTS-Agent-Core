import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from protocol import model_language

ID = re.compile(r'studio-[0-9a-f]{32}')
DEMUXERS = {'.wav': 'wav', '.mp3': 'mp3', '.flac': 'flac', '.m4a': 'mov', '.ogg': 'ogg',
            '.opus': 'ogg', '.aac': 'aac', '.webm': 'matroska', '.aiff': 'aiff'}
JSON_LIMIT = 64 * 1024
AUDIO_LIMIT = 20 * 1024 * 1024


def voice_id_from(value):
    if not isinstance(value, str):
        return None
    if ID.fullmatch(value):
        return value
    try:
        return 'studio-' + UUID(value).hex
    except ValueError:
        return None


def voice_kind(data):
    value = next((data[field] for field in ('Type', 'VoiceType', 'VoiceKind', 'ModelType', 'Mode', 'Kind')
                  if data.get(field) is not None), None)
    if isinstance(value, str):
        explicit = {'clone': 'Clone', 'voiceclone': 'Clone', 'base': 'Clone',
                    'customvoice': 'CustomVoice', 'voicedesign': 'VoiceDesign'}
        if kind := explicit.get(re.sub(r'[^a-z0-9]', '', value.lower())):
            return kind
    model = data.get('Model') or data.get('ModelId') or data.get('ModelName')
    if isinstance(model, str):
        normalized = re.sub(r'[^a-z0-9]', '', model.lower())
        if 'customvoice' in normalized:
            return 'CustomVoice'
        if 'voicedesign' in normalized:
            return 'VoiceDesign'
    if data.get('CustomVoice') or any(data.get(field) for field in ('Speaker', 'SpeakerName', 'Preset')):
        return 'CustomVoice'
    if data.get('VoiceDesign') or voice_instruction(data):
        return 'VoiceDesign'
    if value is None or value == 0:
        return 'Clone'
    return None


def voice_instruction(data):
    return next((data[field] for field in ('Instruct', 'Instruction', 'Instructions', 'Prompt', 'VoiceDescription', 'VoicePrompt')
                 if data.get(field)), None)


def voice_options(data, kind):
    if kind == 'Clone':
        return {}
    details = data.get(kind)
    options = {**data, **details} if isinstance(details, dict) else data
    instruct = voice_instruction(options)
    if kind == 'VoiceDesign' and not instruct:
        instruct = details if isinstance(details, str) else data.get('Description')
    if instruct is not None and (not isinstance(instruct, str) or not instruct.strip() or len(instruct) > 4000):
        raise ValueError('Provide voice instructions of up to 4000 characters.')
    if instruct:
        instruct.encode('utf-8')
    if kind == 'VoiceDesign':
        if not instruct:
            raise ValueError('VoiceDesign requires a voice description.')
        return {'instruct': instruct}
    speaker = options.get('Speaker') or options.get('SpeakerName') or options.get('Preset')
    if not speaker and isinstance(details, str):
        speaker = details
    if not isinstance(speaker, str) or not speaker.strip():
        raise ValueError('CustomVoice requires a speaker preset.')
    return {'speaker': speaker.strip(), 'instruct': instruct}


def write_json(path, value, *, limit=None):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if limit is not None and len(raw) > limit:
        raise ValueError(f'voice.json exceeds {limit} bytes.')
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def decode_audio(path, *, validate=False):
    output = (['-ac', '1', '-ar', '24000', '-f', 'hash', '-hash', 'md5', '-'] if validate
              else ['-ac', '1', '-ar', '24000', '-f', 'f32le', '-'])
    result = subprocess.run(
        ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror',
         '-protocol_whitelist', 'file,pipe', '-f', DEMUXERS[path.suffix.lower()], '-i', str(path),
         '-map', '0:a:0', *output],
        capture_output=True, timeout=90, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if (result.returncode or not result.stdout
            or (validate and result.stdout.strip() == b'MD5=d41d8cd98f00b204e9800998ecf8427e')):
        raise ValueError('FFmpeg could not decode reference audio. '
                         + result.stderr.decode(errors='replace').strip()[:500])
    return result.stdout


def read_limited(file, limit):
    data = file.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError(f'Entry size must be 1–{limit} bytes.')
    return data


def manifest(raw):
    data = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(data, dict) or type(data.get('Version')) is not int or data['Version'] != 2:
        raise ValueError('Expected a Forge voice manifest with Version 2.')
    for key in ('Name', 'Extension', 'Transcript', 'Description', 'SourceId'):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise ValueError(f'Invalid field {key}.')
    kind = voice_kind(data)
    if not kind or not (data.get('Name') or '').strip():
        raise ValueError('Provide a voice name and a supported voice type.')
    if kind == 'Clone' and (data.get('Extension') or '').lower() not in DEMUXERS:
        raise ValueError('Provide a supported audio extension for the clone.')
    voice_options(data, kind)
    if type(data.get('ApiAvailable', True)) is not bool:
        raise ValueError('Invalid ApiAvailable field.')
    if data.get('Synthesis') is not None and not isinstance(data['Synthesis'], dict):
        raise ValueError('Invalid Synthesis field.')
    synthesis = data.get('Synthesis') or {}
    language = model_language('Auto' if synthesis.get('Language') is None else synthesis['Language'])
    compact = False if synthesis.get('Compact') is None else synthesis['Compact']
    speed = 1 if synthesis.get('Speed') is None else synthesis['Speed']
    if language is None or type(compact) is not bool or type(speed) not in (int, float) or not 0 < speed < math.inf:
        raise ValueError('Invalid voice synthesis settings.')
    data['Synthesis'] = {'Language': language, 'Compact': compact, 'Speed': speed}
    return data


def read_manifest(path):
    with path.open('rb') as file:
        return manifest(read_limited(file, JSON_LIMIT))


def folder_audio(folder, data):
    basename = 'sample' + data['Extension']
    audio = folder / basename
    if not audio.is_file():
        audio = folder / basename.lower()
    return audio


def reference_revision(path):
    try:
        stat = path.stat()
        return path, stat.st_ino, stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def read_archive(source):
    with ZipFile(source) as archive:
        if sorted(archive.namelist()) != ['audio', 'voice.json']:
            raise ValueError('The archive must contain exactly voice.json and audio.')
        with archive.open('voice.json') as file:
            data = manifest(read_limited(file, JSON_LIMIT))
        if archive.getinfo('audio').file_size > AUDIO_LIMIT:
            raise ValueError(f'Invalid size for audio (maximum {AUDIO_LIMIT} bytes).')
        if voice_kind(data) != 'Clone':
            return data, None
        with archive.open('audio') as file:
            return data, read_limited(file, AUDIO_LIMIT)


class MountedVoiceLibrary:
    def __init__(self, path, scratch):
        self.path = path
        self.scratch = scratch
        self.ids_by_source = {}
        self.audio_paths = {}
        self.revisions = {}
        self.refresh()

    def refresh(self):
        # Check the directory before starting CUDA so a bad mount fails quickly.
        entries = sorted(self.path.iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.casefold(), entry.name))
        reserved_ids = {self.ids_by_source[entry] for entry in entries if entry in self.ids_by_source}
        records, audio_paths, revisions, ids_by_source = {}, {}, {}, {}
        for source in entries:
            try:
                if source.is_dir() and (source / 'voice.json').is_file():
                    data = read_manifest(source / 'voice.json')
                    audio_path = folder_audio(source, data) if voice_kind(data) == 'Clone' else None
                    if audio_path and (not audio_path.is_file() or not 0 < audio_path.stat().st_size <= AUDIO_LIMIT):
                        raise ValueError(f'Invalid audio file {audio_path.name}.')
                    audio = None
                    revision = reference_revision(audio_path or source / 'voice.json')
                elif source.is_file() and source.suffix.lower() == '.q3fv':
                    revision = reference_revision(source)
                    data, audio = read_archive(source)
                    audio_path = None
                else:
                    continue

                source_id = source.name if source.is_dir() and ID.fullmatch(source.name) else data.get('SourceId') or ''
                existing_id = self.ids_by_source.get(source)
                voice_id = existing_id or voice_id_from(source_id)
                suffix = 0
                while voice_id is None or voice_id in records or (voice_id in reserved_ids and voice_id != existing_id):
                    voice_id = 'studio-' + uuid5(NAMESPACE_URL, f'russian-tts/{source.name}/{suffix}').hex
                    suffix += 1
                if audio is not None:
                    audio_path = self.scratch / (voice_id + data['Extension'].lower())
                    if self.revisions.get(voice_id) != revision or not audio_path.is_file():
                        audio_path.write_bytes(audio)
                records[voice_id] = data
                if audio_path:
                    audio_paths[voice_id] = audio_path
                revisions[voice_id] = revision
                ids_by_source[source] = voice_id
            except (OSError, EOFError, ValueError, BadZipFile, RuntimeError, ZlibError) as error:
                logging.warning('Skipped voice %s (%s): %s', source.name, type(error).__name__, error)
        stale = set(self.audio_paths.values()) - set(audio_paths.values())
        for path in stale:
            if path.parent == self.scratch:
                path.unlink(missing_ok=True)
        self.records, self.audio_paths, self.revisions, self.ids_by_source = records, audio_paths, revisions, ids_by_source
        return records

    def list(self):
        return self.records

    def audio(self, voice_id, data):
        return self.audio_paths[voice_id]

    def revision(self, voice_id, data):
        return self.revisions[voice_id]


class VoiceLibrary:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def list(self):
        records = {}
        for entry in self.path.iterdir():
            if ID.fullmatch(entry.name) and entry.is_dir():
                try:
                    records[entry.name] = self.read(entry.name)
                except (OSError, ValueError, RecursionError) as error:
                    logging.error('Voice %s could not be loaded (%s)', entry.name, type(error).__name__)
        return records

    def read(self, voice_id):
        return read_manifest(self.path / voice_id / 'voice.json')

    def refresh(self):
        return self.list()

    def audio(self, voice_id, data):
        return self.path / voice_id / ('sample' + data['Extension'].lower())

    def revision(self, voice_id, data):
        return reference_revision(self.audio(voice_id, data)) if voice_kind(data) == 'Clone' else None

    def remove(self, voice_id):
        if not ID.fullmatch(voice_id):
            raise KeyError(voice_id)
        root = self.path.resolve(strict=True)
        target = root / voice_id
        try:
            resolved = target.resolve(strict=True)
        except FileNotFoundError:
            return
        if resolved != target or not target.is_dir():
            raise ValueError('Voice directory is outside the managed library.')
        with tempfile.TemporaryDirectory(dir=root, prefix='.deleted-', ignore_cleanup_errors=True) as scratch:
            target.rename(Path(scratch) / voice_id)

    def import_voice(self, source):
        if source.is_dir():
            data = read_manifest(source / 'voice.json')
            audio = None
            if voice_kind(data) == 'Clone':
                with folder_audio(source, data).open('rb') as file:
                    audio = read_limited(file, AUDIO_LIMIT)
        else:
            data, audio = read_archive(source)
        voice_id = voice_id_from(data.get('SourceId')) or 'studio-' + uuid4().hex
        while (self.path / voice_id).exists():
            voice_id = 'studio-' + uuid4().hex
        staging = Path(tempfile.mkdtemp(dir=self.path))
        try:
            if audio is not None:
                sample = staging / ('sample' + data['Extension'].lower())
                sample.write_bytes(audio)
                decode_audio(sample, validate=True)
            write_json(staging / 'voice.json', data, limit=JSON_LIMIT)
            staging.rename(self.path / voice_id)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return voice_id, data

    def edit_transcript(self, voice_id, data, transcript):
        updated = {**data, 'Transcript': transcript}
        path = self.path / voice_id / 'voice.json'
        write_json(path, updated, limit=JSON_LIMIT)
        return updated

    def replace_reference(self, voice_id, data, source):
        target = self.audio(voice_id, data)
        if source.suffix.lower() != target.suffix:
            raise ValueError(f'Select a {target.suffix} audio file.')
        with source.open('rb') as file:
            audio = read_limited(file, AUDIO_LIMIT)
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as file:
            temporary = Path(file.name)
        try:
            temporary.write_bytes(audio)
            decode_audio(temporary, validate=True)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
