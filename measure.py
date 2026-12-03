import argparse
import getpass
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

from engine import MODEL, MODELS
from protocol import DEFAULT_TEXT, model_language

TEST_TEXT = DEFAULT_TEXT


def request_once(url, key, voice, text, *, model=MODEL, language='Auto'):
    request = Request(url.rstrip('/') + '/v1/audio/speech',
                      data=json.dumps({'model': model, 'voice': voice, 'input': text, 'language': language,
                                       'response_format': 'pcm', 'speed': 1}).encode('utf-8'),
                      headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    opener = build_opener(ProxyHandler({}))
    start = perf_counter()
    times, sizes = [], []
    first_full_chunk = None
    received = 0
    with opener.open(request, timeout=180) as response:
        audio_chunk_bytes = int(response.headers['X-PCM-First-Chunk-Bytes'])
        while block := response.read1():
            times.append(perf_counter())
            sizes.append(len(block))
            received += len(block)
            if first_full_chunk is None and received >= audio_chunk_bytes:
                first_full_chunk = times[-1]
    end = perf_counter()
    if first_full_chunk is None:
        raise RuntimeError('The server did not return a complete first PCM chunk.')
    return {
        'first_pcm_ms': round((times[0] - start) * 1000, 1),
        'first_full_chunk_ms': round((first_full_chunk - start) * 1000, 1),
        'first_pcm_bytes': sizes[0], 'first_engine_chunk_bytes': audio_chunk_bytes,
        'reads': len(sizes), 'bytes': sum(sizes),
        'total_ms': round((end - start) * 1000, 1),
        'max_chunk_gap_ms': round(max((b - a for a, b in zip(times, times[1:])), default=0) * 1000, 1),
    }


def percentiles(values):
    values = sorted(values)
    return {f'p{p}': values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95)} if values else {}


def measure_runs(url, key, voice, count, parallel, *, model=MODEL, language='Auto', text=TEST_TEXT):
    with ThreadPoolExecutor(parallel) as executor:
        runs = list(executor.map(lambda _: request_once(url, key, voice, text,
                                                        model=model, language=language), range(count)))
    summary = {field: percentiles([run[field] for run in runs if run.get(field) is not None])
               for field in ('first_pcm_ms', 'first_full_chunk_ms', 'total_ms', 'first_engine_chunk_bytes',
                             'max_chunk_gap_ms')}
    return {'summary': summary, 'runs': runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('voice')
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--model-size', choices=MODELS, default='1.7B')
    parser.add_argument('--language', type=model_language, default='auto')
    parser.add_argument('--text', default=TEST_TEXT)
    args = parser.parse_args()
    if args.runs < 1 or args.parallel < 1:
        parser.error('Request count and concurrency must be positive.')
    if args.language is None:
        parser.error('Unsupported language.')
    key = os.environ.get('QWEN3_TTS_API_KEY') or getpass.getpass('Bearer key: ')
    result = measure_runs(args.url, key, args.voice, args.runs, args.parallel,
                          model=MODELS[args.model_size], language=args.language, text=args.text)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
