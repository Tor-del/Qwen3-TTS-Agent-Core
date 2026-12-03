import argparse
import json
from pathlib import Path

from engine import MODELS, REQUIRED, Engine


def main():
    parser = argparse.ArgumentParser(description='Generate a Compose override for an existing Hugging Face Hub cache.')
    parser.add_argument('--model-size', choices=MODELS, default='1.7B')
    parser.add_argument('--output', type=Path, default=Path('compose.models.local.json'))
    args = parser.parse_args()
    model = Engine(4, MODELS[args.model_size])
    try:
        snapshot = model.cached_snapshot()
        repo = snapshot.parent.parent.resolve(strict=True)
        mounts = []
        for name in REQUIRED:
            source = (snapshot / name).resolve(strict=True)
            if not source.is_relative_to(repo) or not source.is_file() or source.stat().st_size == 0:
                raise ValueError(f'Invalid cache file: {name}')
            mounts.append({'type': 'bind', 'source': str(source), 'target': f'/models/{snapshot.name}/{name}',
                           'read_only': True, 'bind': {'create_host_path': False}})
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\nChecked path: {model.status.get("checked_path", "—")}\n')
    compose = {'services': {'tts': {
        'volumes': mounts,
        'environment': {'QWEN3_TTS_MODEL_DIR': f'/models/{snapshot.name}'},
        'command': ['--serve', '--host', '0.0.0.0', '--voices-dir', '/voices', '--model-size', args.model_size],
    }}}
    args.output.write_text(json.dumps(compose, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
