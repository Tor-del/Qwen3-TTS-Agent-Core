import re

APP_NAME = 'Qwen3 TTS Agent'
PUBLIC_MODEL = 'qwen3-tts'
LANGUAGE_NAMES = {'auto': 'Auto', 'en': 'English', 'ru': 'Russian', 'zh': 'Chinese',
                  'ja': 'Japanese', 'ko': 'Korean', 'de': 'German', 'fr': 'French',
                  'pt': 'Portuguese', 'es': 'Spanish', 'it': 'Italian'}
LANGUAGES = tuple(LANGUAGE_NAMES.values())
NAMES_BY_CASE = {name.casefold(): name for name in LANGUAGES}
DEFAULT_TEXT = 'Today is a good day for a walk. Let’s see what we discover along the way.'


def model_language(value):
    if not isinstance(value, str):
        return None
    key = value.strip().casefold()
    if key in NAMES_BY_CASE:
        return NAMES_BY_CASE[key]
    if re.fullmatch(r'[a-z]{2}(?:-[a-z]{4})?(?:-(?:[a-z]{2}|[0-9]{3}))?', key):
        return LANGUAGE_NAMES.get(key.split('-', 1)[0])
    return None
