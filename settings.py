import base64
import ctypes as ct
import json
import re
import secrets
from ctypes import wintypes

from voices import write_json

DEFAULT = {'enabled': False, 'port': 8880, 'host': '127.0.0.1'}


class Blob(ct.Structure):
    _fields_ = [('size', wintypes.DWORD), ('data', ct.POINTER(ct.c_char))]


def dpapi(data, *, encrypt):
    crypt = ct.WinDLL('crypt32', use_last_error=True)
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    operation = crypt.CryptProtectData if encrypt else crypt.CryptUnprotectData
    operation.argtypes = [ct.POINTER(Blob), ct.c_void_p, ct.c_void_p, ct.c_void_p,
                          ct.c_void_p, wintypes.DWORD, ct.POINTER(Blob)]
    operation.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ct.c_void_p]
    kernel.LocalFree.restype = ct.c_void_p
    buffer = ct.create_string_buffer(data)
    source = Blob(len(data), ct.cast(buffer, ct.POINTER(ct.c_char)))
    result = Blob()
    if not operation(ct.byref(source), None, None, None, None, 1, ct.byref(result)):
        raise OSError(f'Windows DPAPI error ({ct.get_last_error()}).')
    try:
        return ct.string_at(result.data, result.size)
    finally:
        kernel.LocalFree(result.data)


def new_key():
    return secrets.token_urlsafe(32)


def load_settings(path):
    if not path.exists():
        return dict(DEFAULT), new_key()
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('protected_key'), str):
        raise ValueError('Invalid public API settings file.')
    key = dpapi(base64.b64decode(data.pop('protected_key'), validate=True), encrypt=False).decode('ascii')
    return validate_settings(data, key), key


def validate_settings(data, key):
    if not re.fullmatch(r'[!-~]{1,512}', key):
        raise ValueError('Use a key with 1–512 printable ASCII characters without spaces.')
    if type(data['port']) is not int or not 1 <= data['port'] <= 65535:
        raise ValueError('Enter a port between 1 and 65535.')
    if data['host'] not in ('127.0.0.1', '0.0.0.0') or type(data['enabled']) is not bool:
        raise ValueError('Invalid public API settings.')
    return data


def save_settings(path, data, key):
    validate_settings(data, key)
    protected = base64.b64encode(dpapi(key.encode('ascii'), encrypt=True)).decode('ascii')
    write_json(path, {**data, 'protected_key': protected})
