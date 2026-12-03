import csv
import logging
import shutil
import subprocess
import sys
import threading
from logging.handlers import RotatingFileHandler
from time import monotonic

import psutil

API_LOGS = {'public': 'public-api.log', 'management': 'management-api.log'}


def configure_logs(path, *, console=False):
    path.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s')

    def configure(logger, filename):
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        file_handler = RotatingFileHandler(path / filename, maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
        handlers = [file_handler, logging.StreamHandler()] if console else [file_handler]
        for handler in handlers:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    configure(logging.getLogger(), 'app.log')
    for channel, filename in API_LOGS.items():
        logger = logging.getLogger(f'qwen3.api.{channel}')
        configure(logger, filename)
        logger.propagate = False


def tail_log(path):
    try:
        with path.open('rb') as file:
            offset = max(0, file.seek(0, 2) - 64 * 1024)
            file.seek(offset)
            data = file.read(64 * 1024)
        if offset:
            data = data.partition(b'\n')[2]
        return data.decode('utf-8', errors='replace').replace('\r\n', '\n')
    except FileNotFoundError:
        return ''


class ResourceMonitor:
    def __init__(self):
        self.snapshot = {}
        self.stop = threading.Event()
        self.process = psutil.Process()
        self.thread = threading.Thread(target=self.sample, name='resource-monitor', daemon=True)
        self.nvidia_smi = shutil.which('nvidia-smi')
        self.gpus = []

    def sample(self):
        last_gpu = float('-inf')
        self.process.cpu_percent()
        psutil.cpu_percent()
        while not self.stop.is_set():
            try:
                now = monotonic()
                if self.nvidia_smi and now - last_gpu >= 5:
                    self.gpus = self.read_gpus()
                    last_gpu = now
                ram = psutil.virtual_memory()
                self.snapshot = {'pid': self.process.pid, 'cpu_percent': self.process.cpu_percent(),
                                 'rss_bytes': self.process.memory_info().rss, 'threads': self.process.num_threads(),
                                 'system_cpu_percent': psutil.cpu_percent(), 'ram_used_bytes': ram.total - ram.available,
                                 'ram_total_bytes': ram.total, 'gpus': self.gpus, 'torch_vram': self.torch_vram()}
            except (OSError, psutil.Error):
                self.snapshot = {}
            self.stop.wait(2)

    def read_gpus(self):
        try:
            raw = subprocess.check_output(
                [self.nvidia_smi, '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                 '--format=csv,noheader,nounits'], stderr=subprocess.DEVNULL, timeout=1.5,
                encoding='utf-8', errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, subprocess.SubprocessError):
            return []
        return [{'index': index.strip(), 'name': name.strip(), 'used_mib': self.number(used),
                 'total_mib': self.number(total), 'utilization_percent': self.number(utilization)}
                for index, name, used, total, utilization in filter(lambda row: len(row) == 5, csv.reader(raw.splitlines()))]

    @staticmethod
    def number(value):
        value = value.strip()
        return int(value) if value.isascii() and value.isdecimal() else None

    @staticmethod
    def torch_vram():
        torch = sys.modules.get('torch')
        cuda = getattr(torch, 'cuda', None)
        if cuda and getattr(cuda, 'is_initialized', lambda: False)():
            try:
                return {'allocated_bytes': cuda.memory_allocated(), 'reserved_bytes': cuda.memory_reserved()}
            except RuntimeError:
                pass
        return None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=2)
