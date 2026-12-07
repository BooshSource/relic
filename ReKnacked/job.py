
import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading
import knacked_character as backend
MAX_WORKERS = min(61, os.cpu_count() or 1)

class Job:
    def __init__(self):
        self.lock = threading.RLock()
        self.status = 'idle'
        self.events = []
        self.progress = 0
        self.path = None
        self.generation = 0
        self.cancel = threading.Event()
        self.thread = None

    def log(self, message, kind='INFO'):
        with self.lock:
            for line in str(message).splitlines():
                if line.strip():
                    self.events.append({'time': datetime.datetime.now().strftime('%H:%M:%S'), 'kind': kind, 'message': line})

    def update_progress(self, done, total):
        with self.lock:
            self.progress = min(99, round(100 * done / max(1, total)))

    def start(self, args):
        with self.lock:
            if self.status in ('running', 'cancelling'):
                raise ValueError('An extraction is already running.')
            source, output = args.get('source', ''), args.get('output', '')
            if not isinstance(source, str) or not source.strip() or not isinstance(output, str):
                raise ValueError('Choose your game source.')
            workers = args.get('workers')
            if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
                raise ValueError('Invalid worker count.')
            relics = args.get('relics', False)
            if type(relics) is not bool:
                raise ValueError('Invalid relic option.')
            src = backend.locate_source(source.strip().strip('"'))
            dest = backend.output_path(src, output.strip().strip('"') or None)
            backend.get_tools()
            self.generation += 1
            self.events = []
            self.progress = 0
            self.path = None
            self.cancel = threading.Event()
            self.status = 'running'
            self.log('Source: ' + str(src))
            self.log('Output: ' + str(dest))
            self.log(f'Offline backend · {workers} workers · GLB output')
            self.thread = threading.Thread(target=self.run, args=(src, dest, relics, workers), daemon=False)
            self.thread.start()
            return {'generation': self.generation}

    def run(self, src, dest, relics, workers):
        def report(message):
            kind = 'STAGE' if message.startswith('\n') else 'INFO'
            if message.startswith('WARNING:'):
                kind = 'WARN'
            self.log(message, kind)
        try:
            result = backend.extract(src, dest, relics, workers, log=report, progress=self.update_progress, cancel=self.cancel)
            with self.lock:
                self.path = str(result)
                self.progress = 100
                self.status = 'complete'
                self.log('Extraction finished.', 'OK')
        except backend.ExtractionCancelled:
            with self.lock:
                self.log('Extraction cancelled. Any already-published models have been retained.', 'WARN')
                self.status = 'cancelled'
        except Exception as e:
            with self.lock:
                self.log(str(e), 'ERROR')
                self.status = 'failed'

    def stop(self):
        with self.lock:
            if self.status == 'running':
                self.status = 'cancelling'
                self.cancel.set()
                self.log('Cancelling extraction…', 'WARN')
            return {'status': self.status}

    def snapshot(self, generation, offset):
        with self.lock:
            if generation != self.generation:
                offset = 0
            offset = min(max(0, offset), len(self.events))
            events = self.events[offset:offset+250]
            return dict(generation=self.generation, events=events, offset=offset+len(events), more=offset+len(events)<len(self.events), status=self.status, progress=self.progress, can_open=self.path is not None)

    def open_output(self):
        with self.lock:
            if not self.path or not Path(self.path).is_dir():
                raise ValueError('No completed export to open.')
            p = self.path
        if os.name == 'nt':
            os.startfile(p)
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', p])
        return {}

