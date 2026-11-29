from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen
from transformers import AutoTokenizer
from stream_load_probe import PROMPT

src = Path(__file__).resolve().parent
model = Path('/home/optics/JD/SN/models/Qwen3-4B')
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
url = f'http://127.0.0.1:{port}'
python = sys.executable
server_command = [python, '-B', str(src/'stream_api.py'), '--model',str(model),'--devices','0','--pages','16','--port',str(port)]
probe_command = [python,'-B',str(src/'stream_load_probe.py'),'--url',url,'--below','64','--above','192','--repeats','3','--max-tokens','16','--sample-ms','50','--output',str(Path.cwd()/'http.json')]
env = dict(utc_start=datetime.now(timezone.utc).isoformat(),python=sys.version,system=platform.platform(),
    packages={x:version(x) for x in ['torch','aiohttp','transformers','tokenizers','flash-attn']},
    nano_commit=subprocess.check_output(['git','-C','/home/optics/JD/SN/nano-vllm','rev-parse','HEAD'],text=True).strip(),
    device=os.environ['CUDA_VISIBLE_DEVICES'],model=model.name,dtype=json.loads((model/'config.json').read_text()).get('torch_dtype'),
    prompt_tokens=len(AutoTokenizer.from_pretrained(model, local_files_only=True).encode(PROMPT,add_special_tokens=False)),
    max_tokens=16,greedy=True,server_command=server_command,probe_command=probe_command,
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')})
Path('environment.json').write_text(json.dumps(env,indent=2)+'\n')
with Path('server.log').open('x') as log:
    server=subprocess.Popen(server_command,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=monotonic()+180
        while monotonic()<deadline:
            if server.poll() is not None: raise RuntimeError(f'server exit={server.returncode}')
            try:
                with urlopen(url+'/metrics',timeout=2) as resp:
                    if json.load(resp)['healthy']: break
            except OSError: pass
            sleep(1)
        else: raise TimeoutError('stream_api startup')
        subprocess.run(probe_command,check=True)
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            try: server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.terminate()
                server.wait(timeout=20)

