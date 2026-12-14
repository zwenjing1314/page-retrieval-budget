"""Bounded subprocess launcher with logs, process liveness and RSS sampling."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil

p=argparse.ArgumentParser();p.add_argument('--record',required=True);p.add_argument('--seconds',type=int,default=300)
p.add_argument('command',nargs=argparse.REMAINDER);args=p.parse_args()
cmd=args.command[1:] if args.command[:1]==['--'] else args.command
out=Path(args.record);out.mkdir(parents=True,exist_ok=False)
start=time.perf_counter();samples=[];timed_out=False
with (out/'console.log').open('w',encoding='utf-8') as log:
    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    while proc.poll() is None:
        elapsed=time.perf_counter()-start
        try:
            root=psutil.Process(proc.pid)
            rss=sum(x.memory_info().rss for x in [root]+root.children(recursive=True) if x.is_running())
        except (psutil.NoSuchProcess,psutil.AccessDenied):rss=None
        samples.append({'seconds':elapsed,'rss_bytes':rss})
        (out/'progress.json').write_text(json.dumps({'pid':proc.pid,'elapsed':elapsed,'rss_bytes':rss}),encoding='utf-8')
        if elapsed>args.seconds:
            timed_out=True
            try:
                children=psutil.Process(proc.pid).children(recursive=True)
                for child in children:child.kill()
            except psutil.NoSuchProcess:pass
            proc.kill();break
        time.sleep(2)
    code=proc.wait()
report=dict(command=cmd,exit_code=code,timeout=timed_out,hard_timeout_seconds=args.seconds,
            wall_seconds=time.perf_counter()-start,resource_samples=samples)
(out/'process.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='resource_samples'},indent=2))
print((out/'console.log').read_text(encoding='utf-8')[-7000:])
sys.exit(code if not timed_out else 124)
