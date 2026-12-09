"""Bounded sequential local campaign; durable status and logs survive the chat."""
import json
import os
import subprocess
import sys
import time
from research.ground_field_v2.refine import OUT, ROOT, sha, write


def main():
    budget=json.loads((OUT/'campaign_budget.json').read_text())
    deadline=budget['started_unix']+budget['wall_hours_cap']*3600
    sources=list((ROOT/'src/gnss_field/ground_field').glob('*.py'))+list((ROOT/'research/ground_field_v2').glob('refine*.py'))
    write(OUT/'campaign_sources.json',{str(p.relative_to(ROOT)):sha(p) for p in sources})
    stages=[('mean','research.ground_field_v2.refine',['--phase','mean']),
            ('baselines','research.ground_field_v2.refine',['--phase','baselines']),
            ('calibration','research.ground_field_v2.refine',['--phase','calibrate']),
            ('evaluation','research.ground_field_v2.refine_evaluate',[])]
    receipt={'pid':os.getpid(),'status':'RUNNING','completed':[],'deadline_unix':deadline}
    for name,module,args in stages:
        if time.time()>=deadline:
            receipt.update(status='BUDGET_STOP',stage=name);write(OUT/'campaign_status.json',receipt);return
        receipt['stage']=name;write(OUT/'campaign_status.json',receipt)
        with (OUT/(name+'_campaign.log')).open('a',encoding='utf8') as stream:
            child=subprocess.Popen([sys.executable,'-m',module,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            receipt['child_pid']=child.pid;write(OUT/'campaign_status.json',receipt)
            code=child.wait()
        if code:
            receipt.update(status='STOPPED',returncode=code);write(OUT/'campaign_status.json',receipt);return
        receipt['completed'].append(name)
    receipt.update(status='COMPLETE',finished_unix=time.time());write(OUT/'campaign_status.json',receipt)


if __name__=='__main__':main()
