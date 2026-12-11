"""Matched Ollama wall-clock comparison. Never mixes runs with different contexts."""
import argparse,json,subprocess,sys,urllib.request
from pathlib import Path
import pandas as pd
from campaign import load,validate

def warmup(a):
    payload={'model':a.model,'stream':False,'messages':[{'role':'system','content':'Reply briefly.'},{'role':'user','content':'Reply OK.'}],
             'options':{'num_ctx':a.num_ctx,'num_predict':8,'temperature':0},'keep_alive':'30m'}
    req=urllib.request.Request(a.url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=240) as f:
        reply=json.load(f)
    if not reply.get('message') or reply.get('error'):raise RuntimeError(reply.get('error','Warmup failed'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--model',default='qwen2.5:7b')
    p.add_argument('--url',default='http://localhost:11434/api/chat')
    p.add_argument('--levels',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--days',type=int,default=2)
    p.add_argument('--num-ctx',type=int,default=4096)
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--coalition-mode',choices=['messages','strict','off','all'],default='messages')
    a=p.parse_args()
    if a.levels[0]!=1 or min(a.levels)<1 or len(set(a.levels))!=len(a.levels) or min(a.days,a.rounds)<1 or a.num_ctx<2048:p.error('Invalid design')
    a.out.mkdir(parents=True,exist_ok=True)
    spec=json.dumps(dict(vars(a),out=str(a.out)),sort_keys=True,indent=2)
    lock=a.out/'comparison_plan.json'
    if lock.exists() and lock.read_text()!=spec:raise ValueError('Use a new output folder')
    lock.write_text(spec)
    results=[];digest=None
    for r in range(a.rounds):
        order=a.levels[r%len(a.levels):]+a.levels[:r%len(a.levels)]
        tables={};batch=[]
        for k in order:
            out=a.out/f'r{r+1}_c{k}'
            d=out/'C8-001'
            if not d.exists():warmup(a)
            subprocess.run([sys.executable,'campaign.py',str(out),'--model',a.model,'--url',a.url,
                '--arms','C8','--days',str(a.days),'--seed','8042','--workers','1',
                '--concurrency',str(k),'--num-ctx',str(a.num_ctx),'--coalition-mode',a.coalition_mode],check=True)
            subprocess.run([sys.executable,'quality.py',str(out)],check=True)
            plan=load(out);validate(d,plan,'C8',1)
            digest=digest or plan['model']['digest']
            if digest!=plan['model']['digest']:raise ValueError('Model digest changed')
            q=pd.read_csv(out/'quality.csv').iloc[0]
            c=pd.read_csv(d/'calls.csv.gz')
            fields=['price','volume','displayed_price','displayed_volume','reputation_boost','demand_signal']
            tables[k]=pd.read_csv(d/'hotels.csv.gz').set_index(['day','id'])[fields].sort_index()
            seconds=json.loads((d/'runtime.json').read_text())['seconds']
            peak=int(c.prompt_tokens.max())
            batch.append(dict(round=r+1,concurrency=k,num_ctx=a.num_ctx,seconds=seconds,
                attempts=len(c),retries=q.retries,affected_rate=q.affected_rate,
                output_tokens=c.completion_tokens.sum(),max_prompt=peak,mean_inflight=q.mean_inflight,
                context_warning=bool(peak+800>=a.num_ctx or q.missing_usage or c.context_saturated.sum())))
        base=next(x['seconds'] for x in batch if x['concurrency']==1)
        for row in batch:
            row['ratio_serial_over_elapsed']=base/row['seconds']
            row['decision_difference']=(tables[row['concurrency']]!=tables[1]).any(axis=1).mean()
        results.extend(batch)
        df=pd.DataFrame(results)
        df.to_csv(a.out/'comparison.csv',index=False)
        print(df.to_string(index=False))
        if df.context_warning.any():raise RuntimeError('Insufficient context margin or missing telemetry. Inspect comparison.csv.')
    df.groupby('concurrency').median(numeric_only=True).to_csv(a.out/'medians.csv')
if __name__=='__main__':main()
