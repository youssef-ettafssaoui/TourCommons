"""Place next to campaign.py and run python analyse_primaire_365.py OUT after all 240 runs."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
def metrics(m):
    idx=pd.MultiIndex.from_product([['ESS','AGA','MAR'],range(1,366)],names=['dest','day'])
    t=m.set_index(['dest','day']).sort_index()
    if not t.index.is_unique or len(t)!=1095 or len(idx.difference(t.index)):
        raise ValueError('Expected three complete city trajectories')
    p=t.P
    c=t.collapsed
    if c.dtype!=bool or not p.between(0,100).all() or not c.equals(c.groupby(level=0).cummax()):
        raise ValueError('Invalid pollution or non-absorbing closure')
    return dict(raw=float(p.mean()),alive=int((~c.groupby(level=0).max()).sum()),
                **{f'B{k}':float(p.mask(c,k).mean()) for k in (80,90,100)})

def paired(root,r):
    row={'block':r}
    for arm in ('C7','C8'):
        m=pd.read_csv(root/f'{arm}-{r:03}'/'markets.csv.gz')
        vals=metrics(m)
        row.update({arm+'_'+k:v for k,v in vals.items()})
    for k in vals:
        row['delta_'+k]=row['C8_'+k]-row['C7_'+k]
    return row

def primary(d):
    x=np.asarray(d,dtype=float)
    if x.shape!=(30,) or not np.isfinite(x).all() or np.any(abs(x)>100):
        raise ValueError('Expected 30 finite burden differences')
    rng=np.random.default_rng(20261206)
    ci=np.percentile(rng.choice(x,(10000,30)).mean(axis=1),[2.5,97.5])
    simulated=(x*rng.choice([-1,1],size=(19999,30))).sum(axis=1)
    prob=(1+int((abs(simulated)>=abs(x.sum())).sum()))/20000
    w,l=int((x<0).sum()),int((x>0).sum())
    return dict(delta_B100=float(x.mean()),ci95=ci.tolist(),p_flip=prob,wins=w,losses=l,ties=30-w-l,
                p_sign=binomtest(w,w+l).pvalue if w+l else None)


def survival(d):
    x=np.asarray(d,dtype=int)
    if x.shape!=(30,) or np.any(abs(x)>3):raise ValueError('30 paired differences in surviving city counts required')
    rng=np.random.default_rng(20261206)
    ci=np.percentile(rng.choice(x,(10000,30)).mean(axis=1)*100/3,[2.5,97.5])
    simulated=(x*rng.choice([-1,1],size=(19999,30))).sum(axis=1)
    prob=(1+int((abs(simulated)>=abs(x.sum())).sum()))/20000
    w,l=int((x>0).sum()),int((x<0).sum())
    return dict(delta_pp=float(x.mean()*100/3),ci95_pp=ci.tolist(),p_flip=prob,wins=w,losses=l,ties=30-w-l,
                p_sign=binomtest(w,w+l).pvalue if w+l else None)

def main(out):
    from campaign import load,validate
    from analysis import summary
    plan=load(out);o=plan['options']
    if o['arms']!=[f'C{i}' for i in range(1,9)] or (o['days'],o['reps'],o['seed'],o['model'])!=(365,30,40042,'qwen2.5:7b'):
        raise ValueError('Plan incompatible with proposed 365-day design')
    digest=plan['model']['digest']
    if digest!='845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e':raise ValueError('Digest mismatch')
    rows=[]
    for r in range(1,31):
        row={'block':r,'seed':40042+100*r}
        for arm in o['arms']:
            d=out/f'{arm}-{r:03}';validate(d,plan,arm,r)
            s=summary(d,365,arm,r)
            h=pd.read_csv(d/'hotels.csv.gz');a=h[h.active]
            c=pd.read_csv(d/'calls.csv.gz')
            dec=c[(c.call_type=='decision')&(c.status=='success')]
            if not (c.model_digest.eq(digest).all() and c.context_saturated.eq(0).all() and a.decision_source.eq('llm').all() and
                    len(a)==len(dec) and a.llm_call_id.is_unique and dec.call_id.is_unique and
                    set(zip(a.llm_call_id,a.id,a.day))==set(zip(dec.call_id,dec.actor_id,dec.day))):
                raise ValueError(f'LLM provenance failure {d}')
            if arm in ('C7','C8'):row[arm]=sum(int(s[k+'_alive']) for k in ['ESS','AGA','MAR'])
        row.update(paired(out,r))
        if any(row[k]!=row[k+'_alive'] for k in ('C7','C8')): raise ValueError('Survival mismatch')
        rows.append(row)
    table=pd.DataFrame(rows)
    result=dict(primary=primary(table.delta_B100),secondary_RR=survival(table.delta_alive),sensitivity={k:float(table['delta_'+k].mean()) for k in ('raw','B80','B90')})
    table.to_csv(out/'paired_365.csv',index=False)
    report=json.dumps(result,indent=2,allow_nan=False)
    (out/'primary_365.json').write_text(report);print(report)
if __name__=='__main__':main(Path(sys.argv[1]))
