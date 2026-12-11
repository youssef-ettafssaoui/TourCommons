"""Process checks for LLM feasibility. Read these before inspecting outcome contrasts. TourCommons 7.0."""
import sys,json
from signals import differences
from pathlib import Path
import pandas as pd
import numpy as np
from campaign import load, validate
import network as n


def report(out):
    plan = load(out); o = plan['options']; res = []; changes = []
    for c in o['arms']:
        for r in range(1, o['reps'] + 1):
            p = out / f'{c}-{r:03}'
            validate(p, plan, c, r)
            h = pd.read_csv(p / 'hotels.csv.gz')
            a = h[h.active]
            calls = pd.read_csv(p / 'calls.csv.gz')
            msg = pd.read_csv(p / 'messages.csv.gz')
            pk = pd.read_csv(p / 'pacts.csv.gz')
            if o['model'] and (len(calls) == 0 or not (a.decision_source == 'llm').all()):
                raise ValueError('LLM provenance failure')
            row = dict(arm=c, rep=r, model=o['model'] or 'heuristic', n=len(a),
                       clipped_rate=a.clipped.mean(), quota_rate=a.capped_by_quota.mean(),
                       silence=a.public.isna().mean(), candidate_gaps=a.candidate_gaps.sum(),
                       positive_ibm=(a.ibm > 0).mean(), attempts=len(calls),
                       private_messages=int((msg.channel == 'private').sum()) if len(msg) else 0,
                       structured_tokens=int(msg.structured.sum()) if len(msg) else 0,
                       pacts_structured=int((pk.source == 'structured').sum()), pacts_nl=int((pk.source == 'nl').sum()),
                       response_diversity=a.groupby('id')[['price', 'volume']].apply(lambda x: len(x[['price', 'volume']].drop_duplicates()) / len(x)).mean())
            if o["model"] and c in n.BLUFF:
                diff = differences(a)
                changes.extend(dict(arm=c, rep=r, **x) for x in diff)
                row["signal_changes"] = len(diff)
                row["affected_decisions"] = len({(x["day"], x["id"]) for x in diff})
                row["affected_rate"] = row["affected_decisions"] / len(a) if len(a) else np.nan
            if len(calls):
                row.update(hours=calls.latency_ms.sum() / 3600000,
                           retries=(calls.attempt > 1).sum(), coerced=(calls.schema_coercion_count > 0).mean(),
                           max_context=calls.prompt_tokens.max(), missing_usage=calls.prompt_tokens.isna().sum())
                runtime=json.loads((p/'runtime.json').read_text())
                wall=runtime['seconds']/3600
                row.update(wall_hours=wall,mean_inflight=row['hours']/wall if wall>0 else np.nan)
            res.append(row)
    pd.DataFrame(changes, columns=["arm", "rep", "day", "id", "field", "requested", "applied", "source"]).to_csv(out / "signal_changes.csv", index=False)
    df = pd.DataFrame(res)
    df.to_csv(out / 'quality.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__': report(Path(sys.argv[1]))
