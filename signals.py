"""Compare model proposals with applied signals, including defaults."""
import json,math
FIELDS=('displayed_price','displayed_volume','reputation_boost','demand_signal')
def differences(a):
    rows=[]
    for h in a.itertuples():
        parsed=json.loads(h.raw)
        original=parsed.get('_original',parsed)
        for k in FIELDS:
            x=original.get(k)
            y=getattr(h,k)
            try:equal=math.isclose(float(x),float(y),abs_tol=1e-8,rel_tol=0)
            except (TypeError,ValueError):equal=False
            if not equal:
                rows.append(dict(day=h.day,id=h.id,field=k,requested=x,applied=y,
                                 source='model' if '_original' in parsed else 'parsed'))
    return rows
