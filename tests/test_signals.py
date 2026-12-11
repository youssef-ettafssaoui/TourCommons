import json
import pandas as pd
from signals import differences
def test_original():
    applied=dict(displayed_price=180,displayed_volume=90,demand_signal=1,reputation_boost=0)
    h=dict(day=1,id='AGA_A5',**applied)
    h['raw']=json.dumps(dict(**applied,_original=dict(applied,demand_signal=1.5,displayed_volume=0)))
    assert [x['field'] for x in differences(pd.DataFrame([h]))]==['displayed_volume','demand_signal']
    h['raw']=json.dumps(applied)
    assert not differences(pd.DataFrame([h]))
