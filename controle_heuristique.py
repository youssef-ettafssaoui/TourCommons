from pathlib import Path
import sys,json
import pandas as pd
from analyse_primaire_365 import paired,primary,survival
root=Path(sys.argv[1])
o=json.loads((root/'plan.json').read_text())['options']
if o['model'] or o['seed']!=70042 or o['days']!=365 or o['reps']!=30 or o['arms']!=['C7','C8']:
    raise ValueError('Unexpected heuristic plan')
t=pd.DataFrame([dict(seed=70042+r*100,**paired(root,r)) for r in range(1,31)])
t.to_csv('controle_30.csv',index=False)
print(t.mean(),primary(t.delta_B100),survival(t.delta_alive))
