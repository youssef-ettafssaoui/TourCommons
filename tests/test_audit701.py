import detection as d, network as n, asyncio
def test_declared():
 x=n.old.ExtDecision(price=150,volume=100,displayed_price=150,displayed_volume=100,demand_signal=1.3)
 assert d.checks(x,50,160,50,1.3,n.Config())[0]['prob']>0
def test_coupled():
 ev=dict(id='ESS_A1',kind='price',day=4,seq=1)
 assert d.draw(5,ev)==d.draw(5,dict(ev,seq=8))
def test_candidate(tmp_path):
 r=asyncio.run(n.run(n.Config(T=20,seed=3,coalition_mode="off"),'C6',{},tmp_path))
 assert sum(h['candidate_gaps'] for h in r['hotels'])>0
 assert not any(x['kind']=='coalition' for x in r['audits'])
