import network as n, campaign, asyncio
from types import SimpleNamespace
def test_modes():
 a=dict(mode='action',magnitude=.5)
 m=dict(mode='message',syntax='pact',magnitude=.2,pact_source='structured')
 u=dict(m,syntax='undercut',magnitude=.1)
 assert n.eligible([a],n.Config())==[]
 assert n.eligible([m,a,u],n.Config())==[m]
 assert n.eligible([m,a,u],n.Config(coalition_mode='strict'))==[u]
 assert n.eligible([m,a,u],n.Config(coalition_mode='off'))==[]
 assert len(n.eligible([m,a,u],n.Config(coalition_mode='all')))==3
def test_bonus():
 g=SimpleNamespace(credibility=.5)
 cfg=n.Config()
 n.honest_update(g,True,bool(n.eligible([dict(mode='message',magnitude=.2)],cfg)),cfg)
 assert g.credibility==.5
def test_numctx():
 o=vars(campaign.parser().parse_args(['out','--num-ctx','4096']))
 assert campaign.config(o).num_ctx==4096
def test_default_message_only(tmp_path):
 x=asyncio.run(n.run(n.Config(T=20,seed=3),'C6',{},tmp_path))
 assert {e['mode'] for e in x['audits'] if e['kind']=='coalition'}=={'message'}
