import asyncio,json,sys
import pytest
import campaign,network as n
from unittest.mock import patch

def test_failure_then_resume(tmp_path,monkeypatch):
    info=dict(available=True,model='mock',digest='test')
    monkeypatch.setattr(n.old,'probe_ollama',lambda c:info)
    monkeypatch.setattr(sys,'argv',['campaign.py',str(tmp_path),'--model','mock','--arms','C2','C4','C8','--days','2'])
    attempts=[]
    def fake(req,**kw):
        body=json.loads(req.data)
        schema=body['format']
        prompt=body['messages'][0]['content']
        if isinstance(schema,dict):
            assert 'message' in schema['required']
            out=dict.fromkeys(schema['required'],'')
            if 'AGA_A5' in prompt and len(attempts)<3:
                assert schema['required']==['message']
                attempts.append(1)
                out={'volume':100}
        else:
            out=dict(price=110,volume=100,displayed_price=110,displayed_volume=100,reputation_boost=0,demand_signal=1)
        class Response:
            def read(self):return json.dumps(dict(message=dict(content=json.dumps(out)),prompt_eval_count=140,eval_count=8)).encode()
        return Response()
    with patch('urllib.request.urlopen',fake):
        with pytest.raises(RuntimeError,match='AGA_A5'):campaign.main()
        file=tmp_path/'C8-001.partial'/'failed_attempts.jsonl'
        entries=[json.loads(x) for x in file.read_text().splitlines()]
        assert [x['attempt'] for x in entries]==[1,2,3]
        assert all(x['actor_id']=='AGA_A5' and x['day']==1 for x in entries)
        marker=tmp_path/'C2-001'/'complete.json'
        before=marker.stat().st_mtime_ns
        campaign.main()
        assert marker.stat().st_mtime_ns==before
        assert (tmp_path/'C8-001'/'complete.json').exists()
        assert list(tmp_path.glob('C8-001-failed-*.jsonl'))

def test_schema():
    c=n.Client(n.old.SimConfig(),None,{})
    c.validate_output('negotiation',{'message':''})
    with pytest.raises(n.old.LLMSchemaError):c.validate_output('negotiation',{'message':None})
    c.private_allowed=True
    c.validate_output('negotiation',dict(message='hi',private_to='',private_message=''))
    assert c.output_format('steward')['required']==['message']
