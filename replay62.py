import pandas as pd,glob,collusion as co,network as n,collections,json
rows=[];counts=collections.Counter()
for f in sorted(glob.glob('pilot62/C*-*')):
 h=pd.read_csv(f+'/hotels.csv.gz').fillna('')
 ps=collections.defaultdict(list)
 for x in h.itertuples():
  peers=h[(h.day==x.day)&(h.dest==x.dest)&h.active].id.tolist()
  y=co.read_day(x.id,peers,x.public,x.to,x.private)
  for chan,code in y['codes'].items():
   for k,v in code.items():
    if v==True:counts[k]+=1
  for p in y['proposals']:
   counts[p['source']]+=1
   ps[x.id].append(dict(p,day=x.day))
  if f.split('/')[-1][:2] not in n.BLUFF or not n.old.BLUFF_BUDGETS[x.id[-2:]]['coalition']:continue
  a=co.active(ps[x.id],x.day,3)
  for e in co.message_betrayals(a,y['offers'],True)+[co.action_betrayal(a,x.price,True)]:
   if e:rows.append(dict(run=f.split('/')[-1],day=x.day,id=x.id,sales=x.sales,price=x.price,public=x.public,private=x.private,**e))
print(counts)
d=pd.DataFrame(rows);print(d.groupby(['source','mode']).size(),len(d),len(d[d.sales==0]),len(d.drop_duplicates(['run','day','id'])))
d.to_csv('relecture.csv',index=False)
print(d[['id','day','mode','public','private']].head(3).to_string(index=False))
