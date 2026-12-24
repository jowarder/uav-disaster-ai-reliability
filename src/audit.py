from context_statistics import *
a=pd.read_csv(V/'context.csv').set_index(['model','arm'])
for m in names+['external','high']:
 d=a.loc[m]
 assert abs(d.loc['RR','pp']-d.loc[['GR','RG','interaction'],'pp'].sum())<1e-7
 for k in 'bn':
    assert abs(d.loc[k+'GR','pp']-d.loc[k+'GG','pp']-d.loc[k+'loss','pp']+d.loc[k+'gain','pp'])<1e-7
c=pd.read_csv(V/'control.csv')
assert len(c)==338
d=pd.read_csv(Path('results/external_validation/building.csv'))
assert len(d)==4098 and d.groupby(['id','scale']).size().eq(3).all()
assert d.building.le(d.H).all() and d.severe.le(d.building).all()
e=pd.read_csv(Path('results/external_validation/eligibility.csv'))
assert e.id.nunique()==778
a=d[d.scale==1].copy()
a['vote']=np.where(2*a.building<a.H,'miss',np.where(2*a.severe>=a.building,'severe','low'))
m=a.groupby(['id','site','label']).vote.value_counts().unstack(fill_value=0)
m['result']=m.idxmax(axis=1).where(m.max(axis=1)>1,'split')
print(m.groupby(['site','label','result']).size())
m.to_csv(Path('results/external_validation/votes.csv'))
print('All checks passed')
