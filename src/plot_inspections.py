from context_statistics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.size':10,'text.color':'#17344a','axes.spines.top':False,'axes.spines.right':False})
r=pd.read_csv(Path('results/external_validation/ranking.csv')).query('scale==1')
fig,ax=plt.subplots(figsize=(7.3,3.08))
for m,c,s,l in zip(['score','max','sd','entropy'],['#00796c','#445087','#bf4815','#73547e'],['o','s','D','^'],['Mean','Maximum','Disagreement','Entropy']):
 t=r[r.method==m]
 ax.plot(t['count'],t.found,marker=s,color=c,label=l,ms=5,lw=1.6)
ax.plot(t['count'],t.random*28,'--',color='#59646a',label='Random')
ax.set_xticks(t['count']);ax.set_ylim(0,28);ax.set_yticks([0,7,14,21,28]);ax.set_xlabel('Footprints reviewed');ax.set_ylabel('Severe footprints found')
ax.grid(alpha=.22);ax.legend(ncol=3,frameon=False,fontsize=8.5,loc='upper left')
fig.tight_layout();fig.savefig('figures/inspection_prioritization.png',dpi=400)
if not (V/'examples').exists():
    raise SystemExit(0)
a=pd.read_csv(V/'SegFormer-B22026.csv',dtype={'id':str}).query("arm=='bGR' and H>=5000").copy()
a['shift']=(a.loss-a.gain)/a.H
a=a.sort_values(['shift','id'])
fig,axes=plt.subplots(2,4,figsize=(8,3.65))
for j,id in enumerate([a.id.iloc[-1],a.id.iloc[0]]):
 ar=np.load('cache/test/'+id+'.npy');h=np.isin(ar[:,:,3],[4,5])
 z=np.load(V/'examples'/(id+'.npz'))
 g=z['bGG'];r=z['bGR']
 p=lambda v:np.where((v>=4)&(v<=5),2,np.where((v>=2)&(v<=3),1,0))
 for col,v in enumerate([ar[:,:,:3],p(ar[:,:,3]),p(g),p(r)]):
    ax=axes[j,col];ax.imshow(v,cmap=ListedColormap(['#e8edf2','#dba34b','#006e72']),vmin=0,vmax=2,interpolation='nearest')
    ax.contour(h,levels=[.5],colors='#a00048',linewidths=.5)
    ax.set_xticks([]);ax.set_yticks([])
    if col==0:ax.set_ylabel(id)
    if not j:ax.set_title(['Reference RGB','Labels','Global blur','Outside changed'][col],fontsize=10)
fig.tight_layout(pad=.4);fig.savefig('cache/context_examples.png',dpi=400)
print(len(a),a.iloc[[0,-1]].to_string(index=False))
