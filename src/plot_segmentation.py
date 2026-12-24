from segmentation_statistics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'text.color':'#163448','axes.labelcolor':'#163448','xtick.color':'#163448','ytick.color':'#163448'})
a=pd.read_csv(V/'rates.csv').set_index(['model','input','metric'])
b=pd.read_csv(V/'effects.csv').set_index(['model','condition','metric'])
names=['SegFormer-B2','U-Net','DeepLabV3+']
colors=['#176987','#b14419']
fig,ax=plt.subplots(figsize=(7.4,3.45))
for j,k in enumerate(['U','M']):
    for i,name in enumerate(names):
        for t,z in enumerate(['blur0','noise0']):
            y=7-3*i-t
            r=a.loc[name,z,k]-a.loc[name,'clean',k]
            yy=y+(.13 if not j else -.13)
            ax.barh(yy,r['mean'],.24,color=colors[j],label=['Downgrade','Omission'][j] if i+t==0 else None)
            ax.errorbar(r['mean'],yy,xerr=r.iloc[:3].std(),fmt='none',capsize=2,color='#172f39',lw=1)
ax.set_yticks([7,6,4,3,1,0],[v+'   '+w for v in names for w in ['Blur','Noise']])
ax.legend(loc='upper right',frameon=False)
ax.set_xlabel('Change from clean input (percentage points)')
ax.axvline(0,color='#576575',lw=.7)
ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2)
fig.tight_layout();fig.savefig('figures/segmentation_changes.png',dpi=450)
fig,ax=plt.subplots(figsize=(7.4,3.32))
for i,name in enumerate(names):
    for j,k in enumerate(['SSIM','PSNR']):
        y=7-i*3-j
        r=b.loc[name,k+'Shift','M']
        ax.plot([r.lo,r.hi],[y,y],lw=2,color=colors[j])
        ax.plot(r['mean'],y,['o','s'][j],color=colors[j])
ax.set_yticks([7,6,4,3,1,0],[v+'   '+w for v in names for w in ['SSIM','PSNR']])
ax.set_xlabel('Regional minus global contrast (percentage points)')
ax.axvline(0,color='#576575',lw=1,ls='--')
ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2);ax.margins(y=.1)
fig.tight_layout();fig.savefig('figures/calibration_shifts.png',dpi=450)
