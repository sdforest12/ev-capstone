import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, D, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
S='#fcfcfb'; T1='#0b0b0b'; T2='#52514e'; G='#e6e5e1'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#6250d6']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':G,'axes.labelcolor':T2,'xtick.color':T2,'ytick.color':T2,'figure.facecolor':S,'axes.facecolor':S})
def clean(ax):
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
    ax.yaxis.grid(True,color=G,lw=0.8); ax.set_axisbelow(True)
def src(fig,t): fig.text(0.01,0.01,t,color=T2,fontsize=8)

q=pd.read_csv(D); q=q[q.quarter>='2022Q1'].reset_index(drop=True)
fc=pd.read_csv(f'{R}/fixed_origin_forecasts.csv')
# F3 fixed-origin forecasts vs actual
fig,ax=plt.subplots(figsize=(11,5.4))
x=np.arange(len(q)); lab=q.quarter.tolist(); t0=lab.index('2024Q1')
ax.axvspan(t0-0.5,len(q)-0.5,color='#f0efec',zorder=0)
ax.plot(x,q.bev/1000,color=T1,lw=2.5,marker='o',ms=5,label='Actual',zorder=5)
xs=np.arange(t0,len(q))
for (m,c) in zip(['Seasonal naive','ARIMAX','XGBoost','Neural network (own)'],C[:4]):
    ax.plot(xs,fc[m]/1000,color=c,lw=2,marker='o',ms=4,label=m,zorder=4)
ax.set_xticks(x); ax.set_xticklabels(lab,rotation=45,ha='right',fontsize=8)
ax.set_ylabel('BEV registrations per quarter (thousands)'); clean(ax)
ax.legend(frameon=False,loc='upper left',ncol=5,fontsize=9)
ax.set_ylim(0,900)
ax.set_title('Models trained through 2023 could not foresee the 2024 slowdown or the 2025 shock',loc='left',color=T1,fontsize=12.5,fontweight='bold')
ax.text(t0-0.3,760,'Forecast period (drivers known, no refitting)',color=T2,fontsize=9)
src(fig,'Source: author\'s models; actual BEV registrations from Ember. Ridge, log-linear trend, drift and S-curve forecasts are in Table 4.')
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(f'{OUT}/fig3_fixed_origin.png',dpi=200); plt.close()

# F4 MAPE by model, fixed vs rolling
mf=pd.read_csv(f'{R}/metrics_fixed_origin.csv').set_index('model'); mr=pd.read_csv(f'{R}/metrics_rolling.csv').set_index('model')
order=mr.MAPE_pct_all.sort_values(ascending=False).index
fig,ax=plt.subplots(figsize=(10,5.2))
y=np.arange(len(order)); h=0.38
ax.barh(y+h/2,mf.loc[order,'MAPE_pct_all'],height=h-0.04,color=C[1],label='Fixed origin (trained once, through 2023)')
ax.barh(y-h/2,mr.loc[order,'MAPE_pct_all'],height=h-0.04,color=C[0],label='Rolling one-step (refit every quarter)')
for i,m in enumerate(order):
    ax.text(mf.loc[m,'MAPE_pct_all']+1.5,i+h/2,f"{mf.loc[m,'MAPE_pct_all']:.1f}",va='center',fontsize=8,color=T2)
    ax.text(mr.loc[m,'MAPE_pct_all']+1.5,i-h/2,f"{mr.loc[m,'MAPE_pct_all']:.1f}",va='center',fontsize=8,color=T2)
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel('Mean absolute percentage error, 2024 Q1 – 2026 Q3 (%)')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.xaxis.grid(True,color=G,lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False,loc='lower right',fontsize=9)
ax.set_title('Forecast error by model (lower is better)',loc='left',color=T1,fontsize=12.5,fontweight='bold')
src(fig,'Source: author\'s models, 11 test quarters.')
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(f'{OUT}/fig4_errors.png',dpi=200); plt.close()

# F5 effects (full-sample ARIMAX), dot + 90% CI
a=pd.read_csv(f'{R}/drivers_arimax_full_sample.csv').set_index('term')
rows=[('post_credit','Federal credit ended (2025 Q4 on)'),('credit_expiry_rush','Pre-expiry rush (2025 Q3)'),
      ('gas_price','Gasoline price, +$1/gallon'),('vehicle_sales_saar','Total vehicle market, +1M SAAR'),
      ('auto_loan_rate','Auto-loan rate, +1 point'),('unemployment','Unemployment, +1 point'),('consumer_sentiment','Consumer sentiment, +1 index point')]
fig,ax=plt.subplots(figsize=(10,4.8))
for i,(k,l) in enumerate(rows[::-1]):
    c,se,p=a.loc[k,'coef'],a.loc[k,'std_err'],a.loc[k,'p_value']
    lo,hi=100*(np.exp(c-1.645*se)-1),100*(np.exp(c+1.645*se)-1); mid=100*(np.exp(c)-1)
    col=C[0] if p<0.1 else '#9a9994'
    ax.plot([lo,hi],[i,i],color=col,lw=2); ax.plot(mid,i,'o',color=col,ms=8,markeredgecolor=S,markeredgewidth=2)
    ax.text(max(hi,mid)+2,i,f'{mid:+.1f}%  (' + ('p < 0.001' if p<0.001 else f'p = {p:.3f}') + ')',va='center',fontsize=8.5,color=T2)
ax.axvline(0,color=T2,lw=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _,l in rows[::-1]])
ax.set_xlabel('Effect on quarterly BEV registrations (%), with 90% confidence interval')
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.xaxis.grid(True,color=G,lw=0.8); ax.set_axisbelow(True); ax.set_xlim(-60,75)
ax.set_title('Policy moved EV sales far more than any economic driver',loc='left',color=T1,fontsize=12.5,fontweight='bold')
src(fig,'Source: author\'s full-sample ARIMAX (2013 Q1 – 2026 Q3), Newey-West errors. Blue = significant at 10%; gray = not significant.')
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(f'{OUT}/fig5_effects.png',dpi=200); plt.close()

# F6 scenarios
sc=pd.read_csv(f'{R}/scenarios_2027.csv')
hist=q[q.quarter>='2024Q1']
fig,ax=plt.subplots(figsize=(10,5))
labs=hist.quarter.tolist()+sc.quarter.unique().tolist(); xh=np.arange(len(hist)); xf=np.arange(len(hist)-1,len(labs))
cur=sc[sc.scenario=='Current gas ($4.25)']
ax.fill_between(xf[1:],cur.lo80/1000,cur.hi80/1000,color=C[0],alpha=0.12,lw=0)
ax.plot(xh,hist.bev/1000,color=T1,lw=2.5,marker='o',ms=5,label='Actual')
for (s_,c) in zip(['High gas ($5.00)','Current gas ($4.25)','Low gas ($3.25)'],[C[1],C[0],C[2]]):
    d=sc[sc.scenario==s_]
    ax.plot(xf,np.r_[hist.bev.iloc[-1],d.forecast]/1000,color=c,lw=2,marker='o',ms=4,label=s_)
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs,rotation=45,ha='right',fontsize=8)
ax.set_ylabel('BEV registrations per quarter (thousands)'); clean(ax); ax.set_ylim(0,600)
ax.legend(frameon=False,loc='upper left',ncol=4,fontsize=9)
ax.set_title('2027 scenarios: higher gas prices mean more EVs, but no return to 2025 peaks soon',loc='left',color=T1,fontsize=12,fontweight='bold')
src(fig,'Source: author\'s ARIMAX scenarios; other drivers held at 2026 Q3 values; no federal credit. Shaded: 80% interval, current-gas scenario.')
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(f'{OUT}/fig6_scenarios.png',dpi=200); plt.close()

# F7 SWOT diagram
fig,ax=plt.subplots(figsize=(10,7)); ax.axis('off'); ax.set_xlim(0,2); ax.set_ylim(0,2.12)
box=[('Strengths',0,1,'#dcebfb',['Free, public, regularly updated data (Ember, FRED, KBB)','Quarterly data from 2011 to 2026; clear target','Eight models compared under one fair test','Two test designs: fixed origin and rolling','Fully reproducible Python pipeline']),
     ('Weaknesses',1,1,'#fde3d8',['Only 44 training quarters for many features','Policy shocks appear once, so effects rest on few points','National totals hide state and model differences','Registrations, not sales: 5-9% below KBB since 2025 Q4','One-person project, no peer code review']),
     ('Opportunities',0,0,'#d6f2e6',['Add state-level data (e.g., California) for more variation','Add EV prices, model count and charging stations','Monthly data would triple the sample','Results useful to automakers, utilities and planners','Extend to used EVs and hybrids']),
     ('Threats',1,0,'#fdeec6',['Further policy changes (tariffs, state incentives)','Data revisions (KBB revised Q3 2025 down 0.7%)','Supply shocks and model launches not in the data','Gas price swings are hard to forecast themselves','Forecasts age quickly after structural breaks'])]
for t,x0,y0,col,items in box:
    ax.add_patch(plt.Rectangle((x0+0.02,y0+0.02),0.96,0.96,color=col,ec='none'))
    ax.text(x0+0.07,y0+0.9,t,fontsize=15,fontweight='bold',color=T1,va='top')
    for i,it in enumerate(items): ax.text(x0+0.07,y0+0.74-i*0.14,'•  '+it,fontsize=9.4,color=T1,va='top')
ax.text(0.5,2.08,'Helpful',ha='center',fontsize=11,color=T2,fontweight='bold'); ax.text(1.5,2.08,'Harmful',ha='center',fontsize=11,color=T2,fontweight='bold')
ax.text(-0.02,1.5,'Internal',rotation=90,va='center',ha='right',fontsize=11,color=T2,fontweight='bold'); ax.text(-0.02,0.5,'External',rotation=90,va='center',ha='right',fontsize=11,color=T2,fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/fig7_swot.png',dpi=200); plt.close()
print('ok')
