import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
q=pd.read_csv(sys.argv[1]); OUT=sys.argv[2]
S='#fcfcfb'; T1='#0b0b0b'; T2='#52514e'; B='#2a78d6'; O='#eb6834'; G='#e6e5e1'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':G,'axes.labelcolor':T2,'xtick.color':T2,'ytick.color':T2,'figure.facecolor':S,'axes.facecolor':S})
x=range(len(q)); lab=q.quarter.tolist()
fig,ax=plt.subplots(figsize=(11,5.2))
ti=lab.index('2024Q1'); ax.axvspan(ti-0.5,len(q)-0.5,color='#f0efec',zorder=0)
ax.bar(x,q.bev/1000,color=B,width=0.78,label='Battery electric (BEV)',zorder=2)
ax.bar(x,q.phev/1000,bottom=q.bev/1000,color=O,width=0.78,label='Plug-in hybrid (PHEV)',zorder=2,edgecolor=S,linewidth=1)
for qq,txt in [('2023Q1','IRA credit rules\nbegin'),('2025Q4','Federal credit\nends Sept 30, 2025')]:
    i=lab.index(qq); ax.axvline(i-0.5,color=T2,lw=1,ls='--',zorder=3)
    ax.text(i-0.7,560,txt,ha='right',va='top',color=T2,fontsize=9)
ax.set_xticks([i for i,l in enumerate(lab) if l.endswith('Q1')]); ax.set_xticklabels([l[:4] for l in lab if l.endswith('Q1')])
ax.set_ylabel('EVs registered per quarter (thousands)'); ax.set_ylim(0,580)
ax.yaxis.grid(True,color=G,lw=0.8); ax.set_axisbelow(True)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.legend(frameon=False,loc='upper left',labelcolor=T1)
ax.set_title('U.S. EV registrations by quarter, 2011–2026 Q3 (shaded = test period)',loc='left',color=T1,fontsize=13,fontweight='bold')
fig.text(0.01,0.01,'Source: Ember, Monthly EV Sales Data (Nov 24, 2026), U.S. series. Quarterly sums of monthly registrations.',color=T2,fontsize=8)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(f'{OUT}/fig1_ev_quarterly.png',dpi=200)
# drivers
fig,axs=plt.subplots(2,3,figsize=(12,6.4))
items=[('ev_share_pct','EV share, BEV + PHEV (% of new vehicles)'),('gas_price','Gasoline price ($/gallon)'),('auto_loan_rate','60-month new-auto loan rate (%)'),('consumer_sentiment','Consumer sentiment (index)'),('unemployment','Unemployment rate (%)'),('vehicle_sales_saar','Total vehicle sales (millions, SAAR)')]
for ax,(c,t) in zip(axs.flat,items):
    ax.axvspan(ti-0.5,len(q)-0.5,color='#f0efec',zorder=0)
    ax.plot(x,q[c],color=B,lw=2,zorder=2)
    ax.set_title(t,loc='left',color=T1,fontsize=10)
    ax.set_xticks([i for i,l in enumerate(lab) if l.endswith('Q1') and int(l[:4])%3==2]); ax.set_xticklabels([l[:4] for l in lab if l.endswith('Q1') and int(l[:4])%3==2])
    ax.yaxis.grid(True,color=G,lw=0.8)
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
fig.suptitle('Target and candidate drivers by quarter (shaded = test period, 2024–2026)',x=0.01,ha='left',color=T1,fontsize=13,fontweight='bold')
fig.text(0.01,0.01,'Sources: Ember (EV share); FRED series APU000074714, RIFLPBCIANM60NM, UMCSENT, UNRATE, TOTALSA.',color=T2,fontsize=8)
fig.tight_layout(rect=(0,0.03,1,0.95)); fig.savefig(f'{OUT}/fig2_drivers.png',dpi=200)
