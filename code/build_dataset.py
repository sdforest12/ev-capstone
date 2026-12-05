import sys, pandas as pd, numpy as np
R=sys.argv[1]; OUT=sys.argv[2]
d=pd.read_csv(f'{R}/monthly_ev_sales.csv')
u=d[d.Area=='United States']
m=u.pivot_table(index='Date',columns='Drivetrain',values='Registrations',aggfunc='sum')
m=m.rename(columns={'Battery electric':'bev','Plug-in hybrid':'phev','Electric vehicle (BEV+PHEV)':'ev','Hybrid':'hybrid','Combustion (unspecified)':'ice','All drivetrains':'all_vehicles'})
m.index=pd.to_datetime(m.index)
def fred(name,col):
    f=pd.read_csv(f'{R}/{name}.csv',parse_dates=['observation_date']).set_index('observation_date')[name]
    return pd.to_numeric(f,errors='coerce').rename(col)
gas=fred('APU000074714','gas_price'); loan=fred('RIFLPBCIANM60NM','auto_loan_rate')
sent=fred('UMCSENT','consumer_sentiment'); un=fred('UNRATE','unemployment'); tot=fred('TOTALSA','vehicle_sales_saar')
mon=m.join([gas,loan,sent,un,tot],how='left')
mon=mon[(mon.index>='2011-01-01')&(mon.index<='2026-09-01')]
mon['ev_share_pct']=100*mon.ev/mon.all_vehicles
mon.index.name='month'
mon.round(4).to_csv(f'{OUT}/ev_monthly_2011_2026.csv')
# quarterly
q=pd.DataFrame({
 'bev':mon.bev.resample('QS').sum(),'phev':mon.phev.resample('QS').sum(),'ev':mon.ev.resample('QS').sum(),
 'hybrid':mon.hybrid.resample('QS').sum(),'all_vehicles':mon.all_vehicles.resample('QS').sum(),
 'gas_price':mon.gas_price.resample('QS').mean(),'auto_loan_rate':mon.auto_loan_rate.resample('QS').mean(),
 'consumer_sentiment':mon.consumer_sentiment.resample('QS').mean(),'unemployment':mon.unemployment.resample('QS').mean(),
 'vehicle_sales_saar':mon.vehicle_sales_saar.resample('QS').mean()})
q['ev_share_pct']=100*q.ev/q.all_vehicles
q['quarter']=q.index.to_period('Q').astype(str)
idx=q.index
q['ira_period']=((idx>='2023-01-01')&(idx<='2025-07-01')).astype(int)
q['point_of_sale_credit']=((idx>='2024-01-01')&(idx<='2025-07-01')).astype(int)
q['credit_expiry_rush']=(idx=='2025-07-01').astype(int)
q['post_credit']=(idx>='2025-10-01').astype(int)
q['covid_shock']=(idx=='2020-04-01').astype(int)
q['split']=np.where(idx<='2023-10-01','train','test')
cols=['quarter','split','ev','bev','phev','ev_share_pct','all_vehicles','hybrid','gas_price','auto_loan_rate','consumer_sentiment','unemployment','vehicle_sales_saar','ira_period','point_of_sale_credit','credit_expiry_rush','post_credit','covid_shock']
q=q[cols]
for c in ['gas_price','auto_loan_rate','consumer_sentiment','unemployment','vehicle_sales_saar','ev_share_pct']: q[c]=q[c].round(3)
q.to_csv(f'{OUT}/ev_quarterly_2011_2026.csv',index=False)
print(q.shape); print(q.isna().sum()[q.isna().sum()>0]); print(q.head(3).to_string()); print(q.tail(8).to_string())
print(q.split.value_counts())
