import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chisquare, pearsonr, hypergeom, norm
import streamlit as st

st.set_page_config(page_title='Lottery Intelligence',page_icon='📊',layout='centered')
st.markdown("""<style>
:root {color-scheme:dark} .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:#091321;color:#eef4ff} [data-testid="stHeader"] {background:#091321!important;box-shadow:none!important} [data-testid="stToolbar"] {visibility:hidden} .block-container {padding-top:3.5rem;padding-bottom:3rem;max-width:760px} h1,h2,h3 {color:#eef4ff!important} h1 {font-size:1.7rem!important} h2 {font-size:1.3rem!important} h3 {font-size:1.1rem!important} [data-testid="stMetric"], [data-testid="stForm"] {background:#17273e;border:1px solid #304661;border-radius:18px;padding:16px} [data-testid="stMetricValue"] {color:#e9bd65} .st-key-top_menu {max-width:100%;margin-bottom:12px} .st-key-top_menu button {min-height:48px;font-size:18px!important} .st-key-top_menu [role="radiogroup"] {gap:10px} .st-key-top_menu label p {font-size:18px!important} .pickball {display:inline-flex;align-items:center;justify-content:center;width:clamp(30px,10vw,48px);height:clamp(30px,10vw,48px);border-radius:50%;background:#304661;color:white;font-weight:bold;margin:2px} .pickball.mb {background:#e9bd65;color:#091321} .stButton button,.stDownloadButton button,.stFormSubmitButton button {border-radius:12px;background:#e9bd65!important;color:#091321!important;border:0;min-height:44px} .stButton button p,.stDownloadButton button p,.stFormSubmitButton button p {color:#091321!important} [data-testid="stCaptionContainer"] {color:#a9b8cc!important} [data-testid="stExpander"] summary {color:#eef4ff} [data-testid="stPopover"] button {background:#17273e;color:#eef4ff;border:1px solid #304661} [data-testid="stPopover"] button p {color:#eef4ff} 

html, body, #root, .stApp {background:#091321!important;}
[data-testid="stHeader"] {display:none!important;}
[data-testid="stDecoration"] {display:none!important;}
[data-testid="stMainBlockContainer"], .block-container {padding-top:1rem!important; padding-bottom:2rem!important;}
.st-key-app_header {padding:10px 0 14px;border-bottom:1px solid #304661;margin-bottom:8px;}
.st-key-app_header [data-testid="stHorizontalBlock"] {flex-wrap:nowrap!important;align-items:center!important;gap:12px!important;}
.st-key-app_header [data-testid="stColumn"]:first-child {flex:0 0 48px!important;width:48px!important;min-width:48px!important;}
.st-key-app_header [data-testid="stColumn"]:last-child {flex:1 1 0!important;width:auto!important;min-width:0!important;}
.st-key-app_header [data-testid="stPopover"] button {min-height:48px!important;padding:4px!important;}
.st-key-app_header [data-testid="stPopover"] button p {font-size:24px!important;}
.app-brand {font-size:clamp(19px,5vw,27px);font-weight:750;color:#eef4ff;line-height:1.2;overflow-wrap:anywhere;}
.app-credit {font-size:12px;color:#b7c7dc;line-height:1.4;margin-top:5px;}
[data-testid="stCaptionContainer"] p,[data-testid="stMetricLabel"] p {color:#b7c7dc!important;}
[data-testid="stPopoverBody"] [role="radiogroup"] label {min-height:44px;}
[data-testid="stPopoverBody"] [role="radiogroup"] label p {font-size:18px!important;}
</style>""",unsafe_allow_html=True)
with st.container(key='app_header'):
    menu_col, title_col = st.columns([1, 5], gap='small', vertical_alignment='center')
    with menu_col:
        with st.popover('☰', use_container_width=True):
            page=st.radio('Navigation',['⌂ Home','＋ Add','◎ Predict','◷ History','▥ Analysis'],label_visibility='collapsed',key='mobile_page')
    with title_col:
        st.markdown('<div class="app-brand">Lottery Intelligence</div><div class="app-credit">V5.0 · Developed by Pragnesh Bhikadiya</div>',unsafe_allow_html=True)
with st.expander('Data import / backup'):
    source=st.file_uploader('Upload updated master CSV',type='csv')

try:
 d=pd.read_csv(source if source is not None else Path(__file__).with_name('Millionaire_for_Life_Master.csv'))
 d['Draw Date']=pd.to_datetime(d['Draw Date'],errors='raise'); d=d.sort_values('Draw Date')
 cols=['N1','N2','N3','N4','N5','Millionaire Ball']; v=d[cols].apply(pd.to_numeric).to_numpy()
 assert np.isfinite(v).all() and (v==v.astype(int)).all(), 'Noninteger values'
 a=v[:,:5].astype(int); b=v[:,5].astype(int); n=len(b)
 assert n>=30 and not d['Draw Date'].duplicated().any(), 'Need 30+ unique dates'
 assert ((a>=1)&(a<=58)).all() and ((b>=1)&(b<=5)).all(), 'Out-of-range numbers'
 assert all(len(set(r))==5 for r in a), 'Duplicate main numbers'
except Exception as e:
 st.error(str(e)); st.stop()
gaps=(d['Draw Date'].diff().dt.days.dropna()-1).clip(lower=0).sum()
if page.endswith('Analysis'): st.write(f'{n} draws | {d["Draw Date"].min().date()} to {d["Draw Date"].max().date()} | Missing calendar days: {int(gaps)}')
if gaps: st.warning('Missing dates: adjacent-row tests may not represent consecutive daily draws.')

# Daily adaptive research: deterministic models and chronological evaluation.
from datetime import timedelta, datetime
from zoneinfo import ZoneInfo
import sqlite3
import hashlib

MODELS = ['All-time hot','Recent 30','Recent 90','Recency weighted','Cold frequency','Previous draw','Uniform random','Recent 7','Recent 15','Recent 60','Recent 120','Recent 180','Gap analysis','Pair frequency','Triple frequency','Markov transition','Bayesian frequency','Exponential fast','Moving trend','Random forest','Gradient boosting','Logistic regression','Monte Carlo','Genetic search','Ensemble']

def candidate(x,y,model,target):
    seed=int.from_bytes(hashlib.sha256(str(target).encode()).digest()[:8],'big'); r=np.random.default_rng(seed)
    if model=='Uniform random': return sorted(r.choice(np.arange(1,59),5,replace=False).tolist()),int(r.integers(1,6))
    if model=='Previous draw': return sorted(x[-1].tolist()),int(y[-1])
    z=np.zeros((len(y),58)); z[np.arange(len(y))[:,None],x-1]=1
    w=np.ones(len(y)); window=int(model.split()[1]) if model.startswith('Recent ') else len(y)
    if model in ('Recency weighted','Exponential fast'): w=np.exp(-np.arange(len(y)-1,-1,-1)/(30 if model=='Recency weighted' else 10))
    f=(z[-window:]*w[-window:,None]).sum(0); g=np.bincount(y[-window:],weights=w[-window:],minlength=6)[1:]
    if model=='Cold frequency': f=-f; g=-g
    elif model=='Gap analysis': f=np.array([len(y)-1-ix[-1] if len(ix:=np.flatnonzero(z[:,j])) else len(y) for j in range(58)])
    elif model in ('Pair frequency','Triple frequency'):
        overlap=z@z[-1]; f=z.T@(overlap if model=='Pair frequency' else overlap*(overlap-1)/2)
    elif model=='Markov transition': f=z[1:].T@(z[:-1]@z[-1]); g=np.bincount(y[1:][y[:-1]==y[-1]],minlength=6)[1:]
    elif model=='Bayesian frequency': f=(z[-30:].sum(0)+20*z.mean(0))/50
    elif model=='Moving trend': f=z[-15:].mean(0)-z[-60:].mean(0)
    elif model in ('Random forest','Gradient boosting','Logistic regression'):
        from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        # pooled number-level features, strictly prior to each target
        def feat(i):
            h=z[:i]; return np.column_stack([h[-7:].mean(0),h[-30:].mean(0),h.mean(0),h[-1]])
        ix=range(max(7,len(y)-60),len(y)); X=np.concatenate([feat(i) for i in ix]); Y=z[list(ix)].ravel()
        clf={'Random forest':RandomForestClassifier(n_estimators=12,max_depth=3,random_state=42,n_jobs=1),'Gradient boosting':HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=5,random_state=42),'Logistic regression':LogisticRegression(max_iter=100)}[model]
        clf.fit(X,Y); f=clf.predict_proba(feat(len(y)))[:,1]
    elif model=='Monte Carlo':
        f=np.bincount(r.choice(58,2000,p=(f+1)/(f+1).sum()),minlength=58)
    elif model=='Genetic search':
        pop=[r.choice(58,5,replace=False) for _ in range(20)]
        for _ in range(8):
            pop=sorted(pop,key=lambda q:f[q].sum(),reverse=True)[:8]; children=[]
            for q in pop:
                v=q.copy(); v[r.integers(5)]=r.choice(np.setdiff1d(np.arange(58),v)); children.append(v)
            pop+=children
        return sorted((max(pop,key=lambda q:f[q].sum())+1).tolist()),int(np.argmax(g)+1)
    elif model=='Ensemble':
        f=np.zeros(58); g=np.zeros(5)
        for m in ['All-time hot','Recent 30','Recent 90','Recency weighted','Bayesian frequency']:
            q,t=candidate(x,y,m,target); f[np.array(q)-1]+=1; g[t-1]+=1
    return sorted((np.argsort(-f,kind='stable')[:5]+1).tolist()),int(np.argmax(g)+1)

@st.cache_data(show_spinner='Evaluating 25 models…')
def evaluate_models(x,y,dates):
    scores={m:[] for m in MODELS}; adaptive=[]
    for i in range(max(30,len(y)-90),len(y)):
        # selection uses only earlier scores; reserve final 30 draws for selector evaluation
        leader=max(MODELS,key=lambda m:np.mean(scores[m]) if scores[m] else 0)
        for m in MODELS:
            p,q=candidate(x[:i],y[:i],m,dates[i]); scores[m].append(len(set(p)&set(x[i]))+int(q==y[i]))
        if i>=len(y)-30: adaptive.append(scores[leader][-1])
    rows=[{'Model':m,'Evaluated draws':len(scores[m]),'Mean total matches':float(np.mean(scores[m])) if scores[m] else 0} for m in MODELS]
    return sorted(rows,key=lambda r:-r['Mean total matches']),adaptive

def daily_dashboard(d):
    st.header('Millionaire for Life')
    st.caption('Experimental research only. One combination, not guaranteed winning numbers. No demonstrated advantage over random selection.')
    db=Path(__file__).with_name('daily_research.sqlite3')
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE IF NOT EXISTS draws (day TEXT PRIMARY KEY,n1 INTEGER,n2 INTEGER,n3 INTEGER,n4 INTEGER,n5 INTEGER,ball INTEGER)')
        con.execute('CREATE TABLE IF NOT EXISTS picks (day TEXT PRIMARY KEY,n1 INTEGER,n2 INTEGER,n3 INTEGER,n4 INTEGER,n5 INTEGER,ball INTEGER,model TEXT,created TEXT)')
        extra=con.execute('SELECT * FROM draws ORDER BY day').fetchall()
    base=d[['Draw Date','N1','N2','N3','N4','N5','Millionaire Ball']].copy(); base['Draw Date']=base['Draw Date'].dt.strftime('%Y-%m-%d')
    merged=pd.concat([base,pd.DataFrame(extra,columns=base.columns)],ignore_index=True)
    if merged.drop_duplicates().duplicated('Draw Date').any():
        st.error('Conflicting historical and manually entered results. Resolve the CSV conflict before continuing.'); return
    merged=merged.drop_duplicates('Draw Date').sort_values('Draw Date').reset_index(drop=True)
    latest=pd.Timestamp(merged.iloc[-1,0]).date(); next_day=latest+timedelta(days=1)
    today=datetime.now(ZoneInfo('America/New_York')).date()
    st.metric('Saved draws',len(merged)); st.write('Latest result:',str(latest))
    if page.endswith('Add'):
        with st.form('daily_entry'):
            day=st.date_input('Draw date',value=min(next_day,today),max_value=today)
            nums=st.text_input('Five main numbers (1–58, separated by spaces)',placeholder='Example: 1 12 23 34 45')
            ball=st.number_input('Millionaire Ball',1,5,1,step=1)
            save=st.form_submit_button('Save winning numbers')
        if save:
            try:
                p=sorted(map(int,nums.replace(',',' ').split()))
                if len(p)!=5 or len(set(p))!=5 or min(p)<1 or max(p)>58: raise ValueError('Enter five different numbers from 1 to 58.')
                if str(day) in set(merged['Draw Date']): raise ValueError('This date already exists; duplicate results are not saved.')
                if day!=next_day: raise ValueError(f'Enter the next missing draw first: {next_day}.')
                with sqlite3.connect(db) as con: con.execute('INSERT INTO draws VALUES (?,?,?,?,?,?,?)',(str(day),*p,int(ball)))
                st.rerun()
            except ValueError as e: st.error(str(e))
    x=merged.iloc[:,1:6].to_numpy(dtype=int); y=merged.iloc[:,6].to_numpy(dtype=int)
    rows,adaptive=evaluate_models(x,y,merged['Draw Date'].tolist()); leader='Uniform random' # no validated prospective advantage yet
    show_pick=page.endswith(('Home','Predict'))
    if show_pick: st.subheader('Next experimental combination')
    with sqlite3.connect(db) as con:
        pick=con.execute('SELECT * FROM picks WHERE day=?',(str(next_day),)).fetchone()
        if pick is None and next_day>=today:
            p,q=candidate(x,y,leader,str(next_day)); con.execute('INSERT OR IGNORE INTO picks VALUES (?,?,?,?,?,?,?,?,?)',(str(next_day),*p,q,leader,datetime.now(ZoneInfo('America/New_York')).isoformat())); pick=con.execute('SELECT * FROM picks WHERE day=?',(str(next_day),)).fetchone()
    if show_pick:
        p,q=(pick[1:6],pick[6]) if pick else candidate(x,y,leader,str(next_day))
        st.write('Draw date:',str(next_day))
        st.markdown(''.join(f'<span class="pickball">{v:02d}</span>' for v in p)+f'<span class="pickball mb">{q:02d}</span>',unsafe_allow_html=True)
        st.write('Selected model:',pick[7] if pick else leader); st.caption('Research leader: '+rows[0]['Model']+' · Random fallback until prospective advantage is established.')
        st.caption('Gold ball = Millionaire Ball. Same-day timing is unverified; past dates are historical previews. No proven predictive advantage.')
        if page.endswith('Home'): st.metric('Research models',len(MODELS))
    if page.endswith('Analysis'):
        st.subheader('Model performance — last 90 walk-forward draws')
        st.dataframe(pd.DataFrame(rows),hide_index=True); st.caption('Ranking uses mean main matches plus special match, equal weight per match. Random expectation: 0.6310 total matches. Historical ranking is not evidence of future advantage.')
        if adaptive: st.write('Historical adaptive selector mean total matches:',round(float(np.mean(adaptive)),4))
    with sqlite3.connect(db) as con: history=con.execute('SELECT * FROM picks ORDER BY day DESC').fetchall()
    actual={r[0]:r[1:] for r in merged.itertuples(index=False,name=None)}; report=[]
    for r in history:
        v=actual.get(r[0]); report.append({'Date':r[0],'Combination':' '.join(map(str,r[1:6])),'MB':r[6],'Model':r[7],'Created':r[8],'Timing':'Before draw date' if datetime.fromisoformat(r[8]).date()<datetime.fromisoformat(r[0]).date() else 'Same day — pre-draw unverified','Main matches':len(set(r[1:6])&set(v[:5])) if v else None,'MB match':int(r[6]==v[5]) if v else None})
    if page.endswith('History'):
        st.subheader('Draw history'); st.dataframe(merged.sort_values('Draw Date',ascending=False),hide_index=True)
        st.subheader('Locked prediction history'); st.dataframe(pd.DataFrame(report))
        st.download_button('Export updated draw history',merged.to_csv(index=False),'updated_draws.csv')
        st.download_button('Export prediction history',pd.DataFrame(report).to_csv(index=False),'prediction_history.csv')
    return merged

merged=daily_dashboard(d)
if merged is None: st.stop()
if not page.endswith('Analysis'): st.stop()
a=merged.iloc[:,1:6].to_numpy(dtype=int); b=merged.iloc[:,6].to_numpy(dtype=int); n=len(b)
st.divider()
def features(a,b):
 n=len(b); f=np.bincount(a.ravel(),minlength=59)[1:]; g=np.bincount(b,minlength=6)[1:]; s=a.sum(axis=1)
 overlap=np.count_nonzero(a[:-1,:,None]==a[1:,None,:])
 corr=np.corrcoef(s[:-1],s[1:])[0,1]; corr=0 if not np.isfinite(corr) else corr
 return np.array([sum((f-n*5/58)**2/(n*5/58)),sum((g-n/5)**2/(n/5)),overlap,abs(corr),sum(b[:-1]==b[1:])])

names=['Main frequency statistic','Special ball frequency statistic','Adjacent main overlap','Absolute lag-1 sum correlation','Adjacent special repeats']
obs=features(a,b)
st.subheader('Observed frequencies')
st.bar_chart(pd.DataFrame({'Actual':np.bincount(a.ravel(),minlength=59)[1:],'Expected':n*5/58},index=range(1,59)),stack=False)
st.bar_chart(pd.DataFrame({'Actual':np.bincount(b,minlength=6)[1:],'Expected':n/5},index=range(1,6)),stack=False)
reps=st.selectbox('Simulations per generator',[100,500,1000,10000,50000,100000],index=2)
@st.cache_data
def simulate(n,reps):
 out={}
 for name,cls in [('PCG64',np.random.PCG64),('MT19937',np.random.MT19937),('Philox',np.random.Philox),('SFC64',np.random.SFC64),('PCG64DXSM',np.random.PCG64DXSM)]:
  rng=np.random.Generator(cls(20261211)); rows=[]
  for _ in range(reps):
   x=np.argpartition(rng.random((n,58)),4,axis=1)[:,:5]+1; y=rng.integers(1,6,n); rows.append(features(x,y))
  out[name]=np.array(rows)
 return out
st.subheader('RNG simulation and statistical comparison')
st.caption('All candidates use the same uniform selection mapping. Similarity does not identify the real generator. Fixed research seed for reproducibility.')
st.caption('Large runs may take several minutes or longer. Start with 10,000. Results are not algorithm identification.')
if st.button('Run simulation tests'):
 with st.spinner('Simulating independent datasets...'):
  sims=simulate(n,reps); rows=[]
  for name,sim in sims.items():
   for j,test in enumerate(names):
    low=(1+sum(sim[:,j]<=obs[j]))/(reps+1); high=(1+sum(sim[:,j]>=obs[j]))/(reps+1)
    p=min(1,2*min(low,high)); rows.append([name,test,obs[j],sim[:,j].mean(),p,min(1,p*len(names)*len(sims))])
  report=pd.DataFrame(rows,columns=['Generator','Test','Observed','Simulated mean','Two-sided p','Bonferroni p']); st.session_state['report']=(a.tobytes(),b.tobytes(),reps,report)
if 'report' in st.session_state:
 aa,bb,rr,report=st.session_state['report']
 if (aa,bb,rr)==(a.tobytes(),b.tobytes(),reps):
  st.dataframe(report); st.download_button('Download simulation report',report.to_csv(index=False),'simulation_report_v2.csv')
st.subheader('Special ball transition matrix')
t=np.zeros((5,5),dtype=int)
np.add.at(t,(b[:-1]-1,b[1:]-1),1)
st.caption('Rows: previous ball; columns: next ball. Descriptive counts, not independent significance tests.')
st.dataframe(pd.DataFrame(t,index=range(1,6),columns=range(1,6)))
st.subheader('Number gap analysis')
gap_rows=[]
for j in range(1,59):
 ix=np.flatnonzero((a==j).any(axis=1)); delta=np.diff(ix)
 gap_rows.append([j,len(ix),float(delta.mean()) if len(delta) else np.nan,int(delta.max()) if len(delta) else np.nan])
st.caption('Gaps measured in draw rows, excluding incomplete intervals at the ends.')
st.dataframe(pd.DataFrame(gap_rows,columns=['Number','Occurrences','Mean gap','Maximum gap']))
st.subheader('Lag 1–30 correlation')
sums=a.sum(axis=1)
lag_rows=[]
for lag in range(1,min(30,n-3)+1):
 x,y=sums[:-lag],sums[lag:]
 lag_rows.append([lag,float(np.corrcoef(x,y)[0,1]) if x.std() and y.std() else np.nan])
st.caption('Exploratory correlations of main-number sums; no significance claims.')
st.line_chart(pd.DataFrame(lag_rows,columns=['Lag','Correlation']).set_index('Lag'))
st.subheader('Walk-forward backtest')
start=max(20,int(n*.7)); counts=np.bincount(a[:start].ravel(),minlength=59); special_counts=np.bincount(b[:start],minlength=6); mh=[]; sh=[]
for i in range(start,n):
 hot=np.argsort(-counts[1:],kind='stable')[:5]+1; special=np.argmax(special_counts[1:])+1
 mh.append(np.isin(a[i],hot).sum()); sh.append(b[i]==special)
 counts[a[i]]+=1; special_counts[b[i]]+=1
st.caption('Expanding training window; each draw evaluated using earlier draws only. Exploratory retrospective test.')
st.write({'Test draws':len(mh),'Mean main matches':float(np.mean(mh)),'Random expected':25/58,'Special match rate':float(np.mean(sh)),'Expected special match rate':.2})
st.subheader('Chronological holdout backtest')
st.caption('Fixed hot-number heuristic versus uniform random baseline. First 70% training only; last 30% holdout. This is retrospective, not prospective validation.')
k=int(n*.7); hot=np.argsort(-np.bincount(a[:k].ravel(),minlength=59)[1:],kind='stable')[:5]+1; special=np.argmax(np.bincount(b[:k],minlength=6)[1:])+1
hits=np.array([len(set(hot)&set(r)) for r in a[k:]]); m=len(hits); rng=np.random.default_rng(42); null=rng.hypergeometric(5,53,5,size=(10000,m)).mean(axis=1)
st.write({'Training draws':k,'Holdout draws':m,'Mean main matches':float(hits.mean()),'Random expected':25/58,'Random baseline 95% interval':np.quantile(null,[.025,.975]).tolist(),'One-sided Monte Carlo p':float((1+sum(null>=hits.mean()))/10001),'Special match rate':float(np.mean(b[k:]==special)),'Expected special match rate':.2})
st.warning('No exact algorithm identification or demonstrated predictive advantage. Do not use these results as a reason to buy tickets.')

st.subheader('Seed research — controlled demonstration')
st.caption('Synthetic PCG64 example only. This does not recover the lottery seed or identify its algorithm.')
seed=st.number_input('Synthetic seed',0,2147483647,42)
r=np.random.default_rng(int(seed)); st.write(sorted(r.choice(np.arange(1,59),5,replace=False).tolist()),int(r.integers(1,6)))
st.caption('Time can be used as a seed in a toy system, but the real initialization, entropy and mapping are unknown. Matching outputs alone do not prove a seed match.')
