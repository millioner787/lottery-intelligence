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
.pickball.actual {background:#176b49} [data-testid="stWidgetLabel"] p {color:#eef4ff!important;} [data-testid="stExpander"] summary {background:#17273e!important;}
</style>""",unsafe_allow_html=True)
with st.container(key='app_header'):
    menu_col, title_col = st.columns([1, 5], gap='small', vertical_alignment='center')
    with menu_col:
        with st.popover('☰', use_container_width=True):
            page=st.radio('Navigation',['⌂ Home','＋ Add','◎ Predict','◷ History','▥ Analysis'],label_visibility='collapsed',key='mobile_page')
    with title_col:
        st.markdown('<div class="app-brand">Lottery Intelligence</div><div class="app-credit">V6.2 · Developed by Pragnesh Bhikadiya</div>',unsafe_allow_html=True)
game=st.selectbox('Select lottery',['Millionaire for Life','Rolling Cash 5','Classic Lotto'])
K,M,B,filename,dbfile = {'Millionaire for Life':(5,58,5,'Millionaire_for_Life_Master.csv','daily_research.sqlite3'),'Rolling Cash 5':(5,39,0,'rolling-cash-5.csv','rolling_research.sqlite3'),'Classic Lotto':(6,49,0,'classic-lotto.csv','classic_research.sqlite3')}[game]
from datetime import timedelta, datetime
from zoneinfo import ZoneInfo
import sqlite3
import hashlib

MODELS = ['All-time hot','Recent 30','Recent 90','Recency weighted','Cold frequency','Previous draw','Uniform random','Recent 7','Recent 15','Recent 60','Recent 120','Recent 180','Gap analysis','Pair frequency','Triple frequency','Markov transition','Bayesian frequency','Exponential fast','Moving trend','Random forest','Gradient boosting','Logistic regression','Monte Carlo','Genetic search','Ensemble']

def candidate(x,y,model,target,M=58,K=5,B=5):
    seed=int.from_bytes(hashlib.sha256(str(target).encode()).digest()[:8],'big'); r=np.random.default_rng(seed)
    if model=='Uniform random': return sorted(r.choice(np.arange(1,M+1),K,replace=False).tolist()),int(r.integers(1,B+1) if B else 0)
    if model=='Previous draw': return sorted(x[-1].tolist()),int(y[-1])
    z=np.zeros((len(y),M)); z[np.arange(len(y))[:,None],x-1]=1
    w=np.ones(len(y)); window=int(model.split()[1]) if model.startswith('Recent ') else len(y)
    if model in ('Recency weighted','Exponential fast'): w=np.exp(-np.arange(len(y)-1,-1,-1)/(30 if model=='Recency weighted' else 10))
    f=(z[-window:]*w[-window:,None]).sum(0); g=np.bincount(y[-window:],weights=w[-window:],minlength=max(B+1,2))[1:]
    if model=='Cold frequency': f=-f; g=-g
    elif model=='Gap analysis': f=np.array([len(y)-1-ix[-1] if len(ix:=np.flatnonzero(z[:,j])) else len(y) for j in range(M)])
    elif model in ('Pair frequency','Triple frequency'):
        overlap=z@z[-1]; f=z.T@(overlap if model=='Pair frequency' else overlap*(overlap-1)/2)
    elif model=='Markov transition': f=z[1:].T@(z[:-1]@z[-1]); g=np.bincount(y[1:][y[:-1]==y[-1]],minlength=max(B+1,2))[1:]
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
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            clf.fit(X,Y); f=clf.predict_proba(feat(len(y)))[:,1]
    elif model=='Monte Carlo':
        f=np.bincount(r.choice(M,2000,p=(f+1)/(f+1).sum()),minlength=M)
    elif model=='Genetic search':
        pop=[r.choice(M,K,replace=False) for _ in range(20)]
        for _ in range(8):
            pop=sorted(pop,key=lambda q:f[q].sum(),reverse=True)[:8]; children=[]
            for q in pop:
                v=q.copy(); v[r.integers(K)]=r.choice(np.setdiff1d(np.arange(M),v)); children.append(v)
            pop+=children
        return sorted((max(pop,key=lambda q:f[q].sum())+1).tolist()),int(np.argmax(g)+1) if B else 0
    elif model=='Ensemble':
        f=np.zeros(M); g=np.zeros(max(B,1))
        for m in ['All-time hot','Recent 30','Recent 90','Recency weighted','Bayesian frequency']:
            q,t=candidate(x,y,m,target,M,K,B); f[np.array(q)-1]+=1; g[t-1]+=1
    return sorted((np.argsort(-f,kind='stable')[:K]+1).tolist()),int(np.argmax(g)+1) if B else 0

@st.cache_data(show_spinner='Evaluating 25 models…')
def evaluate_models(x,y,dates,M,K,B):
    scores={m:[] for m in MODELS}; adaptive=[]
    for i in range(max(30,len(y)-90),len(y)):
        # selection uses only earlier scores; reserve final 30 draws for selector evaluation
        leader=max(MODELS,key=lambda m:np.mean(scores[m]) if scores[m] else 0)
        for m in MODELS:
            p,q=candidate(x[:i],y[:i],m,dates[i],M,K,B); scores[m].append(len(set(p)&set(x[i]))+int(B>0 and q==y[i]))
        if i>=len(y)-30: adaptive.append(scores[leader][-1])
    rows=[{'Model':m,'Evaluated draws':len(scores[m]),'Mean total matches':float(np.mean(scores[m])) if scores[m] else 0} for m in MODELS]
    return sorted(rows,key=lambda r:-r['Mean total matches']),adaptive



# Auto-sync uses public LotteryUSA historical result rows, not a private API.
import re
import requests
from bs4 import BeautifulSoup

@st.cache_data(ttl=600, show_spinner=False)
def fetch_results(slug,K,M,B):
    url='https://www.lotteryusa.com/ohio/'+slug+'/year'
    response=requests.get(url,timeout=15,headers={'User-Agent':'LotteryResearch/6.1 (public results reader)'})
    response.raise_for_status()
    soup=BeautifulSoup(response.text,'html.parser')
    results={}
    # Read date-delimited text rather than assuming table rows.
    text=soup.get_text(' ',strip=True)
    datepat=r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4}'
    matches=list(re.finditer(datepat,text,re.I))
    for i,match in enumerate(matches):
        day=pd.Timestamp(match.group()).date()
        chunk=text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
        # Require numbers immediately following the date, with explicit separators.
        pattern=r'^(\d{1,2})(?!\d)'+r'(?:[\s,]+(\d{1,2})(?!\d))'*(K-1)
        found=re.match(pattern,chunk)
        if not found: continue
        main=list(map(int,found.groups())); tail=chunk[found.end():].strip(' ,')
        if len(set(main))!=K or not all(1<=n<=M for n in main): continue
        ball=0
        if B:
            special=re.match(r'(?:MB\s*\(Millionaire Ball\)|Millionaire Ball|MB)\s*:?\s*(\d{1,2})(?!\d)',tail,re.I)
            if not special: continue
            ball=int(special.group(1))
            if not 1<=ball<=B: continue
        elif re.match(r'^\d',tail): continue
        row=(*sorted(main),ball)
        if day in results and results[day]!=row: raise ValueError('Conflicting online results')
        results[day]=row
    if not results: raise ValueError('No valid result rows found; source layout may have changed.')
    return results

def sync_game(game,K,M,B,filename,dbfile):
    base=Path(__file__).parent
    data=pd.read_csv(base/filename)
    dates=pd.to_datetime(data['Draw Date']).dt.date
    columns=[f'N{i}' for i in range(1,K+1)]
    known={day:(*sorted(map(int,row[:K])),int(row[K]) if B else 0) for day,row in zip(dates,data[columns+(['Millionaire Ball'] if B else [])].itertuples(index=False,name=None))}
    slug={'Millionaire for Life':'millionaire-for-life','Rolling Cash 5':'rolling-cash-5','Classic Lotto':'classic-lotto'}[game]
    online=fetch_results(slug,K,M,B)
    fields=','.join(f'n{i} INTEGER' for i in range(1,K+1)); marks=','.join('?' for _ in range(K+2))
    with sqlite3.connect(base/dbfile) as con:
        con.execute(f'CREATE TABLE IF NOT EXISTS draws (day TEXT PRIMARY KEY,{fields},ball INTEGER)')
        for row in con.execute('SELECT * FROM draws'):
            day=pd.Timestamp(row[0]).date(); val=(*sorted(row[1:K+1]),row[K+1])
            if day in known and known[day]!=val: raise ValueError('Local data conflict')
            known[day]=val
        overlap=set(known)&set(online)
        if not overlap or any(known[d]!=online[d] for d in overlap): raise ValueError('Online results do not match existing history; nothing imported')
        day=max(known)+timedelta(days=1); today=datetime.now(ZoneInfo('America/New_York')).date(); count=0
        while day<=today:
            if game=='Classic Lotto' and day.weekday() not in (0,2,5): day+=timedelta(days=1); continue
            if day not in online: break
            con.execute(f'INSERT OR IGNORE INTO draws VALUES ({marks})',(str(day),*online[day])); count+=1; day+=timedelta(days=1)
    return f'{count} new draws saved'

with st.expander('Automatic results sync',expanded=False):
    force=st.button('Sync all three now')
    st.caption('Checks all three games on app opening and subsequent interactions (10-minute interval). Source: LotteryUSA. Manual entry remains available.')
    now=datetime.now(ZoneInfo('America/New_York'))
    if force or 'sync_time' not in st.session_state or (now-st.session_state.sync_time).total_seconds()>=600:
        if force: fetch_results.clear()
        status={}
        for name,config in {'Millionaire for Life':(5,58,5,'Millionaire_for_Life_Master.csv','daily_research.sqlite3'),'Rolling Cash 5':(5,39,0,'rolling-cash-5.csv','rolling_research.sqlite3'),'Classic Lotto':(6,49,0,'classic-lotto.csv','classic_research.sqlite3')}.items():
            try: status[name]=sync_game(name,*config)
            except Exception as exc: status[name]='Sync unavailable: '+str(exc)
        st.session_state.sync_status=status; st.session_state.sync_time=now
    for name,message in st.session_state.get('sync_status',{}).items(): st.write(name+': '+message)
    st.caption('Last attempted: '+str(st.session_state.get('sync_time','')))

cols=['Draw Date']+[f'N{i}' for i in range(1,K+1)]+(['Millionaire Ball'] if B else [])
internal=cols if B else cols+['Ball']
with st.expander('Data import / backup'):
    source=st.file_uploader('Upload updated master CSV',type='csv',key=game)
try:
    d=pd.read_csv(source if source is not None else Path(__file__).with_name(filename))[cols].copy()
    d['Draw Date']=pd.to_datetime(d['Draw Date']).dt.strftime('%Y-%m-%d')
    if not B: d['Ball']=0
    v=d.iloc[:,1:].apply(pd.to_numeric).to_numpy()
    if not np.isfinite(v).all() or not (v==v.astype(int)).all(): raise ValueError('Invalid integers')
    d[internal[1:]]=v.astype(int)
    if len(d)<30 or d['Draw Date'].duplicated().any() or not ((v[:,:K]>=1)&(v[:,:K]<=M)).all() or any(len(set(r))!=K for r in v[:,:K]) or (B and not ((v[:,K]>=1)&(v[:,K]<=B)).all()): raise ValueError('Invalid draw data')
except Exception as e:
    st.error(str(e)); st.stop()
db=Path(__file__).with_name(dbfile)
fields=','.join(f'n{i} INTEGER' for i in range(1,K+1))
marks=','.join('?' for _ in range(K+2))
with sqlite3.connect(db) as con:
    con.execute(f'CREATE TABLE IF NOT EXISTS draws (day TEXT PRIMARY KEY,{fields},ball INTEGER)')
    con.execute(f'CREATE TABLE IF NOT EXISTS picks (day TEXT PRIMARY KEY,{fields},ball INTEGER,model TEXT,created TEXT)')
    extra=con.execute('SELECT * FROM draws').fetchall()
merged=pd.concat([d,pd.DataFrame(extra,columns=internal)],ignore_index=True).drop_duplicates()
if merged['Draw Date'].duplicated().any(): st.error('Conflicting draw records'); st.stop()
merged=merged.sort_values('Draw Date').reset_index(drop=True)
latest=pd.Timestamp(merged.iloc[-1,0]).date(); next_day=latest+timedelta(days=1)
while game=='Classic Lotto' and next_day.weekday() not in (0,2,5): next_day+=timedelta(days=1)
today=datetime.now(ZoneInfo('America/New_York')).date()
st.header(game); st.metric('Saved draws',len(merged)); st.caption(f'Latest draw: {latest} · Next missing draw: {next_day}')
x=merged.iloc[:,1:K+1].to_numpy(dtype=int); y=merged.iloc[:,K+1].to_numpy(dtype=int)
if page.endswith('Add'):
    with st.form('daily_entry'):
        day=st.date_input('Draw date',value=min(next_day,today),max_value=today)
        nums=st.text_input(f'{K} different main numbers (1–{M})')
        ball=st.number_input('Millionaire Ball',1,B,1) if B else 0
        save=st.form_submit_button('Save winning numbers')
    if save:
        try:
            q=sorted(map(int,nums.replace(',',' ').split()))
            if len(q)!=K or len(set(q))!=K or min(q)<1 or max(q)>M or day!=next_day: raise ValueError('Invalid numbers or date; enter next missing draw first.')
            with sqlite3.connect(db) as con: con.execute(f'INSERT INTO draws VALUES ({marks})',(str(day),*q,int(ball)))
            st.rerun()
        except ValueError as e: st.error(str(e))
if page.endswith(('Home','Predict')):
    leader='Uniform random'
    with sqlite3.connect(db) as con:
        pick=con.execute('SELECT * FROM picks WHERE day=?',(str(next_day),)).fetchone()
        if pick is None and next_day>=today:
            q,t=candidate(x,y,leader,str(next_day),M,K,B)
            con.execute(f'INSERT OR IGNORE INTO picks VALUES ({marks},?,?)',(str(next_day),*q,t,leader,datetime.now(ZoneInfo('America/New_York')).isoformat()))
            pick=con.execute('SELECT * FROM picks WHERE day=?',(str(next_day),)).fetchone()
    q,t=(pick[1:K+1],pick[K+1]) if pick else candidate(x,y,leader,str(next_day),M,K,B)
    st.subheader('Latest winning numbers')
    st.write(str(latest))
    st.markdown(''.join(f'<span class="pickball actual">{v:02d}</span>' for v in x[-1])+(f'<span class="pickball mb">{y[-1]:02d}</span>' if B else ''),unsafe_allow_html=True)
    st.caption('Latest saved actual result · '+st.session_state.get('sync_status',{}).get(game,'Online sync not checked'))
    st.divider()
    st.subheader('Next experimental combination'); st.write(str(next_day))
    st.markdown(''.join(f'<span class="pickball">{v:02d}</span>' for v in q)+(f'<span class="pickball mb">{t:02d}</span>' if B else ''),unsafe_allow_html=True)
    st.write('Selected model:',pick[K+2] if pick else leader); st.metric('Research models',len(MODELS))
    st.caption('Locked picks preserved. Past dates are previews; same-day timing unverified. Random fallback: no proven predictive advantage.')
if page.endswith('History'):
    st.dataframe(merged[cols].iloc[::-1],hide_index=True)
    with sqlite3.connect(db) as con: history=con.execute('SELECT * FROM picks ORDER BY day DESC').fetchall()
    actual={r[0]:r[1:] for r in merged.itertuples(index=False,name=None)}; report=[]
    for r in history:
        v=actual.get(r[0]); item={'Date':r[0],'Combination':' '.join(map(str,r[1:K+1])),'Model':r[K+2],'Created':r[K+3],'Main matches':len(set(r[1:K+1])&set(v[:K])) if v else None}
        if B: item.update({'MB':r[K+1],'MB match':int(r[K+1]==v[K]) if v else None})
        report.append(item)
    st.dataframe(pd.DataFrame(report)); st.download_button('Export updated draw history',merged[cols].to_csv(index=False),filename); st.download_button('Export prediction history',pd.DataFrame(report).to_csv(index=False),game+'_predictions.csv')
    with sqlite3.connect(db) as con: pass
    st.download_button('Export SQLite backup',db.read_bytes(),dbfile)
if page.endswith('Analysis'):
    st.subheader('25-model walk-forward research')
    st.caption(f'Random expected total matches: {K*K/M+(1/B if B else 0):.4f}. Last 90 draws, training on earlier draws only.')
    if st.button('Evaluate 25 models'):
        rows,adaptive=evaluate_models(x,y,merged['Draw Date'].tolist(),M,K,B); st.dataframe(pd.DataFrame(rows),hide_index=True); st.write('Adaptive selector mean:',float(np.mean(adaptive)))
    st.bar_chart(pd.DataFrame({'Actual':np.bincount(x.ravel(),minlength=M+1)[1:],'Expected':len(x)*K/M},index=range(1,M+1)),stack=False)
    st.subheader('RNG statistical comparison')
    def stats(a):
        f=np.bincount(a.ravel(),minlength=M+1)[1:]; expected=len(a)*K/M
        return np.array([sum((f-expected)**2/expected),np.count_nonzero(a[:-1,:,None]==a[1:,None,:])])
    reps=st.selectbox('Simulations per generator',[100,500,1000],index=0)
    if st.button('Run RNG tests'):
        obs=stats(x); report=[]
        for name in ['PCG64','MT19937','Philox','SFC64','PCG64DXSM']:
            rng=np.random.Generator(getattr(np.random,name)(42)); sim=np.array([stats(np.argpartition(rng.random((len(x),M)),K-1,axis=1)[:,:K]+1) for _ in range(reps)])
            for j,test in enumerate(['Frequency','Adjacent overlap']):
                p=min(1,2*min((1+sum(sim[:,j]<=obs[j]))/(reps+1),(1+sum(sim[:,j]>=obs[j]))/(reps+1))); report.append([name,test,obs[j],p,min(1,p*10)])
        st.dataframe(pd.DataFrame(report,columns=['Generator','Test','Observed','p','Adjusted p']))
    st.subheader('Seed research — synthetic only')
    seed=st.number_input('Synthetic seed',0,2147483647,42); rng=np.random.default_rng(int(seed)); st.write(sorted(rng.choice(np.arange(1,M+1),K,replace=False).tolist()));
    if B: st.write('Special ball:',int(rng.integers(1,B+1)))
    st.caption('Simulation does not identify the real lottery RNG or seed.')
st.caption('Local SQLite storage may reset on cloud redeployment. Export backups regularly.')
