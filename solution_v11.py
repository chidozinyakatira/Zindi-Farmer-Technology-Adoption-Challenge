"""
Reconstruction of v11: train on Train plus late Prior (May 2025 onwards),
with farmer and group statistics from early Prior.
Rebuilt from v16 by removing its late-Prior farmer-rate features.
"""
import pandas as pd
import numpy as np
import ast, re
import pandas.api.types as pat
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('data/Train.csv')
prior = pd.read_csv('data/Prior.csv')
test  = pd.read_csv('data/Test.csv')
for df in [train, prior, test]:
    df['training_day'] = pd.to_datetime(df['training_day'])

targets = ['adopted_within_07_days', 'adopted_within_90_days', 'adopted_within_120_days']
windows = {'adopted_within_07_days': 7, 'adopted_within_90_days': 90, 'adopted_within_120_days': 120}
print(f"Train: {train.shape}, Prior: {prior.shape}, Test: {test.shape}")

def parse_trainer(val):
    try:
        p = ast.literal_eval(str(val))
        return p[0] if isinstance(p, list) and p else str(val)
    except:
        m = re.search(r'TRA_\w+', str(val))
        return m.group(0) if m else str(val)
for df in [train, prior, test]:
    df['trainer'] = df['trainer'].apply(parse_trainer)

def parse_topics(s):
    try:
        t = ast.literal_eval(str(s))
        return [x for item in t for x in (item if isinstance(item, list) else [item])]
    except:
        return re.findall(r"'([^']+)'", str(s))

prior_max  = prior['training_day'].max()
train_end  = pd.Timestamp('2025-04-30')
test_start = pd.Timestamp('2025-05-01')
early = prior[prior['training_day'] <= train_end].copy()

late = {}
for t, w in windows.items():
    cutoff = prior_max - pd.Timedelta(days=w)
    late[t] = prior[(prior['training_day'] >= test_start) & (prior['training_day'] <= cutoff)].copy()
    print(f"Late {t}: {len(late[t])} rows, prev={late[t][t].mean():.4f}")

enc_prev = {t: early[t].mean() for t in targets}

all_frames = pd.concat([train, prior, test], ignore_index=True)
label_encs = {}
for col in ['trainer','county','subcounty','ward','group_name']:
    le = LabelEncoder(); le.fit(all_frames[col].astype(str)); label_encs[col] = le

def smoothed_enc(df, col, k):
    rows = []
    for gval, sub in df.groupby(col):
        row = {col: gval}
        for t in targets:
            n=len(sub); s=sub[t].sum(); mu=enc_prev[t]
            row[f'{col}_{t}'] = (s+k*mu)/(n+k)
            row[f'{col}_{t}_n'] = n
        rows.append(row)
    return pd.DataFrame(rows)

print("Building encodings...")
county_enc  = smoothed_enc(early, 'county',    k=30)
subco_enc   = smoothed_enc(early, 'subcounty', k=30)
trainer_enc = smoothed_enc(early, 'trainer',   k=30)
ward_enc    = smoothed_enc(early, 'ward',      k=80)

month_rates = {}
for t, w in windows.items():
    cutoff = prior_max - pd.Timedelta(days=w)
    rel = prior[prior['training_day'] <= cutoff].copy()
    rel['cal_month'] = rel['training_day'].dt.month
    mr = rel.groupby('cal_month')[t].mean()
    cnt = rel.groupby('cal_month')[t].count()
    mu = enc_prev[t]
    month_rates[t] = (mr*cnt + 200*mu)/(cnt+200)

trainer_month = {}
for t, w in windows.items():
    cutoff = prior_max - pd.Timedelta(days=w)
    rel = prior[prior['training_day'] <= cutoff].copy()
    rel['cal_month'] = rel['training_day'].dt.month
    grp = rel.groupby(['trainer','cal_month'])[t].agg(['sum','count'])
    mu = enc_prev[t]
    trainer_month[t] = (grp['sum'] + 50*mu)/(grp['count']+50)

early['topics_parsed'] = early['topics_list'].apply(parse_topics)
topic_adoption = {}
for t in targets:
    exploded = early.explode('topics_parsed')
    raw = exploded.groupby('topics_parsed')[t].agg(['sum','count'])
    mu=enc_prev[t]; k=50; n,s=raw['count'],raw['sum']
    topic_adoption[t] = ((s+k*mu)/(n+k)).to_dict()

# ─── Farmer history from early prior (for train rows) ─────────────────────────
early_farmer = {}
for t in targets:
    fh = early.groupby('farmer_name').agg(
        n=('adopted_within_07_days','count'),
        last=('training_day','max'),
    ).reset_index()
    rate = early.groupby('farmer_name')[t].mean().reset_index()
    rate.columns = ['farmer_name', f'early_rate_{t}']
    early_farmer[t] = fh.merge(rate, on='farmer_name')

def feature_engineer(df):
    df = df.copy()
    df['cal_month'] = df['training_day'].dt.month
    df['dayofweek'] = df['training_day'].dt.dayofweek
    df['quarter']   = df['training_day'].dt.quarter
    df['year']      = df['training_day'].dt.year
    df['is_female'] = (df['gender']=='Female').astype(int)
    df['is_above35']= (df['age']=='Above 35').astype(int)
    df['is_ussd']   = (df['registration']=='Ussd').astype(int)

    for t in targets:
        short = t.replace('adopted_within_','').replace('_days','')
        df[f'monthly_rate_{short}'] = df['cal_month'].map(month_rates[t]).fillna(enc_prev[t])
        tm = trainer_month[t]
        df[f'trainer_month_{short}'] = df.apply(
            lambda r: tm.get((r['trainer'],r['cal_month']),enc_prev[t]), axis=1)

    def topic_feats(s):
        topics = parse_topics(s)
        joined = ' '.join([tp.lower() for tp in topics])
        d = {'n_topics': len(topics),
             'has_dairy': int(any(k in joined for k in ['dairy','cow','milk','calf','lactating'])),
             'has_poultry': int(any(k in joined for k in ['poultry','chicken','kienyeji','layer','broiler'])),
             'has_health': int(any(k in joined for k in ['health','disease','biosecurity','vaccination'])),
             'has_zero_adopt': int(any(k in joined for k in ['sheep','goat','silage','ndume app']))}
        d['topic_diversity'] = sum([d['has_dairy'],d['has_poultry']])
        for t in targets:
            short = t.replace('adopted_within_','').replace('_days','')
            rates = [topic_adoption[t].get(tp,enc_prev[t]) for tp in topics]
            d[f'topic_max_{short}'] = max(rates) if rates else enc_prev[t]
        return pd.Series(d)
    tfeats = df['topics_list'].apply(topic_feats)
    df = pd.concat([df.reset_index(drop=True), tfeats.reset_index(drop=True)], axis=1)

    for col, le in label_encs.items():
        df[col+'_le'] = le.transform(df[col].astype(str))

    for enc_df, key in [(county_enc,'county'),(subco_enc,'subcounty'),
                        (trainer_enc,'trainer'),(ward_enc,'ward')]:
        df = df.merge(enc_df, on=key, how='left')
        for t in targets:
            df[f'{key}_{t}']   = df[f'{key}_{t}'].fillna(enc_prev[t])
            df[f'{key}_{t}_n'] = df[f'{key}_{t}_n'].fillna(0)

    # Farmer history from early prior only
    ef = early_farmer[targets[0]]
    df = df.merge(ef[['farmer_name','n','last']], on='farmer_name', how='left')
    df['farmer_has_early'] = df['n'].notna().astype(int)
    df['farmer_n_early']   = df['n'].fillna(0)
    df['days_since_last']  = (df['training_day'] - df['last']).dt.days.fillna(9999)
    for t in targets:
        ef2 = early_farmer[t][['farmer_name',f'early_rate_{t}']]
        df  = df.merge(ef2, on='farmer_name', how='left')
        df[f'early_rate_{t}'] = df[f'early_rate_{t}'].fillna(enc_prev[t])

    df['coop_x_county_07']  = df['belong_to_cooperative'] * df['county_adopted_within_07_days']
    df['coop_x_subco_07']   = df['belong_to_cooperative'] * df['subcounty_adopted_within_07_days']
    df['county_x_month_07'] = df['county_adopted_within_07_days'] * df['monthly_rate_07']
    return df

print("\nBuilding features...")
train_fe = feature_engineer(train)
test_fe  = feature_engineer(test)

exclude = set(targets + ['ID','farmer_name','training_day','gender','age','registration',
                          'group_name','county','subcounty','ward','trainer','topics_list',
                          'n','last','cal_month','year'])
FCOLS = [c for c in train_fe.columns
         if c not in exclude and pat.is_numeric_dtype(train_fe[c])]
print(f"Features: {len(FCOLS)}")

X_train = train_fe[FCOLS].fillna(-1)
X_test  = test_fe[FCOLS].reindex(columns=FCOLS, fill_value=0).fillna(-1)

models = {}
print()
for target in targets:
    y_tr = train_fe[target].values

    lp = late[target].copy()
    lp_fe = feature_engineer(lp)
    X_lp  = lp_fe[FCOLS].reindex(columns=FCOLS, fill_value=0).fillna(-1)
    y_lp  = lp_fe[target].values

    X_comb = pd.concat([X_train, pd.DataFrame(X_lp, columns=FCOLS)], ignore_index=True)
    y_comb = np.concatenate([y_tr, y_lp])

    print(f"--- {target}: train={y_tr.mean():.4f} | late={y_lp.mean():.4f} | combined={y_comb.mean():.4f}")

    base = HistGradientBoostingClassifier(
        max_iter=600, max_depth=5, learning_rate=0.03,
        min_samples_leaf=20, l2_regularization=2.0, random_state=42,
    )
    cv  = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(base, X_train, y_tr, cv=cv, method='predict_proba')[:,1]
    auc = roc_auc_score(y_tr, oof); ll = log_loss(y_tr, oof)
    print(f"  CV AUC={auc:.4f} | LL={ll:.4f} | Score={0.25*auc+0.75*(1-ll):.4f}")

    cal = CalibratedClassifierCV(base, method='sigmoid', cv=5)
    cal.fit(X_comb, y_comb)
    models[target] = (cal, FCOLS)

# Predictions + monotonicity
submission = pd.DataFrame({'ID': test['ID']})
all_preds = {}
for target in targets:
    cal, FCOLS_ = models[target]
    preds = cal.predict_proba(X_test)[:,1]
    all_preds[target] = preds
    print(f"{target}: pred mean={preds.mean():.4f}")

p07  = all_preds['adopted_within_07_days'].copy()
p90  = all_preds['adopted_within_90_days'].copy()
p120 = all_preds['adopted_within_120_days'].copy()
p90  = np.maximum(p90, p07)
p120 = np.maximum(p120, p90)

submission['Target_07_AUC']  = p07;  submission['Target_07_LogLoss']  = p07
submission['Target_90_AUC']  = p90;  submission['Target_90_LogLoss']  = p90
submission['Target_120_AUC'] = p120; submission['Target_120_LogLoss'] = p120

test2 = test.copy(); test2['cal_month'] = test2['training_day'].dt.month
m = test2.merge(submission, on='ID')
print("\nPreds by month:")
print(m.groupby('cal_month')[['Target_07_AUC','Target_90_AUC','Target_120_AUC']].mean().round(4))

submission.to_csv('submission.csv', index=False)
print(f"\nSaved: {submission.shape}")
