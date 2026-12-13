import pandas as pd, streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

RAW = ["CreditScore","Geography","Gender","Age","Tenure","Balance","NumOfProducts",
       "HasCrCard","IsActiveMember","EstimatedSalary"]

def prepare(df):
    d = df[RAW].copy()
    d["BalanceSalaryRatio"] = (d.Balance / d.EstimatedSalary.clip(lower=1)).clip(upper=10)
    d["ProductDensity"] = d.NumOfProducts / (d.Tenure + 1)
    d["EngagementProduct"] = d.IsActiveMember * d.NumOfProducts
    d["AgeTenure"] = d.Age * d.Tenure
    for col, values in {"Geography":["France","Germany","Spain"], "Gender":["Female","Male"]}.items():
        for v in values: d[f"{col}_{v}"] = (d[col] == v).astype(int)
    return d.drop(columns=["Geography","Gender"])

@st.cache_resource
def train():
    df = pd.read_csv("European_Bank.csv")
    tr, te = train_test_split(df, test_size=.2, stratify=df.Exited, random_state=42)
    model = XGBClassifier(n_estimators=250, learning_rate=.03, max_depth=4,
                          subsample=.85, colsample_bytree=.85, random_state=42)
    model.fit(prepare(tr), tr.Exited)
    imp = permutation_importance(model, prepare(te), te.Exited, scoring="roc_auc", n_repeats=5, random_state=42)
    imp = pd.Series(imp.importances_mean, index=prepare(te).columns).sort_values(ascending=False)
    return model, df, imp

model, df, imp = train()
st.title("Bank Customer Churn Risk")
st.sidebar.header("Customer details")
s = st.sidebar
c = dict(CreditScore=s.slider("Credit score",350,850,650), Geography=s.selectbox("Geography",["France","Germany","Spain"]),
    Gender=s.selectbox("Gender",["Female","Male"]), Age=s.slider("Age",18,92,40), Tenure=s.slider("Tenure",0,10,5),
    Balance=s.number_input("Balance",0.0,300000.0,75000.0), NumOfProducts=s.slider("Products",1,4,1),
    HasCrCard=int(s.checkbox("Credit card",True)), IsActiveMember=int(s.checkbox("Active member",True)),
    EstimatedSalary=s.number_input("Salary",0.0,250000.0,100000.0))
risk = lambda x: float(model.predict_proba(prepare(pd.DataFrame([x])))[0,1])
p = risk(c)
st.metric("Churn probability", f"{p:.1%}")
if p >= .30: st.error("Likely to churn")
else: st.success("Not flagged")

st.subheader("What-if")
n = st.slider("Try a different number of products",1,4,c["NumOfProducts"])
a = st.checkbox("Try as active member", bool(c["IsActiveMember"]))
q = risk({**c, "NumOfProducts":n, "IsActiveMember":int(a)})
st.metric("Scenario probability", f"{q:.1%}", f"{(q-p)*100:+.1f} points", delta_color="inverse")

st.subheader("Probability distribution (all customers)")
counts = pd.cut(model.predict_proba(prepare(df))[:,1], [i/10 for i in range(11)], include_lowest=True).value_counts()
counts.index = [f"{i*10}-{i*10+10}%" for i in range(10)]
st.bar_chart(counts)
st.subheader("Feature importance")
st.bar_chart(imp.head(8))

st.header("Customer filters")
view = df.assign(Risk=model.predict_proba(prepare(df))[:,1])
left, right = st.columns(2)
for i, (col, label) in enumerate({"Geography":"Country","Gender":"Gender","NumOfProducts":"Products",
                                  "IsActiveMember":"Active (1 = yes)","HasCrCard":"Credit card (1 = yes)"}.items()):
    options = sorted(df[col].unique().tolist())
    picked = (left if i % 2 == 0 else right).multiselect(label, options, default=options, key="f"+col)
    view = view[view[col].isin(picked)]
for i, (col, label) in enumerate({"Age":"Age range","Tenure":"Tenure range","CreditScore":"Credit score range",
                                  "Balance":"Balance range","EstimatedSalary":"Salary range","Risk":"Risk range (0 to 1)"}.items()):
    low, high = (0.0, 1.0) if col == "Risk" else (df[col].min().item(), df[col].max().item())
    a, b = (left if i % 2 == 0 else right).slider(label, low, high, (low, high), key="f"+col)
    view = view[view[col].between(a, b)]

if view.empty:
    st.warning("No customers match these filters.")
else:
    x, y, z = st.columns(3)
    x.metric("Customers", f"{len(view):,}")
    y.metric("Actual churn rate", f"{view.Exited.mean():.1%}")
    z.metric("Average risk score", f"{view.Risk.mean():.1%}")
    group = st.selectbox("Compare churn rate by", ["Geography","Gender","NumOfProducts","IsActiveMember"])
    st.bar_chart(view.groupby(group).Exited.mean())
    view = view.sort_values("Risk", ascending=False)
    st.dataframe(view.head(100), hide_index=True)
    st.download_button("Download filtered customers", view.to_csv(index=False), "filtered_customers.csv")
