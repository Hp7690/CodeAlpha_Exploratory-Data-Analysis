import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Titanic EDA — Harsh Pandey", page_icon="🚢", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("titanic.csv")
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    return df.drop(columns=["Cabin"])

df = load_data()
st.title("🚢 Titanic — Exploratory Data Analysis")
st.caption("CodeAlpha Internship — Task 2 | Author: Harsh Pandey")
st.divider()

st.sidebar.header("🔍 Filters")
gender = st.sidebar.multiselect("Gender", ["male","female"], default=["male","female"])
pclass = st.sidebar.multiselect("Class", [1,2,3], default=[1,2,3], format_func=lambda x: f"Class {x}")
age_range = st.sidebar.slider("Age Range", int(df.Age.min()), int(df.Age.max()), (int(df.Age.min()), int(df.Age.max())))

f = df[df.Sex.isin(gender) & df.Pclass.isin(pclass) & df.Age.between(*age_range)]

c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("👥 Passengers", len(f))
c2.metric("✅ Survived", f.Survived.sum())
c3.metric("❌ Died", (f.Survived==0).sum())
c4.metric("📊 Survival Rate", f"{f.Survived.mean()*100:.1f}%")
c5.metric("🎂 Avg Age", f"{f.Age.mean():.1f} yrs")
st.divider()

col1,col2,col3 = st.columns(3)
with col1:
    st.subheader("Survival by Gender")
    fig,ax = plt.subplots(figsize=(5,4))
    sns.countplot(x="Sex", hue="Survived", data=f, palette={0:"#e74c3c",1:"#2ecc71"}, ax=ax)
    ax.legend(["Died","Survived"]); ax.set_xlabel("")
    st.pyplot(fig)
with col2:
    st.subheader("Survival by Class")
    fig2,ax2 = plt.subplots(figsize=(5,4))
    sns.countplot(x="Pclass", hue="Survived", data=f, palette={0:"#e74c3c",1:"#2ecc71"}, ax=ax2)
    ax2.legend(["Died","Survived"]); ax2.set_xlabel("1=First  2=Second  3=Third")
    st.pyplot(fig2)
with col3:
    st.subheader("Age Distribution")
    fig3,ax3 = plt.subplots(figsize=(5,4))
    ax3.hist(f[f.Survived==0].Age, bins=25, alpha=0.6, color="#e74c3c", label="Died")
    ax3.hist(f[f.Survived==1].Age, bins=25, alpha=0.6, color="#2ecc71", label="Survived")
    ax3.legend(); ax3.set_xlabel("Age")
    st.pyplot(fig3)

st.divider()
col4,col5,col6 = st.columns(3)
with col4:
    st.subheader("Fare vs Survival")
    fig4,ax4 = plt.subplots(figsize=(5,4))
    sns.boxplot(x="Survived", y="Fare", data=f, hue="Survived", palette={0:"#e74c3c",1:"#2ecc71"}, legend=False, ax=ax4)
    ax4.set_xticks([0,1]); ax4.set_xticklabels(["Died","Survived"]); ax4.set_xlabel("")
    st.pyplot(fig4)
with col5:
    st.subheader("Embarkation Port")
    fig5,ax5 = plt.subplots(figsize=(5,4))
    sns.countplot(x="Embarked", hue="Survived", data=f, palette={0:"#e74c3c",1:"#2ecc71"}, ax=ax5)
    ax5.legend(["Died","Survived"]); ax5.set_xlabel("C=Cherbourg  Q=Queenstown  S=Southampton")
    st.pyplot(fig5)
with col6:
    st.subheader("Correlation Heatmap")
    fig6,ax6 = plt.subplots(figsize=(5,4))
    sns.heatmap(f[["Survived","Age","Fare","Pclass","SibSp","Parch"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax6)
    st.pyplot(fig6)

st.divider()
st.subheader("🔍 Key Findings")
fa,fb,fc,fd = st.columns(4)
fa.info(f"👩 Female survival: **{f[f.Sex=='female'].Survived.mean()*100:.1f}%**")
fb.error(f"👨 Male survival: **{f[f.Sex=='male'].Survived.mean()*100:.1f}%**")
fc.success(f"🥇 1st Class: **{f[f.Pclass==1].Survived.mean()*100:.1f}%**")
fd.warning(f"🥉 3rd Class: **{f[f.Pclass==3].Survived.mean()*100:.1f}%**")
st.divider()
st.subheader(f"📋 Passenger Data ({len(f)} records)")
st.dataframe(f, use_container_width=True, hide_index=True)
st.caption("Titanic Dataset | CodeAlpha Data Analytics Internship | Harsh Pandey")
