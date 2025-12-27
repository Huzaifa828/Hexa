import streamlit as st
import pandas as pd
from functools import reduce
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(page_title="Facebook Reports Analysis", layout="wide")

class File:
    def __init__(self, title, label):
        st.subheader(title)
        self.df = None

        files = st.file_uploader(label, type=['csv', 'xlsx', 'xls'], accept_multiple_files=True, key=label)
        if files:
            dfs = []
            for file in files:
                if file.name.endswith('csv'):
                    df = pd.read_csv(file)
                    st.success(f'Uploaded {file.name}')
                else:
                    df = pd.read_excel(file)
                    st.success(f'Uploaded {file.name}')
                dfs.append(df)

            if len(dfs) > 1:
                common_cols = list(set(dfs[0].columns).intersection(set(dfs[1].columns)))
                if common_cols:
                    self.df = reduce(lambda left, right: pd.merge(left, right, on=common_cols, how='outer'), dfs)
                else:
                    self.df = pd.concat(dfs, ignore_index=True)
            else:
                self.df = dfs[0]

            self.df.fillna('?', inplace=True)
            st.dataframe(self.df)
        else:
            self.df = None


a = File("File Uploader 1", "Upload 1")
b = File("File Uploader 2", "Upload 2")


with st.sidebar:
    uploader_select = st.selectbox('Select dataset', ['Upload 1', 'Upload 2'], key='uploader_select')
    chart_select = st.selectbox('Select chart type', ['Scatter', 'Bar', 'Line', 'Pie'], key='chart_select')
    ml_select = st.selectbox('ML Mode', ['None', 'Train Model'], key='ml_select')
    butt = st.button("Run", key='run_button')


def charts(df):
    if df is None or df.empty:
        st.warning("No data to visualize")
        return

    x_col = st.selectbox('Select X column', df.columns, key='x_col')
    y_col = st.selectbox('Select Y column', df.columns, key='y_col')

    if chart_select == 'Scatter':
        fig = px.scatter(df, x=x_col, y=y_col, title="Scatter Plot")
    elif chart_select == 'Bar':
        fig = px.bar(df, x=x_col, y=y_col, title="Bar Chart")
    elif chart_select == 'Line':
        fig = px.line(df, x=x_col, y=y_col, title="Line Chart")
    elif chart_select == 'Pie':
        fig = px.pie(df, names=x_col, values=y_col, title="Pie Chart")
    else:
        st.write("Invalid chart type selected.")
        return

    st.plotly_chart(fig, use_container_width=True)


def ml_train(df):
    st.subheader("🧠 Machine Learning Model")

    num_cols = df.select_dtypes(include=['number']).columns
    if len(num_cols) < 2:
        st.warning("Need at least two numeric columns for ML training.")
        return

    target = st.selectbox('Select target column (Y)', num_cols, key='target_col')
    features = [col for col in num_cols if col != target]

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    score = r2_score(y_test, preds)

    st.success(f"Model Trained! R² Score: {score:.3f}")

    st.write("### Sample Predictions:")
    pred_df = pd.DataFrame({'Actual': y_test[:10].values, 'Predicted': preds[:10]})
    st.dataframe(pred_df)


if 'run' not in st.session_state:
    st.session_state.run = False

if butt:
    st.session_state.run = True
    st.session_state.upload_choice = uploader_select
    st.session_state.ml_choice = ml_select

if st.session_state.run:
    df = a.df if st.session_state.upload_choice == 'Upload 1' else b.df
    charts(df)
    if st.session_state.ml_choice == 'Train Model':
        ml_train(df)