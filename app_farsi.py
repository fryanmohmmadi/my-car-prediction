import streamlit as st
import pandas as pd
import joblib
import sqlite3
import altair as alt
from datetime import datetime

# تنظیمات صفحه
st.set_page_config(
    page_title="سامانه پیش‌بینی خودرو | فریان محمدی",
    page_icon="🚗",
    layout="wide"
)

DB_PATH = "prediction_history.db"

# اتصال و آماده‌سازی پایگاه داده
def init_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle TEXT,
                engine REAL,
                cylinder INTEGER,
                fuelcomb REAL,
                predicted_out1 REAL,
                created_at TEXT
            )
        """)
        conn.commit()


def save_predictions(data):
    """ذخیره نتایج در پایگاه داده با نام ستون‌های ثابت."""
    db_data = data.rename(columns={
        "خودرو": "vehicle",
        "حجم موتور": "engine",
        "تعداد سیلندر": "cylinder",
        "مصرف سوخت ترکیبی": "fuelcomb",
        "خروجی پیش‌بینی‌شده": "predicted_out1",
        "تاریخ و ساعت": "created_at"
    })
    db_data = db_data[
        ["vehicle", "engine", "cylinder", "fuelcomb",
         "predicted_out1", "created_at"]
    ]
    with sqlite3.connect(DB_PATH) as conn:
        db_data.to_sql("predictions", conn, if_exists="append", index=False)


def load_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT id, vehicle, engine, cylinder, fuelcomb, "
            "predicted_out1, created_at FROM predictions ORDER BY id DESC",
            conn
        )


init_database()

# بارگذاری مدل
@st.cache_resource
def load_model():
    return joblib.load("my_model.pkl")

try:
    model = load_model()
except Exception as exc:
    st.error("مدل بارگذاری نشد. مطمئن شوید فایل my_model.pkl کنار app.py قرار دارد.")
    st.exception(exc)
    st.stop()

# ظاهر فارسی و راست‌چین
st.markdown("""
<style>
html, body, [class*="css"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stAppViewContainer"] {
    direction: rtl;
}
[data-testid="stSidebar"] {
    direction: rtl;
}
[data-testid="stMetric"] {
    background-color: #202633;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #343b4a;
}
h1, h2, h3, p, label {
    text-align: right;
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    direction: rtl;
}
.developer-credit {
    text-align: center;
    direction: rtl;
    padding: 22px 10px;
}
</style>
""", unsafe_allow_html=True)

# سربرگ
st.title("🚗 سامانه پیش‌بینی خودرو")
st.subheader("داشبورد تحلیل و پیش‌بینی با یادگیری ماشین")
st.write("مشخصات خودرو را وارد کنید تا مقدار خروجی مدل تخمین زده شود.")
st.caption("الگوریتم مورد استفاده: جنگل تصادفی (Random Forest)")
st.divider()

# ورودی‌های پیش‌بینی تکی
st.sidebar.title("⚙️ مشخصات خودرو")
st.sidebar.write("مشخصات خودرو را وارد کنید.")

engine = st.sidebar.number_input(
    "حجم موتور",
    min_value=1.0,
    max_value=6.8,
    value=4.0,
    step=0.1
)
cylinder = st.sidebar.selectbox(
    "تعداد سیلندر",
    [4, 6, 8, 12]
)
fuelcomb = st.sidebar.number_input(
    "مصرف سوخت ترکیبی",
    min_value=4.8,
    max_value=25.8,
    value=15.0,
    step=0.1
)

st.subheader("🔮 پیش‌بینی برای یک خودرو")
if st.button("اجرای پیش‌بینی", use_container_width=True):
    one_vehicle = pd.DataFrame({
        "engine": [engine],
        "cylandr": [cylinder],
        "fuelcomb": [fuelcomb]
    })
    prediction = float(model.predict(one_vehicle)[0])
    st.session_state["single_prediction"] = prediction
    st.session_state["single_inputs"] = {
        "حجم موتور": engine,
        "تعداد سیلندر": cylinder,
        "مصرف سوخت ترکیبی": fuelcomb
    }

    single_result = pd.DataFrame([{
        "خودرو": "خودرو تکی",
        "حجم موتور": engine,
        "تعداد سیلندر": cylinder,
        "مصرف سوخت ترکیبی": fuelcomb,
        "خروجی پیش‌بینی‌شده": prediction,
        "تاریخ و ساعت": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])
    try:
        save_predictions(single_result)
        st.success("پیش‌بینی انجام شد و در سوابق ذخیره شد.")
    except Exception as exc:
        st.error("پیش‌بینی انجام شد، اما ذخیره در سوابق با مشکل روبه‌رو شد.")
        st.exception(exc)

if "single_prediction" in st.session_state:
    st.metric("خروجی پیش‌بینی‌شده (OUT1)", f"{st.session_state['single_prediction']:.2f}")

if "single_inputs" in st.session_state:
    st.subheader("خلاصه مشخصات ورودی")
    st.dataframe(
        pd.DataFrame(
            list(st.session_state["single_inputs"].items()),
            columns=["مشخصات", "مقدار"]
        ),
        use_container_width=True,
        hide_index=True
    )

st.divider()

# اطلاعات و عملکرد مدل
st.subheader("ℹ️ اطلاعات مدل")
info1, info2, info3 = st.columns(3)
info1.metric("الگوریتم", "جنگل تصادفی")
info2.metric("نوع مسئله", "رگرسیون")
info3.metric("تعداد ویژگی‌ها", "۳")

st.subheader("📈 ارزیابی عملکرد مدل")
m1, m2, m3 = st.columns(3)
m1.metric("ضریب تعیین (R²)", "۰٫۹۵۳")
m2.metric("میانگین قدرمطلق خطا (MAE)", "۷٫۱۸")
m3.metric("میانگین مربع خطا (MSE)", "۲۸۲٫۴۸")
st.caption("این معیارها مربوط به ارزیابی قبلی مدل روی داده‌های آزمون هستند.")

st.divider()

# مقایسه چند خودرو
st.subheader("🚙 پیش‌بینی و مقایسه چند خودرو")
st.write("می‌توانید مشخصات چند خودرو را در جدول زیر وارد یا ویرایش کنید.")

vehicles = pd.DataFrame({
    "حجم موتور": [2.0, 3.5, 4.0],
    "تعداد سیلندر": [4, 6, 8],
    "مصرف سوخت ترکیبی": [9.5, 12.0, 15.0]
})

edited_vehicles = st.data_editor(
    vehicles,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="vehicle_editor"
)

if st.button("🚀 پیش‌بینی و مقایسه خودروها", use_container_width=True):
    if edited_vehicles.empty:
        st.warning("لطفاً دست‌کم مشخصات یک خودرو را وارد کنید.")
    elif edited_vehicles.isnull().any().any():
        st.error("لطفاً همه خانه‌های جدول را تکمیل کنید.")
    else:
        try:
            numeric_data = edited_vehicles[
                ["حجم موتور", "تعداد سیلندر", "مصرف سوخت ترکیبی"]
            ].copy()

            # نام ستون‌ها باید با نام ویژگی‌های زمان آموزش مدل یکسان باشد.
            model_input = numeric_data.rename(columns={
                "حجم موتور": "engine",
                "تعداد سیلندر": "cylandr",
                "مصرف سوخت ترکیبی": "fuelcomb"
            })

            predictions = model.predict(model_input)

            results = numeric_data.copy()
            results.insert(
                0, "خودرو",
                [f"خودرو {i + 1}" for i in range(len(results))]
            )
            results["خروجی پیش‌بینی‌شده"] = predictions
            results["تاریخ و ساعت"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            save_predictions(results)
            st.success("پیش‌بینی‌ها انجام و با موفقیت در پایگاه داده ذخیره شدند.")

            st.subheader("📋 نتایج پیش‌بینی")
            st.dataframe(results, use_container_width=True, hide_index=True)

            st.subheader("📊 مقایسه خروجی خودروها")
            chart_data = results.set_index("خودرو")[["خروجی پیش‌بینی‌شده"]]
            st.bar_chart(chart_data)

            csv_data = results.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 دریافت نتایج به‌صورت فایل CSV",
                data=csv_data,
                file_name="natayej_pishbini_khodro.csv",
                mime="text/csv"
            )
        except Exception as exc:
            st.error("هنگام پیش‌بینی یا ذخیره نتایج خطایی رخ داد.")
            st.exception(exc)

st.divider()

# اهمیت ویژگی‌ها
st.subheader("📊 اهمیت ویژگی‌های مدل")
importance_df = pd.DataFrame({
    "ویژگی": ["حجم موتور", "تعداد سیلندر", "مصرف سوخت ترکیبی"],
    "میزان اهمیت": model.feature_importances_
}).sort_values("میزان اهمیت", ascending=False)

st.bar_chart(importance_df.set_index("ویژگی"))
st.dataframe(importance_df, use_container_width=True, hide_index=True)

st.subheader("📊 مقایسه روش‌های محاسبه اهمیت ویژگی")
comparison = pd.DataFrame({
    "ویژگی": ["مصرف سوخت ترکیبی", "حجم موتور", "تعداد سیلندر"],
    "اهمیت جنگل تصادفی": [0.5021, 0.4198, 0.0780],
    "اهمیت جایگشتی": [0.717291, 0.328353, 0.053245]
})
comparison["اهمیت جایگشتی"] = (
    comparison["اهمیت جایگشتی"] / comparison["اهمیت جایگشتی"].sum()
)
comparison_long = comparison.melt(
    id_vars="ویژگی",
    var_name="روش",
    value_name="میزان اهمیت"
)
comparison_chart = alt.Chart(comparison_long).mark_bar().encode(
    x=alt.X("ویژگی:N", title="ویژگی"),
    xOffset="روش:N",
    y=alt.Y("میزان اهمیت:Q", title="میزان اهمیت"),
    color=alt.Color("روش:N", title="روش"),
    tooltip=["ویژگی", "روش", "میزان اهمیت"]
).properties(height=380)
st.altair_chart(comparison_chart, use_container_width=True)

st.divider()

# تاریخچه دائمی از SQLite
st.subheader("🕘 سوابق پیش‌بینی")
try:
    history = load_history()
    if history.empty:
        st.info("هنوز سابقه‌ای برای نمایش ثبت نشده است.")
    else:
        history_fa = history.rename(columns={
            "id": "شماره",
            "vehicle": "خودرو",
            "engine": "حجم موتور",
            "cylinder": "تعداد سیلندر",
            "fuelcomb": "مصرف سوخت ترکیبی",
            "predicted_out1": "خروجی پیش‌بینی‌شده",
            "created_at": "تاریخ و ساعت"
        })
        st.dataframe(history_fa, use_container_width=True, hide_index=True)

        history_csv = history_fa.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 دریافت همه سوابق به‌صورت CSV",
            data=history_csv,
            file_name="tarikhche_pishbini.csv",
            mime="text/csv"
        )

        if st.button("🗑️ پاک کردن همه سوابق", type="secondary"):
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("DELETE FROM predictions")
                conn.commit()
            st.success("همه سوابق پاک شدند.")
            st.rerun()
except Exception as exc:
    st.error("خواندن سوابق پیش‌بینی با مشکل روبه‌رو شد.")
    st.exception(exc)

# امضای سازنده
st.markdown("""
<hr>
<div class="developer-credit">
    <h3>🚗 سامانه پیش‌بینی خودرو</h3>
    <p>طراحی و توسعه با ❤️</p>
    <h2 style="color: #4DA8FF;">فریان محمدی</h2>
    <p>پایتون | یادگیری ماشین | استریم‌لیت</p>
    <p>© ۲۰۲۶ - تمامی حقوق محفوظ است.</p>
</div>
""", unsafe_allow_html=True)
