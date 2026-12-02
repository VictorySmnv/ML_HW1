import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. ЗАГРУЗКА МОДЕЛИ И ДАННЫХ ---
@st.cache_resource
def load_models():
    with open('ridge_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('ohe_encoder.pkl', 'rb') as f:
        ohe = pickle.load(f)
    with open('ui_data.pkl', 'rb') as f:
        ui_data = pickle.load(f)
    return model, scaler, ohe, ui_data

model, scaler, ohe, ui_data = load_models()

# --- 2. НАСТРОЙКА СТРАНИЦЫ ---
st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Прогноз стоимости автомобиля")
st.write("Введите характеристики автомобиля, чтобы узнать его примерную стоимость.")

# --- 3. СОЗДАЕМ ВКЛАДКИ ---
tab1, tab2 = st.tabs(["Прогноз", "Анализ данных"])

# ==========================================
# ВКЛАДКА 2: EDA
# ==========================================
with tab2:
    st.header("Визуальный анализ данных")
    
    @st.cache_data
    def load_eda_data():
        url = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
        df = pd.read_csv(url)
        df = df[df['selling_price'] < 5000000] # Убираем сильные выбросы
        return df

    df_eda = load_eda_data()

    # Графики в колонках 
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Цена и Год")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df_eda, x='year', y='selling_price', alpha=0.3, color='teal', ax=ax1)
        st.pyplot(fig1)

    with col2:
        st.subheader("Цена и Топливо")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_eda, x='fuel', y='selling_price', palette='Set2', ax=ax2)
        st.pyplot(fig2)

    st.markdown("---")
    
    # Матрицы корреляции
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Матрица корреляций Пирсона)")
        # Считаем только для числовых колонок
        num_df = df_eda.select_dtypes(include=[np.number])
        corr_pearson = num_df.corr()
        fig3, ax3 = plt.subplots(figsize=(6, 5))
        sns.heatmap(corr_pearson, annot=False, cmap='coolwarm', ax=ax3)
        st.pyplot(fig3)

    with col4:
        st.subheader("Матрица корреляций Phik")
        # Для phik нужны и числовые, и категориальные
        try:
            import phik
            phik_corr = df_eda.phik_matrix()
            fig4, ax4 = plt.subplots(figsize=(6, 5))
            sns.heatmap(phik_corr, annot=False, cmap='Blues', ax=ax4)
            st.pyplot(fig4)
        except ImportError:
            st.info("Библиотека phik не установлена. Добавьте её в requirements.txt для отображения графика.")

# ==========================================
# ВКЛАДКА 1: ПРОГНОЗ
# ==========================================
with tab1:
    st.sidebar.header("Характеристики автомобиля")
    
    # ДОБАВЛЯЕМ ЗАГРУЗКУ CSV
    uploaded_file = st.sidebar.file_uploader("Или загрузите CSV-файл с данными", type=["csv"])

    def user_input_features():
        brand = st.sidebar.selectbox("Марка", ui_data['brands'])
        year = st.sidebar.slider("Год выпуска", 1980, 2024, 2015)
        km_driven = st.sidebar.number_input("Пробег (км)", 0, 2000000, 50000, step=10000)
        fuel = st.sidebar.selectbox("Топливо", ui_data['fuels'])
        seller_type = st.sidebar.selectbox("Тип продавца", ui_data['seller_types'])
        transmission = st.sidebar.selectbox("Коробка передач", ui_data['transmissions'])
        owner = st.sidebar.selectbox("Владельцы", ui_data['owners'])
        mileage = st.sidebar.number_input("Расход (kmpl)", 1.0, 50.0, 18.0)
        engine = st.sidebar.number_input("Объем двигателя (CC)", 500, 6000, 1200)
        max_power = st.sidebar.number_input("Мощность (bhp)", 30.0, 500.0, 80.0)
        torque = st.sidebar.number_input("Крутящий момент (Nm)", 50.0, 800.0, 150.0)
        max_torque_rpm = st.sidebar.number_input("Обороты макс. момента", 1000, 6000, 3000)
        seats = st.sidebar.selectbox("Количество мест", ui_data['seats'])

        data = {
            'name': brand, 'year': year, 'km_driven': km_driven, 'fuel': fuel,
            'seller_type': seller_type, 'transmission': transmission, 'owner': owner,
            'mileage': mileage, 'engine': engine, 'max_power': max_power,
            'torque': torque, 'max_torque_rpm': max_torque_rpm, 'seats': seats
        }
        return pd.DataFrame([data])

    # Логика: если загружен CSV, берем данные оттуда, иначе из ползунков
    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.write("### Загруженные данные:")
        st.dataframe(input_df)
    else:
        input_df = user_input_features()

    def create_features_for_app(df):
        df = df.copy()
        # Защита от деления на ноль, если вдруг в CSV пришел 0
        df['power_per_engine'] = df['max_power'] / df['engine'].replace(0, 1) 
        df['year_squared'] = df['year'] ** 2
        df['car_age'] = 2024 - df['year']
        df['km_driven_log'] = np.log1p(df['km_driven'])
        df['name_len'] = 2 
        luxury_brands = ['Audi', 'BMW', 'Mercedes-Benz', 'Jaguar', 'Volvo', 'Lexus']
        df['is_luxury'] = df['name'].apply(lambda x: 1 if x in luxury_brands else 0)
        return df

    # Приводим названия колонок к нижнему регистру на случай CSV
    input_df.columns = [c.lower() for c in input_df.columns]
    
    input_df_fe = create_features_for_app(input_df)

    num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 
                'power_per_engine', 'year_squared', 'car_age', 'km_driven_log', 'name_len', 'is_luxury']
    cat_cols = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']

    st.subheader("Результат прогноза:")
    try:
        X_num = scaler.transform(input_df_fe[num_cols])
        X_cat = ohe.transform(input_df_fe[cat_cols])
        X_final = np.hstack([X_num, X_cat])
        
        prediction_log = model.predict(X_final)
        prediction = np.expm1(prediction_log)
        
        if uploaded_file is not None:
            # Если это CSV, добавляем колонку с прогнозом и показываем
            input_df['predicted_price'] = prediction
            st.write("### Результаты прогноза для загруженных авто:")
            st.dataframe(input_df[['name', 'year', 'predicted_price']])
        else:
            # Если это ползунки, показываем большую цифру
            st.metric(label="Предсказанная стоимость", value=f"{prediction[0]:,.0f} руб.")
    except Exception as e:
        st.error(f"Ошибка при предсказании. Проверьте формат данных: {e}")

st.subheader("Важность признаков (веса модели)")
    
    # Собираем имена признаков
    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': model_coefs})
    
    # ФИЛЬТР: убираем все признаки, которые начинаются с 'name_' 
    # (названия конкретных моделей машин), чтобы график был читаемым
    coef_df = coef_df[~coef_df['Feature'].str.startswith('name_')]
    
    # Сортируем по модулю коэффициента и берем топ-15
    coef_df['Abs_Coef'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values(by='Abs_Coef', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette='viridis', ax=ax)
    ax.set_title("Градация признаков по важности")
    st.pyplot(fig)

