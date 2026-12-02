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

# --- ВКЛАДКА 2: EDA ---
with tab2:
    st.header("Визуальный анализ данных")
    st.write("Здесь представлены основные зависимости из тренировочного датасета.")
    
    @st.cache_data
    def load_eda_data():
        url = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
        df = pd.read_csv(url)
        df = df[df['selling_price'] < 5000000] # Убираем сильные выбросы для красоты графика
        return df

    df_eda = load_eda_data()

    st.subheader("Зависимость цены от года выпуска")
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df_eda, x='year', y='selling_price', alpha=0.3, color='teal', ax=ax1)
    ax1.set_title("Цена vs Год")
    st.pyplot(fig1)

    st.subheader("Распределение цен по типу топлива")
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df_eda, x='fuel', y='selling_price', palette='Set2', ax=ax2)
    ax2.set_title("Цена vs Топливо")
    st.pyplot(fig2)

# --- ВКЛАДКА 1: ПРОГНОЗ ---
with tab1:
    st.sidebar.header("Характеристики авто")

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

    input_df = user_input_features()

    def create_features_for_app(df):
        df = df.copy()
        df['power_per_engine'] = df['max_power'] / df['engine']
        df['year_squared'] = df['year'] ** 2
        df['car_age'] = 2024 - df['year']
        df['km_driven_log'] = np.log1p(df['km_driven'])
        df['name_len'] = 2 
        luxury_brands = ['Audi', 'BMW', 'Mercedes-Benz', 'Jaguar', 'Volvo', 'Lexus']
        df['is_luxury'] = df['name'].apply(lambda x: 1 if x in luxury_brands else 0)
        return df

    input_df_fe = create_features_for_app(input_df)

    # Списки колонок
    num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 
                'power_per_engine', 'year_squared', 'car_age', 'km_driven_log', 'name_len', 'is_luxury']
    cat_cols = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']

    st.subheader("Результат прогноза:")
    try:
        # Трансформируем по отдельности
        X_num = scaler.transform(input_df_fe[num_cols])
        X_cat = ohe.transform(input_df_fe[cat_cols])
        
        # Склеиваем и предсказываем
        X_final = np.hstack([X_num, X_cat])
        prediction_log = model.predict(X_final)
        prediction = np.expm1(prediction_log)[0]
        
        st.metric(label="Предсказанная стоимость", value=f"{prediction:,.0f} руб.")
    except Exception as e:
        st.error(f"Ошибка при предсказании: {e}")

    st.subheader("Важность признаков (веса модели)")
    # Собираем имена признаков вручную
    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    coefficients = model.coef_
    
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
    coef_df['Abs_Coef'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values(by='Abs_Coef', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette='viridis', ax=ax)
    ax.set_title("Топ-15 самых важных признаков")
    st.pyplot(fig)
