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

# Извлекаем веса для визуализации и ручного расчета
model_coefs = model.coef_
model_intercept = model.intercept_

# --- 2. НАСТРОЙКА СТРАНИЦЫ ---
st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Прогноз стоимости автомобиля")
st.write("Введите характеристики автомобиля, чтобы получить оценку его рыночной стоимости.")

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
        df = df[df['selling_price'] < 5000000] # Исключаем экстремальные выбросы для наглядности
        return df

    df_eda = load_eda_data()

    # Графики распределений
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Зависимость selling_price от года выпуска")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df_eda, x='year', y='selling_price', alpha=0.3, color='teal', ax=ax1)
        ax1.set_xlabel("Год выпуска")
        ax1.set_ylabel("selling_price")
        st.pyplot(fig1)
        st.caption("Наблюдается нелинейная, похожая на экспоненциальную зависимость: стоимость автомобилей резко возрастает для машин, выпущенных после 2010 года. Это обосновывает добавление полиномиального признака (квадрата года) в модель.")

    with col2:
        st.subheader("Распределение selling_price по типу топлива")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_eda, x='fuel', y='selling_price', palette='Set2', ax=ax2)
        ax2.set_xlabel("Тип топлива")
        ax2.set_ylabel("selling_price")
        st.pyplot(fig2)
        st.caption("Дизельные автомобили имеют более высокий медианный уровень цен и больший разброс. Наличие длинных «усов» и точек сверху указывает на присутствие дорогих премиальных автомобилей (выбросов) в выборке.")

    st.markdown("---")
    
    # Матрицы корреляции
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Матрица корреляций (Пирсон)")
        num_df = df_eda.select_dtypes(include=[np.number])
        corr_pearson = num_df.corr()
        fig3, ax3 = plt.subplots(figsize=(6, 5))
        sns.heatmap(corr_pearson, annot=True, fmt=".2f", cmap='coolwarm', ax=ax3)
        st.pyplot(fig3)
        st.caption("""
        **Интерпретация:**
        * **year и selling_price (0.45):** Умеренная положительная связь — чем новее машина, тем она дороже.
        * **km_driven и year (-0.40):** Обратная связь — чем старше автомобиль, тем больше у него пробег.
        * **seats:** Почти не имеет линейной связи с ценой (0.12), что говорит о нелинейном характере влияния количества мест.
        """)

    with col4:
        st.subheader("Матрица корреляций (Phik)")
        try:
            import phik
            import warnings
            warnings.filterwarnings("ignore")
            
            # Копируем данные для обработки
            df_phik = df_eda.copy()
            
            # Очищаем числовые признаки от единиц измерения 
            for col in ['mileage', 'engine', 'max_power']:
                df_phik[col] = df_phik[col].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
            
            df_phik = df_phik.drop(columns=['name', 'torque'], errors='ignore')
            
            interval_cols = ['year', 'selling_price', 'km_driven', 'seats', 'max_power', 'engine', 'mileage']
            
            phik_corr = df_phik.phik_matrix(interval_cols=interval_cols)
            fig4, ax4 = plt.subplots(figsize=(6, 5))
            sns.heatmap(phik_corr, annot=True, fmt=".2f", cmap='Blues', ax=ax4)
            st.pyplot(fig4)
            st.caption("""
            **Интерпретация:**
            * В отличие от Пирсона, Phik улавливает нелинейные связи между признаками.
            * **selling_price и max_power (0.78):** Очень сильная связь. Мощность двигателя — один из главных факторов ценообразования.
            * **selling_price и engine (0.76):** Объем двигателя также сильно влияет на стоимость.
            * **selling_price и engine (0.32):** Объем двигателя имеет умеренную связь с ценой, что может говорить о том, что сам по себе объем (без учета мощности) не так важен.
            * **engine и max_power (0.85):** Ожидаемо высокая связь, так как эти показатели прямо пропорциональны друг другу.
            """)
        except Exception as e:
            st.error(f"Ошибка при построении матрицы Phik: {e}")

# ==========================================
# ВКЛАДКА 1: ПРОГНОЗ
# ==========================================
with tab1:
    st.sidebar.header("Параметры автомобиля")
    
    uploaded_file = st.sidebar.file_uploader("Загрузить CSV-файл с признаками", type=["csv"])

    def user_input_features():
        brand = st.sidebar.selectbox("Марка", ui_data['brands'])
        year = st.sidebar.slider("Год выпуска", 1980, 2024, 2015)
        km_driven = st.sidebar.number_input("Пробег (км)", 0, 2000000, 50000, step=10000)
        fuel = st.sidebar.selectbox("Топливо", ui_data['fuels'])
        seller_type = st.sidebar.selectbox("Тип продавца", ui_data['seller_types'])
        transmission = st.sidebar.selectbox("Коробка передач", ui_data['transmissions'])
        owner = st.sidebar.selectbox("Количество владельцев", ui_data['owners'])
        mileage = st.sidebar.number_input("Расход топлива (kmpl)", 1.0, 50.0, 18.0)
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

    # Обработка входных данных
    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.write("### Загруженные данные:")
        st.dataframe(input_df)
    else:
        input_df = user_input_features()

    def create_features_for_app(df):
        df = df.copy()
        df['power_per_engine'] = df['max_power'] / df['engine'].replace(0, 1) 
        df['year_squared'] = df['year'] ** 2
        df['car_age'] = 2024 - df['year']
        df['km_driven_log'] = np.log1p(df['km_driven'])
        df['name_len'] = 2 
        luxury_brands = ['Audi', 'BMW', 'Mercedes-Benz', 'Jaguar', 'Volvo', 'Lexus']
        df['is_luxury'] = df['name'].apply(lambda x: 1 if x in luxury_brands else 0)
        return df

    input_df.columns = [c.lower() for c in input_df.columns]
    input_df_fe = create_features_for_app(input_df)

    num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 
                'power_per_engine', 'year_squared', 'car_age', 'km_driven_log', 'name_len', 'is_luxury']
    cat_cols = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']

    st.subheader("Результат прогнозирования:")
    
    try:
        X_num = scaler.transform(input_df_fe[num_cols])
        X_cat = ohe.transform(input_df_fe[cat_cols])
        X_final = np.hstack([X_num, X_cat])
        
        prediction_log = np.dot(X_final, model_coefs) + model_intercept
        prediction = np.expm1(prediction_log)
        
        if uploaded_file is not None:
            input_df['predicted_price'] = prediction
            st.write("### Таблица предсказанных значений:")
            st.dataframe(input_df[['name', 'year', 'predicted_price']])
        else:
            st.metric(label="Предсказанная стоимость", value=f"{prediction[0]:,.0f} руб.")
    except Exception as e:
        st.error(f"Ошибка при обработке данных: {e}")

    # ==========================================
    # ВИЗУАЛИЗАЦИЯ ВАЖНОСТИ ПРИЗНАКОВ
    # ==========================================
    st.subheader("Анализ весов обученной модели")
    st.write("На графике отображены наиболее влиятельные признаки.")
    
    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': model_coefs})
    
    coef_df = coef_df[~coef_df['Feature'].str.startswith('name_')]
    coef_df['Abs_Coef'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values(by='Abs_Coef', ascending=False).head(15)

    fig5, ax5 = plt.subplots(figsize=(10, 6))
    sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette='viridis', ax=ax5)
    ax5.set_title("Градация признаков по важности (Топ-15)")
    ax5.set_xlabel("Значение коэффициента")
    ax5.set_ylabel("Признак")
    st.pyplot(fig5)
    
    st.caption("""
    **Интерпретация графика (веса Ridge-регрессии):**
    * Данный график отображает коэффициенты обученной модели **Ridge**. Благодаря L2-регуляризации, веса являются стабильными и устойчивыми к выбросам в данных, что позволяет корректно интерпретировать вклад каждого признака.
    * **Положительные коэффициенты (вправо):** Увеличение признака повышает логарифм цены. Например, объем двигателя (`engine`), год в квадрате (`year_squared`) и дизельное топливо (`fuel_Diesel`) толкают цену вверх.
    * **Отрицательные коэффициенты (влево):** Механическая коробка передач (`transmission_Manual`), количество мест (4 места) и большое число владельцев (`owner_Third Owner`) снижают стоимость автомобиля.
    * **owner_Test Drive Car:** Имеет огромный положительный вес. В датасете такие машины, как правило, являются дорогими премиальными авто с минимальным пробегом.
    """)
