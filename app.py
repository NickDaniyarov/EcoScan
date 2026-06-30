import streamlit as st
import requests
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go

# 1. Настройка интерфейса
st.set_page_config(page_title="EcoScan AI Analytics", layout="wide")
st.title("🌿 Интеллектуальная система мониторинга EcoScan")
st.markdown("---")

# 2. Функция загрузки данных
def get_data():
    # Ваш ID канала: 3293999
    url = "https://api.thingspeak.com/channels/3293999/feeds.json?results=50"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            return pd.DataFrame(response.json()['feeds'])
    except:
        return pd.DataFrame()
    return pd.DataFrame()

try:
    raw_df = get_data()

    if not raw_df.empty:
        # 3. Глубокая очистка данных (Превращаем строки в числа)
        df = raw_df.copy()
        # Словарь соответствия полей и названий
        field_map = {
            'field1': 'CO', 'field2': 'CO2', 'field3': 'VOC', 
            'field4': 'Temp', 'field5': 'Hum', 'field6': 'NO2', 
            'field7': 'PM', 'field8': 'AQI'
        }
        
        # Очищаем данные от лишних пробелов и конвертируем в числа
        for f in field_map.keys():
            if f in df.columns:
                df[f] = pd.to_numeric(df[f].astype(str).str.strip(), errors='coerce')
        
        # Удаляем пустые строки, чтобы графики не ломались
        df = df.dropna(subset=['field2'])

        # 4. ВЕРХНЯЯ ПАНЕЛЬ: Текущие значения
        last = df.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CO2 (ppm)", f"{int(last['field2'])}", delta_color="inverse")
        c2.metric("Температура", f"{last['field4']}°C")
        c3.metric("Влажность", f"{int(last['field5'])}%")
        c4.metric("Качество (AQI)", f"{int(last['field8'])}")

        st.markdown("---")

        # 5. ГРАФИКИ (Используем Plotly для надежности)
        st.subheader("📊 Динамика показателей в реальном времени")
        
        fig = go.Figure()
        # Добавляем линию CO2
        fig.add_trace(go.Scatter(x=df.index, y=df['field2'], name="CO2 (ppm)", line=dict(color='firebrick', width=3)))
        # Добавляем линию Температуры
        fig.add_trace(go.Scatter(x=df.index, y=df['field4'], name="Temp (°C)", line=dict(color='royalblue', width=3)))
        # Добавляем линию AQI
        fig.add_trace(go.Scatter(x=df.index, y=df['field8'], name="AQI Index", line=dict(color='green', width=3)))

        fig.update_layout(height=400, template="plotly_white", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # 6. БЛОК ИИ-АНАЛИЗА (Предиктивная модель)
        st.subheader("🤖 Прогноз нейросети (Linear Regression)")
        
        # Подготовка данных для модели
        y = df['field2'].values.reshape(-1, 1) # Цель: CO2
        x = np.array(range(len(y))).reshape(-1, 1) # Время
        
        model = LinearRegression()
        model.fit(x, y)
        
        # Прогноз на 1 шаг вперед
        next_step = np.array([[len(y)]])
        prediction = model.predict(next_step)[0][0]
        
        # Определение тренда
        delta = prediction - last['field2']
        trend_text = "Растет 📈" if delta > 0 else "Снижается 📉"
        
        col_ai_1, col_ai_2 = st.columns(2)
        with col_ai_1:
            st.info(f"**Анализ тренда:** {trend_text}")
        with col_ai_2:
            st.success(f"**Ожидаемое значение CO2:** {int(prediction)} ppm")
            
        # Секретная строка для считывания смартфоном (если нужно)
        st.caption(f"PREDICT_VALUE:{int(prediction)}")

    else:
        st.warning("База данных ThingSpeak пуста. Отправьте данные с прибора!")

except Exception as e:
    st.error(f"Ошибка обработки данных: {e}")

# Вспомогательная таблица для отладки (скрыта в спойлер)
with st.expander("Технические данные (JSON Table)"):
    st.write(df)
