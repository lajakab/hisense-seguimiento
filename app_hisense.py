import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Seguimiento Operativo Hisense",
    page_icon="📊",
    layout="wide",
)

RUTA_PARQUET = os.path.join("data", "hisense_historico.parquet")


@st.cache_data(ttl=300)
def cargar_datos():
    if not os.path.exists(RUTA_PARQUET):
        return pd.DataFrame()
    df = pd.read_parquet(RUTA_PARQUET)
    df["Fecha_Descarga"] = pd.to_datetime(df["Fecha_Descarga"])
    if "Process Days" in df.columns:
        df["Process Days"] = pd.to_numeric(df["Process Days"], errors="coerce")
    return df


def clasificar_embudo(dias):
    if pd.isna(dias):
        return "Sin dato"
    if dias <= 0:
        return "1. <= 0 días (Óptimo)"
    if dias <= 5:
        return "2. 1 a 5 días (Normal)"
    if dias <= 14:
        return "3. 6 a 14 días (Alerta)"
    return "4. >= 15 días (Crítico)"


df = cargar_datos()

if df.empty:
    st.warning("Aún no se ha cargado `data/hisense_historico.parquet`. Ejecuta `consolidar_y_subir_hisense.py` en tu PC.")
    st.stop()

fechas_disponibles = sorted(df["Fecha_Descarga"].unique())
fecha_ultima = fechas_disponibles[-1]

# ==============================================================================
# BARRA LATERAL DE FILTROS
# ==============================================================================
st.sidebar.title("Filtros Operativos")
fecha_sel = st.sidebar.selectbox(
    "Fecha de corte principal",
    options=list(reversed(fechas_disponibles)),
    format_func=lambda x: pd.Timestamp(x).strftime("%d/%m/%Y"),
)

centros = sorted([c for c in df["Service Provider"].dropna().unique() if c != ""])
centros_sel = st.sidebar.multiselect("Centro de Servicio", options=centros, default=[])

categorias = sorted([c for c in df["Category"].dropna().unique() if c != ""])
cat_sel = st.sidebar.multiselect("Categoría", options=categorias, default=[])

df_filtrado = df.copy()
if centros_sel:
    df_filtrado = df_filtrado[df_filtrado["Service Provider"].isin(centros_sel)]
if cat_sel:
    df_filtrado = df_filtrado[df_filtrado["Category"].isin(cat_sel)]

df_corte = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_sel].copy()

# ==============================================================================
# ENCABEZADO Y KPIS DEL CORTE SELECCIONADO
# ==============================================================================
st.title("📊 Seguimiento Diario de Órdenes de Servicio - Hisense")
st.caption(
    f"Corte seleccionado: **{pd.Timestamp(fecha_sel).strftime('%d/%m/%Y')}** | "
    f"Cortes históricos cargados: **{len(fechas_disponibles)}** "
    f"({pd.Timestamp(fechas_disponibles[0]).strftime('%d/%m/%Y')} al {pd.Timestamp(fecha_ultima).strftime('%d/%m/%Y')})"
)

total_activas = len(df_corte)
prom_dias = df_corte["Process Days"].mean() if total_activas > 0 else 0
criticas_15 = int((df_corte["Process Days"] >= 15).sum()) if total_activas > 0 else 0
alerta_6_14 = int(((df_corte["Process Days"] >= 6) & (df_corte["Process Days"] <= 14)).sum()) if total_activas > 0 else 0
rep_open = int((df_corte["Parts 1 status"].str.lower() == "open").sum()) if "Parts 1 status" in df_corte.columns else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total ODS Activas", f"{total_activas:,}")
c2.metric("Promedio Días Proceso", f"{prom_dias:.1f}")
c3.metric("Críticas (>= 15 días)", f"{criticas_15:,}")
c4.metric("Alerta (6 a 14 días)", f"{alerta_6_14:,}")
c5.metric("Repuestos Open", f"{rep_open:,}")

tab1, tab2, tab3, tab4 = st.tabs([
    "🚨 Alertas y Centros (Corte)",
    "📈 Evolución Diaria (Nuevos vs. Cierres)",
    "⏳ Estancamiento sin Cambio",
    "🔎 Trazabilidad por Orden",
])

# ==============================================================================
# TAB 1: ALERTAS DEL CORTE ACTUAL Y CENTROS DE SERVICIO
# ==============================================================================
with tab1:
    df_corte["Etapa_Embudo"] = df_corte["Process Days"].apply(clasificar_embudo)

    col_izq, col_der = st.columns([1.1, 1.4])
    with col_izq:
        st.subheader("Embudo por Días de Proceso")
        embudo_df = (
            df_corte.groupby("Etapa_Embudo", as_index=False)
            .agg(Ordenes=("Order ID", "count"))
            .sort_values("Etapa_Embudo")
        )
        embudo_df["% Part."] = (embudo_df["Ordenes"] / max(total_activas, 1) * 100).round(1)
        fig_emb = px.bar(
            embudo_df,
            x="Etapa_Embudo",
            y="Ordenes",
            text="Ordenes",
            color="Etapa_Embudo",
            color_discrete_map={
                "1. <= 0 días (Óptimo)": "#2e7d32",
                "2. 1 a 5 días (Normal)": "#1565c0",
                "3. 6 a 14 días (Alerta)": "#ef6c00",
                "4. >= 15 días (Crítico)": "#c62828",
            },
        )
        fig_emb.update_layout(showlegend=False, height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_emb, use_container_width=True)

    with col_der:
        st.subheader("Resumen por Centro de Servicio")
        res_sp = (
            df_corte.groupby("Service Provider", as_index=False)
            .agg(
                Activas=("Order ID", "count"),
                Prom_Dias=("Process Days", "mean"),
                Criticas_15=("Process Days", lambda s: int((s >= 15).sum())),
                Alerta_6_14=("Process Days", lambda s: int(((s >= 6) & (s <= 14)).sum())),
            )
            .sort_values(by=["Criticas_15", "Activas"], ascending=[False, False])
        )
        res_sp["Prom_Dias"] = res_sp["Prom_Dias"].round(1)
        st.dataframe(res_sp, use_container_width=True, height=340, hide_index=True)

    st.subheader("Detalle de Órdenes Críticas (>= 15 días)")
    cols_crit = [
        c for c in [
            "Service Provider", "Order ID", "Category", "Model Number",
            "END USER NAME", "Suburb", "In Progress", "Parts 1 status", "Process Days", "Notes"
        ] if c in df_corte.columns
    ]
    df_crit = df_corte[df_corte["Process Days"] >= 15].sort_values(by="Process Days", ascending=False)
    st.dataframe(df_crit[cols_crit], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: EVOLUCIÓN DIARIA (INGRESOS NUEVOS VS. SALIDAS/CIERRES)
# ==============================================================================
with tab2:
    st.subheader("Evolución del Backlog y Flujo Diario de Órdenes")
    fechas_ord = sorted(df_filtrado["Fecha_Descarga"].unique())
    registros_flujo = []
    ordenes_previas = set()

    for idx, f_actual in enumerate(fechas_ord):
        sub = df_filtrado[df_filtrado["Fecha_Descarga"] == f_actual]
        ordenes_actuales = set(sub["Order ID"].unique())

        if idx == 0:
            nuevas = 0
            cerradas = 0
        else:
            ids_nuevos = ordenes_actuales - ordenes_previas
            ids_cerrados = ordenes_previas - ordenes_actuales
            nuevas = len(ids_nuevos)
            cerradas = len(ids_cerrados)

        registros_flujo.append({
            "Fecha": pd.Timestamp(f_actual),
            "Fecha_Str": pd.Timestamp(f_actual).strftime("%d/%m/%Y"),
            "Backlog_Activo": len(ordenes_actuales),
            "Nuevas_Ingresadas": nuevas,
            "Cerradas_Salientes": cerradas,
            "Criticas_15": int((sub["Process Days"] >= 15).sum()),
        })
        ordenes_previas = ordenes_actuales

    df_flujo = pd.DataFrame(registros_flujo)

    fig_evo = px.line(
        df_flujo,
        x="Fecha_Str",
        y=["Backlog_Activo", "Nuevas_Ingresadas", "Cerradas_Salientes", "Criticas_15"],
        markers=True,
        labels={"value": "Cantidad ODS", "Fecha_Str": "Fecha de Descarga", "variable": "Indicador"},
    )
    fig_evo.update_layout(height=360, margin=dict(t=20, b=20))
    st.plotly_chart(fig_evo, use_container_width=True)

    st.dataframe(
        df_flujo[["Fecha_Str", "Backlog_Activo", "Nuevas_Ingresadas", "Cerradas_Salientes", "Criticas_15"]],
        use_container_width=True,
        hide_index=True,
    )

    if len(fechas_ord) >= 2:
        st.subheader("Detalle de Casos Nuevos Ingresados por Día y Categoría")
        sets_por_fecha = {
            f: set(df_filtrado[df_filtrado["Fecha_Descarga"] == f]["Order ID"].unique())
            for f in fechas_ord
        }
        nuevos_detalle = []
        for idx in range(1, len(fechas_ord)):
            f_act = fechas_ord[idx]
            f_ant = fechas_ord[idx - 1]
            ids_n = sets_por_fecha[f_act] - sets_por_fecha[f_ant]
            sub_n = df_filtrado[(df_filtrado["Fecha_Descarga"] == f_act) & (df_filtrado["Order ID"].isin(ids_n))].copy()
            nuevos_detalle.append(sub_n)

        df_todos_nuevos = pd.concat(nuevos_detalle, ignore_index=True) if nuevos_detalle else pd.DataFrame()
        if not df_todos_nuevos.empty:
            df_todos_nuevos["Fecha_Str"] = df_todos_nuevos["Fecha_Descarga"].dt.strftime("%d/%m/%Y")
            res_nuevos_cat = (
                df_todos_nuevos.groupby(["Fecha_Str", "Category"], as_index=False)
                .agg(Casos_Nuevos=("Order ID", "count"))
            )
            fig_ncat = px.bar(
                res_nuevos_cat,
                x="Fecha_Str",
                y="Casos_Nuevos",
                color="Category",
                text="Casos_Nuevos",
                barmode="stack",
            )
            fig_ncat.update_layout(height=320, margin=dict(t=20, b=20))
            st.plotly_chart(fig_ncat, use_container_width=True)

# ==============================================================================
# TAB 3: ALERTAS DE ESTANCAMIENTO (GESTIONES SIN CAMBIO EN DÍAS)
# ==============================================================================
with tab3:
    st.subheader("Órdenes Activas sin Cambio de Estado (`In Progress`) entre Cortes")
    min_cortes = st.slider("Mínimo de descargas consecutivas en el mismo estado:", 2, max(len(fechas_ord), 2), 2)

    df_ord = df_filtrado.sort_values(["Order ID", "Fecha_Descarga"]).copy()
    df_ord["Cambio_Estado"] = (
        df_ord["In Progress"] != df_ord.groupby("Order ID")["In Progress"].shift(1)
    ).astype(int)
    df_ord["Grupo_Racha"] = df_ord.groupby("Order ID")["Cambio_Estado"].cumsum()

    rachas = (
        df_ord.groupby(["Order ID", "Grupo_Racha"], as_index=False)
        .agg(
            Fecha_Inicio_Estado=("Fecha_Descarga", "min"),
            Fecha_Ultimo_Corte=("Fecha_Descarga", "max"),
            Cortes_Sin_Cambio=("Fecha_Descarga", "count"),
            Estado_Actual=("In Progress", "last"),
            Centro=("Service Provider", "last"),
            Categoria=("Category", "last"),
            Modelo=("Model Number", "last"),
            Cliente=("END USER NAME", "last"),
            Process_Days=("Process Days", "last"),
            Ultima_Nota=("Notes", "last"),
        )
    )

    estancadas = rachas[
        (rachas["Fecha_Ultimo_Corte"] == fecha_sel) & (rachas["Cortes_Sin_Cambio"] >= min_cortes)
    ].copy()
    estancadas["Dias_Calendario_Sin_Cambio"] = (
        estancadas["Fecha_Ultimo_Corte"] - estancadas["Fecha_Inicio_Estado"]
    ).dt.days
    estancadas["Desde"] = estancadas["Fecha_Inicio_Estado"].dt.strftime("%d/%m/%Y")
    estancadas = estancadas.sort_values(
        by=["Cortes_Sin_Cambio", "Dias_Calendario_Sin_Cambio", "Process_Days"],
        ascending=[False, False, False],
    )

    st.info(f"Se detectaron **{len(estancadas)}** órdenes en el corte actual con **{min_cortes} o más descargas** sin cambiar de estado.")
    cols_est = [
        "Centro", "Order ID", "Categoria", "Modelo", "Cliente",
        "Estado_Actual", "Desde", "Cortes_Sin_Cambio", "Dias_Calendario_Sin_Cambio", "Process_Days", "Ultima_Nota"
    ]
    st.dataframe(estancadas[cols_est], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: TRAZABILIDAD HISTÓRICA DE UNA ORDEN
# ==============================================================================
with tab4:
    st.subheader("Historial Completo por Order ID o Cliente")
    busqueda = st.text_input("Escribe el Order ID o nombre del cliente:")
    if busqueda.strip():
        mask = (
            df["Order ID"].str.contains(busqueda.strip(), case=False, na=False)
            | df["END USER NAME"].str.contains(busqueda.strip(), case=False, na=False)
        )
        hist_ord = df[mask].sort_values(["Order ID", "Fecha_Descarga"]).copy()
        if hist_ord.empty:
            st.warning("No se encontraron registros con ese criterio.")
        else:
            hist_ord["Fecha_Descarga"] = hist_ord["Fecha_Descarga"].dt.strftime("%d/%m/%Y")
            cols_hist = [
                c for c in [
                    "Fecha_Descarga", "Order ID", "Service Provider", "Order Status",
                    "In Progress", "Parts 1 status", "Process Days", "END USER NAME", "Notes"
                ] if c in hist_ord.columns
            ]
            st.dataframe(hist_ord[cols_hist], use_container_width=True, hide_index=True)
