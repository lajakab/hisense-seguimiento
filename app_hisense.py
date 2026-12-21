import os
from datetime import date, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Torre de Control ODS - Hisense Colombia",
    page_icon="📊",
    layout="wide",
)

RUTA_PARQUET = os.path.join("data", "hisense_historico.parquet")

# Festivos oficiales en Colombia 2026 para cálculo exacto de días hábiles
FESTIVOS_CO_2026 = {
    date(2026, 1, 1), date(2026, 1, 12), date(2026, 3, 23),
    date(2026, 4, 2), date(2026, 4, 3), date(2026, 5, 1),
    date(2026, 5, 18), date(2026, 6, 8), date(2026, 6, 15),
    date(2026, 6, 29), date(2026, 7, 20), date(2026, 8, 7),
    date(2026, 8, 17), date(2026, 10, 12), date(2026, 11, 2),
    date(2026, 11, 16), date(2026, 12, 8), date(2026, 12, 25),
}


def calcular_dias_habiles(fecha_ini: pd.Timestamp, fecha_fin: pd.Timestamp) -> int:
    """Calcula días hábiles entre dos fechas excluyendo fines de semana y festivos CO."""
    d1 = pd.Timestamp(fecha_ini).date()
    d2 = pd.Timestamp(fecha_fin).date()
    if d2 <= d1:
        return 0
    dias = 0
    actual = d1 + timedelta(days=1)
    while actual <= d2:
        if actual.weekday() < 5 and actual not in FESTIVOS_CO_2026:
            dias += 1
        actual += timedelta(days=1)
    return dias


def buscar_corte_calendario_cercano(fecha_actual: pd.Timestamp, fechas_ordenadas: list, dias_atras: int):
    """Encuentra la fecha de descarga anterior más cercana a N días calendario atrás."""
    anteriores = [f for f in fechas_ordenadas if pd.Timestamp(f) < pd.Timestamp(fecha_actual)]
    if not anteriores:
        return None, 0
    objetivo = pd.Timestamp(fecha_actual) - timedelta(days=dias_atras)
    mejor_fecha = min(
        anteriores,
        key=lambda f: abs((pd.Timestamp(f) - objetivo).days),
    )
    dias_reales = (pd.Timestamp(fecha_actual) - pd.Timestamp(mejor_fecha)).days
    return mejor_fecha, dias_reales


def buscar_corte_habil_cercano(fecha_actual: pd.Timestamp, fechas_ordenadas: list, objetivo_habiles: int):
    """Encuentra la fecha de descarga anterior más cercana a N días hábiles."""
    anteriores = [f for f in fechas_ordenadas if pd.Timestamp(f) < pd.Timestamp(fecha_actual)]
    if not anteriores:
        return None, 0
    mejor_fecha = min(
        anteriores,
        key=lambda f: abs(calcular_dias_habiles(f, fecha_actual) - objetivo_habiles),
    )
    return mejor_fecha, calcular_dias_habiles(mejor_fecha, fecha_actual)


def es_completed_repair(serie: pd.Series) -> pd.Series:
    """Detecta 'Completed Repair', 'Completed', 'Repair Completed', etc."""
    return serie.fillna("").astype(str).str.lower().str.contains("complet", regex=False)


def es_canceled(serie: pd.Series) -> pd.Series:
    """Detecta 'Canceled' y 'Cancelled' (con una o dos L)."""
    return serie.fillna("").astype(str).str.lower().str.contains("cancel", regex=False)


def es_estado_cerrado(serie: pd.Series) -> pd.Series:
    """Detecta órdenes en estado Completed Repair o Canceled/Cancelled."""
    return es_completed_repair(serie) | es_canceled(serie)


def preparar_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df["Fecha_Descarga"] = pd.to_datetime(df["Fecha_Descarga"])

    # 1. Región desde columna BY original (en Parquet queda como Region.1 o segunda Region)
    if "Region.1" in df.columns:
        df["Region_Nombre"] = df["Region.1"].fillna("").astype(str).str.strip()
    else:
        reg_cols = [c for c in df.columns if c.lower().startswith("region")]
        if len(reg_cols) >= 2:
            df["Region_Nombre"] = df[reg_cols[1]].fillna("").astype(str).str.strip()
        elif len(reg_cols) == 1:
            df["Region_Nombre"] = df[reg_cols[0]].fillna("").astype(str).str.strip()
        else:
            df["Region_Nombre"] = "Sin Región"
    df["Region_Nombre"] = df["Region_Nombre"].replace(
        {"": "Sin Región", "nan": "Sin Región", "None": "Sin Región"}
    )

    # 2. Cadena Retail (H -> Retailer.1) y Tienda (Store Name)
    if "Retailer.1" in df.columns:
        df["Cadena_Retail"] = df["Retailer.1"].fillna("").astype(str).str.strip()
    elif "Retailer" in df.columns:
        df["Cadena_Retail"] = df["Retailer"].fillna("").astype(str).str.strip()
    else:
        df["Cadena_Retail"] = "Sin Cadena"
    df["Cadena_Retail"] = df["Cadena_Retail"].replace(
        {"": "Sin Cadena", "nan": "Sin Cadena", "None": "Sin Cadena"}
    )

    if "Store Name" in df.columns:
        df["Tienda_Nombre"] = df["Store Name"].fillna("").astype(str).str.strip()
    else:
        df["Tienda_Nombre"] = df["Cadena_Retail"]
    df["Tienda_Nombre"] = df["Tienda_Nombre"].replace(
        {"": "Sin Tienda", "nan": "Sin Tienda", "None": "Sin Tienda"}
    )

    # 3. Process Days limpio (excluyendo > 300 días de promedios y rangos válidos)
    df["Process_Days_Raw"] = pd.to_numeric(df.get("Process Days", np.nan), errors="coerce")
    df["Es_Error_300"] = df["Process_Days_Raw"] > 300
    df["Process_Days_Valid"] = np.where(df["Es_Error_300"], np.nan, df["Process_Days_Raw"])

    # 4. Estandarizar textos clave (incluyendo Changed by y Created By)
    defaults = {
        "In Progress": "Sin subestado",
        "Order Status": "Sin estatus",
        "Service type": "Sin tipo servicio",
        "Category": "Sin categoría",
        "Model Number": "Sin modelo",
        "Service Provider": "Sin centro",
        "Parts 1 status": "Sin repuesto",
        "Suburb": "Sin ciudad",
        "END USER NAME": "Sin cliente",
        "Changed by": "Sin usuario",
        "Created By": "Sin creador",
        "Changed on": "",
        "Notes": "",
    }
    for col, val_def in defaults.items():
        if col in df.columns:
            df[col] = (
                df[col]
                .fillna("")
                .astype(str)
                .str.strip()
                .replace({"": val_def, "nan": val_def, "None": val_def})
            )
        else:
            # Soporte si en Excel viene como "Created by" con b minúscula
            alt_col = next((c for c in df.columns if c.lower() == col.lower()), None)
            if alt_col is not None:
                df[col] = (
                    df[alt_col]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .replace({"": val_def, "nan": val_def, "None": val_def})
                )
            else:
                df[col] = val_def

    return df


@st.cache_data(ttl=300)
def cargar_datos() -> pd.DataFrame:
    if not os.path.exists(RUTA_PARQUET):
        return pd.DataFrame()
    raw = pd.read_parquet(RUTA_PARQUET)
    return preparar_dataframe(raw)


def clasificar_rango_dias(dias) -> str:
    if pd.isna(dias):
        return "Sin fecha (>300d)"
    if dias <= 4:
        return "1. <= 4 días"
    if dias < 7:
        return "2. 5 a 6 días"
    if dias < 15:
        return "3. 7 a 14 días"
    if dias < 20:
        return "4. 15 a 19 días"
    if dias < 30:
        return "5. 20 a 29 días"
    return "6. >= 30 días"


def fmt_pct_diff(diff: int, base: int) -> str:
    if base > 0:
        return f"{(diff / base) * 100:+.1f}%"
    if diff == 0:
        return "0.0%"
    return "N/A"


def fmt_pct_share(num: int, den: int) -> str:
    if den > 0:
        return f"{(num / den) * 100:.1f}%"
    return "0.0%"


def render_tarjeta_html(titulo: str, valor: str, subtitulo: str, borde_color: str, fondo_badge: str = "#f8fafc", texto_color: str = "#0f172a"):
    st.markdown(
        f"""
        <div style="
            background-color: {fondo_badge};
            border-left: 5px solid {borde_color};
            border-top: 1px solid #e2e8f0;
            border-right: 1px solid #e2e8f0;
            border-bottom: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 8px;
        ">
            <div style="font-size: 0.78rem; font-weight: 700; color: #475569; text-transform: uppercase;">{titulo}</div>
            <div style="font-size: 1.45rem; font-weight: 800; color: {texto_color}; line-height: 1.2; margin: 4px 0;">{valor}</div>
            <div style="font-size: 0.75rem; color: #334155;">{subtitulo}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def calcular_metricas_flujo_cortes(df_in: pd.DataFrame, fechas_ord: list) -> pd.DataFrame:
    """Calcula nuevos ingresos, cierres y conteos de Order Status día por día."""
    filas = []
    prev_ids = set()
    for idx, f_act in enumerate(fechas_ord):
        sub = df_in[df_in["Fecha_Descarga"] == f_act]
        act_ids = set(sub["Order ID"].unique())
        if idx == 0:
            nuevos_ids = set()
            cerrados_ids = set()
        else:
            nuevos_ids = act_ids - prev_ids
            cerrados_ids = prev_ids - act_ids

        ack_c = int((sub["Order Status"].str.lower() == "acknowledged").sum())
        asg_c = int((sub["Order Status"].str.lower() == "assigned").sum())
        cmp_c = int(es_completed_repair(sub["Order Status"]).sum())
        can_c = int(es_canceled(sub["Order Status"]).sum())

        filas.append({
            "Fecha": pd.Timestamp(f_act),
            "Fecha_Str": pd.Timestamp(f_act).strftime("%d/%m/%Y"),
            "Total_Activas": len(sub),
            "Nuevos_Ingresos": len(nuevos_ids),
            "Cerrados_Salientes": len(cerrados_ids),
            "Acknowledged": ack_c,
            "Assigned": asg_c,
            "Ack_Mas_Asg": ack_c + asg_c,
            "Completed_Repair": cmp_c,
            "Canceled": can_c,
            "Comp_Mas_Canc": cmp_c + can_c,
            "Prom_Dias": round(float(sub["Process_Days_Valid"].mean()), 1) if sub["Process_Days_Valid"].notna().any() else 0.0,
            "Criticas_15": int((sub["Process_Days_Valid"] >= 15).sum()),
        })
        prev_ids = act_ids
    return pd.DataFrame(filas)


def calcular_estancamiento_vigente(df_in: pd.DataFrame, fecha_corte_sel, exigir_nota_igual: bool) -> pd.DataFrame:
    """Calcula rachas consecutivas sin cambio de estado (y opcionalmente sin cambio de nota)."""
    if df_in.empty:
        return pd.DataFrame(columns=[
            "Order ID", "Grupo_Racha", "Fecha_Inicio", "Fecha_Ultimo", "Cortes_Iguales",
            "Estado_In_Progress", "Order_Status", "Service_Type", "Region", "Tienda",
            "Centro", "Changed_By", "Created_By", "Categoria", "Modelo", "Cliente",
            "Process_Days", "Ultima_Nota", "Dias_Sin_Cambio", "Desde"
        ])
    df_ord = df_in.sort_values(["Order ID", "Fecha_Descarga"]).copy()
    if exigir_nota_igual:
        df_ord["Clave_Estado"] = df_ord["In Progress"] + "||" + df_ord["Notes"]
    else:
        df_ord["Clave_Estado"] = df_ord["In Progress"]

    df_ord["Cambio_Estado"] = (
        df_ord["Clave_Estado"] != df_ord.groupby("Order ID")["Clave_Estado"].shift(1)
    ).astype(int)
    df_ord["Grupo_Racha"] = df_ord.groupby("Order ID")["Cambio_Estado"].cumsum()

    rachas = (
        df_ord.groupby(["Order ID", "Grupo_Racha"], as_index=False)
        .agg(
            Fecha_Inicio=("Fecha_Descarga", "min"),
            Fecha_Ultimo=("Fecha_Descarga", "max"),
            Cortes_Iguales=("Fecha_Descarga", "count"),
            Estado_In_Progress=("In Progress", "last"),
            Order_Status=("Order Status", "last"),
            Service_Type=("Service type", "last"),
            Region=("Region_Nombre", "last"),
            Tienda=("Tienda_Nombre", "last"),
            Centro=("Service Provider", "last"),
            Changed_By=("Changed by", "last"),
            Created_By=("Created By", "last"),
            Categoria=("Category", "last"),
            Modelo=("Model Number", "last"),
            Cliente=("END USER NAME", "last"),
            Process_Days=("Process_Days_Valid", "last"),
            Ultima_Nota=("Notes", "last"),
        )
    )

    vigentes = rachas[rachas["Fecha_Ultimo"] == fecha_corte_sel].copy()
    vigentes["Dias_Sin_Cambio"] = (vigentes["Fecha_Ultimo"] - vigentes["Fecha_Inicio"]).dt.days
    vigentes["Desde"] = vigentes["Fecha_Inicio"].dt.strftime("%d/%m/%Y")
    return vigentes


# ==============================================================================
# CARGA DE DATOS
# ==============================================================================
df = cargar_datos()
if df.empty:
    st.warning("No se encontró `data/hisense_historico.parquet`. Ejecuta primero tu script de consolidación.")
    st.stop()

fechas_disponibles = sorted(df["Fecha_Descarga"].unique())
fecha_ultima = fechas_disponibles[-1]
fecha_inicial_hist = fechas_disponibles[0]

# ==============================================================================
# BARRA LATERAL (FILTROS ESTRUCTURALES)
# ==============================================================================
st.sidebar.title("🎛️ Filtros Estructurales")
fecha_sel = st.sidebar.selectbox(
    "📅 Fecha de corte principal",
    options=list(reversed(fechas_disponibles)),
    format_func=lambda x: pd.Timestamp(x).strftime("%d/%m/%Y"),
)

usuarios_disp = sorted(df["Changed by"].unique())
usuarios_sel = st.sidebar.multiselect("👤 Usuario (Changed by)", options=usuarios_disp, default=[])

creadores_disp = sorted(df["Created By"].unique())
creadores_sel = st.sidebar.multiselect("✍️ Creado por (Created By)", options=creadores_disp, default=[])

regiones_disp = sorted(df["Region_Nombre"].unique())
regiones_sel = st.sidebar.multiselect("🗺️ Región (Columna BY)", options=regiones_disp, default=[])

cadenas_disp = sorted(df["Cadena_Retail"].unique())
cadenas_sel = st.sidebar.multiselect("🏬 Cadena / Retailer", options=cadenas_disp, default=[])

tiendas_disp = sorted(df["Tienda_Nombre"].unique())
tiendas_sel = st.sidebar.multiselect("🏪 Tienda (Store Name)", options=tiendas_disp, default=[])

centros_disp = sorted(df["Service Provider"].unique())
centros_sel = st.sidebar.multiselect("🔧 Centro de Servicio", options=centros_disp, default=[])

cats_disp = sorted(df["Category"].unique())
cats_sel = st.sidebar.multiselect("📦 Categoría", options=cats_disp, default=[])

modelos_disp = sorted(df["Model Number"].unique())
modelos_sel = st.sidebar.multiselect("🏷️ Modelo / Referencia", options=modelos_disp, default=[])

# Aplicar filtros estructurales de barra lateral
df_base = df.copy()
if usuarios_sel:
    df_base = df_base[df_base["Changed by"].isin(usuarios_sel)]
if creadores_sel:
    df_base = df_base[df_base["Created By"].isin(creadores_sel)]
if regiones_sel:
    df_base = df_base[df_base["Region_Nombre"].isin(regiones_sel)]
if cadenas_sel:
    df_base = df_base[df_base["Cadena_Retail"].isin(cadenas_sel)]
if tiendas_sel:
    df_base = df_base[df_base["Tienda_Nombre"].isin(tiendas_sel)]
if centros_sel:
    df_base = df_base[df_base["Service Provider"].isin(centros_sel)]
if cats_sel:
    df_base = df_base[df_base["Category"].isin(cats_sel)]
if modelos_sel:
    df_base = df_base[df_base["Model Number"].isin(modelos_sel)]

# ==============================================================================
# ENCABEZADO Y FILTROS INTERNOS DENTRO DE LA HOJA (IN PROGRESS, STATUS, SERVICE TYPE)
# ==============================================================================
st.title("📊 Torre de Control Operativo - Órdenes de Servicio Hisense")

idx_sel = fechas_disponibles.index(fecha_sel)
fecha_prev = fechas_disponibles[idx_sel - 1] if idx_sel > 0 else None
dias_cal_prev = (pd.Timestamp(fecha_sel) - pd.Timestamp(fecha_prev)).days if fecha_prev is not None else 0
dias_hab_prev = calcular_dias_habiles(fecha_prev, fecha_sel) if fecha_prev is not None else 0
fecha_7d, dias_cal_7d = buscar_corte_calendario_cercano(fecha_sel, fechas_disponibles, 7)
fecha_15d, dias_hab_15d = buscar_corte_habil_cercano(fecha_sel, fechas_disponibles, 15)

st.caption(
    f"Corte activo: **{pd.Timestamp(fecha_sel).strftime('%d/%m/%Y')}** | "
    f"Corte anterior: **{pd.Timestamp(fecha_prev).strftime('%d/%m/%Y') if fecha_prev is not None else 'N/A'}** | "
    f"Corte ~7d atrás: **{pd.Timestamp(fecha_7d).strftime('%d/%m/%Y') if fecha_7d is not None else 'N/A'}** ({dias_cal_7d}d cal.) | "
    f"Corte inicial: **{pd.Timestamp(fecha_inicial_hist).strftime('%d/%m/%Y')}**"
)

# Panel de filtros rápidos DENTRO de la hoja
with st.container():
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.6, 1.2, 1.2, 1.1])
    with f_col1:
        ip_opciones = sorted(df_base["In Progress"].unique())
        ip_sel = st.multiselect(
            "🔎 Filtro en hoja: In Progress (Subestado)",
            options=ip_opciones,
            default=[],
            placeholder="Todos los estados In Progress...",
        )
    with f_col2:
        os_opciones = sorted(df_base["Order Status"].unique())
        os_default = [
            op for op in os_opciones
            if str(op).strip().lower() in {"acknowledged", "assigned"}
        ]
        os_sel = st.multiselect(
            "📌 Filtro en hoja: Order Status",
            options=os_opciones,
            default=os_default,
            placeholder="Todos los Order Status...",
        )
    with f_col3:
        st_opciones = sorted(df_base["Service type"].unique())
        st_sel = st.multiselect(
            "🚚 Filtro en hoja: Service Type",
            options=st_opciones,
            default=[],
            placeholder="Todos los Service Type...",
        )
    with f_col4:
        ref_comp = st.selectbox(
            "⚖️ Comparar tarjetas vs.:",
            options=[
                "Día anterior disponible",
                "Corte cercano ~7 días atrás",
                "Corte inicial disponible",
            ],
        )

# Aplicar filtros internos de la hoja
df_filtrado = df_base.copy()
if ip_sel:
    df_filtrado = df_filtrado[df_filtrado["In Progress"].isin(ip_sel)]
if os_sel:
    df_filtrado = df_filtrado[df_filtrado["Order Status"].isin(os_sel)]
if st_sel:
    df_filtrado = df_filtrado[df_filtrado["Service type"].isin(st_sel)]

# Determinar fecha de comparación elegida
if ref_comp == "Día anterior disponible":
    fecha_comp = fecha_prev
    etiqueta_comp = f"vs. {pd.Timestamp(fecha_comp).strftime('%d/%m/%Y')}" if fecha_comp is not None else "Sin corte previo"
elif ref_comp == "Corte cercano ~7 días atrás":
    fecha_comp = fecha_7d
    etiqueta_comp = f"vs. {pd.Timestamp(fecha_comp).strftime('%d/%m/%Y')} ({dias_cal_7d}d)" if fecha_comp is not None else "Sin corte previo"
else:
    fecha_comp = fecha_inicial_hist if pd.Timestamp(fecha_inicial_hist) < pd.Timestamp(fecha_sel) else None
    etiqueta_comp = f"vs. Inicial {pd.Timestamp(fecha_comp).strftime('%d/%m/%Y')}" if fecha_comp is not None else "Sin corte previo"

df_corte = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_sel].copy()
df_comp = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_comp].copy() if fecha_comp is not None else pd.DataFrame(columns=df_filtrado.columns)

# ==============================================================================
# PESTAÑAS PRINCIPALES (9 PESTAÑAS - INCLUYE RESUMEN GERENCIAL FINAL)
# ==============================================================================
(
    tab_resumen,
    tab_nuevos,
    tab_tiendas,
    tab_regiones,
    tab_estancados,
    tab_traza,
    tab_estancados_usr,
    tab_diagnostico,
    tab_gerencial_final,
) = st.tabs([
    "🏠 Resumen Ejecutivo y Alertas",
    "📥 Nuevos Ingresos y Cierres (1d / 7d / Inicial)",
    "🏪 Análisis por Tienda / Retail",
    "🗺️ Análisis por Región (BY)",
    "⏳ Estancamiento (>4, >5, >7 días)",
    "🔎 Trazabilidad por Orden",
    "👤 Estancamiento por Usuario (Changed by)",
    "📋 Diagnóstico y Resumen de Órdenes",
    "🏆 Resumen Gerencial Final",
])

# ==============================================================================
# TAB 1: RESUMEN EJECUTIVO, ORDER STATUS, IN PROGRESS, ANTIGÜEDAD Y SERVICE TYPE
# ==============================================================================
with tab_resumen:
    st.subheader(f"1. Estado General de Órdenes (`Order Status`) — {etiqueta_comp}")

    def contar_status(df_sub: pd.DataFrame, nombre_st: str) -> int:
        if df_sub.empty:
            return 0
        if nombre_st.lower() == "completed repair":
            return int(es_completed_repair(df_sub["Order Status"]).sum())
        if nombre_st.lower() == "canceled":
            return int(es_canceled(df_sub["Order Status"]).sum())
        return int((df_sub["Order Status"].str.lower() == nombre_st.lower()).sum())

    tot_act = len(df_corte)
    tot_prev = len(df_comp)

    ack_act, ack_prev = contar_status(df_corte, "Acknowledged"), contar_status(df_comp, "Acknowledged")
    asg_act, asg_prev = contar_status(df_corte, "Assigned"), contar_status(df_comp, "Assigned")
    can_act, can_prev = contar_status(df_corte, "Canceled"), contar_status(df_comp, "Canceled")
    cmp_act, cmp_prev = contar_status(df_corte, "Completed Repair"), contar_status(df_comp, "Completed Repair")

    prom_act = float(df_corte["Process_Days_Valid"].mean()) if df_corte["Process_Days_Valid"].notna().any() else 0.0
    prom_prev = float(df_comp["Process_Days_Valid"].mean()) if (not df_comp.empty and df_comp["Process_Days_Valid"].notna().any()) else 0.0
    errores_300_act = int(df_corte["Es_Error_300"].sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Total ODS en Base",
        f"{tot_act:,}",
        delta=f"{tot_act - tot_prev:+d} {etiqueta_comp}" if fecha_comp is not None else None,
        delta_color="inverse",
    )
    k2.metric(
        "Acknowledged",
        f"{ack_act:,}",
        delta=f"{ack_act - ack_prev:+d}" if fecha_comp is not None else None,
        delta_color="inverse",
    )
    k3.metric(
        "Assigned",
        f"{asg_act:,}",
        delta=f"{asg_act - asg_prev:+d}" if fecha_comp is not None else None,
        delta_color="inverse",
    )
    k4.metric(
        "Completed Repair",
        f"{cmp_act:,}",
        delta=f"{cmp_act - cmp_prev:+d}" if fecha_comp is not None else None,
        delta_color="normal",
    )
    k5.metric(
        "Canceled",
        f"{can_act:,}",
        delta=f"{can_act - can_prev:+d}" if fecha_comp is not None else None,
        delta_color="inverse",
    )
    k6.metric(
        "Prom. Días (<=300d)",
        f"{prom_act:.1f} d",
        delta=f"{prom_act - prom_prev:+.1f} d" if fecha_comp is not None else None,
        delta_color="inverse",
        help=f"Excluye {errores_300_act} registro(s) con >300 días (error fecha SAP).",
    )

    if errores_300_act > 0:
        st.caption(
            f"ℹ️ Nota de calidad de dato: Se excluyeron **{errores_300_act}** registro(s) con `Process Days > 300` (valor atípico SAP 739962) del cálculo del promedio de días."
        )

    st.subheader("2. Semáforo de Antigüedad (`Process Days` válidos <= 300d)")
    dias_v = df_corte["Process_Days_Valid"]
    dias_v_comp = df_comp["Process_Days_Valid"] if not df_comp.empty else pd.Series(dtype=float)

    umbrales = [
        ("<= 4 DÍAS (ÓPTIMO)", int((dias_v <= 4).sum()), int((dias_v_comp <= 4).sum()) if len(dias_v_comp) else None, "#16a34a", "#f0fdf4", "#14532d", True),
        (">= 5 DÍAS (SEGUIMIENTO)", int((dias_v >= 5).sum()), int((dias_v_comp >= 5).sum()) if len(dias_v_comp) else None, "#0284c7", "#f0f9ff", "#0c4a6e", False),
        (">= 7 DÍAS (ALERTA)", int((dias_v >= 7).sum()), int((dias_v_comp >= 7).sum()) if len(dias_v_comp) else None, "#d97706", "#fffbeb", "#78350f", False),
        (">= 15 DÍAS (CRÍTICO)", int((dias_v >= 15).sum()), int((dias_v_comp >= 15).sum()) if len(dias_v_comp) else None, "#ea580c", "#fff7ed", "#7c2d12", False),
        (">= 20 DÍAS (MUY CRÍTICO)", int((dias_v >= 20).sum()), int((dias_v_comp >= 20).sum()) if len(dias_v_comp) else None, "#dc2626", "#fef2f2", "#7f1d1d", False),
        (">= 30 DÍAS (EXTREMO)", int((dias_v >= 30).sum()), int((dias_v_comp >= 30).sum()) if len(dias_v_comp) else None, "#881337", "#fff1f2", "#4c0519", False),
    ]

    cols_umb = st.columns(6)
    for col_ui, (tit, val_act, val_ant, b_col, f_col, t_col, es_bueno) in zip(cols_umb, umbrales):
        with col_ui:
            pct = (val_act / max(tot_act, 1)) * 100
            if val_ant is not None:
                diff = val_act - val_ant
                flecha = "🟢" if ((diff >= 0 and es_bueno) or (diff <= 0 and not es_bueno)) else "🔴"
                sub = f"{pct:.1f}% del total | {flecha} {diff:+d} vs. ref."
            else:
                sub = f"{pct:.1f}% del total"
            render_tarjeta_html(tit, f"{val_act:,}", sub, b_col, f_col, t_col)

    st.subheader("3. Distribución por Subestado (`In Progress`)")
    ip_counts = df_corte["In Progress"].value_counts()
    ip_comp_counts = df_comp["In Progress"].value_counts() if not df_comp.empty else pd.Series(dtype=int)

    top_ips = ip_counts.head(6)
    if not top_ips.empty:
        cols_ip = st.columns(len(top_ips))
        for col_ui, (ip_name, cnt_ip) in zip(cols_ip, top_ips.items()):
            prev_ip = int(ip_comp_counts.get(ip_name, 0)) if not df_comp.empty else None
            diff_ip = f"{cnt_ip - prev_ip:+d} vs. ref." if prev_ip is not None else f"{cnt_ip / max(tot_act, 1) * 100:.1f}%"
            col_ui.metric(ip_name, f"{cnt_ip:,}", delta=diff_ip, delta_color="off")

    st.subheader("4. Síntesis Gerencial: Avances, Oportunidades y Riesgos")
    ids_act_set = set(df_corte["Order ID"].unique())
    ids_prev_set = set(df_comp["Order ID"].unique()) if not df_comp.empty else set()
    cerradas_entre_cortes = len(ids_prev_set - ids_act_set) if not df_comp.empty else 0

    top_reg_crit = (
        df_corte[df_corte["Process_Days_Valid"] >= 15]["Region_Nombre"].value_counts().head(2).to_dict()
    )
    top_tda_crit = (
        df_corte[df_corte["Process_Days_Valid"] >= 15]["Tienda_Nombre"].value_counts().head(2).to_dict()
    )
    top_mod_crit = (
        df_corte[df_corte["Process_Days_Valid"] >= 15]["Model Number"].value_counts().head(2).to_dict()
    )

    c_av, c_op, c_ri = st.columns(3)
    with c_av:
        st.success(
            f"**✅ AVANCES Y CIERRES**\n\n"
            f"- **{cerradas_entre_cortes:,}** órdenes salieron/cerraron frente al corte de comparación.\n"
            f"- **{cmp_act:,}** casos en estado *Completed Repair* en el corte.\n"
            f"- **{int((dias_v <= 4).sum()):,}** órdenes (**{(dias_v <= 4).sum() / max(tot_act, 1) * 100:.1f}%**) se mantienen en rango óptimo (`<= 4 días`)."
        )
    with c_op:
        st.info(
            f"**🎯 OPORTUNIDADES DE GESTIÓN**\n\n"
            f"- **{asg_act:,}** órdenes siguen en *Assigned* pendientes de aceptación/avance.\n"
            f"- **{int(((dias_v >= 7) & (dias_v < 15)).sum()):,}** casos en zona de alerta (`7 a 14 días`) rescatables antes de vencer.\n"
            f"- **{int((df_corte['Parts 1 status'].str.lower() == 'open').sum()):,}** órdenes con repuesto abierto (`Parts 1 status = Open`)."
        )
    with c_ri:
        st.error(
            f"**🚨 RIESGOS PRIORITARIOS (>= 15 DÍAS)**\n\n"
            f"- **{int((dias_v >= 15).sum()):,}** órdenes críticas (`>= 15d`) y **{int((dias_v >= 20).sum()):,}** con `>= 20 días`.\n"
            f"- Regiones críticas: **{top_reg_crit if top_reg_crit else 'Sin casos'}**.\n"
            f"- Tiendas / Modelos críticos: **{top_tda_crit if top_tda_crit else 'Sin casos'}** | **{top_mod_crit if top_mod_crit else 'Sin casos'}**."
        )

    st.subheader("5. Análisis por `Service Type`, Categorías y Modelos")
    col_st, col_cat = st.columns(2)

    with col_st:
        st.markdown("**Desempeño por `Service Type` (Días tomados de `Process Days` <= 300d)**")
        res_st = (
            df_corte.groupby("Service type", as_index=False)
            .agg(
                Ordenes=("Order ID", "count"),
                Prom_Dias=("Process_Days_Valid", "mean"),
                Menor_Igual_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
                Alerta_7d=("Process_Days_Valid", lambda s: int((s >= 7).sum())),
                Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
            )
            .sort_values("Ordenes", ascending=False)
        )
        res_st["Prom_Dias"] = res_st["Prom_Dias"].round(1)
        fig_st = px.bar(
            res_st,
            x="Service type",
            y="Ordenes",
            color="Prom_Dias",
            text="Ordenes",
            color_continuous_scale="Blues",
            title="Volumen y Promedio de Días por Service Type",
        )
        fig_st.update_layout(height=310, margin=dict(t=35, b=10))
        st.plotly_chart(fig_st, use_container_width=True)
        st.dataframe(res_st, use_container_width=True, hide_index=True)

    with col_cat:
        st.markdown("**Desempeño por Categoría de Producto**")
        res_cat = (
            df_corte.groupby("Category", as_index=False)
            .agg(
                Ordenes=("Order ID", "count"),
                Prom_Dias=("Process_Days_Valid", "mean"),
                Alerta_7d=("Process_Days_Valid", lambda s: int((s >= 7).sum())),
                Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
                Criticas_20d=("Process_Days_Valid", lambda s: int((s >= 20).sum())),
            )
            .sort_values("Ordenes", ascending=False)
        )
        res_cat["Prom_Dias"] = res_cat["Prom_Dias"].round(1)
        fig_cat = px.bar(
            res_cat,
            x="Category",
            y=["Ordenes", "Alerta_7d", "Criticas_15d"],
            barmode="group",
            title="Órdenes Activas vs. Alertas por Categoría",
        )
        fig_cat.update_layout(height=310, margin=dict(t=35, b=10))
        st.plotly_chart(fig_cat, use_container_width=True)
        st.dataframe(res_cat, use_container_width=True, hide_index=True)

    st.markdown("**Top 15 Modelos / Referencias con Mayor Volumen y Criticidad**")
    res_mod = (
        df_corte.groupby(["Model Number", "Category"], as_index=False)
        .agg(
            Ordenes=("Order ID", "count"),
            Prom_Dias=("Process_Days_Valid", "mean"),
            Alerta_7d=("Process_Days_Valid", lambda s: int((s >= 7).sum())),
            Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
            Criticas_20d=("Process_Days_Valid", lambda s: int((s >= 20).sum())),
        )
        .sort_values(by=["Criticas_15d", "Ordenes"], ascending=[False, False])
        .head(15)
    )
    res_mod["Prom_Dias"] = res_mod["Prom_Dias"].round(1)
    c_m1, c_m2 = st.columns([1.2, 1.3])
    with c_m1:
        fig_mod = px.bar(
            res_mod.head(10),
            x="Ordenes",
            y="Model Number",
            color="Criticas_15d",
            orientation="h",
            text="Ordenes",
            color_continuous_scale="OrRd",
            title="Top 10 Referencias (Color = Críticas >= 15d)",
        )
        fig_mod.update_layout(height=360, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
        st.plotly_chart(fig_mod, use_container_width=True)
    with c_m2:
        st.subheader("6. Detalle de Órdenes por Semáforo de Antigüedad (Notas y Resumen de Interacciones)")

    def construir_resumen_notas_interacciones(
        df_objetivo: pd.DataFrame,
        df_hist_full: pd.DataFrame,
        fecha_corte_sel,
    ) -> pd.DataFrame:
        import re

        cols_meta = [
            "Resumen_Notas_Interacciones",
            "Dias_Sin_Cambio_Sub",
            "Solo_SRV_Portal",
            "Nota_Sin_Cambio_Hist",
            "Temas_Detectados",
            "N_Cortes_Hist",
        ]
        if df_objetivo.empty:
            return pd.DataFrame(columns=cols_meta)

        ids_obj = set(df_objetivo["Order ID"].unique())
        fecha_lim = pd.Timestamp(fecha_corte_sel)
        hist_sub = (
            df_hist_full[
                (df_hist_full["Order ID"].isin(ids_obj))
                & (df_hist_full["Fecha_Descarga"] <= fecha_lim)
            ]
            .sort_values(["Order ID", "Fecha_Descarga"])
            .copy()
        )
        grupos_hist = {oid: g for oid, g in hist_sub.groupby("Order ID", sort=False)}

        reglas_tema = [
            (r"molest|enojad|pondra dp|derecho de petici|\bsic\b|queja|reclamo|inconform|demanda|no tiene cobertura", "Riesgo cliente/DP/SIC"),
            (r"rma|carta cambio|autoriza cambio|cambio del producto|devoluci[oó]n|reembolso|refund|nota cr[eé]dito", "Trámite RMA/Cambio"),
            (r"producto reparado|cargar las evidencias|cierre de la ods|pendiente cierre|listo para entrega", "Reparado pend. evidencias/cierre"),
            (r"no disponible en inventario|sin stock|agotad|espera de que llegue|pendiente pedido|demora en despacho|backorder", "Demora/sin stock repuesto"),
            (r"no contesta|no responde|buz[oó]n|ilocalizable|cliente ausente|sin contacto", "Sin contacto cliente"),
            (r"validaci[oó]n|aprobaci[oó]n|free of charge|\bfoc\b|garant[ií]a", "Validación/aprobación"),
            (r"visita|agend|programad|reprogram", "Gestión de visita/agenda"),
            (r"open cell|compresor|tarjeta|main\b|display|panel|pantalla|diagn[oó]stic", "Hallazgo técnico/parte"),
        ]

        filas_meta = []
        for _, row in df_objetivo.iterrows():
            oid = row["Order ID"]
            nota_act = str(row.get("Notes", "") or "").strip()
            parts_act = str(row.get("Parts 1 status", "") or "").strip()
            estatus_act = str(row.get("Order Status", "") or "").strip()
            subestado_act = str(row.get("In Progress", "") or "").strip()
            usr_act = str(row.get("Changed by", "") or "").strip()

            g = grupos_hist.get(oid)
            notas_unicas = []
            if g is not None and not g.empty:
                for n_val in g["Notes"].fillna("").astype(str).str.strip().tolist():
                    if n_val and n_val not in notas_unicas:
                        notas_unicas.append(n_val)
            texto_analisis = " \n ".join(notas_unicas) if notas_unicas else nota_act
            texto_low = texto_analisis.lower()

            partes = []

            # 1. Temas clave detectados en las notas (actual + historial)
            temas = [etq for pat, etq in reglas_tema if re.search(pat, texto_low)]
            if temas:
                partes.append("Temas: " + ", ".join(temas))

            # 2. Lectura de la nota actual
            lineas_nota = [ln.strip() for ln in re.split(r"[\r\n]+", nota_act) if ln.strip()]
            if not nota_act and not notas_unicas:
                partes.append("Sin notas registradas")
            elif lineas_nota:
                ultima_ln = re.sub(r"\s+", " ", lineas_nota[-1])
                recorte = ultima_ln[:95] + ("..." if len(ultima_ln) > 95 else "")
                if len(lineas_nota) > 1:
                    partes.append(f"Última nota ({len(lineas_nota)} líneas): {recorte}")
                elif not temas:
                    partes.append(f"Nota: {recorte}")
            elif notas_unicas:
                nota_prev = re.sub(r"\s+", " ", notas_unicas[-1])
                partes.append(f"Nota previa: {nota_prev[:80]}{'...' if len(nota_prev) > 80 else ''}")

            # 3. Alertas operativas vigentes
            if parts_act.lower() == "open":
                partes.append("Repuesto Open")
            elif parts_act.lower() == "free of charge":
                partes.append("Parte Free of Charge")
            if estatus_act.lower() == "assigned":
                partes.append("Pend. aceptar (Assigned)")

            # 4. Evolución e interacciones entre cortes
            dias_sin_cambio = 0
            solo_srv = usr_act.upper() == "SRV_PORTAL"
            nota_sin_cambio = False
            n_cortes = 1

            if g is not None and not g.empty:
                n_cortes = len(g)
                if n_cortes > 1:
                    estados_seq = g["In Progress"].astype(str).tolist()
                    seq_unicos = [estados_seq[0]]
                    for st_val in estados_seq[1:]:
                        if st_val != seq_unicos[-1]:
                            seq_unicos.append(st_val)

                    fecha_ini_racha = g["Fecha_Descarga"].iloc[-1]
                    for i in range(n_cortes - 1, -1, -1):
                        if str(g["In Progress"].iloc[i]) == subestado_act:
                            fecha_ini_racha = g["Fecha_Descarga"].iloc[i]
                        else:
                            break
                    dias_sin_cambio = int((fecha_lim - pd.Timestamp(fecha_ini_racha)).days)

                    n_notas_hist = len(notas_unicas)
                    usuarios_seq = [
                        u for u in dict.fromkeys(g["Changed by"].astype(str).tolist())
                        if u and u.lower() != "sin usuario"
                    ]

                    if len(seq_unicos) > 1:
                        partes.append(f"Flujo ({n_cortes} cortes): {' → '.join(seq_unicos[-3:])}")
                    else:
                        partes.append(f"Sin cambio subestado en {n_cortes} cortes ({dias_sin_cambio}d)")

                    if n_notas_hist == 0:
                        partes.append("0 notas en cortes")
                        nota_sin_cambio = True
                    elif n_notas_hist == 1:
                        partes.append("Nota sin cambio")
                        nota_sin_cambio = True
                    else:
                        partes.append(f"{n_notas_hist} notas distintas")

                    if usuarios_seq == ["SRV_PORTAL"]:
                        partes.append("Solo SRV_PORTAL")
                        solo_srv = True
                    else:
                        solo_srv = False
                        if len(usuarios_seq) > 1:
                            partes.append(f"Usuarios: {' → '.join(usuarios_seq[-3:])}")
                else:
                    partes.append("1 corte observado")
                    if solo_srv:
                        partes.append("Solo SRV_PORTAL")

            filas_meta.append({
                "Resumen_Notas_Interacciones": " | ".join(partes),
                "Dias_Sin_Cambio_Sub": dias_sin_cambio,
                "Solo_SRV_Portal": solo_srv,
                "Nota_Sin_Cambio_Hist": nota_sin_cambio,
                "Temas_Detectados": ", ".join(temas),
                "N_Cortes_Hist": n_cortes,
            })

        return pd.DataFrame(filas_meta, index=df_objetivo.index)

    def generar_excel_semaforo(
        df_export: pd.DataFrame,
        col_labels: dict,
        titulo_rango: str,
        fecha_corte_str: str,
        kpis_resumen: list,
        hallazgos_txt: list,
        acciones_txt: list,
    ) -> bytes:
        import io
        import re
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        def limpiar_texto_excel(valor):
            if pd.isna(valor):
                return ""
            txt = str(valor)
            return re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", "", txt)

        wb = Workbook()

        # ---------- HOJA 1: DETALLE EXACTO (FORMATO LIMPIO COMO EN PANTALLA) ----------
        ws = wb.active
        ws.title = "Detalle Órdenes"
        ws.views.sheetView[0].showGridLines = False

        fill_header = PatternFill("solid", fgColor="F1F5F9")
        fill_zebra = PatternFill("solid", fgColor="F8FAFC")
        fill_white = PatternFill("solid", fgColor="FFFFFF")
        border_thin = Side(border_style="thin", color="E2E8F0")
        border_head_bottom = Side(border_style="medium", color="CBD5E1")

        font_header = Font(name="Calibri", size=10, bold=True, color="475569")
        font_cell = Font(name="Calibri", size=10, bold=False, color="0F172A")

        borde_celda = Border(left=border_thin, right=border_thin, top=border_thin, bottom=border_thin)
        borde_header = Border(left=border_thin, right=border_thin, top=border_thin, bottom=border_head_bottom)

        cols_df = list(df_export.columns)
        cols_num_derecha = {"Process_Days_Valid"}
        cols_wrap = {"Notes", "Resumen_Notas_Interacciones", "Service Provider", "Tienda_Nombre"}

        anchos_base = {
            "Order ID": 14,
            "Process_Days_Valid": 18,
            "Order Status": 15,
            "In Progress": 19,
            "Parts 1 status": 16,
            "Changed by": 15,
            "Created By": 15,
            "Changed on": 20,
            "Region_Nombre": 17,
            "Tienda_Nombre": 30,
            "Service Provider": 32,
            "Service type": 14,
            "Category": 11,
            "Model Number": 16,
            "END USER NAME": 24,
            "Notes": 54,
            "Resumen_Notas_Interacciones": 58,
        }

        ws.row_dimensions[1].height = 26
        for col_idx, col_name in enumerate(cols_df, start=1):
            label = col_labels.get(col_name, col_name)
            celda = ws.cell(row=1, column=col_idx, value=label)
            celda.font = font_header
            celda.fill = fill_header
            celda.border = borde_header
            celda.alignment = Alignment(
                horizontal="right" if col_name in cols_num_derecha else "left",
                vertical="center",
                wrap_text=True,
            )

        anchos_calc = [anchos_base.get(c, max(14, min(32, len(col_labels.get(c, c)) + 4))) for c in cols_df]
        for row_idx, (_, row_vals) in enumerate(df_export.iterrows(), start=2):
            fill_fila = fill_white if row_idx % 2 == 0 else fill_zebra
            max_lineas = 1
            for col_idx, col_name in enumerate(cols_df, start=1):
                raw_v = row_vals[col_name]
                celda = ws.cell(row=row_idx, column=col_idx)
                celda.font = font_cell
                celda.fill = fill_fila
                celda.border = borde_celda

                if col_name == "Process_Days_Valid":
                    if pd.notna(raw_v):
                        num_val = float(raw_v)
                        celda.value = int(num_val) if num_val.is_integer() else round(num_val, 1)
                        celda.number_format = "0" if num_val.is_integer() else "0.0"
                    else:
                        celda.value = ""
                    celda.alignment = Alignment(horizontal="right", vertical="top")
                elif col_name == "Order ID":
                    txt_id = limpiar_texto_excel(raw_v)
                    celda.value = txt_id
                    celda.data_type = "s"
                    celda.number_format = "@"
                    celda.alignment = Alignment(horizontal="right", vertical="top")
                else:
                    txt_val = limpiar_texto_excel(raw_v)
                    celda.value = txt_val
                    celda.data_type = "s"
                    celda.number_format = "@"
                    usa_wrap = col_name in cols_wrap
                    celda.alignment = Alignment(horizontal="left", vertical="top", wrap_text=usa_wrap)
                    if usa_wrap and txt_val:
                        w_col = max(anchos_calc[col_idx - 1], 16)
                        lineas_est = 0
                        for ln in txt_val.splitlines() or [txt_val]:
                            lineas_est += max(1, (len(ln) + int(w_col) - 2) // max(int(w_col) - 2, 1))
                        if lineas_est > max_lineas:
                            max_lineas = lineas_est
                    elif len(txt_val) + 3 > anchos_calc[col_idx - 1] and col_name not in cols_wrap:
                        anchos_calc[col_idx - 1] = min(38, len(txt_val) + 3)

            ws.row_dimensions[row_idx].height = min(145, max(20, max_lineas * 14.5))

        for col_idx, ancho in enumerate(anchos_calc, start=1):
            ws.column_dimensions[get_column_letter(col_idx)].width = ancho

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols_df))}{len(df_export) + 1}"

        # ---------- HOJA 2: RESUMEN Y ANÁLISIS DEL RANGO SELECCIONADO ----------
        ws_res = wb.create_sheet(title="Resumen y Análisis")
        ws_res.views.sheetView[0].showGridLines = False

        fill_titulo = PatternFill("solid", fgColor="0F172A")
        fill_sec_warn = PatternFill("solid", fgColor="FFFBEB")
        fill_sec_info = PatternFill("solid", fgColor="EFF6FF")
        font_titulo = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
        font_sub = Font(name="Calibri", size=10, bold=True, color="334155")
        font_sec_warn = Font(name="Calibri", size=11, bold=True, color="92400E")
        font_sec_info = Font(name="Calibri", size=11, bold=True, color="1E40AF")

        def escribir_bloque_lista(fila_ini: int, titulo_sec: str, items: list, f_font, f_fill) -> int:
            ws_res.merge_cells(start_row=fila_ini, start_column=1, end_row=fila_ini, end_column=2)
            ch = ws_res.cell(row=fila_ini, column=1, value=titulo_sec)
            ch.font = f_font
            ch.fill = f_fill
            ch.border = borde_celda
            ws_res.cell(row=fila_ini, column=2).border = borde_celda
            ws_res.row_dimensions[fila_ini].height = 24
            r_next = fila_ini + 1

            for item in items:
                ws_res.merge_cells(start_row=r_next, start_column=1, end_row=r_next, end_column=2)
                txt_limpio = limpiar_texto_excel(item)
                ci = ws_res.cell(row=r_next, column=1, value=txt_limpio)
                ci.font = font_cell
                ci.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                ci.border = borde_celda
                ws_res.cell(row=r_next, column=2).border = borde_celda
                lineas_est = sum(max(1, (len(ln) + 109) // 110) for ln in (txt_limpio.splitlines() or [txt_limpio]))
                ws_res.row_dimensions[r_next].height = max(20, lineas_est * 15)
                r_next += 1
            return r_next

        ws_res.merge_cells("A1:B1")
        c_t = ws_res["A1"]
        c_t.value = f"Resumen y Análisis — Rango {titulo_rango} (Corte {fecha_corte_str})"
        c_t.font = font_titulo
        c_t.fill = fill_titulo
        c_t.alignment = Alignment(horizontal="left", vertical="center")
        ws_res.row_dimensions[1].height = 28

        r_cur = 3
        for col_i, h_lbl in [(1, "Indicador"), (2, "Valor")]:
            hc = ws_res.cell(row=r_cur, column=col_i, value=h_lbl)
            hc.font = font_header
            hc.fill = fill_header
            hc.border = borde_header
        ws_res.row_dimensions[r_cur].height = 22
        r_cur += 1

        for k_lbl, k_val in kpis_resumen:
            ck = ws_res.cell(row=r_cur, column=1, value=limpiar_texto_excel(k_lbl))
            cv = ws_res.cell(row=r_cur, column=2, value=limpiar_texto_excel(k_val))
            ck.font = font_sub
            cv.font = font_cell
            ck.border = borde_celda
            cv.border = borde_celda
            cv.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            ws_res.row_dimensions[r_cur].height = 20
            r_cur += 1

        r_cur += 1
        r_cur = escribir_bloque_lista(r_cur, "¿Qué está pasando con estas órdenes?", hallazgos_txt, font_sec_warn, fill_sec_warn)
        r_cur += 1
        escribir_bloque_lista(r_cur, "¿Qué se recomienda realizar?", acciones_txt, font_sec_info, fill_sec_info)

        ws_res.column_dimensions["A"].width = 34
        ws_res.column_dimensions["B"].width = 88

        buffer = io.BytesIO()
        wb.save(buffer)
        buffer.seek(0)
        return buffer.getvalue()

    filtro_sem = st.radio(
        "Selecciona el rango del Semáforo (`Process Days` válidos <= 300d):",
        options=["Todas", "<= 4 días", ">= 5 días", ">= 7 días", ">= 15 días", ">= 20 días", ">= 30 días"],
        index=3,
        horizontal=True,
        key="radio_resumen_semaforo",
    )

    df_sem = df_corte.copy()
    if filtro_sem == "<= 4 días":
        df_sem = df_sem[df_sem["Process_Days_Valid"] <= 4].copy()
    elif filtro_sem == ">= 5 días":
        df_sem = df_sem[df_sem["Process_Days_Valid"] >= 5].copy()
    elif filtro_sem == ">= 7 días":
        df_sem = df_sem[df_sem["Process_Days_Valid"] >= 7].copy()
    elif filtro_sem == ">= 15 días":
        df_sem = df_sem[df_sem["Process_Days_Valid"] >= 15].copy()
    elif filtro_sem == ">= 20 días":
        df_sem = df_sem[df_sem["Process_Days_Valid"] >= 20].copy()
    elif filtro_sem == ">= 30 días":
        df_sem = df_sem[df_sem["Process_Days_Valid"] >= 30].copy()

    if df_sem.empty:
        st.success(f"No hay órdenes para el filtro **{filtro_sem}** con los filtros activos.")
    else:
        df_sem_sorted = df_sem.sort_values(
            by="Process_Days_Valid", ascending=False, na_position="last"
        ).copy()
        meta_sem = construir_resumen_notas_interacciones(df_sem_sorted, df, fecha_sel)
        df_sem_sorted["Resumen_Notas_Interacciones"] = meta_sem["Resumen_Notas_Interacciones"]

        # ---------- RESUMEN Y ANÁLISIS DINÁMICO DEL RANGO SELECCIONADO ----------
        n_sem = len(df_sem_sorted)
        pct_sem = (n_sem / max(len(df_corte), 1)) * 100
        prom_sem = float(df_sem_sorted["Process_Days_Valid"].mean()) if df_sem_sorted["Process_Days_Valid"].notna().any() else 0.0
        max_sem = int(df_sem_sorted["Process_Days_Valid"].max()) if df_sem_sorted["Process_Days_Valid"].notna().any() else 0

        rep_open_sem = int((df_sem_sorted["Parts 1 status"].str.lower() == "open").sum())
        rep_foc_sem = int((df_sem_sorted["Parts 1 status"].str.lower() == "free of charge").sum())
        asg_sem = int((df_sem_sorted["Order Status"].str.lower() == "assigned").sum())
        quietas_4_sem = int((meta_sem["Dias_Sin_Cambio_Sub"] > 4).sum())
        solo_srv_sem = int(meta_sem["Solo_SRV_Portal"].sum())
        nota_igual_sem = int(meta_sem["Nota_Sin_Cambio_Hist"].sum())

        temas_low_sem = meta_sem["Temas_Detectados"].fillna("").str.lower()
        sin_inv_sem = int(temas_low_sem.str.contains("demora/sin stock", regex=False).sum())
        rma_sem = int(temas_low_sem.str.contains("trámite rma/cambio", regex=False).sum())
        rep_pend_sem = int(temas_low_sem.str.contains("reparado pend", regex=False).sum())
        riesgo_cli_sem = int(temas_low_sem.str.contains("riesgo cliente/dp/sic", regex=False).sum())
        sin_contacto_sem = int(temas_low_sem.str.contains("sin contacto cliente", regex=False).sum())
        mask_val = df_sem_sorted["In Progress"].str.lower().str.contains("validat|refund", regex=True)
        validacion_sem = int(mask_val.sum())
        mask_foc_val = (df_sem_sorted["Parts 1 status"].str.lower() == "free of charge") | mask_val
        n_foc_val = int(mask_foc_val.sum())
        sin_nota_sem = int((df_sem_sorted["Notes"].fillna("").str.strip() == "").sum())

        ids_rep_open = df_sem_sorted.loc[df_sem_sorted["Parts 1 status"].str.lower() == "open", "Order ID"].astype(str).head(6).tolist()
        ids_foc_val = df_sem_sorted.loc[mask_foc_val, "Order ID"].astype(str).head(6).tolist()
        ids_srv = df_sem_sorted.loc[meta_sem["Solo_SRV_Portal"], "Order ID"].astype(str).head(6).tolist()
        ids_riesgo = df_sem_sorted.loc[temas_low_sem.str.contains("riesgo cliente/dp/sic", regex=False), "Order ID"].astype(str).head(6).tolist()
        ids_rep_pend = df_sem_sorted.loc[temas_low_sem.str.contains("reparado pend", regex=False), "Order ID"].astype(str).head(6).tolist()
        ids_asg = df_sem_sorted.loc[df_sem_sorted["Order Status"].str.lower() == "assigned", "Order ID"].astype(str).head(6).tolist()

        top_ip_s = df_sem_sorted["In Progress"].value_counts().head(3).to_dict()
        top_csa_s = df_sem_sorted["Service Provider"].value_counts().head(3).to_dict()
        top_reg_s = df_sem_sorted["Region_Nombre"].value_counts().head(3).to_dict()
        top_tda_s = df_sem_sorted["Tienda_Nombre"].value_counts().head(2).to_dict()
        top_usr_s = df_sem_sorted["Changed by"].value_counts().head(3).to_dict()
        top_cat_s = df_sem_sorted["Category"].value_counts().head(3).to_dict()

        sm1, sm2, sm3, sm4, sm5 = st.columns(5)
        sm1.metric(f"Órdenes ({filtro_sem})", f"{n_sem:,}", delta=f"{pct_sem:.1f}% del corte", delta_color="off")
        sm2.metric("Prom. / Máx. Días", f"{prom_sem:.1f} d", delta=f"Máx: {max_sem} días", delta_color="inverse" if max_sem >= 7 else "off")
        sm3.metric("Repuestos Open / FOC", f"{rep_open_sem:,}", delta=f"Free of Charge: {rep_foc_sem}", delta_color="inverse" if rep_open_sem > 0 else "off")
        sm4.metric("Sin cambio >4d / Portal", f"{quietas_4_sem:,}", delta=f"Solo SRV_PORTAL: {solo_srv_sem}", delta_color="inverse" if (quietas_4_sem > 0 or solo_srv_sem > 0) else "off")
        sm5.metric("Riesgo DP / RMA", f"{riesgo_cli_sem:,}", delta=f"RMA/Cambio: {rma_sem} | Sin stock: {sin_inv_sem}", delta_color="inverse" if riesgo_cli_sem > 0 else "off")

        hallazgos_md = [
            f"- **Concentración por subestado (`In Progress`):** {top_ip_s}.",
            f"- **Gestión de repuestos y trámites:** **{rep_open_sem:,}** en `Open`, **{rep_foc_sem:,}** en `Free of Charge`, **{validacion_sem:,}** en validación/reembolso (`On validation`/`Refund`).",
            f"- **Principales hallazgos en notas:** Sin stock/demora parte (**{sin_inv_sem:,}**), RMA/Cambio (**{rma_sem:,}**), Reparado pend. cierre (**{rep_pend_sem:,}**), Sin contacto (**{sin_contacto_sem:,}**), Riesgo cliente/DP/SIC (**{riesgo_cli_sem:,}**), Sin nota actual (**{sin_nota_sem:,}**).",
            f"- **Movimiento histórico y control:** **{quietas_4_sem:,}** sin cambio de subestado en `> 4 días`, **{nota_igual_sem:,}** con nota repetida entre cortes y **{solo_srv_sem:,}** bajo `SRV_PORTAL` sin último toque de agente.",
            f"- **Concentración operativa:** Regiones **{top_reg_s}** | Tiendas **{top_tda_s}** | CSA **{top_csa_s}** | Usuarios **{top_usr_s}** | Categoría **{top_cat_s}**.",
        ]

        if n_sem <= 5:
            hallazgos_md.append("- **Lectura puntual por orden:**")
            for _, r_caso in df_sem_sorted.iterrows():
                dias_txt = f"{int(r_caso['Process_Days_Valid'])}d" if pd.notna(r_caso["Process_Days_Valid"]) else "N/A"
                hallazgos_md.append(
                    f"  - **ODS `{r_caso['Order ID']}` ({dias_txt})** — `{r_caso['In Progress']}` | Parte: `{r_caso['Parts 1 status']}` | "
                    f"CSA: *{r_caso['Service Provider']}* ({r_caso['Region_Nombre']}) | Usuario: `{r_caso['Changed by']}` → {r_caso['Resumen_Notas_Interacciones']}"
                )

        acciones_md = []
        if riesgo_cli_sem > 0:
            acciones_md.append(f"- **Contención prioritaria cliente/DP ({riesgo_cli_sem:,} ODS):** Contactar hoy mismo para prevenir escalamiento formal (`ODS`: {', '.join(ids_riesgo)}).")
        if rep_open_sem > 0:
            acciones_md.append(f"- **Seguimiento logístico de repuestos `Open` ({rep_open_sem:,} ODS):** Confirmar ETA de despacho o activar reemplazo/carta cambio si no hay stock (`ODS`: {', '.join(ids_rep_open)}).")
        if n_foc_val > 0:
            acciones_md.append(f"- **Destrabar aprobaciones `Free of Charge` / `On validation` ({n_foc_val:,} ODS):** Validar autorización interna para que el caso no siga sumando días (`ODS`: {', '.join(ids_foc_val)}).")
        if rma_sem > 0:
            acciones_md.append(f"- **Agilizar RMA / carta cambio ({rma_sem:,} ODS):** Cerrar firma y cargue documental para liberar casos vencidos.")
        if rep_pend_sem > 0:
            acciones_md.append(f"- **Cierre administrativo urgente ({rep_pend_sem:,} ODS):** Subir evidencias y cerrar órdenes que ya registran producto reparado (`ODS`: {', '.join(ids_rep_pend)}).")
        if solo_srv_sem > 0:
            acciones_md.append(f"- **Asignar responsable humano a `SRV_PORTAL` ({solo_srv_sem:,} ODS):** Revisar y actualizar gestión real por un agente (`ODS`: {', '.join(ids_srv)}).")
        if asg_sem > 0:
            acciones_md.append(f"- **Acelerar aceptación de `Assigned` ({asg_sem:,} ODS):** Confirmar toma del caso por el CSA o reasignar (`ODS`: {', '.join(ids_asg)}).")
        if not acciones_md:
            if filtro_sem == "<= 4 días":
                acciones_md.append("- **Seguimiento preventivo dentro de SLA:** Verificar agendamiento de primera visita y disponibilidad temprana de repuestos para evitar que estas órdenes crucen a `>= 5 días`.")
            else:
                acciones_md.append("- **Control operativo de cierre:** Revisar avances con cada CSA asignado y asegurar actualización oportuna de notas en portal.")

        c_an1, c_an2 = st.columns(2)
        with c_an1:
            if filtro_sem == "<= 4 días" and riesgo_cli_sem == 0:
                st.success(f"**🔍 Resumen y análisis ({n_sem:,} órdenes | {filtro_sem})**\n\n" + "\n".join(hallazgos_md))
            else:
                st.warning(f"**🔍 ¿Qué está pasando con estas {n_sem:,} órdenes ({filtro_sem})?**\n\n" + "\n".join(hallazgos_md))
        with c_an2:
            st.info(f"**🛠️ ¿Qué se recomienda realizar?**\n\n" + "\n".join(acciones_md))

        # ---------- TABLA Y DESCARGA EXCEL CON FORMATO ----------
        cols_sem_show = [
            c for c in [
                "Order ID", "Process_Days_Valid", "Order Status", "In Progress", "Parts 1 status",
                "Changed by", "Created By", "Changed on", "Region_Nombre", "Tienda_Nombre",
                "Service Provider", "Service type", "Category", "Model Number", "END USER NAME",
                "Notes", "Resumen_Notas_Interacciones"
            ] if c in df_sem_sorted.columns
        ]

        col_labels_sem = {
            "Resumen_Notas_Interacciones": "Resumen (Notas e Interacciones)"
        }

        c_sem_t, c_sem_dl = st.columns([3, 1])
        with c_sem_t:
            st.markdown(f"**Detalle de las {n_sem:,} Órdenes Filtradas ({filtro_sem})**")
        with c_sem_dl:
            kpis_excel = [
                ("Rango seleccionado", filtro_sem),
                ("Fecha de corte", pd.Timestamp(fecha_sel).strftime("%d/%m/%Y")),
                ("Total órdenes filtradas", f"{n_sem:,} ({pct_sem:.1f}% del corte)"),
                ("Promedio / Máximo días", f"{prom_sem:.1f} d / Máx: {max_sem} d"),
                ("Repuestos Open / Free of Charge", f"{rep_open_sem:,} / {rep_foc_sem:,}"),
                ("Sin cambio >4d / Solo SRV_PORTAL", f"{quietas_4_sem:,} / {solo_srv_sem:,}"),
                ("Riesgo DP-SIC / RMA / Sin stock", f"{riesgo_cli_sem:,} / {rma_sem:,} / {sin_inv_sem:,}"),
            ]
            limpiar_md = lambda s: s.replace("**", "").replace("`", "").replace("*", "")
            hallazgos_excel = [limpiar_md(x) for x in hallazgos_md]
            acciones_excel = [limpiar_md(x) for x in acciones_md]

            slug_rango = (
                filtro_sem.replace("<=", "le").replace(">=", "ge")
                .replace("í", "i").replace(" ", "_")
            )
            xlsx_bytes = generar_excel_semaforo(
                df_export=df_sem_sorted[cols_sem_show],
                col_labels=col_labels_sem,
                titulo_rango=filtro_sem,
                fecha_corte_str=pd.Timestamp(fecha_sel).strftime("%d/%m/%Y"),
                kpis_resumen=kpis_excel,
                hallazgos_txt=hallazgos_excel,
                acciones_txt=acciones_excel,
            )
            st.download_button(
                label="⬇️ Descargar detalle (.xlsx)",
                data=xlsx_bytes,
                file_name=f"hisense_resumen_{slug_rango}_{pd.Timestamp(fecha_sel).strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="btn_dl_resumen_semaforo",
            )

        st.dataframe(
            df_sem_sorted[cols_sem_show],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Notes": st.column_config.TextColumn("Notes", width="large"),
                "Resumen_Notas_Interacciones": st.column_config.TextColumn(
                    "Resumen (Notas e Interacciones)", width="large"
                ),
            },
        )
# ==============================================================================
# TAB 2: NUEVOS INGRESOS, CIERRES Y MIGRACIÓN DE RANGOS (CORTE ANTERIOR / 7D / INICIAL)
# ==============================================================================
with tab_nuevos:
    st.subheader("📥 Nuevos Ingresos, Transiciones de Estado y Movimiento entre Rangos")

    f_hoy_str = pd.Timestamp(fecha_sel).strftime("%d/%m/%Y")
    f_prev_str = pd.Timestamp(fecha_prev).strftime("%d/%m/%Y") if fecha_prev is not None else "N/A"
    f_7d_str = pd.Timestamp(fecha_7d).strftime("%d/%m/%Y") if fecha_7d is not None else "N/A"
    fecha_ini_ref = fecha_inicial_hist if pd.Timestamp(fecha_inicial_hist) < pd.Timestamp(fecha_sel) else None
    f_ini_str = pd.Timestamp(fecha_ini_ref).strftime("%d/%m/%Y") if fecha_ini_ref is not None else "N/A"

    st.caption(
        f"Ventanas comparadas contra **{f_hoy_str}**: "
        f"1) Corte anterior disponible: **{f_prev_str}** | "
        f"2) Hace ~7 días: **{f_7d_str}** ({dias_cal_7d}d atrás) | "
        f"3) Corte inicial disponible: **{f_ini_str}**"
    )

    ESTADOS_ACTIVOS = {"acknowledged", "assigned"}

    def analizar_ventana_estados(f_ref):
        if f_ref is None:
            return None
        sub_r = df_filtrado[df_filtrado["Fecha_Descarga"] == f_ref].copy()
        mask_act_r = sub_r["Order Status"].str.lower().isin(ESTADOS_ACTIVOS)
        mask_cer_r = es_estado_cerrado(sub_r["Order Status"])

        act_r = sub_r[mask_act_r]
        cer_r = sub_r[mask_cer_r]
        no_cer_r = sub_r[~mask_cer_r]

        mapa_estado_r = dict(zip(sub_r["Order ID"], sub_r["Order Status"]))

        return {
            "df": sub_r,
            "total": len(sub_r),
            "ids_todos": set(sub_r["Order ID"].unique()),
            "act_count": len(act_r),
            "ids_act": set(act_r["Order ID"].unique()),
            "cer_count": len(cer_r),
            "ids_cer": set(cer_r["Order ID"].unique()),
            "ids_no_cer": set(no_cer_r["Order ID"].unique()),
            "mapa_estado": mapa_estado_r,
        }

    # Datos corte actual
    mask_act_hoy = df_corte["Order Status"].str.lower().isin(ESTADOS_ACTIVOS)
    mask_cer_hoy = es_estado_cerrado(df_corte["Order Status"])

    df_act_hoy = df_corte[mask_act_hoy].copy()
    df_cer_hoy = df_corte[mask_cer_hoy].copy()

    ack_hoy = int((df_corte["Order Status"].str.lower() == "acknowledged").sum())
    asg_hoy = int((df_corte["Order Status"].str.lower() == "assigned").sum())
    tot_act_hoy = len(df_act_hoy)
    ids_act_hoy = set(df_act_hoy["Order ID"].unique())

    cmp_hoy = int(es_completed_repair(df_corte["Order Status"]).sum())
    can_hoy = int(es_canceled(df_corte["Order Status"]).sum())
    tot_cer_hoy = len(df_cer_hoy)
    ids_cer_hoy = set(df_cer_hoy["Order ID"].unique())

    v_prev = analizar_ventana_estados(fecha_prev)
    v_7d = analizar_ventana_estados(fecha_7d)
    v_ini = analizar_ventana_estados(fecha_ini_ref)

    # --------------------------------------------------------------------------
    # BLOQUE 1: TARJETAS DE ORDER STATUS ACTIVOS (ACKNOWLEDGED + ASSIGNED)
    # --------------------------------------------------------------------------
    st.markdown("### 1. Órdenes Activas (`Acknowledged + Assigned` sumados)")
    c_act1, c_act2, c_act3, c_act4 = st.columns(4)

    with c_act1:
        render_tarjeta_html(
            f"TOTAL ACK + ASSIGNED ({f_hoy_str})",
            f"{tot_act_hoy:,} ODS",
            f"Acknowledged: <b>{ack_hoy:,}</b> | Assigned: <b>{asg_hoy:,}</b> ({fmt_pct_share(tot_act_hoy, len(df_corte))} del corte)",
            "#2563eb",
            "#eff6ff",
            "#1e3a8a",
        )

    with c_act2:
        if v_prev is not None:
            nuevas_act_prev = len(ids_act_hoy - v_prev["ids_act"])
            diff_act_prev = tot_act_hoy - v_prev["act_count"]
            color_b = "#dc2626" if diff_act_prev > 0 else "#16a34a"
            color_f = "#fef2f2" if diff_act_prev > 0 else "#f0fdf4"
            render_tarjeta_html(
                f"NUEVAS EN ACK+ASG VS. ANTERIOR ({f_prev_str})",
                f"+{nuevas_act_prev:,} nuevas ({fmt_pct_share(nuevas_act_prev, tot_act_hoy)})",
                f"Base {f_prev_str}: <b>{v_prev['act_count']:,}</b> | Var. neta: <b>{diff_act_prev:+d} ({fmt_pct_diff(diff_act_prev, v_prev['act_count'])})</b>",
                color_b,
                color_f,
                "#0f172a",
            )
        else:
            render_tarjeta_html("NUEVAS VS. ANTERIOR", "Primer corte", "No hay fecha anterior disponible", "#64748b")

    with c_act3:
        if v_7d is not None:
            nuevas_act_7d = len(ids_act_hoy - v_7d["ids_act"])
            diff_act_7d = tot_act_hoy - v_7d["act_count"]
            color_b = "#dc2626" if diff_act_7d > 0 else "#16a34a"
            color_f = "#fef2f2" if diff_act_7d > 0 else "#f0fdf4"
            render_tarjeta_html(
                f"ACK + ASSIGNED VS. HACE ~7 DÍAS ({f_7d_str})",
                f"{diff_act_7d:+d} ({fmt_pct_diff(diff_act_7d, v_7d['act_count'])})",
                f"Base {f_7d_str}: <b>{v_7d['act_count']:,}</b> | Nuevas vivas vs {f_7d_str}: <b>{nuevas_act_7d:,} ({fmt_pct_share(nuevas_act_7d, tot_act_hoy)})</b>",
                color_b,
                color_f,
                "#0f172a",
            )
        else:
            render_tarjeta_html("VS. HACE ~7 DÍAS", "N/A", "No hay corte previo a 7 días", "#64748b")

    with c_act4:
        if v_ini is not None:
            nuevas_act_ini = len(ids_act_hoy - v_ini["ids_act"])
            diff_act_ini = tot_act_hoy - v_ini["act_count"]
            color_b = "#dc2626" if diff_act_ini > 0 else "#16a34a"
            color_f = "#fef2f2" if diff_act_ini > 0 else "#f0fdf4"
            render_tarjeta_html(
                f"ACK + ASSIGNED VS. INICIAL ({f_ini_str})",
                f"{diff_act_ini:+d} ({fmt_pct_diff(diff_act_ini, v_ini['act_count'])})",
                f"Base {f_ini_str}: <b>{v_ini['act_count']:,}</b> | Nuevas vivas vs {f_ini_str}: <b>{nuevas_act_ini:,} ({fmt_pct_share(nuevas_act_ini, tot_act_hoy)})</b>",
                color_b,
                color_f,
                "#0f172a",
            )
        else:
            render_tarjeta_html("VS. CORTE INICIAL", "N/A", "Estás visualizando el corte inicial", "#64748b")

    # --------------------------------------------------------------------------
    # BLOQUE 2: TARJETAS DE CIERRES Y TRANSICIONES DESDE ACKNOWLEDGED / ASSIGNED
    # (Cruza órdenes que estaban en Ack/Asg y pasaron a Completed/Canceled O cerraron)
    # --------------------------------------------------------------------------
    st.markdown("### 2. Cierres y Transiciones (`Completed Repair + Canceled` y Salidas de `Ack/Assigned`)")

    def evaluar_cruce_cierres(ventana_ref):
        """
        Cruza las órdenes que estaban en Acknowledged/Assigned en ventana_ref
        y verifica cuántas pasaron a Completed Repair/Canceled en el corte actual
        o ya cerraron y salieron del reporte abierto.
        """
        if ventana_ref is None:
            return None
        mapa_est = ventana_ref["mapa_estado"]
        ids_todos_hoy = set(df_corte["Order ID"].unique())

        # 1) Órdenes presentes hoy en Completed Repair / Canceled que venían de otro estado en ventana_ref
        visibles_cerradas_trans = 0
        vis_de_ack = 0
        vis_de_asg = 0
        nuevas_directas_cer = 0

        for oid in ids_cer_hoy:
            if oid in mapa_est:
                est_ant_low = str(mapa_est[oid]).strip().lower()
                if ("complet" not in est_ant_low) and ("cancel" not in est_ant_low):
                    visibles_cerradas_trans += 1
                    if est_ant_low == "acknowledged":
                        vis_de_ack += 1
                    elif est_ant_low == "assigned":
                        vis_de_asg += 1
            else:
                nuevas_directas_cer += 1

        # 2) Órdenes que estaban en Acknowledged / Assigned en ventana_ref y ya cerraron (salieron de Ack/Asg)
        ids_cerraron_total = ventana_ref["ids_act"] - ids_act_hoy
        salieron_de_ack = sum(1 for oid in ids_cerraron_total if str(mapa_est.get(oid, "")).strip().lower() == "acknowledged")
        salieron_de_asg = sum(1 for oid in ids_cerraron_total if str(mapa_est.get(oid, "")).strip().lower() == "assigned")
        salieron_reporte_abierto = len(ventana_ref["ids_act"] - ids_todos_hoy)

        total_gestion_cierre = len(ids_cerraron_total)
        return {
            "total_gestion_cierre": total_gestion_cierre,
            "salieron_de_ack": salieron_de_ack,
            "salieron_de_asg": salieron_de_asg,
            "visibles_cerradas_trans": visibles_cerradas_trans,
            "vis_de_ack": vis_de_ack,
            "vis_de_asg": vis_de_asg,
            "salieron_reporte_abierto": salieron_reporte_abierto,
            "nuevas_directas_cer": nuevas_directas_cer,
            "base_act": ventana_ref["act_count"],
            "ids_cerraron_total": ids_cerraron_total,
        }

    tr_prev = evaluar_cruce_cierres(v_prev)
    tr_7d = evaluar_cruce_cierres(v_7d)
    tr_ini = evaluar_cruce_cierres(v_ini)

    c_cer1, c_cer2, c_cer3, c_cer4 = st.columns(4)

    with c_cer1:
        sub_c1 = f"En corte {f_hoy_str}: Comp <b>{cmp_hoy:,}</b> | Canc <b>{can_hoy:,}</b>"
        if tr_prev is not None:
            sub_c1 += f"<br>Cerradas vs {f_prev_str}: <b>{tr_prev['total_gestion_cierre']:,} ODS</b>"
        render_tarjeta_html(
            f"COMPLETED + CANCELED ({f_hoy_str})",
            f"{tot_cer_hoy:,} en archivo" if tot_cer_hoy > 0 else (f"{tr_prev['total_gestion_cierre']:,} cerradas" if tr_prev is not None else "0 ODS"),
            sub_c1,
            "#0d9488",
            "#f0fdfa",
            "#115e59",
        )

    with c_cer2:
        if tr_prev is not None:
            pct_tr_prev = fmt_pct_share(tr_prev["total_gestion_cierre"], tr_prev["base_act"])
            render_tarjeta_html(
                f"CERRADAS / COMP-CANC VS. ANTERIOR ({f_prev_str})",
                f"{tr_prev['total_gestion_cierre']:,} ODS ({pct_tr_prev})",
                f"Venían de Ack: <b>{tr_prev['salieron_de_ack']:,}</b> | Asg: <b>{tr_prev['salieron_de_asg']:,}</b><br>"
                f"En archivo Comp/Canc: <b>{tr_prev['visibles_cerradas_trans']:,}</b> | Salieron SAP: <b>{tr_prev['salieron_reporte_abierto']:,}</b>",
                "#16a34a",
                "#f0fdf4",
                "#14532d",
            )
        else:
            render_tarjeta_html("TRANSICIÓN VS. ANTERIOR", "Primer corte", "No hay fecha anterior disponible", "#64748b")

    with c_cer3:
        if tr_7d is not None:
            pct_tr_7d = fmt_pct_share(tr_7d["total_gestion_cierre"], tr_7d["base_act"])
            render_tarjeta_html(
                f"CERRADAS / COMP-CANC VS. ~7 DÍAS ({f_7d_str})",
                f"{tr_7d['total_gestion_cierre']:,} ODS ({pct_tr_7d})",
                f"Venían de Ack: <b>{tr_7d['salieron_de_ack']:,}</b> | Asg: <b>{tr_7d['salieron_de_asg']:,}</b><br>"
                f"En archivo Comp/Canc: <b>{tr_7d['visibles_cerradas_trans']:,}</b> | Salieron SAP: <b>{tr_7d['salieron_reporte_abierto']:,}</b>",
                "#16a34a",
                "#f0fdf4",
                "#14532d",
            )
        else:
            render_tarjeta_html("TRANSICIÓN VS. ~7 DÍAS", "N/A", "No hay corte previo a 7 días", "#64748b")

    with c_cer4:
        if tr_ini is not None:
            pct_tr_ini = fmt_pct_share(tr_ini["total_gestion_cierre"], tr_ini["base_act"])
            render_tarjeta_html(
                f"CERRADAS / COMP-CANC VS. INICIAL ({f_ini_str})",
                f"{tr_ini['total_gestion_cierre']:,} ODS ({pct_tr_ini})",
                f"Venían de Ack: <b>{tr_ini['salieron_de_ack']:,}</b> | Asg: <b>{tr_ini['salieron_de_asg']:,}</b><br>"
                f"En archivo Comp/Canc: <b>{tr_ini['visibles_cerradas_trans']:,}</b> | Salieron SAP: <b>{tr_ini['salieron_reporte_abierto']:,}</b>",
                "#16a34a",
                "#f0fdf4",
                "#14532d",
            )
        else:
            render_tarjeta_html("TRANSICIÓN VS. INICIAL", "N/A", "Estás visualizando el corte inicial", "#64748b")

    if tr_prev is not None and tr_prev["total_gestion_cierre"] > 0:
        with st.expander(f"🔎 Ver detalle de las {tr_prev['total_gestion_cierre']:,} órdenes de {f_prev_str} que pasaron a `Completed/Canceled` o cerraron en {f_hoy_str}"):
            df_cerradas_det = v_prev["df"][v_prev["df"]["Order ID"].isin(tr_prev["ids_cerraron_total"])].copy()
            mapa_hoy_est = dict(zip(df_corte["Order ID"], df_corte["Order Status"]))
            df_cerradas_det[f"Estado en {f_hoy_str}"] = df_cerradas_det["Order ID"].map(mapa_hoy_est).fillna("Cerrada / Salió del reporte abierto SAP")
            df_cerradas_det = df_cerradas_det.rename(columns={"Order Status": f"Estado en {f_prev_str}"})
            cols_det_c = [
                c for c in [
                    "Order ID", f"Estado en {f_prev_str}", f"Estado en {f_hoy_str}", "In Progress",
                    "Region_Nombre", "Tienda_Nombre", "Service Provider", "Changed by", "Created By",
                    "Category", "Model Number", "Process_Days_Valid"
                ] if c in df_cerradas_det.columns
            ]
            st.dataframe(df_cerradas_det[cols_det_c], use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # BLOQUE 3: TARJETAS DE ALERTA POR CAMBIO / MIGRACIÓN ENTRE RANGOS DE DÍAS
    # --------------------------------------------------------------------------
    st.markdown("### 3. Alerta de Migración entre Rangos de Días (`Process Days` <= 300d)")

    opciones_ref_rango = {}
    if fecha_prev is not None:
        opciones_ref_rango[f"Corte Anterior ({f_prev_str})"] = fecha_prev
    if fecha_7d is not None:
        opciones_ref_rango[f"Hace ~7 Días ({f_7d_str})"] = fecha_7d
    if fecha_ini_ref is not None:
        opciones_ref_rango[f"Corte Inicial ({f_ini_str})"] = fecha_ini_ref

    if opciones_ref_rango:
        lbl_rango_sel = st.radio(
            "Comparar movimiento entre rangos contra:",
            options=list(opciones_ref_rango.keys()),
            index=0,
            horizontal=True,
            key="radio_migracion_rangos",
        )
        fecha_base_rango = opciones_ref_rango[lbl_rango_sel]
        f_base_r_str = pd.Timestamp(fecha_base_rango).strftime("%d/%m/%Y")

        df_hoy_r = df_corte.copy()
        df_hoy_r["Rango_Hoy"] = df_hoy_r["Process_Days_Valid"].apply(clasificar_rango_dias)

        df_ant_r = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_base_rango].copy()
        df_ant_r["Rango_Ant"] = df_ant_r["Process_Days_Valid"].apply(clasificar_rango_dias)

        cruce_rangos = pd.merge(
            df_ant_r[["Order ID", "Rango_Ant", "Process_Days_Valid"]].rename(columns={"Process_Days_Valid": "Dias_Ant"}),
            df_hoy_r[["Order ID", "Rango_Hoy", "Process_Days_Valid", "Region_Nombre", "Tienda_Nombre", "Service Provider", "In Progress", "Category", "Model Number"]].rename(columns={"Process_Days_Valid": "Dias_Hoy"}),
            on="Order ID",
            how="inner",
        )

        rangos_orden = [
            ("1. <= 4 días", "<= 4 DÍAS (ÓPTIMO)", True),
            ("2. 5 a 6 días", "5 A 6 DÍAS (SEGUIMIENTO)", False),
            ("3. 7 a 14 días", "7 A 14 DÍAS (ALERTA)", False),
            ("4. 15 a 19 días", "15 A 19 DÍAS (CRÍTICO)", False),
            ("5. 20 a 29 días", "20 A 29 DÍAS (MUY CRÍTICO)", False),
            ("6. >= 30 días", ">= 30 DÍAS (EXTREMO)", False),
        ]

        cols_r_cards = st.columns(6)
        for col_ui, (clave_r, titulo_r, es_rango_optimo) in zip(cols_r_cards, rangos_orden):
            cnt_hoy_r = int((df_hoy_r["Rango_Hoy"] == clave_r).sum())
            cnt_ant_r = int((df_ant_r["Rango_Ant"] == clave_r).sum())
            diff_r = cnt_hoy_r - cnt_ant_r

            entraron_desde_otro = int(
                ((cruce_rangos["Rango_Hoy"] == clave_r) & (cruce_rangos["Rango_Ant"] != clave_r)).sum()
            )

            if es_rango_optimo:
                mejora = diff_r >= 0
            else:
                mejora = diff_r <= 0

            b_color = "#16a34a" if mejora else "#dc2626"
            f_color = "#f0fdf4" if mejora else "#fef2f2"
            t_color = "#14532d" if mejora else "#7f1d1d"
            icono = "🟢" if mejora else "🔴"

            with col_ui:
                render_tarjeta_html(
                    titulo_r,
                    f"{cnt_hoy_r:,} ({diff_r:+d})",
                    f"{icono} Var: <b>{fmt_pct_diff(diff_r, cnt_ant_r)}</b> vs {f_base_r_str} ({cnt_ant_r})<br>↪ Pasaron a este rango: <b>{entraron_desde_otro:,} ODS</b>",
                    b_color,
                    f_color,
                    t_color,
                )

        with st.expander(f"📊 Ver Matriz de Movimiento entre Rangos ({f_base_r_str} ➔ {f_hoy_str}) y Órdenes que Subieron de Alerta"):
            cm1, cm2 = st.columns([1.1, 1.4])
            with cm1:
                st.markdown(f"**Matriz de Transición (`{f_base_r_str}` en filas ➔ `{f_hoy_str}` en columnas)**")
                if not cruce_rangos.empty:
                    matriz_r = pd.crosstab(
                        cruce_rangos["Rango_Ant"],
                        cruce_rangos["Rango_Hoy"],
                        margins=True,
                        margins_name="Total",
                    )
                    st.dataframe(matriz_r, use_container_width=True)
                else:
                    st.info("No hay órdenes coincidentes entre ambos cortes.")

            with cm2:
                st.markdown("**Órdenes que escalaron a un rango de mayor antigüedad**")
                escaladas = cruce_rangos[cruce_rangos["Rango_Hoy"] > cruce_rangos["Rango_Ant"]].sort_values(
                    by=["Dias_Hoy", "Dias_Ant"], ascending=[False, False]
                )
                st.dataframe(
                    escaladas[[
                        "Order ID", "Rango_Ant", "Rango_Hoy", "Dias_Ant", "Dias_Hoy",
                        "Region_Nombre", "Tienda_Nombre", "Service Provider", "In Progress", "Category"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.info("Selecciona una fecha posterior al primer corte para ver el movimiento entre rangos.")

    # --------------------------------------------------------------------------
    # BLOQUE 4: EVOLUCIÓN HISTÓRICA Y DETALLE DE CASOS NUEVOS DEL DÍA
    # --------------------------------------------------------------------------
    st.markdown("### 4. Evolución Histórica Diaria y Detalle de Casos Nuevos")
    fechas_ord_base = sorted(df_filtrado["Fecha_Descarga"].unique())
    df_flujo = calcular_metricas_flujo_cortes(df_filtrado, fechas_ord_base)

    if not df_flujo.empty:
        fig_flujo = go.Figure()
        fig_flujo.add_trace(go.Bar(x=df_flujo["Fecha_Str"], y=df_flujo["Nuevos_Ingresos"], name="Nuevos Ingresos", marker_color="#2563eb"))
        fig_flujo.add_trace(go.Bar(x=df_flujo["Fecha_Str"], y=df_flujo["Cerrados_Salientes"], name="Cerradas / Salientes", marker_color="#16a34a"))
        fig_flujo.add_trace(go.Scatter(x=df_flujo["Fecha_Str"], y=df_flujo["Ack_Mas_Asg"], name="Activas (Ack + Assigned)", mode="lines+markers", line=dict(color="#0f172a", width=3)))
        fig_flujo.update_layout(
            barmode="group",
            title="Flujo Diario: Nuevos Ingresos vs. Órdenes Cerradas y Activas (Ack + Assigned)",
            height=350,
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_flujo, use_container_width=True)

        st.dataframe(
            df_flujo[[
                "Fecha_Str", "Total_Activas", "Ack_Mas_Asg", "Acknowledged", "Assigned",
                "Comp_Mas_Canc", "Completed_Repair", "Canceled", "Nuevos_Ingresos", "Cerrados_Salientes",
                "Prom_Dias", "Criticas_15"
            ]],
            use_container_width=True,
            hide_index=True,
        )

    if fecha_prev is not None:
        ids_hoy_todos = set(df_corte["Order ID"].unique())
        ids_nuevos_hoy = ids_hoy_todos - set(df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_prev]["Order ID"].unique())
        df_nuevos_corte = df_corte[df_corte["Order ID"].isin(ids_nuevos_hoy)].copy()
        st.subheader(f"Detalle de Casos Nuevos Ingresados en {f_hoy_str} vs. {f_prev_str} ({len(df_nuevos_corte)} ODS)")
        if not df_nuevos_corte.empty:
            c_n1, c_n2 = st.columns(2)
            with c_n1:
                nc_cat = df_nuevos_corte.groupby("Category", as_index=False).agg(Nuevos=("Order ID", "count")).sort_values("Nuevos", ascending=False)
                fig_nc1 = px.bar(nc_cat, x="Category", y="Nuevos", text="Nuevos", title="Nuevos Ingresos por Categoría", color_discrete_sequence=["#2563eb"])
                fig_nc1.update_layout(height=280, margin=dict(t=35, b=10))
                st.plotly_chart(fig_nc1, use_container_width=True)
            with c_n2:
                nc_st = df_nuevos_corte.groupby("Service type", as_index=False).agg(Nuevos=("Order ID", "count")).sort_values("Nuevos", ascending=False)
                fig_nc2 = px.bar(nc_st, x="Service type", y="Nuevos", text="Nuevos", title="Nuevos Ingresos por Service Type", color_discrete_sequence=["#0d9488"])
                fig_nc2.update_layout(height=280, margin=dict(t=35, b=10))
                st.plotly_chart(fig_nc2, use_container_width=True)

            cols_n_show = [
                c for c in [
                    "Order ID", "Region_Nombre", "Tienda_Nombre", "Service Provider", "Changed by", "Created By",
                    "Service type", "Category", "Model Number", "Order Status", "In Progress", "Process_Days_Valid"
                ] if c in df_nuevos_corte.columns
            ]
            st.dataframe(df_nuevos_corte[cols_n_show], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: ANÁLISIS POR TIENDA / RETAIL
# ==============================================================================
with tab_tiendas:
    st.subheader("🏪 Análisis Operativo y Alertas por Tienda / Canal Retail")
    nivel_tienda = st.radio(
        "Agrupar análisis comercial por:",
        options=["Tienda_Nombre", "Cadena_Retail"],
        format_func=lambda x: "Punto de Venta (Store Name)" if x == "Tienda_Nombre" else "Cadena / Retailer (Columna H)",
        horizontal=True,
    )

    res_tda = (
        df_corte.groupby(nivel_tienda, as_index=False)
        .agg(
            Total_ODS=("Order ID", "count"),
            Prom_Dias=("Process_Days_Valid", "mean"),
            Menor_Igual_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
            Alerta_7d=("Process_Days_Valid", lambda s: int((s >= 7).sum())),
            Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
            Criticas_20d=("Process_Days_Valid", lambda s: int((s >= 20).sum())),
            Criticas_30d=("Process_Days_Valid", lambda s: int((s >= 30).sum())),
            Repuestos_Open=("Parts 1 status", lambda s: int((s.str.lower() == "open").sum())),
        )
        .sort_values(by=["Criticas_15d", "Total_ODS"], ascending=[False, False])
    )
    res_tda["Prom_Dias"] = res_tda["Prom_Dias"].round(1)
    res_tda["% Críticas >=15d"] = (res_tda["Criticas_15d"] / res_tda["Total_ODS"].replace(0, np.nan) * 100).round(1).fillna(0)

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Tiendas / Cadenas Activas", f"{len(res_tda):,}")
    top_vol_tda = res_tda.sort_values("Total_ODS", ascending=False).iloc[0] if not res_tda.empty else None
    top_crt_tda = res_tda.iloc[0] if not res_tda.empty else None
    t2.metric(
        "Mayor Volumen",
        f"{top_vol_tda['Total_ODS']:,} ODS" if top_vol_tda is not None else "0",
        delta=str(top_vol_tda[nivel_tienda])[:28] if top_vol_tda is not None else None,
        delta_color="off",
    )
    t3.metric(
        "Mayor Criticidad (>=15d)",
        f"{top_crt_tda['Criticas_15d']:,} ODS" if top_crt_tda is not None else "0",
        delta=str(top_crt_tda[nivel_tienda])[:28] if top_crt_tda is not None else None,
        delta_color="inverse",
    )
    t4.metric(
        "Total Críticas Tiendas (>=15d)",
        f"{int(res_tda['Criticas_15d'].sum()):,}",
        delta=f"Alerta >=7d: {int(res_tda['Alerta_7d'].sum()):,}",
        delta_color="inverse",
    )

    ct1, ct2 = st.columns([1.2, 1.3])
    with ct1:
        fig_tda = px.bar(
            res_tda.head(12),
            x="Total_ODS",
            y=nivel_tienda,
            color="Criticas_15d",
            orientation="h",
            text="Total_ODS",
            color_continuous_scale="Reds",
            title="Top 12 Tiendas por Volumen (Color = Críticas >= 15d)",
        )
        fig_tda.update_layout(height=400, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
        st.plotly_chart(fig_tda, use_container_width=True)
    with ct2:
        st.markdown("**Cruce Tienda × `Service Type` (Top 15 Tiendas)**")
        top15_names = res_tda.head(15)[nivel_tienda].tolist()
        piv_tda_st = pd.pivot_table(
            df_corte[df_corte[nivel_tienda].isin(top15_names)],
            index=nivel_tienda,
            columns="Service type",
            values="Order ID",
            aggfunc="count",
            fill_value=0,
        ).reset_index()
        st.dataframe(piv_tda_st, use_container_width=True, height=400, hide_index=True)

    st.markdown("**Tabla Completa de Indicadores y Alertas por Tienda**")
    st.dataframe(res_tda, use_container_width=True, hide_index=True)

    st.markdown("**Órdenes Críticas (`>= 15 días`) por Tienda**")
    df_crit_tda = df_corte[df_corte["Process_Days_Valid"] >= 15].sort_values("Process_Days_Valid", ascending=False)
    cols_tda_crit = [
        c for c in [
            nivel_tienda, "Region_Nombre", "Service Provider", "Changed by", "Created By", "Order ID", "Service type",
            "Category", "Model Number", "In Progress", "Process_Days_Valid", "Notes"
        ] if c in df_crit_tda.columns
    ]
    st.dataframe(df_crit_tda[cols_tda_crit], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: ANÁLISIS POR REGIÓN (COLUMNA BY -> REGION.1)
# ==============================================================================
with tab_regiones:
    st.subheader("🗺️ Análisis Regional (Columna BY) y Alertas por Departamento")

    res_reg = (
        df_corte.groupby("Region_Nombre", as_index=False)
        .agg(
            Total_ODS=("Order ID", "count"),
            Prom_Dias=("Process_Days_Valid", "mean"),
            Menor_Igual_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
            Alerta_5d=("Process_Days_Valid", lambda s: int((s >= 5).sum())),
            Alerta_7d=("Process_Days_Valid", lambda s: int((s >= 7).sum())),
            Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
            Criticas_20d=("Process_Days_Valid", lambda s: int((s >= 20).sum())),
            Criticas_30d=("Process_Days_Valid", lambda s: int((s >= 30).sum())),
            Repuestos_Open=("Parts 1 status", lambda s: int((s.str.lower() == "open").sum())),
        )
        .sort_values(by=["Criticas_15d", "Total_ODS"], ascending=[False, False])
    )
    res_reg["Prom_Dias"] = res_reg["Prom_Dias"].round(1)
    res_reg["% Part."] = (res_reg["Total_ODS"] / max(tot_act, 1) * 100).round(1)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Regiones con Gestión Activa", f"{len(res_reg):,}")
    top_r_vol = res_reg.sort_values("Total_ODS", ascending=False).iloc[0] if not res_reg.empty else None
    top_r_crt = res_reg.iloc[0] if not res_reg.empty else None
    r2.metric(
        "Región Mayor Volumen",
        f"{top_r_vol['Total_ODS']:,} ODS" if top_r_vol is not None else "0",
        delta=str(top_r_vol["Region_Nombre"]) if top_r_vol is not None else None,
        delta_color="off",
    )
    r3.metric(
        "Región Mayor Criticidad (>=15d)",
        f"{top_r_crt['Criticas_15d']:,} ODS" if top_r_crt is not None else "0",
        delta=str(top_r_crt["Region_Nombre"]) if top_r_crt is not None else None,
        delta_color="inverse",
    )
    r4.metric(
        "Regiones con Casos >= 15d",
        f"{int((res_reg['Criticas_15d'] > 0).sum())} de {len(res_reg)}",
        delta=f"Total críticas: {int(res_reg['Criticas_15d'].sum()):,}",
        delta_color="inverse",
    )

    cr1, cr2 = st.columns([1.3, 1.2])
    with cr1:
        fig_reg = px.bar(
            res_reg.head(15),
            x="Region_Nombre",
            y=["Total_ODS", "Alerta_7d", "Criticas_15d"],
            barmode="group",
            title="Top 15 Regiones: Total ODS vs. Alerta >=7d y Críticas >=15d",
        )
        fig_reg.update_layout(height=370, margin=dict(t=35, b=20))
        st.plotly_chart(fig_reg, use_container_width=True)
    with cr2:
        st.markdown("**Distribución Región × Categoría**")
        piv_reg_cat = pd.pivot_table(
            df_corte,
            index="Region_Nombre",
            columns="Category",
            values="Order ID",
            aggfunc="count",
            fill_value=0,
        ).reset_index()
        st.dataframe(piv_reg_cat, use_container_width=True, height=370, hide_index=True)

    st.markdown("**Tabla Ejecutiva Completa por Región**")
    st.dataframe(res_reg, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 5: ALERTAS DE ESTANCAMIENTO (QUIETOS SIN CAMBIO > 4, > 5 Y > 7 DÍAS)
# ==============================================================================
with tab_estancados:
    st.subheader("⏳ Alertas de Estancamiento: Órdenes Quietas sin Cambio (> 4, > 5 y > 7 Días)")

    c_est_opt1, c_est_opt2 = st.columns([1.2, 1.8])
    with c_est_opt1:
        umbral_quieto = st.radio(
            "Filtrar tabla por días calendario sin cambio:",
            options=[4, 5, 7],
            index=0,
            format_func=lambda d: f"Más de {d} días sin cambio (> {d}d)",
            horizontal=True,
            key="radio_est_reg",
        )
    with c_est_opt2:
        exigir_nota_igual = st.checkbox(
            "Exigir también que la nota (`Notes`) no haya cambiado entre cortes",
            value=False,
            key="chk_est_reg",
        )

    vigentes_est = calcular_estancamiento_vigente(df_filtrado, fecha_sel, exigir_nota_igual)

    q_mas_4 = int((vigentes_est["Dias_Sin_Cambio"] > 4).sum())
    q_mas_5 = int((vigentes_est["Dias_Sin_Cambio"] > 5).sum())
    q_mas_7 = int((vigentes_est["Dias_Sin_Cambio"] > 7).sum())

    e1, e2, e3 = st.columns(3)
    with e1:
        render_tarjeta_html("QUIETOS > 4 DÍAS SIN CAMBIO", f"{q_mas_4:,} ODS", "Sin avance de estado en > 4 días calendario", "#d97706", "#fffbeb", "#78350f")
    with e2:
        render_tarjeta_html("QUIETOS > 5 DÍAS SIN CAMBIO", f"{q_mas_5:,} ODS", "Sin avance de estado en > 5 días calendario", "#ea580c", "#fff7ed", "#7c2d12")
    with e3:
        render_tarjeta_html("QUIETOS > 7 DÍAS SIN CAMBIO", f"{q_mas_7:,} ODS", "Estancamiento crítico (> 1 semana sin cambio)", "#dc2626", "#fef2f2", "#7f1d1d")

    df_est_sel = vigentes_est[vigentes_est["Dias_Sin_Cambio"] > umbral_quieto].sort_values(
        by=["Dias_Sin_Cambio", "Process_Days"], ascending=[False, False]
    )

    if not df_est_sel.empty:
        ce1, ce2 = st.columns(2)
        with ce1:
            est_ip = df_est_sel.groupby("Estado_In_Progress", as_index=False).agg(Ordenes=("Order ID", "count")).sort_values("Ordenes", ascending=False)
            fig_eip = px.bar(est_ip, x="Ordenes", y="Estado_In_Progress", orientation="h", text="Ordenes", title=f"Estancadas (> {umbral_quieto}d) por In Progress", color_discrete_sequence=["#dc2626"])
            fig_eip.update_layout(height=300, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_eip, use_container_width=True)
        with ce2:
            est_reg = df_est_sel.groupby("Region", as_index=False).agg(Ordenes=("Order ID", "count")).sort_values("Ordenes", ascending=False).head(10)
            fig_ereg = px.bar(est_reg, x="Ordenes", y="Region", orientation="h", text="Ordenes", title=f"Top 10 Regiones con Casos Quietos (> {umbral_quieto}d)", color_discrete_sequence=["#ea580c"])
            fig_ereg.update_layout(height=300, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_ereg, use_container_width=True)

    st.markdown(f"**Listado Detallado de Órdenes Quietas (> {umbral_quieto} días sin cambio): {len(df_est_sel)} casos**")
    cols_est_show = [
        "Region", "Tienda", "Centro", "Changed_By", "Created_By", "Order ID", "Service_Type", "Categoria", "Modelo",
        "Estado_In_Progress", "Desde", "Dias_Sin_Cambio", "Cortes_Iguales", "Process_Days", "Ultima_Nota"
    ]
    st.dataframe(df_est_sel[cols_est_show], use_container_width=True, hide_index=True)

# TAB 6: TRAZABILIDAD HISTORICA POR ORDEN / CLIENTE / REFERENCIA
# ==============================================================================
with tab_traza:
    st.subheader("🔎 Trazabilidad Descarga por Descarga")
    criterio = st.text_input("Buscar por Order ID, Cliente, Modelo, Usuario o Centro de Servicio:")

    def _analizar_trazabilidad_orden(df_ord_hist: pd.DataFrame, fecha_max_base, order_id_label: str) -> dict:
        import re

        ord_df = df_ord_hist.copy()
        ord_df["Fecha_Descarga"] = pd.to_datetime(ord_df["Fecha_Descarga"], errors="coerce")
        sort_cols = ["Fecha_Descarga"]
        if "Changed on" in ord_df.columns:
            ord_df["_changed_on_sort"] = pd.to_datetime(ord_df["Changed on"], errors="coerce")
            sort_cols.append("_changed_on_sort")
        ord_df = ord_df.sort_values(sort_cols, ascending=True, na_position="last").reset_index(drop=True)
        if "_changed_on_sort" in ord_df.columns:
            ord_df = ord_df.drop(columns=["_changed_on_sort"])

        def _limpiar(v, default=""):
            if pd.isna(v):
                return default
            s = str(v).strip()
            return default if s in ("", "nan", "None", "NaT") else s

        def _fmt_fecha(v):
            ts = pd.to_datetime(v, errors="coerce")
            return ts.strftime("%d/%m/%Y") if pd.notna(ts) else "N/D"

        def _dias_num(row):
            if "Process_Days_Valid" in row.index and pd.notna(row["Process_Days_Valid"]):
                return float(row["Process_Days_Valid"])
            for col_d in ("Process_Days_Raw", "Process Days"):
                if col_d in row.index:
                    val = pd.to_numeric(row[col_d], errors="coerce")
                    if pd.notna(val):
                        return float(val) if val <= 300 else np.nan
            return np.nan

        n_cortes = len(ord_df)
        idx_con_fecha = ord_df.index[ord_df["Fecha_Descarga"].notna()].tolist()
        if idx_con_fecha:
            r_ini = ord_df.loc[idx_con_fecha[0]]
            r_fin = ord_df.loc[idx_con_fecha[-1]]
            idx_racha_start = idx_con_fecha[-1]
        else:
            r_ini = ord_df.iloc[0]
            r_fin = ord_df.iloc[-1]
            idx_racha_start = n_cortes - 1

        f_ini = pd.to_datetime(r_ini["Fecha_Descarga"], errors="coerce")
        f_fin = pd.to_datetime(r_fin["Fecha_Descarga"], errors="coerce")
        f_max_global = pd.to_datetime(fecha_max_base, errors="coerce")
        dias_seguimiento = int((f_fin - f_ini).days) if (pd.notna(f_ini) and pd.notna(f_fin)) else 0
        sigue_en_ultimo_corte = bool(pd.notna(f_fin) and pd.notna(f_max_global) and f_fin >= f_max_global)

        oid_txt = _limpiar(r_fin.get("Order ID", order_id_label), str(order_id_label))
        estatus_fin = _limpiar(r_fin.get("Order Status"), "Sin estatus")
        estatus_ini = _limpiar(r_ini.get("Order Status"), "Sin estatus")
        sub_fin = _limpiar(r_fin.get("In Progress"), "Sin subestado")
        sub_ini = _limpiar(r_ini.get("In Progress"), "Sin subestado")
        parte_fin = _limpiar(r_fin.get("Parts 1 status"), "Sin repuesto")
        usr_fin = _limpiar(r_fin.get("Changed by"), "Sin usuario")
        creador = _limpiar(r_fin.get("Created By"), "Sin creador")
        changed_on_fin = _limpiar(r_fin.get("Changed on"), "N/D")
        region = _limpiar(r_fin.get("Region_Nombre", r_fin.get("Region.1")), "Sin región")
        ciudad = _limpiar(r_fin.get("Suburb"), "")
        tienda = _limpiar(r_fin.get("Tienda_Nombre", r_fin.get("Store Name")), "Sin tienda")
        csa = _limpiar(r_fin.get("Service Provider"), "Sin centro")
        servicio = _limpiar(r_fin.get("Service type"), "N/D")
        categoria = _limpiar(r_fin.get("Category"), "N/D")
        modelo = _limpiar(r_fin.get("Model Number"), "N/D")
        cliente = _limpiar(r_fin.get("END USER NAME"), "Sin cliente")

        dias_act = _dias_num(r_fin)
        dias_ini = _dias_num(r_ini)
        dias_raw_fin = pd.to_numeric(
            r_fin.get("Process_Days_Raw", r_fin.get("Process Days", np.nan)), errors="coerce"
        )
        error_300 = bool(r_fin.get("Es_Error_300", False)) or (pd.notna(dias_raw_fin) and dias_raw_fin > 300)

        cambios_col = []
        eventos_cambio = []
        notas_hist_unicas = []
        notas_vistas = set()

        for i in range(n_cortes):
            row = ord_df.iloc[i]
            f_txt = _fmt_fecha(row["Fecha_Descarga"])
            nota_i = _limpiar(row.get("Notes"), "")
            usr_i = _limpiar(row.get("Changed by"), "Sin usuario")
            est_i = _limpiar(row.get("Order Status"), "Sin estatus")
            sub_i = _limpiar(row.get("In Progress"), "Sin subestado")
            prt_i = _limpiar(row.get("Parts 1 status"), "Sin repuesto")

            if nota_i and nota_i not in notas_vistas:
                notas_vistas.add(nota_i)
                notas_hist_unicas.append({
                    "Fecha": f_txt,
                    "Changed by": usr_i,
                    "In Progress": sub_i,
                    "Nota": nota_i,
                })

            if i == 0:
                cambios_col.append(f"Registro inicial ({est_i} / {sub_i})")
                eventos_cambio.append(
                    f"**{f_txt}:** Ingreso observado en `{est_i}` → `{sub_i}` | Parte: `{prt_i}` | Usuario: `{usr_i}`."
                )
                continue

            prev = ord_df.iloc[i - 1]
            diffs = []
            for col_chk, etq_chk in [
                ("Order Status", "Estatus"),
                ("In Progress", "Subestado"),
                ("Parts 1 status", "Parte"),
                ("Service Provider", "CSA"),
                ("Changed by", "Usuario"),
            ]:
                v_prev = _limpiar(prev.get(col_chk), "Sin dato")
                v_act = _limpiar(row.get(col_chk), "Sin dato")
                if v_prev != v_act:
                    diffs.append(f"{etq_chk}: {v_prev} → {v_act}")

            nota_prev = _limpiar(prev.get("Notes"), "")
            if nota_prev != nota_i:
                if nota_i and not nota_prev:
                    diffs.append("Se agregó nota")
                elif nota_prev and not nota_i:
                    diffs.append("Nota quedó vacía (borrada/sobrescrita)")
                else:
                    diffs.append("Nota actualizada")

            if diffs:
                txt_diff = " | ".join(diffs)
                cambios_col.append(txt_diff)
                eventos_cambio.append(f"**{f_txt}:** {txt_diff}")
            else:
                cambios_col.append("Sin cambios vs. corte anterior")

        ord_df["Cambios_vs_Corte_Anterior"] = cambios_col

        cortes_sin_cambio_sub = 1
        fecha_ini_racha = f_fin
        for i in range(idx_racha_start - 1, -1, -1):
            if _limpiar(ord_df.iloc[i].get("In Progress"), "Sin subestado") == sub_fin:
                cortes_sin_cambio_sub += 1
                f_row = pd.to_datetime(ord_df.iloc[i]["Fecha_Descarga"], errors="coerce")
                if pd.notna(f_row):
                    fecha_ini_racha = f_row
            else:
                break
        dias_en_subestado = int((f_fin - fecha_ini_racha).days) if (pd.notna(f_fin) and pd.notna(fecha_ini_racha)) else 0

        usuarios_seq = [
            u for u in dict.fromkeys(_limpiar(x, "") for x in ord_df["Changed by"].tolist())
            if u and u.lower() != "sin usuario"
        ]
        solo_srv_portal = (usuarios_seq == ["SRV_PORTAL"]) or (len(usuarios_seq) == 0 and usr_fin.upper() == "SRV_PORTAL")
        ultimo_fue_portal = usr_fin.upper() == "SRV_PORTAL"

        texto_notas_full = " \n ".join(n["Nota"] for n in notas_hist_unicas).lower()
        reglas_tema = [
            ("riesgo", r"molest|enojad|pondra dp|derecho de petici|\bsic\b|queja|reclamo|inconform|demanda|no tiene cobertura|escalad", "Riesgo cliente / DP / SIC"),
            ("rma", r"rma|carta cambio|autoriza cambio|cambio del producto|devoluci[oó]n|reembolso|refund|nota cr[eé]dito", "Trámite RMA / Cambio / Refund"),
            ("reparado", r"producto reparado|cargar las evidencias|cierre de la ods|pendiente cierre|listo para entrega", "Reparado pend. evidencias o cierre"),
            ("sin_stock", r"no disponible en inventario|sin stock|agotad|espera de que llegue|pendiente pedido|demora en despacho|backorder", "Demora / sin stock de repuesto"),
            ("sin_contacto", r"no contesta|no responde|buz[oó]n|ilocalizable|cliente ausente|sin contacto", "Sin contacto con cliente"),
            ("validacion", r"validaci[oó]n|aprobaci[oó]n|free of charge|\bfoc\b|garant[ií]a", "Validación / aprobación / FOC"),
            ("visita", r"visita|agend|programad|reprogram", "Gestión de visita / agenda"),
            ("tecnico", r"open cell|compresor|tarjeta|main\b|display|panel|pantalla|diagn[oó]stic", "Hallazgo técnico / parte"),
        ]
        temas_cod, temas_lbl = [], []
        for cod, pat, etq in reglas_tema:
            if re.search(pat, texto_notas_full):
                temas_cod.append(cod)
                temas_lbl.append(etq)

        estatus_low = estatus_fin.lower()
        sub_low = sub_fin.lower()
        parte_low = parte_fin.lower()
        nota_fin = _limpiar(r_fin.get("Notes"), "")
        es_cerrada = estatus_low in ("completed repair", "canceled", "closed", "cancelled")

        dias_txt = f"{int(dias_act)}d" if pd.notna(dias_act) else ("Error >300d" if error_300 else "N/D")
        delta_dias_txt = ""
        if pd.notna(dias_act) and pd.notna(dias_ini) and n_cortes > 1:
            delta_dias_txt = f" (pasó de {int(dias_ini)}d a {int(dias_act)}d)"

        que_ha_pasado = [
            f"- **Situación actual:** Orden en **`{estatus_fin}` / `{sub_fin}`**, repuesto **`{parte_fin}`** y antigüedad de **{dias_txt}**{delta_dias_txt}.",
            f"- **Cobertura histórica:** **{n_cortes}** corte(s) entre **{_fmt_fecha(f_ini)}** y **{_fmt_fecha(f_fin)}** ({dias_seguimiento}d de seguimiento). "
            + (
                "Sigue activa en el último corte cargado."
                if sigue_en_ultimo_corte
                else f"**No aparece en el último corte ({_fmt_fecha(f_max_global)})**: revisar cierre, cancelación o salida de base."
            ),
        ]
        if estatus_ini != estatus_fin or sub_ini != sub_fin:
            que_ha_pasado.append(f"- **Evolución:** Inició en `{estatus_ini}` / `{sub_ini}` y avanzó a `{estatus_fin}` / `{sub_fin}`.")
        elif n_cortes > 1:
            que_ha_pasado.append(f"- **Estancamiento:** **{cortes_sin_cambio_sub} corte(s) consecutivos ({dias_en_subestado}d)** sin cambiar de subestado (`{sub_fin}`).")

        if len(notas_hist_unicas) == 0:
            que_ha_pasado.append("- **Notas:** Sin notas registradas en ningún corte.")
        elif len(notas_hist_unicas) == 1 and n_cortes > 1:
            aviso = " (en el último corte aparece vacía — posible sobrescritura)" if not nota_fin else " (sin actualización entre cortes)"
            que_ha_pasado.append(f"- **Notas:** Solo **1 nota única** en {n_cortes} cortes{aviso}.")
        else:
            aviso = " — **en el corte actual está vacía** (se rescató el historial previo)." if not nota_fin else "."
            que_ha_pasado.append(f"- **Notas:** **{len(notas_hist_unicas)} nota(s) distinta(s)** en el histórico{aviso}")

        if temas_lbl:
            que_ha_pasado.append(f"- **Temas detectados en notas:** {', '.join(temas_lbl)}.")
        if solo_srv_portal:
            que_ha_pasado.append("- **Interacción de usuarios:** Solo figura **`SRV_PORTAL`** (sin evidencia de último toque por agente humano).")
        elif usuarios_seq:
            que_ha_pasado.append(f"- **Usuarios que han intervenido:** {' → '.join(usuarios_seq[-5:])}.")
        if error_300:
            que_ha_pasado.append(f"- **Alerta de dato:** `Process_Days_Raw` marca **{int(dias_raw_fin) if pd.notna(dias_raw_fin) else dias_raw_fin}** (> 300d, posible error de fecha en SAP).")

        acciones = []
        ref_agente = f" (último usuario: {usr_fin})" if usr_fin and usr_fin.upper() not in ("SRV_PORTAL", "SIN USUARIO") else ""
        ref_csa = f"CSA {csa}" if csa != "Sin centro" else "CSA asignado"
        ref_tienda = f"Tienda {tienda}" if tienda != "Sin tienda" else "Distribuidor / Tienda"
        ref_cliente = f"Cliente {cliente}" if cliente != "Sin cliente" else "Cliente final"

        if not sigue_en_ultimo_corte or es_cerrada:
            motivo_cierre = f"Orden en estatus `{estatus_fin}`" if es_cerrada else f"Ausente en corte {_fmt_fecha(f_max_global)}"
            acciones.append({
                "Prioridad": "Seguimiento",
                "Que_Realizar": "Confirmar cierre definitivo en portal, validar factura/evidencia cargada y archivar seguimiento (solo reabrir si hay queja posterior).",
                "A_Quien": f"Tracking / {ref_csa}{ref_agente}",
                "Evidencia": motivo_cierre,
            })
        else:
            if "riesgo" in temas_cod:
                acciones.append({
                    "Prioridad": "Crítica",
                    "Que_Realizar": "Activar contención hoy mismo: contactar al cliente para informar estatus real, fecha compromiso y evitar escalamiento a DP / SIC.",
                    "A_Quien": f"PQR / Risk Management + {ref_cliente}",
                    "Evidencia": "Alerta de molestia, queja, DP o SIC en notas históricas.",
                })
            if "sin_stock" in temas_cod:
                acciones.append({
                    "Prioridad": "Alta",
                    "Que_Realizar": "Confirmar ETA real de despacho del repuesto o escalar a reemplazo / carta cambio si no hay disponibilidad próxima.",
                    "A_Quien": f"Logística / Repuestos + RMA / Cambios (copia {ref_csa})",
                    "Evidencia": "Notas reportan demora, backorder o falta de inventario.",
                })
            if parte_low == "open":
                acciones.append({
                    "Prioridad": "Alta",
                    "Que_Realizar": "Validar estado del pedido de repuesto (`Open`), número de guía y confirmación de recepción en taller.",
                    "A_Quien": f"Tracking + Logística / Repuestos + {ref_csa}",
                    "Evidencia": f"Parts 1 status = Open (antigüedad {dias_txt}).",
                })
            if parte_low == "free of charge" or "validat" in sub_low or "validacion" in temas_cod:
                acciones.append({
                    "Prioridad": "Alta",
                    "Que_Realizar": "Destrabar aprobación interna de garantía / Free of Charge (revisar soportes fotográficos y factura) para autorizar despacho o reparación.",
                    "A_Quien": f"Garantías / Validaciones FOC + {ref_csa}{ref_agente}",
                    "Evidencia": f"Subestado `{sub_fin}` / Parte `{parte_fin}`.",
                })
            if "rma" in temas_cod or "refund" in sub_low:
                acciones.append({
                    "Prioridad": "Alta",
                    "Que_Realizar": "Agilizar documentación de RMA / carta cambio o reembolso (validación con tienda, firma del cliente y entrega de soporte).",
                    "A_Quien": f"RMA / Cambios + Dealers Support ({ref_tienda})",
                    "Evidencia": f"Subestado `{sub_fin}` / mención de RMA, cambio o refund en notas.",
                })
            if "reparado" in temas_cod:
                acciones.append({
                    "Prioridad": "Alta",
                    "Que_Realizar": "Exigir cargue inmediato de evidencias de reparación/entrega y ejecutar cierre administrativo de la ODS hoy mismo.",
                    "A_Quien": f"{ref_csa} (seguimiento: Tracking)",
                    "Evidencia": "Notas indican producto reparado pendiente de evidencias o cierre.",
                })
            if estatus_low == "assigned":
                acciones.append({
                    "Prioridad": "Alta",
                    "Que_Realizar": "Confirmar aceptación inmediata de la orden por el taller o reasignar hoy a otro centro con capacidad.",
                    "A_Quien": f"{ref_csa} (coordinación: Tracking)",
                    "Evidencia": f"Order Status permanece en Assigned ({dias_txt}).",
                })
            if "sin_contacto" in temas_cod:
                acciones.append({
                    "Prioridad": "Media",
                    "Que_Realizar": "Ejecutar reintento multicanal (llamada + WhatsApp + correo), validar teléfono con la tienda de origen y dejar evidencia.",
                    "A_Quien": f"{ref_csa} + Dealers Support ({ref_tienda}) → {ref_cliente}",
                    "Evidencia": "Notas reportan cliente sin respuesta / ilocalizable.",
                })
            if solo_srv_portal or ultimo_fue_portal:
                acciones.append({
                    "Prioridad": "Media",
                    "Que_Realizar": "Asignar responsable humano para auditar la gestión real del taller y dejar nota actualizada con fecha compromiso en el portal.",
                    "A_Quien": f"Tracking / Supervisor operativo (hoy figura {usr_fin})",
                    "Evidencia": "Último movimiento bajo SRV_PORTAL sin toque de agente.",
                })
            if dias_en_subestado > 4 and n_cortes > 1:
                acciones.append({
                    "Prioridad": "Media",
                    "Que_Realizar": f"Escalar el estancamiento de {dias_en_subestado}d en `{sub_fin}` y fijar siguiente hito con fecha exacta de revisión.",
                    "A_Quien": f"Tracking + {ref_csa}{ref_agente}",
                    "Evidencia": f"{cortes_sin_cambio_sub} cortes seguidos en `{sub_fin}`.",
                })
            if not nota_fin:
                acciones.append({
                    "Prioridad": "Media",
                    "Que_Realizar": "Solicitar registro obligatorio de nota operativa en SAP/portal con avance real, bloqueo actual y próximo paso.",
                    "A_Quien": f"{ref_csa}{ref_agente if ref_agente else f' / Creador {creador}'}",
                    "Evidencia": "El último corte no tiene nota registrada.",
                })
            if error_300:
                acciones.append({
                    "Prioridad": "Media",
                    "Que_Realizar": "Auditar fecha de creación vs. modificación de la ODS en SAP para corregir la antigüedad (> 300 días).",
                    "A_Quien": f"Soporte Datos / Back Office Hisense (Creador: {creador})",
                    "Evidencia": f"Process_Days_Raw = {int(dias_raw_fin) if pd.notna(dias_raw_fin) else dias_raw_fin}.",
                })
            if not acciones:
                acciones.append({
                    "Prioridad": "Seguimiento",
                    "Que_Realizar": "Mantener monitoreo preventivo: confirmar fecha de visita/reparación y validar que no falten repuestos para cerrar dentro de SLA.",
                    "A_Quien": f"{ref_csa} (monitoreo: Tracking)",
                    "Evidencia": f"Caso activo en `{sub_fin}` ({dias_txt}) sin alertas críticas en notas.",
                })

        orden_prio = {"Crítica": 0, "Alta": 1, "Media": 2, "Seguimiento": 3}
        acciones = sorted(acciones, key=lambda x: orden_prio.get(x["Prioridad"], 9))

        if not sigue_en_ultimo_corte or es_cerrada:
            nivel_alerta = "cerrada"
        elif any(a["Prioridad"] == "Crítica" for a in acciones) or (pd.notna(dias_act) and dias_act >= 15):
            nivel_alerta = "critica"
        elif any(a["Prioridad"] == "Alta" for a in acciones) or (pd.notna(dias_act) and dias_act >= 7):
            nivel_alerta = "alta"
        else:
            nivel_alerta = "ok"

        ficha = {
            "Order ID": oid_txt,
            "Estatus actual": f"{estatus_fin} / {sub_fin}",
            "Estatus inicial": f"{estatus_ini} / {sub_ini}",
            "Antigüedad actual": dias_txt,
            "Repuesto (Parts 1 status)": parte_fin,
            "Cortes / Ventana": f"{n_cortes} corte(s) | {_fmt_fecha(f_ini)} → {_fmt_fecha(f_fin)} ({dias_seguimiento}d)",
            "Días en subestado actual": f"{dias_en_subestado}d ({cortes_sin_cambio_sub} corte(s) en {sub_fin})",
            "CSA (Service Provider)": csa,
            "Tienda / Distribuidor": tienda,
            "Región / Ciudad": f"{region} — {ciudad}" if ciudad else region,
            "Cliente (End User)": cliente,
            "Equipo (Categoría / Modelo)": f"{categoria} | {modelo} ({servicio})",
            "Creado por / Último cambio": f"{creador} / {usr_fin} ({changed_on_fin})",
        }

        return {
            "oid": oid_txt,
            "df_hist": ord_df,
            "ficha": ficha,
            "que_ha_pasado": que_ha_pasado,
            "eventos_cambio": eventos_cambio,
            "notas_unicas": notas_hist_unicas,
            "acciones": acciones,
            "nivel_alerta": nivel_alerta,
            "n_cortes": n_cortes,
            "dias_act": dias_act,
            "dias_en_sub": dias_en_subestado,
            "estatus_fin": estatus_fin,
            "sub_fin": sub_fin,
            "parte_fin": parte_fin,
            "usr_fin": usr_fin,
            "solo_srv": solo_srv_portal,
            "sigue_activa": sigue_en_ultimo_corte,
        }

    def _generar_excel_trazabilidad(info: dict, fecha_corte_str: str, df_busqueda_extra: pd.DataFrame = None) -> bytes:
        import io
        import re
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        def _clean(val):
            if pd.isna(val):
                return ""
            return re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", "", str(val))

        def _clean_md(txt):
            return _clean(txt).replace("**", "").replace("`", "").replace("*", "")

        def _calc_height(text_val, chars_per_line=95, min_h=20, max_h=160):
            s = _clean(text_val)
            if not s:
                return min_h
            lineas = sum(
                max(1, (len(ln) + chars_per_line - 1) // chars_per_line)
                for ln in (s.splitlines() or [s])
            )
            return min(max_h, max(min_h, lineas * 14.5 + 4))

        wb = Workbook()
        fill_navy = PatternFill("solid", fgColor="0F172A")
        fill_head = PatternFill("solid", fgColor="F1F5F9")
        fill_zebra = PatternFill("solid", fgColor="F8FAFC")
        fill_white = PatternFill("solid", fgColor="FFFFFF")
        fill_warn = PatternFill("solid", fgColor="FFFBEB")
        fill_info = PatternFill("solid", fgColor="EFF6FF")
        fill_note = PatternFill("solid", fgColor="F0F9FF")
        fills_prio = {
            "Crítica": (PatternFill("solid", fgColor="FEE2E2"), Font(name="Calibri", size=10, bold=True, color="991B1B")),
            "Alta": (PatternFill("solid", fgColor="FEF3C7"), Font(name="Calibri", size=10, bold=True, color="92400E")),
            "Media": (PatternFill("solid", fgColor="DBEAFE"), Font(name="Calibri", size=10, bold=True, color="1E40AF")),
            "Seguimiento": (PatternFill("solid", fgColor="DCFCE7"), Font(name="Calibri", size=10, bold=True, color="166534")),
        }
        thin = Side(border_style="thin", color="E2E8F0")
        med = Side(border_style="medium", color="CBD5E1")
        borde = Border(left=thin, right=thin, top=thin, bottom=thin)
        borde_h = Border(left=thin, right=thin, top=thin, bottom=med)
        f_title = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
        f_head = Font(name="Calibri", size=10, bold=True, color="334155")
        f_lbl = Font(name="Calibri", size=10, bold=True, color="475569")
        f_cell = Font(name="Calibri", size=10, bold=False, color="0F172A")
        f_warn = Font(name="Calibri", size=11, bold=True, color="92400E")
        f_info = Font(name="Calibri", size=11, bold=True, color="1E40AF")

        ws1 = wb.active
        ws1.title = "Resumen del Caso"
        ws1.views.sheetView[0].showGridLines = False
        ws1.merge_cells("A1:D1")
        ct = ws1["A1"]
        ct.value = f"Trazabilidad y Diagnóstico — ODS {info['oid']} (Base al {fecha_corte_str})"
        ct.font = f_title
        ct.fill = fill_navy
        ct.alignment = Alignment(horizontal="left", vertical="center")
        ws1.row_dimensions[1].height = 28

        r = 3
        ws1.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
        cf = ws1.cell(row=r, column=1, value="1. Ficha del Caso")
        cf.font = f_head
        cf.fill = fill_head
        for ci in range(1, 5):
            ws1.cell(row=r, column=ci).border = borde_h
        ws1.row_dimensions[r].height = 22
        r += 1

        for idx_f, (k_f, v_f) in enumerate(info["ficha"].items()):
            fill_row = fill_white if idx_f % 2 == 0 else fill_zebra
            ck = ws1.cell(row=r, column=1, value=_clean(k_f))
            ck.font = f_lbl
            ck.fill = fill_row
            ck.border = borde
            ck.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            ws1.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
            cv = ws1.cell(row=r, column=2, value=_clean(v_f))
            cv.data_type = "s"
            cv.number_format = "@"
            cv.font = f_cell
            cv.fill = fill_row
            cv.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            for ci in range(2, 5):
                ws1.cell(row=r, column=ci).border = borde
            ws1.row_dimensions[r].height = _calc_height(v_f, chars_per_line=95, min_h=19)
            r += 1

        def _escribir_lista(fila_ini, titulo, lineas, f_sec, fill_sec):
            ws1.merge_cells(start_row=fila_ini, start_column=1, end_row=fila_ini, end_column=4)
            cs = ws1.cell(row=fila_ini, column=1, value=titulo)
            cs.font = f_sec
            cs.fill = fill_sec
            for ci in range(1, 5):
                ws1.cell(row=fila_ini, column=ci).border = borde
            ws1.row_dimensions[fila_ini].height = 24
            rf = fila_ini + 1
            for ln in lineas:
                txt_ln = _clean_md(ln)
                ws1.merge_cells(start_row=rf, start_column=1, end_row=rf, end_column=4)
                cl = ws1.cell(row=rf, column=1, value=txt_ln)
                cl.data_type = "s"
                cl.number_format = "@"
                cl.font = f_cell
                cl.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                for ci in range(1, 5):
                    ws1.cell(row=rf, column=ci).border = borde
                ws1.row_dimensions[rf].height = _calc_height(txt_ln, chars_per_line=118, min_h=20)
                rf += 1
            return rf

        r += 1
        r = _escribir_lista(r, "2. ¿Qué ha pasado? (Diagnóstico)", info["que_ha_pasado"], f_warn, fill_warn)
        r += 1
        r = _escribir_lista(r, "3. Cambios Reales Detectados entre Descargas", info["eventos_cambio"], f_info, fill_info)

        r += 1
        ws1.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
        cp = ws1.cell(row=r, column=1, value="4. Plan de Acción — ¿Qué debemos realizar y a quién?")
        cp.font = f_info
        cp.fill = fill_info
        for ci in range(1, 5):
            ws1.cell(row=r, column=ci).border = borde
        ws1.row_dimensions[r].height = 24
        r += 1

        for ci, h_txt in enumerate(["Prioridad", "Qué debemos realizar", "A quién (Responsable / Escalamiento)", "Evidencia"], start=1):
            hc = ws1.cell(row=r, column=ci, value=h_txt)
            hc.font = f_head
            hc.fill = fill_head
            hc.border = borde_h
            hc.alignment = Alignment(horizontal="center" if ci == 1 else "left", vertical="center", wrap_text=True)
        ws1.row_dimensions[r].height = 24
        r += 1

        for acc in info["acciones"]:
            prio = acc["Prioridad"]
            p_fill, p_font = fills_prio.get(prio, (fill_white, f_cell))
            c1 = ws1.cell(row=r, column=1, value=prio)
            c1.fill = p_fill
            c1.font = p_font
            c1.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
            c1.border = borde
            for ci, key in [(2, "Que_Realizar"), (3, "A_Quien"), (4, "Evidencia")]:
                cc = ws1.cell(row=r, column=ci, value=_clean_md(acc[key]))
                cc.data_type = "s"
                cc.number_format = "@"
                cc.font = f_cell
                cc.fill = fill_white
                cc.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                cc.border = borde
            ws1.row_dimensions[r].height = max(
                _calc_height(acc["Que_Realizar"], chars_per_line=46, min_h=24),
                _calc_height(acc["A_Quien"], chars_per_line=32, min_h=24),
                _calc_height(acc["Evidencia"], chars_per_line=28, min_h=24),
            )
            r += 1

        if info["notas_unicas"]:
            r += 1
            ws1.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
            cn = ws1.cell(row=r, column=1, value="5. Notas Únicas Registradas en el Histórico (anti-sobrescritura)")
            cn.font = f_head
            cn.fill = fill_note
            for ci in range(1, 5):
                ws1.cell(row=r, column=ci).border = borde
            ws1.row_dimensions[r].height = 22
            r += 1
            for ci, h_n in [(1, "Fecha Corte"), (2, "Nota Completa"), (3, "Subestado"), (4, "Usuario")]:
                hc = ws1.cell(row=r, column=ci, value=h_n)
                hc.font = f_head
                hc.fill = fill_head
                hc.border = borde_h
                hc.alignment = Alignment(horizontal="left", vertical="center")
            ws1.row_dimensions[r].height = 21
            r += 1
            for n_item in info["notas_unicas"]:
                for ci, val_n in [(1, n_item["Fecha"]), (2, n_item["Nota"]), (3, n_item["In Progress"]), (4, n_item["Changed by"])]:
                    cc = ws1.cell(row=r, column=ci, value=_clean(val_n))
                    cc.data_type = "s"
                    cc.number_format = "@"
                    cc.font = f_cell
                    cc.fill = fill_white
                    cc.border = borde
                    cc.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                ws1.row_dimensions[r].height = _calc_height(n_item["Nota"], chars_per_line=48, min_h=22, max_h=180)
                r += 1

        ws1.column_dimensions["A"].width = 24
        ws1.column_dimensions["B"].width = 50
        ws1.column_dimensions["C"].width = 35
        ws1.column_dimensions["D"].width = 32

        def _escribir_hoja_tabla(nombre_hoja, df_tab, cols_orden):
            ws = wb.create_sheet(title=nombre_hoja)
            ws.views.sheetView[0].showGridLines = False
            cols_use = [c for c in cols_orden if c in df_tab.columns]
            labels = {
                "Fecha_Descarga": "Fecha Descarga",
                "Process_Days_Raw": "Process Days",
                "Cambios_vs_Corte_Anterior": "Cambios vs. Corte Anterior",
            }
            anchos = {
                "Fecha_Descarga": 15, "Order ID": 14, "Region_Nombre": 17, "Tienda_Nombre": 28,
                "Service Provider": 30, "Changed by": 15, "Created By": 15, "Service type": 14,
                "Order Status": 15, "In Progress": 20, "Parts 1 status": 16, "Process_Days_Raw": 14,
                "Cambios_vs_Corte_Anterior": 42, "Category": 11, "Model Number": 16,
                "END USER NAME": 22, "Notes": 54,
            }
            cols_wrap = {"Notes", "Cambios_vs_Corte_Anterior", "Service Provider", "Tienda_Nombre"}
            ws.row_dimensions[1].height = 26
            for ci, c_name in enumerate(cols_use, start=1):
                hc = ws.cell(row=1, column=ci, value=labels.get(c_name, c_name))
                hc.font = f_head
                hc.fill = fill_head
                hc.border = borde_h
                hc.alignment = Alignment(horizontal="right" if c_name == "Process_Days_Raw" else "left", vertical="center", wrap_text=True)

            for r_idx, (_, rv) in enumerate(df_tab.iterrows(), start=2):
                fill_f = fill_white if r_idx % 2 == 0 else fill_zebra
                max_h_row = 20
                for ci, c_name in enumerate(cols_use, start=1):
                    raw_v = rv[c_name]
                    cc = ws.cell(row=r_idx, column=ci)
                    cc.font = f_cell
                    cc.fill = fill_f
                    cc.border = borde
                    if c_name == "Fecha_Descarga":
                        ts = pd.to_datetime(raw_v, errors="coerce")
                        if pd.notna(ts):
                            cc.value = ts.to_pydatetime()
                            cc.number_format = "dd/mm/yyyy"
                        else:
                            cc.value = ""
                        cc.alignment = Alignment(horizontal="center", vertical="top")
                    elif c_name == "Process_Days_Raw":
                        nv = pd.to_numeric(raw_v, errors="coerce")
                        if pd.notna(nv):
                            nf = float(nv)
                            cc.value = int(nf) if nf.is_integer() else round(nf, 1)
                            cc.number_format = "0" if nf.is_integer() else "0.0"
                        else:
                            cc.value = ""
                        cc.alignment = Alignment(horizontal="right", vertical="top")
                    elif c_name == "Order ID":
                        cc.value = _clean(raw_v)
                        cc.data_type = "s"
                        cc.number_format = "@"
                        cc.alignment = Alignment(horizontal="right", vertical="top")
                    else:
                        txt_v = _clean(raw_v)
                        cc.value = txt_v
                        cc.data_type = "s"
                        cc.number_format = "@"
                        usa_wrap = c_name in cols_wrap
                        cc.alignment = Alignment(horizontal="left", vertical="top", wrap_text=usa_wrap)
                        if usa_wrap and txt_v:
                            h_est = _calc_height(txt_v, chars_per_line=max(24, anchos.get(c_name, 30) - 2), min_h=20, max_h=160)
                            if h_est > max_h_row:
                                max_h_row = h_est
                ws.row_dimensions[r_idx].height = max_h_row

            for ci, c_name in enumerate(cols_use, start=1):
                ws.column_dimensions[get_column_letter(ci)].width = anchos.get(c_name, 16)
            ws.freeze_panes = "A2"
            if cols_use:
                ws.auto_filter.ref = f"A1:{get_column_letter(len(cols_use))}{len(df_tab) + 1}"

        cols_excel_ord = [
            "Fecha_Descarga", "Order ID", "Process_Days_Raw", "Order Status", "In Progress",
            "Parts 1 status", "Cambios_vs_Corte_Anterior", "Changed by", "Created By",
            "Service Provider", "Tienda_Nombre", "Region_Nombre",
            "Service type", "Category", "Model Number", "END USER NAME", "Notes",
        ]
        _escribir_hoja_tabla("Histórico ODS", info["df_hist"], cols_excel_ord)
        if df_busqueda_extra is not None and not df_busqueda_extra.empty:
            cols_excel_all = [c for c in cols_excel_ord if c != "Cambios_vs_Corte_Anterior"]
            _escribir_hoja_tabla("Búsqueda Completa", df_busqueda_extra, cols_excel_all)

        buffer = io.BytesIO()
        wb.save(buffer)
        buffer.seek(0)
        return buffer.getvalue()

    if criterio.strip():
        q = criterio.strip()
        mask = (
            df["Order ID"].str.contains(q, case=False, na=False, regex=False)
            | df["END USER NAME"].str.contains(q, case=False, na=False, regex=False)
            | df["Model Number"].str.contains(q, case=False, na=False, regex=False)
            | df["Service Provider"].str.contains(q, case=False, na=False, regex=False)
            | df["Changed by"].str.contains(q, case=False, na=False, regex=False)
            | df["Created By"].str.contains(q, case=False, na=False, regex=False)
        )
        hist = df[mask].sort_values(["Order ID", "Fecha_Descarga"]).copy()
        if hist.empty:
            st.warning("No se encontraron registros con ese criterio de búsqueda.")
        else:
            ordenes_unicas = sorted(hist["Order ID"].dropna().astype(str).unique().tolist())
            if len(ordenes_unicas) == 1:
                oid_sel = ordenes_unicas[0]
                filtrar_tabla_sel = False
            else:
                st.info(f"Se encontraron **{len(hist)}** registros en **{len(ordenes_unicas)}** órdenes distintas.")
                c_sel1, c_sel2 = st.columns([2, 1])
                with c_sel1:
                    oid_sel = st.selectbox(
                        "Selecciona la Order ID para ver el resumen del caso y su plan de acción:",
                        options=ordenes_unicas,
                        key="sel_oid_resumen_traza",
                    )
                with c_sel2:
                    filtrar_tabla_sel = st.checkbox(
                        "Mostrar solo esta orden en la tabla inferior",
                        value=False,
                        key="chk_filtrar_tabla_traza",
                    )

            df_ord_sel = hist[hist["Order ID"].astype(str) == str(oid_sel)].copy()
            fecha_max_global = pd.to_datetime(df["Fecha_Descarga"], errors="coerce").max()
            info_traza = _analizar_trazabilidad_orden(df_ord_sel, fecha_max_global, oid_sel)

            c_tr_tit, c_tr_btn = st.columns([3, 1])
            with c_tr_tit:
                st.markdown(f"### 📋 Resumen Ejecutivo del Caso — ODS `{info_traza['oid']}`")
            with c_tr_btn:
                f_corte_str = pd.Timestamp(fecha_max_global).strftime("%d/%m/%Y") if pd.notna(fecha_max_global) else "N/D"
                f_file_str = pd.Timestamp(fecha_max_global).strftime("%Y%m%d") if pd.notna(fecha_max_global) else "sin_fecha"
                slug_oid = "".join(ch for ch in str(info_traza["oid"]) if ch.isalnum() or ch in ("_", "-"))
                df_extra_xl = hist if len(ordenes_unicas) > 1 else None
                try:
                    xlsx_traza = _generar_excel_trazabilidad(info_traza, f_corte_str, df_busqueda_extra=df_extra_xl)
                    st.download_button(
                        label="⬇️ Descargar trazabilidad (.xlsx)",
                        data=xlsx_traza,
                        file_name=f"trazabilidad_hisense_ODS_{slug_oid}_{f_file_str}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"btn_dl_traza_{slug_oid}",
                    )
                except ModuleNotFoundError:
                    st.caption("Falta `openpyxl` para `.xlsx`; se habilitó respaldo `.csv`.")
                    st.download_button(
                        label="⬇️ Descargar trazabilidad (.csv)",
                        data=info_traza["df_hist"].to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"trazabilidad_hisense_ODS_{slug_oid}_{f_file_str}.csv",
                        mime="text/csv",
                        key=f"btn_dl_traza_csv_{slug_oid}",
                    )

            delta_usr = (
                "Solo SRV_PORTAL" if info_traza["solo_srv"]
                else ("Sin usuario registrado" if info_traza["usr_fin"] == "Sin usuario" else "Con toque de usuario")
            )
            t_m1, t_m2, t_m3, t_m4, t_m5 = st.columns(5)
            dias_val = info_traza["dias_act"]
            t_m1.metric("Estatus Actual", info_traza["estatus_fin"], delta=info_traza["sub_fin"], delta_color="off")
            t_m2.metric("Antigüedad", f"{int(dias_val)} d" if pd.notna(dias_val) else "N/D", delta=f"{info_traza['dias_en_sub']}d en subestado", delta_color="inverse" if info_traza["dias_en_sub"] > 4 else "off")
            t_m3.metric("Repuesto", info_traza["parte_fin"], delta="Requiere seguimiento" if info_traza["parte_fin"].lower() in ("open", "free of charge") else "Sin alerta parte", delta_color="inverse" if info_traza["parte_fin"].lower() in ("open", "free of charge") else "off")
            t_m4.metric("Cortes Observados", f"{info_traza['n_cortes']}", delta="Activa en último corte" if info_traza["sigue_activa"] else "No está en último corte", delta_color="off")
            t_m5.metric("Último Usuario", info_traza["usr_fin"], delta=delta_usr, delta_color="inverse" if info_traza["solo_srv"] else "off")

            c_diag1, c_diag2 = st.columns(2)
            with c_diag1:
                texto_diag = "**🔍 ¿Qué ha pasado con este caso?**\n\n" + "\n".join(info_traza["que_ha_pasado"])
                if info_traza["nivel_alerta"] == "critica":
                    st.error(texto_diag)
                elif info_traza["nivel_alerta"] == "alta":
                    st.warning(texto_diag)
                else:
                    st.success(texto_diag)

            with c_diag2:
                st.info(
                    "**📌 Cambios reales entre descargas**\n\n"
                    + "\n".join(f"- {ev}" for ev in info_traza["eventos_cambio"])
                )

            with st.expander("🗂️ Ficha del Caso y Notas Únicas Rescatadas", expanded=False):
                c_f1, c_f2 = st.columns(2)
                f_items = list(info_traza["ficha"].items())
                mitad = (len(f_items) + 1) // 2
                with c_f1:
                    st.markdown("\n".join(f"- **{k}:** {v}" for k, v in f_items[:mitad]))
                with c_f2:
                    st.markdown("\n".join(f"- **{k}:** {v}" for k, v in f_items[mitad:]))
                if info_traza["notas_unicas"]:
                    st.markdown("**Notas únicas registradas (incluye notas previas si SAP las sobrescribió):**")
                    st.dataframe(pd.DataFrame(info_traza["notas_unicas"]), use_container_width=True, hide_index=True)

            st.markdown("**🛠️ Plan de Acción: ¿Qué debemos realizar y a quién?**")
            df_acciones_show = pd.DataFrame(info_traza["acciones"]).rename(
                columns={
                    "Que_Realizar": "Qué debemos realizar",
                    "A_Quien": "A quién (Responsable / Escalamiento)",
                }
            )
            st.dataframe(
                df_acciones_show,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Prioridad": st.column_config.TextColumn("Prioridad", width="small"),
                    "Qué debemos realizar": st.column_config.TextColumn("Qué debemos realizar", width="large"),
                    "A quién (Responsable / Escalamiento)": st.column_config.TextColumn("A quién (Responsable / Escalamiento)", width="medium"),
                    "Evidencia": st.column_config.TextColumn("Evidencia", width="medium"),
                },
            )

            st.markdown("**📜 Histórico Descarga por Descarga**")
            hist_base = df_ord_sel.copy() if (len(ordenes_unicas) > 1 and filtrar_tabla_sel) else hist.copy()
            hist_base["Fecha_Descarga"] = pd.to_datetime(hist_base["Fecha_Descarga"], errors="coerce").dt.strftime("%d/%m/%Y")
            cols_h = [
                c for c in [
                    "Fecha_Descarga", "Order ID", "Region_Nombre", "Tienda_Nombre",
                    "Service Provider", "Changed by", "Created By", "Service type", "Order Status", "In Progress",
                    "Parts 1 status", "Process_Days_Raw", "Category", "Model Number", "END USER NAME", "Notes"
                ] if c in hist_base.columns
            ]
            st.dataframe(hist_base[cols_h], use_container_width=True, hide_index=True)
# ==============================================================================
# TAB 7: ESTANCAMIENTO POR USUARIO (`Changed by`) Y REGIÓN
# ==============================================================================
with tab_estancados_usr:
    st.subheader("👤 Alertas de Estancamiento por Usuario (`Changed by`) y Región (> 4, > 5 y > 7 Días)")

    c_usr_opt1, c_usr_opt2 = st.columns([1.2, 1.8])
    with c_usr_opt1:
        umbral_quieto_usr = st.radio(
            "Filtrar tabla por días calendario sin cambio:",
            options=[4, 5, 7],
            index=0,
            format_func=lambda d: f"Más de {d} días sin cambio (> {d}d)",
            horizontal=True,
            key="radio_est_usr",
        )
    with c_usr_opt2:
        exigir_nota_igual_usr = st.checkbox(
            "Exigir también que la nota (`Notes`) no haya cambiado entre cortes",
            value=False,
            key="chk_est_usr",
        )

    vigentes_usr = calcular_estancamiento_vigente(df_filtrado, fecha_sel, exigir_nota_igual_usr)

    qu_mas_4 = int((vigentes_usr["Dias_Sin_Cambio"] > 4).sum())
    qu_mas_5 = int((vigentes_usr["Dias_Sin_Cambio"] > 5).sum())
    qu_mas_7 = int((vigentes_usr["Dias_Sin_Cambio"] > 7).sum())

    eu1, eu2, eu3 = st.columns(3)
    with eu1:
        render_tarjeta_html("QUIETOS > 4 DÍAS SIN CAMBIO", f"{qu_mas_4:,} ODS", "Sin avance de estado en > 4 días calendario", "#d97706", "#fffbeb", "#78350f")
    with eu2:
        render_tarjeta_html("QUIETOS > 5 DÍAS SIN CAMBIO", f"{qu_mas_5:,} ODS", "Sin avance de estado en > 5 días calendario", "#ea580c", "#fff7ed", "#7c2d12")
    with eu3:
        render_tarjeta_html("QUIETOS > 7 DÍAS SIN CAMBIO", f"{qu_mas_7:,} ODS", "Estancamiento crítico (> 1 semana sin cambio)", "#dc2626", "#fef2f2", "#7f1d1d")

    df_est_usr_sel = vigentes_usr[vigentes_usr["Dias_Sin_Cambio"] > umbral_quieto_usr].sort_values(
        by=["Dias_Sin_Cambio", "Process_Days"], ascending=[False, False]
    )

    if not df_est_usr_sel.empty:
        cu1, cu2, cu3 = st.columns(3)
        with cu1:
            est_usr_g = (
                df_est_usr_sel.groupby("Changed_By", as_index=False)
                .agg(Ordenes=("Order ID", "count"))
                .sort_values("Ordenes", ascending=False)
                .head(10)
            )
            fig_eusr = px.bar(
                est_usr_g,
                x="Ordenes",
                y="Changed_By",
                orientation="h",
                text="Ordenes",
                title=f"Top 10 Usuarios (Changed by) Quietos (> {umbral_quieto_usr}d)",
                color_discrete_sequence=["#7c3aed"],
            )
            fig_eusr.update_layout(height=320, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_eusr, use_container_width=True)

        with cu2:
            est_ip_u = (
                df_est_usr_sel.groupby("Estado_In_Progress", as_index=False)
                .agg(Ordenes=("Order ID", "count"))
                .sort_values("Ordenes", ascending=False)
            )
            fig_eipu = px.bar(
                est_ip_u,
                x="Ordenes",
                y="Estado_In_Progress",
                orientation="h",
                text="Ordenes",
                title=f"Estancadas (> {umbral_quieto_usr}d) por In Progress",
                color_discrete_sequence=["#dc2626"],
            )
            fig_eipu.update_layout(height=320, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_eipu, use_container_width=True)

        with cu3:
            est_reg_u = (
                df_est_usr_sel.groupby("Region", as_index=False)
                .agg(Ordenes=("Order ID", "count"))
                .sort_values("Ordenes", ascending=False)
                .head(10)
            )
            fig_eregu = px.bar(
                est_reg_u,
                x="Ordenes",
                y="Region",
                orientation="h",
                text="Ordenes",
                title=f"Top 10 Regiones Quietos (> {umbral_quieto_usr}d)",
                color_discrete_sequence=["#ea580c"],
            )
            fig_eregu.update_layout(height=320, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_eregu, use_container_width=True)

        st.markdown(f"**Resumen Agrupado por Usuario (`Changed by`) — Casos Quietos > {umbral_quieto_usr} Días**")
        res_usr_est = (
            df_est_usr_sel.groupby("Changed_By", as_index=False)
            .agg(
                Casos_Quietos=("Order ID", "count"),
                Prom_Dias_Sin_Cambio=("Dias_Sin_Cambio", "mean"),
                Max_Dias_Sin_Cambio=("Dias_Sin_Cambio", "max"),
                Prom_Process_Days=("Process_Days", "mean"),
                Subestado_Principal=("Estado_In_Progress", lambda s: s.value_counts().index[0]),
                Region_Principal=("Region", lambda s: s.value_counts().index[0]),
            )
            .sort_values("Casos_Quietos", ascending=False)
        )
        res_usr_est["Prom_Dias_Sin_Cambio"] = res_usr_est["Prom_Dias_Sin_Cambio"].round(1)
        res_usr_est["Prom_Process_Days"] = res_usr_est["Prom_Process_Days"].round(1)
        st.dataframe(res_usr_est, use_container_width=True, hide_index=True)

    st.markdown(f"**Listado Detallado de Órdenes Quietas por Usuario (> {umbral_quieto_usr} días sin cambio): {len(df_est_usr_sel)} casos**")
    cols_est_usr_show = [
        "Changed_By", "Created_By", "Region", "Tienda", "Centro", "Order ID", "Service_Type", "Categoria", "Modelo",
        "Estado_In_Progress", "Desde", "Dias_Sin_Cambio", "Cortes_Iguales", "Process_Days", "Ultima_Nota"
    ]
    st.dataframe(df_est_usr_sel[cols_est_usr_show], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 8: DIAGNÓSTICO AUTOMÁTICO Y RESUMEN DE ÓRDENES POR ANTIGÜEDAD
# ==============================================================================
with tab_diagnostico:
    st.subheader("📋 Diagnóstico Ejecutivo, Causas Raíz y Recomendaciones por Antigüedad")

    d_col1, d_col2 = st.columns([2.2, 1.0])
    with d_col1:
        filtro_antig = st.radio(
            "Selecciona el rango de días (`Process Days` válidos <= 300d) a analizar:",
            options=["Todas", "> 4 días", "> 7 días", "> 15 días", "> 20 días", "> 30 días"],
            index=3,
            horizontal=True,
            key="radio_diag_antig",
        )
    with d_col2:
        solo_con_rep_open = st.checkbox("Filtrar solo con `Parts 1 status = Open`", value=False, key="chk_diag_parts")

    df_diag = df_corte.copy()
    if filtro_antig == "> 4 días":
        df_diag = df_diag[df_diag["Process_Days_Valid"] > 4].copy()
    elif filtro_antig == "> 7 días":
        df_diag = df_diag[df_diag["Process_Days_Valid"] > 7].copy()
    elif filtro_antig == "> 15 días":
        df_diag = df_diag[df_diag["Process_Days_Valid"] > 15].copy()
    elif filtro_antig == "> 20 días":
        df_diag = df_diag[df_diag["Process_Days_Valid"] > 20].copy()
    elif filtro_antig == "> 30 días":
        df_diag = df_diag[df_diag["Process_Days_Valid"] > 30].copy()

    if solo_con_rep_open:
        df_diag = df_diag[df_diag["Parts 1 status"].str.lower() == "open"].copy()

    if df_diag.empty:
        st.success(f"No hay órdenes activas que cumplan con el filtro **{filtro_antig}** bajo los criterios seleccionados.")
    else:
        n_diag = len(df_diag)
        pct_backlog = (n_diag / max(len(df_corte), 1)) * 100
        prom_d_diag = float(df_diag["Process_Days_Valid"].mean()) if df_diag["Process_Days_Valid"].notna().any() else 0.0
        max_d_diag = int(df_diag["Process_Days_Valid"].max()) if df_diag["Process_Days_Valid"].notna().any() else 0

        rep_open_n = int((df_diag["Parts 1 status"].str.lower() == "open").sum())
        asg_n = int((df_diag["Order Status"].str.lower() == "assigned").sum())

        notas_low = df_diag["Notes"].fillna("").str.lower()
        sin_inv_n = int(notas_low.str.contains("no disponible en inventario|espera de que llegue|pendiente pedido|demora en despacho", regex=True).sum())
        rma_n = int(notas_low.str.contains("rma|carta cambio|autoriza cambio|cambio del producto|devolución", regex=True).sum())
        reparado_pend_n = int(notas_low.str.contains("producto reparado|cargar las evidencias|cierre de la ods", regex=True).sum())
        mask_riesgo_cli = notas_low.str.contains("molest|enojad|pondra dp|derecho de petici|sic|no tiene cobertura", regex=True)
        riesgo_cli_n = int(mask_riesgo_cli.sum())
        ids_riesgo_cli = df_diag.loc[mask_riesgo_cli, "Order ID"].head(8).tolist()
        ids_rep_pend = df_diag.loc[notas_low.str.contains("producto reparado|cargar las evidencias|cierre de la ods", regex=True), "Order ID"].head(8).tolist()

        top_ip_d = df_diag["In Progress"].value_counts().head(3).to_dict()
        top_usr_d = df_diag["Changed by"].value_counts().head(3).to_dict()
        top_csa_d = df_diag["Service Provider"].value_counts().head(3).to_dict()
        top_reg_d = df_diag["Region_Nombre"].value_counts().head(3).to_dict()
        top_cat_d = df_diag["Category"].value_counts().head(3).to_dict()

        dg1, dg2, dg3, dg4, dg5 = st.columns(5)
        dg1.metric(f"Órdenes ({filtro_antig})", f"{n_diag:,}", delta=f"{pct_backlog:.1f}% del corte", delta_color="off")
        dg2.metric("Promedio / Máximo Días", f"{prom_d_diag:.1f} d", delta=f"Máx: {max_d_diag} días", delta_color="inverse")
        dg3.metric("Repuestos Open", f"{rep_open_n:,}", delta=f"{rep_open_n / max(n_diag, 1) * 100:.1f}% del grupo", delta_color="inverse")
        dg4.metric("Con Trámite RMA / Cambio", f"{rma_n:,}", delta=f"Sin stock en notas: {sin_inv_n}", delta_color="off")
        dg5.metric("Alerta Cliente / DP / SIC", f"{riesgo_cli_n:,}", delta="Prioridad contención", delta_color="inverse")

        box_que_pasa, box_recomienda = st.columns(2)

        with box_que_pasa:
            st.warning(
                f"### 🔍 ¿Qué está pasando en estas {n_diag:,} órdenes ({filtro_antig})?\n\n"
                f"1. **Cuellos de botella operativos (`In Progress`):** Los subestados que más concentran demora son **{top_ip_d}**.\n"
                f"2. **Dependencia de repuestos:** **{rep_open_n:,}** casos (**{rep_open_n / max(n_diag, 1) * 100:.1f}%**) tienen `Parts 1 status = Open`, y en **{sin_inv_n:,}** notas se reporta falta de inventario o demora en despacho de parte.\n"
                f"3. **Casos escalados a cambio/RMA:** **{rma_n:,}** órdenes mencionan validación de RMA, carta cambio o autorización por demora de repuesto.\n"
                f"4. **Concentración por responsable y zona:**\n"
                f"   - **Usuarios (`Changed by`):** {top_usr_d}\n"
                f"   - **Centros (CSA):** {top_csa_d}\n"
                f"   - **Regiones / Categorías:** {top_reg_d} | {top_cat_d}\n"
                f"5. **Fricción con cliente / legal:** Se detectan **{riesgo_cli_n:,}** órdenes con señales de inconformidad alta, amenaza de Derecho de Petición (DP) o falta de cobertura en notas."
            )

        with box_recomienda:
            acciones = []
            if rep_open_n > 0:
                acciones.append(
                    f"**1. Barrido de repuestos abiertos ({rep_open_n:,} ODS):** Cruzar hoy mismo los pedidos `Open` con logística; para partes sin stock (`{sin_inv_n}` casos), validar boletines de reemplazo equivalente o activar carta cambio inmediata."
                )
            if rma_n > 0:
                acciones.append(
                    f"**2. Destrabar aprobaciones RMA / Cambio ({rma_n:,} ODS):** Priorizar firma y cargue de formatos RMA en casos de Open Cell / compresor que superan los 15 días para evitar que sigan sumando antigüedad."
                )
            if asg_n > 0:
                acciones.append(
                    f"**3. Aceptación inmediata de órdenes `Assigned` ({asg_n:,} ODS):** Contactar al CSA asignado en las próximas 2 horas para pasar a `Acknowledged` o reasignar el caso."
                )
            if reparado_pend_n > 0:
                acciones.append(
                    f"**4. Cierre administrativo urgente ({reparado_pend_n:,} ODS):** Existen órdenes con nota de *producto reparado* pendientes solo de subir evidencias y cerrar (`ODS`: {', '.join(ids_rep_pend)})."
                )
            if "SRV_PORTAL" in top_usr_d:
                acciones.append(
                    f"**5. Asignar dueño humano a casos en `SRV_PORTAL` ({top_usr_d['SRV_PORTAL']:,} ODS):** Auditar las órdenes cuya última actualización sigue en portal automático sin gestión reciente de agente."
                )
            if riesgo_cli_n > 0:
                acciones.append(
                    f"**6. Contención telefónica prioritaria ({riesgo_cli_n:,} ODS):** Realizar llamada de seguimiento preventivo hoy a los casos con alerta de cliente molesto/DP: **{', '.join(ids_riesgo_cli)}**."
                )
            if not acciones:
                acciones.append(
                    "**1. Seguimiento preventivo de SLA:** Mantener control diario sobre visitas programadas y cierre oportuno de evidencias en portal."
                )

            st.info(
                "### 🛠️ ¿Qué se recomienda realizar?\n\n" + "\n\n".join(acciones)
            )

        st.markdown("**Resumen Agrupado por Subestado (`In Progress`) y Estado de Repuesto (`Parts 1 status`)**")
        res_cuellos = (
            df_diag.groupby(["In Progress", "Parts 1 status"], as_index=False)
            .agg(
                Cantidad_ODS=("Order ID", "count"),
                Prom_Dias=("Process_Days_Valid", "mean"),
                Max_Dias=("Process_Days_Valid", "max"),
                Usuario_Principal=("Changed by", lambda s: s.value_counts().index[0]),
                CSA_Principal=("Service Provider", lambda s: s.value_counts().index[0]),
                Region_Principal=("Region_Nombre", lambda s: s.value_counts().index[0]),
            )
            .sort_values(by=["Cantidad_ODS", "Prom_Dias"], ascending=[False, False])
        )
        res_cuellos["% Grupo"] = (res_cuellos["Cantidad_ODS"] / max(n_diag, 1) * 100).round(1)
        res_cuellos["Prom_Dias"] = res_cuellos["Prom_Dias"].round(1)
        st.dataframe(res_cuellos, use_container_width=True, hide_index=True)

        df_diag_sorted = df_diag.sort_values(by="Process_Days_Valid", ascending=False)
        cols_diag_show = [
            c for c in [
                "Order ID", "Process_Days_Valid", "Order Status", "In Progress", "Parts 1 status",
                "Changed by", "Created By", "Changed on", "Region_Nombre", "Tienda_Nombre", "Service Provider",
                "Service type", "Category", "Model Number", "END USER NAME", "Notes"
            ] if c in df_diag_sorted.columns
        ]

        c_det_t, c_det_dl = st.columns([3, 1])
        with c_det_t:
            st.markdown(f"**Detalle de las {n_diag:,} Órdenes Filtradas ({filtro_antig})**")
        with c_det_dl:
            csv_bytes = df_diag_sorted[cols_diag_show].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Descargar detalle (.csv)",
                data=csv_bytes,
                file_name=f"hisense_diagnostico_{pd.Timestamp(fecha_sel).strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

        st.dataframe(df_diag_sorted[cols_diag_show], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 9: RESUMEN GERENCIAL FINAL (COMPARATIVO 1D/7D/INICIAL, IN PROGRESS, CENTROS, TIENDAS Y PRODUCTO)
# ==============================================================================
with tab_gerencial_final:
    st.subheader(f"🏆 Resumen Gerencial Final — Corte {f_hoy_str}")
    st.caption(
        f"Síntesis ejecutiva multi-ventana: **{f_hoy_str}** vs. Corte Anterior (**{f_prev_str}**), "
        f"Hace ~7 Días (**{f_7d_str}**) y Primer Día / Inicial (**{f_ini_str}**)."
    )

    if df_corte.empty:
        st.warning("No hay datos disponibles para el corte y filtros seleccionados.")
    else:
        df_gf = df_corte.copy()
        df_gf["Rango_Dias"] = df_gf["Process_Days_Valid"].apply(clasificar_rango_dias)

        df_prev_gf = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_prev].copy() if fecha_prev is not None else pd.DataFrame(columns=df_filtrado.columns)
        df_7d_gf = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_7d].copy() if fecha_7d is not None else pd.DataFrame(columns=df_filtrado.columns)
        df_ini_gf = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_ini_ref].copy() if fecha_ini_ref is not None else pd.DataFrame(columns=df_filtrado.columns)

        vigentes_gf = calcular_estancamiento_vigente(df_filtrado, fecha_sel, exigir_nota_igual=False)
        ids_quietos_4 = set(vigentes_gf[vigentes_gf["Dias_Sin_Cambio"] > 4]["Order ID"])
        ids_quietos_7 = set(vigentes_gf[vigentes_gf["Dias_Sin_Cambio"] > 7]["Order ID"])
        df_gf["Quieta_4d"] = df_gf["Order ID"].isin(ids_quietos_4)
        df_gf["Quieta_7d"] = df_gf["Order ID"].isin(ids_quietos_7)

        # ----------------------------------------------------------------------
        # 1. TARJETAS COMPARATIVAS MULTI-VENTANA (HOY VS ANTERIOR / 7 DÍAS / INICIAL)
        # ----------------------------------------------------------------------
        st.markdown("### 1. Balance Ejecutivo Comparativo (Corte Actual vs. Anterior / ~7 Días / Inicial)")

        def resumen_snapshot(sub_s: pd.DataFrame):
            if sub_s.empty:
                return None
            dv = sub_s["Process_Days_Valid"]
            return {
                "total": len(sub_s),
                "ids": set(sub_s["Order ID"].unique()),
                "prom": float(dv.mean()) if dv.notna().any() else 0.0,
                "opt4": int((dv <= 4).sum()),
                "alerta7": int((dv >= 7).sum()),
                "crit15": int((dv >= 15).sum()),
            }

        snap_hoy = resumen_snapshot(df_gf)
        snap_prev = resumen_snapshot(df_prev_gf)
        snap_7d = resumen_snapshot(df_7d_gf)
        snap_ini = resumen_snapshot(df_ini_gf)

        g_col1, g_col2, g_col3, g_col4 = st.columns(4)
        with g_col1:
            render_tarjeta_html(
                f"ESTADO ACTUAL ({f_hoy_str})",
                f"{snap_hoy['total']:,} ODS | {snap_hoy['prom']:.1f}d",
                f"<=4d: <b>{snap_hoy['opt4']:,}</b> ({fmt_pct_share(snap_hoy['opt4'], snap_hoy['total'])}) | >=15d: <b>{snap_hoy['crit15']:,}</b> | Quietas >4d: <b>{len(ids_quietos_4):,}</b>",
                "#1d4ed8",
                "#eff6ff",
                "#1e3a8a",
            )
        with g_col2:
            if snap_prev:
                cerr_p = len(snap_prev["ids"] - snap_hoy["ids"])
                diff_p = snap_hoy["total"] - snap_prev["total"]
                diff_c15_p = snap_hoy["crit15"] - snap_prev["crit15"]
                render_tarjeta_html(
                    f"VS. CORTE ANTERIOR ({f_prev_str})",
                    f"{diff_p:+d} ODS | Cerradas: {cerr_p:,}",
                    f"Avance cierre: <b>{fmt_pct_share(cerr_p, snap_prev['total'])}</b> | Críticas >=15d: <b>{diff_c15_p:+d}</b> | Prom: <b>{snap_hoy['prom'] - snap_prev['prom']:+.1f}d</b>",
                    "#16a34a" if diff_c15_p <= 0 else "#dc2626",
                    "#f0fdf4" if diff_c15_p <= 0 else "#fef2f2",
                    "#0f172a",
                )
            else:
                render_tarjeta_html("VS. CORTE ANTERIOR", "N/A", "Primer corte disponible", "#64748b")

        with g_col3:
            if snap_7d:
                cerr_7 = len(snap_7d["ids"] - snap_hoy["ids"])
                diff_7 = snap_hoy["total"] - snap_7d["total"]
                diff_c15_7 = snap_hoy["crit15"] - snap_7d["crit15"]
                render_tarjeta_html(
                    f"VS. HACE ~7 DÍAS ({f_7d_str})",
                    f"{diff_7:+d} ODS | Cerradas: {cerr_7:,}",
                    f"Avance cierre 7d: <b>{fmt_pct_share(cerr_7, snap_7d['total'])}</b> | Críticas >=15d: <b>{diff_c15_7:+d}</b> | Prom: <b>{snap_hoy['prom'] - snap_7d['prom']:+.1f}d</b>",
                    "#16a34a" if diff_c15_7 <= 0 else "#dc2626",
                    "#f0fdf4" if diff_c15_7 <= 0 else "#fef2f2",
                    "#0f172a",
                )
            else:
                render_tarjeta_html("VS. HACE ~7 DÍAS", "N/A", "Sin corte previo a 7 días", "#64748b")

        with g_col4:
            if snap_ini:
                cerr_i = len(snap_ini["ids"] - snap_hoy["ids"])
                diff_i = snap_hoy["total"] - snap_ini["total"]
                diff_c15_i = snap_hoy["crit15"] - snap_ini["crit15"]
                render_tarjeta_html(
                    f"VS. PRIMER DÍA ({f_ini_str})",
                    f"{diff_i:+d} ODS | Cerradas: {cerr_i:,}",
                    f"Avance desde inicio: <b>{fmt_pct_share(cerr_i, snap_ini['total'])}</b> | Críticas >=15d: <b>{diff_c15_i:+d}</b> | Prom: <b>{snap_hoy['prom'] - snap_ini['prom']:+.1f}d</b>",
                    "#16a34a" if diff_c15_i <= 0 else "#dc2626",
                    "#f0fdf4" if diff_c15_i <= 0 else "#fef2f2",
                    "#0f172a",
                )
            else:
                render_tarjeta_html("VS. PRIMER DÍA", "N/A", "Estás en el corte inicial", "#64748b")

        # ----------------------------------------------------------------------
        # 2. DIAGNÓSTICO GERENCIAL: ¿QUÉ SE HA MEJORADO? / ¿QUÉ FALTA? / ¿DÓNDE ESTAMOS QUIETOS?
        # ----------------------------------------------------------------------
        st.markdown("### 2. Lectura Gerencial: Mejoras Logradas, Pendientes por Avanzar y Focos Quietos")

        # Calcular centros y tiendas con mayor avance (cierres vs 7d o anterior)
        ref_avance_df = df_7d_gf if not df_7d_gf.empty else df_prev_gf
        ref_avance_lbl = f_7d_str if not df_7d_gf.empty else f_prev_str
        top_csa_avance = "Sin datos previos"
        top_tda_avance = "Sin datos previos"
        if not ref_avance_df.empty:
            ids_hoy_set = set(df_gf["Order ID"])
            cerradas_ref = ref_avance_df[~ref_avance_df["Order ID"].isin(ids_hoy_set)]
            if not cerradas_ref.empty:
                top_csa_avance = str(cerradas_ref["Service Provider"].value_counts().head(2).to_dict())
                top_tda_avance = str(cerradas_ref["Tienda_Nombre"].value_counts().head(2).to_dict())

        asg_pend = int((df_gf["Order Status"].str.lower() == "assigned").sum())
        open_parts_pend = int((df_gf["Parts 1 status"].str.lower() == "open").sum())
        alerta_7_14 = int(((df_gf["Process_Days_Valid"] >= 7) & (df_gf["Process_Days_Valid"] < 15)).sum())
        crit_15_mas = int((df_gf["Process_Days_Valid"] >= 15).sum())

        quietos_ip_top = vigentes_gf[vigentes_gf["Dias_Sin_Cambio"] > 4]["Estado_In_Progress"].value_counts().head(3).to_dict()
        quietos_csa_top = vigentes_gf[vigentes_gf["Dias_Sin_Cambio"] > 4]["Centro"].value_counts().head(3).to_dict()
        quietos_tda_top = vigentes_gf[vigentes_gf["Dias_Sin_Cambio"] > 4]["Tienda"].value_counts().head(2).to_dict()
        quietos_usr_top = vigentes_gf[vigentes_gf["Dias_Sin_Cambio"] > 4]["Changed_By"].value_counts().head(2).to_dict()

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            txt_mejora = f"**✅ ¿QUÉ SE HA MEJORADO?**\n\n"
            if snap_prev:
                txt_mejora += f"- **Cierres recientes ({f_prev_str} ➔ {f_hoy_str}):** **{len(snap_prev['ids'] - snap_hoy['ids']):,}** órdenes cerradas/resueltas.\n"
            if snap_7d:
                txt_mejora += f"- **Avance semanal ({f_7d_str} ➔ {f_hoy_str}):** **{len(snap_7d['ids'] - snap_hoy['ids']):,}** órdenes cerradas ({fmt_pct_share(len(snap_7d['ids'] - snap_hoy['ids']), snap_7d['total'])} de la base).\n"
            if snap_ini:
                txt_mejora += f"- **Avance acumulado desde inicio ({f_ini_str}):** **{len(snap_ini['ids'] - snap_hoy['ids']):,}** órdenes resueltas.\n"
            txt_mejora += (
                f"- **Operación en tiempo óptimo (`<= 4d`):** **{snap_hoy['opt4']:,} ODS** ({fmt_pct_share(snap_hoy['opt4'], snap_hoy['total'])} del backlog).\n"
                f"- **Líderes en cierres vs. {ref_avance_lbl}:** Centros {top_csa_avance} | Tiendas {top_tda_avance}."
            )
            st.success(txt_mejora)

        with col_m2:
            st.info(
                f"**🎯 ¿QUÉ FALTA POR AVANZAR?**\n\n"
                f"- **Aceptación inicial (`Assigned`):** **{asg_pend:,} ODS** aún sin pasar a `Acknowledged`.\n"
                f"- **Rescate preventivo (`7 a 14 días`):** **{alerta_7_14:,} ODS** en zona de alerta antes de cruzar la barrera crítica de 15 días.\n"
                f"- **Backlog crítico (`>= 15 días`):** **{crit_15_mas:,} ODS** vencidas que requieren cierre o definición de RMA/cambio.\n"
                f"- **Gestión logística (`Parts Open`):** **{open_parts_pend:,} ODS** esperando repuesto abierto."
            )

        with col_m3:
            st.error(
                f"**⏸️ ¿EN QUÉ PARTE ESTAMOS QUIETOS?**\n\n"
                f"- **Total sin movimiento:** **{len(ids_quietos_4):,} ODS** llevan `> 4 días` en el mismo subestado y **{len(ids_quietos_7):,} ODS** llevan `> 7 días`.\n"
                f"- **Subestados (`In Progress`) detenidos:** {quietos_ip_top if quietos_ip_top else 'Sin casos'}.\n"
                f"- **Centros más quietos (`> 4d`):** {quietos_csa_top if quietos_csa_top else 'Sin casos'}.\n"
                f"- **Tiendas y Usuarios detenidos:** {quietos_tda_top if quietos_tda_top else 'Sin casos'} | {quietos_usr_top if quietos_usr_top else 'Sin casos'}."
            )

        # ----------------------------------------------------------------------
        # 3. IN PROGRESS POR CANTIDAD Y RANGO DE DÍAS (EN CANTIDAD Y % DEL SEGMENTO)
        # ----------------------------------------------------------------------
        st.markdown("### 3. Distribución por Subestado (`In Progress`) y Rango de Días (Cantidad y `%` del Segmento)")

        rangos_cols = [
            "1. <= 4 días",
            "2. 5 a 6 días",
            "3. 7 a 14 días",
            "4. 15 a 19 días",
            "5. 20 a 29 días",
            "6. >= 30 días",
        ]

        piv_ip_cant = pd.crosstab(df_gf["In Progress"], df_gf["Rango_Dias"])
        for rc in rangos_cols:
            if rc not in piv_ip_cant.columns:
                piv_ip_cant[rc] = 0
        cols_ordenadas_piv = [rc for rc in rangos_cols if rc in piv_ip_cant.columns] + [
            c for c in piv_ip_cant.columns if c not in rangos_cols
        ]
        piv_ip_cant = piv_ip_cant[cols_ordenadas_piv]
        piv_ip_cant["Total_Segmento"] = piv_ip_cant.sum(axis=1)
        piv_ip_cant = piv_ip_cant.sort_values("Total_Segmento", ascending=False)

        # Tabla porcentual donde cada fila (In Progress) suma 100%
        piv_ip_pct = (
            piv_ip_cant[cols_ordenadas_piv]
            .div(piv_ip_cant["Total_Segmento"].replace(0, np.nan), axis=0)
            .mul(100)
            .round(1)
            .fillna(0)
        )
        piv_ip_pct["% del Total Corte"] = (piv_ip_cant["Total_Segmento"] / max(len(df_gf), 1) * 100).round(1)

        # Tabla combinada ejecutiva ("Cant (XX.X%)")
        df_ip_comb = pd.DataFrame(index=piv_ip_cant.index)
        df_ip_comb["Total ODS"] = piv_ip_cant["Total_Segmento"]
        df_ip_comb["% del Corte"] = piv_ip_pct["% del Total Corte"].map(lambda v: f"{v:.1f}%")
        for col_r in cols_ordenadas_piv:
            df_ip_comb[col_r] = [
                f"{int(c):,} ({p:.1f}%)" for c, p in zip(piv_ip_cant[col_r], piv_ip_pct[col_r])
            ]
        df_ip_comb = df_ip_comb.reset_index()

        tab_ip_viz1, tab_ip_viz2 = st.columns([1.2, 1.2])
        with tab_ip_viz1:
            df_melt_ip = piv_ip_cant[cols_ordenadas_piv].reset_index().melt(
                id_vars="In Progress", var_name="Rango_Dias", value_name="Ordenes"
            )
            fig_ip_stack = px.bar(
                df_melt_ip,
                x="Ordenes",
                y="In Progress",
                color="Rango_Dias",
                orientation="h",
                title="Volumen por In Progress y Rango de Días",
                color_discrete_sequence=["#16a34a", "#0284c7", "#f59e0b", "#ea580c", "#dc2626", "#881337", "#64748b"],
            )
            fig_ip_stack.update_layout(height=360, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_ip_stack, use_container_width=True)

        with tab_ip_viz2:
            df_melt_ip_pct = piv_ip_pct[cols_ordenadas_piv].reset_index().melt(
                id_vars="In Progress", var_name="Rango_Dias", value_name="Porcentaje"
            )
            fig_ip_pct = px.bar(
                df_melt_ip_pct,
                x="Porcentaje",
                y="In Progress",
                color="Rango_Dias",
                orientation="h",
                title="Composición % dentro de cada Segmento (In Progress = 100%)",
                color_discrete_sequence=["#16a34a", "#0284c7", "#f59e0b", "#ea580c", "#dc2626", "#881337", "#64748b"],
            )
            fig_ip_pct.update_layout(height=360, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_ip_pct, use_container_width=True)

        st.markdown("**Tabla Gerencial `In Progress` × Rango de Días — Cantidad y `%` del Total de cada Segmento**")
        st.dataframe(df_ip_comb, use_container_width=True, hide_index=True)

        # ----------------------------------------------------------------------
        # 4. RESUMEN POR CENTRO DE SERVICIO Y SU SUBESTADO (IN PROGRESS) POR RANGOS DE DÍAS
        # ----------------------------------------------------------------------
        st.markdown("### 4. Desempeño Gerencial por Centro de Servicio y Subestado (`In Progress`) por Rango de Días")

        # Avance realizado por Centro (órdenes que tenía el centro en 7d/anterior y ya cerró)
        av_csa_prev = {}
        av_csa_7d = {}
        ids_hoy_all = set(df_gf["Order ID"])
        if not df_prev_gf.empty:
            cerr_prev_csa = df_prev_gf[~df_prev_gf["Order ID"].isin(ids_hoy_all)]
            av_csa_prev = cerr_prev_csa["Service Provider"].value_counts().to_dict()
        if not df_7d_gf.empty:
            cerr_7d_csa = df_7d_gf[~df_7d_gf["Order ID"].isin(ids_hoy_all)]
            av_csa_7d = cerr_7d_csa["Service Provider"].value_counts().to_dict()

        res_csa_gf = (
            df_gf.groupby("Service Provider", as_index=False)
            .agg(
                Total_ODS=("Order ID", "count"),
                Prom_Dias=("Process_Days_Valid", "mean"),
                Optimo_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
                Seg_5_6d=("Process_Days_Valid", lambda s: int(((s >= 5) & (s < 7)).sum())),
                Alerta_7_14d=("Process_Days_Valid", lambda s: int(((s >= 7) & (s < 15)).sum())),
                Crit_15_19d=("Process_Days_Valid", lambda s: int(((s >= 15) & (s < 20)).sum())),
                Crit_20_29d=("Process_Days_Valid", lambda s: int(((s >= 20) & (s < 30)).sum())),
                Extremo_30d=("Process_Days_Valid", lambda s: int((s >= 30).sum())),
                Quietas_4d=("Quieta_4d", "sum"),
                Rep_Open=("Parts 1 status", lambda s: int((s.str.lower() == "open").sum())),
            )
            .sort_values(by=["Total_ODS", "Crit_15_19d"], ascending=[False, False])
        )
        res_csa_gf["Prom_Dias"] = res_csa_gf["Prom_Dias"].round(1)
        res_csa_gf["% <=4d"] = (res_csa_gf["Optimo_4d"] / res_csa_gf["Total_ODS"].replace(0, np.nan) * 100).round(1).fillna(0)
        res_csa_gf["% >=15d"] = (
            (res_csa_gf["Crit_15_19d"] + res_csa_gf["Crit_20_29d"] + res_csa_gf["Extremo_30d"])
            / res_csa_gf["Total_ODS"].replace(0, np.nan) * 100
        ).round(1).fillna(0)
        res_csa_gf[f"Cerradas vs {f_prev_str}"] = res_csa_gf["Service Provider"].map(av_csa_prev).fillna(0).astype(int)
        res_csa_gf[f"Cerradas vs {f_7d_str}"] = res_csa_gf["Service Provider"].map(av_csa_7d).fillna(0).astype(int)

        csa_g1, csa_g2 = st.columns([1.2, 1.3])
        with csa_g1:
            top12_csa = res_csa_gf.head(12)
            fig_csa_gf = px.bar(
                top12_csa,
                x="Total_ODS",
                y="Service Provider",
                color="Prom_Dias",
                orientation="h",
                text="Total_ODS",
                color_continuous_scale="RdYlGn_r",
                title="Top 12 Centros de Servicio (Color = Promedio Días)",
            )
            fig_csa_gf.update_layout(height=380, yaxis={"categoryorder": "total ascending"}, margin=dict(t=35, b=10))
            st.plotly_chart(fig_csa_gf, use_container_width=True)
        with csa_g2:
            st.markdown("**Resumen Gerencial por Centro de Servicio (Gestión de Días y Avance Realizado)**")
            st.dataframe(res_csa_gf, use_container_width=True, height=380, hide_index=True)

        # Desglose por Centro de Servicio x Subestado (In Progress) según Rangos de Días
        st.markdown("**Detalle por Centro de Servicio y Subestado (`In Progress`) según Rangos de Días**")
        csa_filtro_det = st.selectbox(
            "Filtrar desglose por Centro de Servicio (o ver todos):",
            options=["Todos los Centros"] + sorted(df_gf["Service Provider"].unique()),
            index=0,
            key="sel_csa_subestado_gf",
        )
        df_csa_sub = df_gf if csa_filtro_det == "Todos los Centros" else df_gf[df_gf["Service Provider"] == csa_filtro_det]

        piv_csa_ip = pd.crosstab(
            [df_csa_sub["Service Provider"], df_csa_sub["In Progress"]],
            df_csa_sub["Rango_Dias"],
        )
        for rc in rangos_cols:
            if rc not in piv_csa_ip.columns:
                piv_csa_ip[rc] = 0
        cols_csa_r = [rc for rc in rangos_cols if rc in piv_csa_ip.columns] + [
            c for c in piv_csa_ip.columns if c not in rangos_cols
        ]
        piv_csa_ip = piv_csa_ip[cols_csa_r]
        piv_csa_ip["Total_Subestado"] = piv_csa_ip.sum(axis=1)

        # % dentro de cada centro
        tot_por_centro = piv_csa_ip.groupby(level=0)["Total_Subestado"].transform("sum")
        piv_csa_ip["% del Centro"] = (piv_csa_ip["Total_Subestado"] / tot_por_centro.replace(0, np.nan) * 100).round(1).fillna(0)
        piv_csa_ip = piv_csa_ip.sort_values(by=["Service Provider", "Total_Subestado"], ascending=[True, False]).reset_index()

        st.dataframe(piv_csa_ip, use_container_width=True, hide_index=True)

        # ----------------------------------------------------------------------
        # 5. RESUMEN GERENCIAL POR TIENDA Y POR PRODUCTO (GESTIÓN DE DÍAS Y AVANCE REALIZADO)
        # ----------------------------------------------------------------------
        st.markdown("### 5. Resumen Gerencial por Tienda y por Producto (Gestión de Días y Avance Realizado)")

        col_gt1, col_gt2 = st.columns(2)
        with col_gt1:
            st.markdown("**🏪 Gestión y Avance por Tienda (`Store Name`)**")
            av_tda_7d = {}
            if not df_7d_gf.empty:
                cerr_7d_tda = df_7d_gf[~df_7d_gf["Order ID"].isin(ids_hoy_all)]
                av_tda_7d = cerr_7d_tda["Tienda_Nombre"].value_counts().to_dict()

            res_tda_gf = (
                df_gf.groupby("Tienda_Nombre", as_index=False)
                .agg(
                    Total_ODS=("Order ID", "count"),
                    Prom_Dias=("Process_Days_Valid", "mean"),
                    Optimo_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
                    Alerta_7_14d=("Process_Days_Valid", lambda s: int(((s >= 7) & (s < 15)).sum())),
                    Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
                    Quietas_4d=("Quieta_4d", "sum"),
                )
                .sort_values(by=["Total_ODS", "Criticas_15d"], ascending=[False, False])
            )
            res_tda_gf["Prom_Dias"] = res_tda_gf["Prom_Dias"].round(1)
            res_tda_gf["% <=4d"] = (res_tda_gf["Optimo_4d"] / res_tda_gf["Total_ODS"].replace(0, np.nan) * 100).round(1).fillna(0)
            res_tda_gf[f"Avance Cerradas vs {f_7d_str}"] = res_tda_gf["Tienda_Nombre"].map(av_tda_7d).fillna(0).astype(int)

            fig_tda_gf = px.bar(
                res_tda_gf.head(10),
                x="Tienda_Nombre",
                y=["Total_ODS", "Optimo_4d", "Criticas_15d"],
                barmode="group",
                title="Top 10 Tiendas: Activas vs. Óptimas (<=4d) y Críticas (>=15d)",
            )
            fig_tda_gf.update_layout(height=310, margin=dict(t=35, b=10))
            st.plotly_chart(fig_tda_gf, use_container_width=True)
            st.dataframe(res_tda_gf, use_container_width=True, height=320, hide_index=True)

        with col_gt2:
            st.markdown("**📦 Gestión y Avance por Producto (`Category`)**")
            av_cat_7d = {}
            if not df_7d_gf.empty:
                cerr_7d_cat = df_7d_gf[~df_7d_gf["Order ID"].isin(ids_hoy_all)]
                av_cat_7d = cerr_7d_cat["Category"].value_counts().to_dict()

            res_cat_gf = (
                df_gf.groupby("Category", as_index=False)
                .agg(
                    Total_ODS=("Order ID", "count"),
                    Prom_Dias=("Process_Days_Valid", "mean"),
                    Optimo_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
                    Alerta_7_14d=("Process_Days_Valid", lambda s: int(((s >= 7) & (s < 15)).sum())),
                    Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
                    Quietas_4d=("Quieta_4d", "sum"),
                )
                .sort_values(by=["Total_ODS", "Criticas_15d"], ascending=[False, False])
            )
            res_cat_gf["Prom_Dias"] = res_cat_gf["Prom_Dias"].round(1)
            res_cat_gf["% <=4d"] = (res_cat_gf["Optimo_4d"] / res_cat_gf["Total_ODS"].replace(0, np.nan) * 100).round(1).fillna(0)
            res_cat_gf[f"Avance Cerradas vs {f_7d_str}"] = res_cat_gf["Category"].map(av_cat_7d).fillna(0).astype(int)

            fig_cat_gf = px.bar(
                res_cat_gf,
                x="Category",
                y=["Total_ODS", "Optimo_4d", "Criticas_15d"],
                barmode="group",
                title="Categorías de Producto: Activas vs. Óptimas (<=4d) y Críticas (>=15d)",
            )
            fig_cat_gf.update_layout(height=310, margin=dict(t=35, b=10))
            st.plotly_chart(fig_cat_gf, use_container_width=True)
            st.dataframe(res_cat_gf, use_container_width=True, height=320, hide_index=True)

        st.markdown("**🏷️ Top 15 Referencias / Modelos por Gestión de Días y Avance Realizado**")
        av_mod_7d = {}
        if not df_7d_gf.empty:
            cerr_7d_mod = df_7d_gf[~df_7d_gf["Order ID"].isin(ids_hoy_all)]
            av_mod_7d = cerr_7d_mod["Model Number"].value_counts().to_dict()

        res_mod_gf = (
            df_gf.groupby(["Model Number", "Category"], as_index=False)
            .agg(
                Total_ODS=("Order ID", "count"),
                Prom_Dias=("Process_Days_Valid", "mean"),
                Optimo_4d=("Process_Days_Valid", lambda s: int((s <= 4).sum())),
                Alerta_7_14d=("Process_Days_Valid", lambda s: int(((s >= 7) & (s < 15)).sum())),
                Criticas_15d=("Process_Days_Valid", lambda s: int((s >= 15).sum())),
                Quietas_4d=("Quieta_4d", "sum"),
                Rep_Open=("Parts 1 status", lambda s: int((s.str.lower() == "open").sum())),
            )
            .sort_values(by=["Total_ODS", "Criticas_15d"], ascending=[False, False])
            .head(15)
        )
        res_mod_gf["Prom_Dias"] = res_mod_gf["Prom_Dias"].round(1)
        res_mod_gf["% <=4d"] = (res_mod_gf["Optimo_4d"] / res_mod_gf["Total_ODS"].replace(0, np.nan) * 100).round(1).fillna(0)
        res_mod_gf[f"Avance Cerradas vs {f_7d_str}"] = res_mod_gf["Model Number"].map(av_mod_7d).fillna(0).astype(int)
        st.dataframe(res_mod_gf, use_container_width=True, hide_index=True)
