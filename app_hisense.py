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

    # 4. Estandarizar textos clave (incluyendo Changed by)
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
            df[col] = val_def

    return df


@st.cache_data(ttl=300)
def cargar_datos() -> pd.DataFrame:
    if not os.path.exists(RUTA_PARQUET):
        return pd.DataFrame()
    raw = pd.read_parquet(RUTA_PARQUET)
    return preparar_dataframe(raw)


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
            <div style="font-size: 1.55rem; font-weight: 800; color: {texto_color}; line-height: 1.2; margin: 4px 0;">{valor}</div>
            <div style="font-size: 0.75rem; color: #64748b;">{subtitulo}</div>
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

        vc_status = sub["Order Status"].value_counts().to_dict()
        filas.append({
            "Fecha": pd.Timestamp(f_act),
            "Fecha_Str": pd.Timestamp(f_act).strftime("%d/%m/%Y"),
            "Total_Activas": len(sub),
            "Nuevos_Ingresos": len(nuevos_ids),
            "Cerrados_Salientes": len(cerrados_ids),
            "Acknowledged": int(vc_status.get("Acknowledged", 0)),
            "Assigned": int(vc_status.get("Assigned", 0)),
            "Canceled": int(vc_status.get("Canceled", 0)),
            "Completed_Repair": int(vc_status.get("Completed Repair", 0)),
            "Prom_Dias": round(float(sub["Process_Days_Valid"].mean()), 1) if sub["Process_Days_Valid"].notna().any() else 0.0,
            "Criticas_15": int((sub["Process_Days_Valid"] >= 15).sum()),
        })
        prev_ids = act_ids
    return pd.DataFrame(filas)


def calcular_estancamiento_vigente(df_in: pd.DataFrame, fecha_corte_sel, exigir_nota_igual: bool) -> pd.DataFrame:
    """Calcula rachas consecutivas sin cambio de estado (y opcionalmente sin cambio de nota)."""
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
dias_hab_prev = calcular_dias_habiles(fecha_prev, fecha_sel) if fecha_prev is not None else 0
fecha_7d, dias_hab_7d = buscar_corte_habil_cercano(fecha_sel, fechas_disponibles, 7)
fecha_15d, dias_hab_15d = buscar_corte_habil_cercano(fecha_sel, fechas_disponibles, 15)

st.caption(
    f"Corte activo: **{pd.Timestamp(fecha_sel).strftime('%d/%m/%Y')}** | "
    f"Día anterior: **{pd.Timestamp(fecha_prev).strftime('%d/%m/%Y') if fecha_prev is not None else 'N/A'}** ({dias_hab_prev}d háb.) | "
    f"Ref. ~7d hábiles: **{pd.Timestamp(fecha_7d).strftime('%d/%m/%Y') if fecha_7d is not None else 'N/A'}** ({dias_hab_7d}d háb.) | "
    f"Ref. ~15d hábiles: **{pd.Timestamp(fecha_15d).strftime('%d/%m/%Y') if fecha_15d is not None else 'N/A'}** ({dias_hab_15d}d háb.)"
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
        os_sel = st.multiselect(
            "📌 Filtro en hoja: Order Status",
            options=os_opciones,
            default=[],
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
                "Corte cercano ~7 días hábiles",
                "Corte cercano ~15 días hábiles",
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
    etiqueta_comp = f"vs. {pd.Timestamp(fecha_comp).strftime('%d/%m/%Y')} ({dias_hab_prev}d háb.)" if fecha_comp is not None else "Sin corte previo"
elif ref_comp == "Corte cercano ~7 días hábiles":
    fecha_comp = fecha_7d
    etiqueta_comp = f"vs. {pd.Timestamp(fecha_comp).strftime('%d/%m/%Y')} ({dias_hab_7d}d háb.)" if fecha_comp is not None else "Sin corte previo"
else:
    fecha_comp = fecha_15d
    etiqueta_comp = f"vs. {pd.Timestamp(fecha_comp).strftime('%d/%m/%Y')} ({dias_hab_15d}d háb.)" if fecha_comp is not None else "Sin corte previo"

df_corte = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_sel].copy()
df_comp = df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_comp].copy() if fecha_comp is not None else pd.DataFrame(columns=df_filtrado.columns)

# ==============================================================================
# PESTAÑAS PRINCIPALES (6 EXISTENTES + 2 NUEVAS)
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
) = st.tabs([
    "🏠 Resumen Ejecutivo y Alertas",
    "📥 Nuevos Ingresos y Cierres (1d / 7d / 15d)",
    "🏪 Análisis por Tienda / Retail",
    "🗺️ Análisis por Región (BY)",
    "⏳ Estancamiento (>4, >5, >7 días)",
    "🔎 Trazabilidad por Orden",
    "👤 Estancamiento por Usuario (Changed by)",
    "📋 Diagnóstico y Resumen de Órdenes",
])

# ==============================================================================
# TAB 1: RESUMEN EJECUTIVO, ORDER STATUS, IN PROGRESS, ANTIGÜEDAD Y SERVICE TYPE
# ==============================================================================
with tab_resumen:
    st.subheader(f"1. Estado General de Órdenes (`Order Status`) — {etiqueta_comp}")

    def contar_status(df_sub: pd.DataFrame, nombre_st: str) -> int:
        if df_sub.empty:
            return 0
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
        st.dataframe(res_mod, use_container_width=True, height=360, hide_index=True)

# ==============================================================================
# TAB 2: NUEVOS INGRESOS Y CIERRES (HOY VS AYER, ~7 DÍAS Y ~15 DÍAS HÁBILES)
# ==============================================================================
with tab_nuevos:
    st.subheader("📥 Evolución de Nuevos Ingresos, Cierres y Comparativo 1d / ~7d / ~15d Hábiles")

    fechas_ord_base = sorted(df_filtrado["Fecha_Descarga"].unique())
    df_flujo = calcular_metricas_flujo_cortes(df_filtrado, fechas_ord_base)

    def obtener_fila_flujo(f_obj):
        if f_obj is None or df_flujo.empty:
            return None
        sub_f = df_flujo[df_flujo["Fecha"] == pd.Timestamp(f_obj)]
        return sub_f.iloc[0] if not sub_f.empty else None

    f_hoy = obtener_fila_flujo(fecha_sel)
    f_ayer = obtener_fila_flujo(fecha_prev)
    f_7 = obtener_fila_flujo(fecha_7d)
    f_15 = obtener_fila_flujo(fecha_15d)

    nuevos_hoy = int(f_hoy["Nuevos_Ingresos"]) if f_hoy is not None else 0
    cerrados_hoy = int(f_hoy["Cerrados_Salientes"]) if f_hoy is not None else 0

    nuevos_ayer = int(f_ayer["Nuevos_Ingresos"]) if f_ayer is not None else 0
    nuevos_7d_corte = int(f_7["Nuevos_Ingresos"]) if f_7 is not None else 0
    nuevos_15d_corte = int(f_15["Nuevos_Ingresos"]) if f_15 is not None else 0

    ids_hoy = set(df_corte["Order ID"].unique())
    ids_7d = set(df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_7d]["Order ID"].unique()) if fecha_7d is not None else set()
    ids_15d = set(df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_15d]["Order ID"].unique()) if fecha_15d is not None else set()

    nuevos_acum_7d = len(ids_hoy - ids_7d) if fecha_7d is not None else 0
    nuevos_acum_15d = len(ids_hoy - ids_15d) if fecha_15d is not None else 0

    st.markdown("**1. Tarjetas de Ingresos Nuevos y Cierres por Ventana Temporal**")
    n1, n2, n3, n4, n5 = st.columns(5)
    n1.metric(
        "Nuevos Hoy vs. Ayer",
        f"{nuevos_hoy:,}",
        delta=f"{nuevos_hoy - nuevos_ayer:+d} vs. ingresos del corte previo" if f_ayer is not None else "Primer corte",
        delta_color="inverse",
    )
    n2.metric(
        "Ingresos de más vs. ~7d Háb.",
        f"{nuevos_hoy - nuevos_7d_corte:+d}" if f_7 is not None else "N/A",
        delta=f"Hoy: {nuevos_hoy} vs. {pd.Timestamp(fecha_7d).strftime('%d/%m')}: {nuevos_7d_corte}" if f_7 is not None else None,
        delta_color="inverse",
    )
    n3.metric(
        "Ingresos de más vs. ~15d Háb.",
        f"{nuevos_hoy - nuevos_15d_corte:+d}" if f_15 is not None else "N/A",
        delta=f"Hoy: {nuevos_hoy} vs. {pd.Timestamp(fecha_15d).strftime('%d/%m')}: {nuevos_15d_corte}" if f_15 is not None else None,
        delta_color="inverse",
    )
    n4.metric(
        "Nuevas Vivas vs. ~7d / ~15d",
        f"{nuevos_acum_7d:,} / {nuevos_acum_15d:,}",
        delta=f"Órdenes actuales ausentes hace {dias_hab_7d}d y {dias_hab_15d}d háb.",
        delta_color="off",
    )
    n5.metric(
        "Cerradas / Salientes Hoy",
        f"{cerrados_hoy:,}",
        delta=f"{cerrados_hoy - (int(f_ayer['Cerrados_Salientes']) if f_ayer is not None else 0):+d} vs. corte previo" if f_ayer is not None else None,
        delta_color="normal",
    )

    st.markdown("**2. Comparativo de los 4 Estados (`Order Status`) en las 3 Ventanas**")
    st_cols = st.columns(4)
    estados_4 = [
        ("Acknowledged", "Acknowledged", "inverse"),
        ("Assigned", "Assigned", "inverse"),
        ("Completed Repair", "Completed_Repair", "normal"),
        ("Canceled", "Canceled", "inverse"),
    ]
    for col_ui, (titulo_st, col_df_st, d_color) in zip(st_cols, estados_4):
        val_h = int(f_hoy[col_df_st]) if f_hoy is not None else 0
        v_ay = int(f_ayer[col_df_st]) if f_ayer is not None else val_h
        v_7 = int(f_7[col_df_st]) if f_7 is not None else val_h
        v_15 = int(f_15[col_df_st]) if f_15 is not None else val_h
        col_ui.metric(
            titulo_st,
            f"{val_h:,}",
            delta=f"{val_h - v_ay:+d} (1d) | {val_h - v_7:+d} (~7d) | {val_h - v_15:+d} (~15d)",
            delta_color=d_color,
        )

    if not df_flujo.empty:
        fig_flujo = go.Figure()
        fig_flujo.add_trace(go.Bar(x=df_flujo["Fecha_Str"], y=df_flujo["Nuevos_Ingresos"], name="Nuevos Ingresos", marker_color="#2563eb"))
        fig_flujo.add_trace(go.Bar(x=df_flujo["Fecha_Str"], y=df_flujo["Cerrados_Salientes"], name="Cerradas / Salientes", marker_color="#16a34a"))
        fig_flujo.add_trace(go.Scatter(x=df_flujo["Fecha_Str"], y=df_flujo["Total_Activas"], name="Backlog Total", mode="lines+markers", line=dict(color="#0f172a", width=3)))
        fig_flujo.update_layout(
            barmode="group",
            title="Flujo Diario: Nuevos Ingresos vs. Órdenes Cerradas y Backlog Total",
            height=360,
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_flujo, use_container_width=True)

        st.dataframe(
            df_flujo[[
                "Fecha_Str", "Total_Activas", "Nuevos_Ingresos", "Cerrados_Salientes",
                "Acknowledged", "Assigned", "Completed_Repair", "Canceled", "Prom_Dias", "Criticas_15"
            ]],
            use_container_width=True,
            hide_index=True,
        )

    if fecha_prev is not None:
        ids_nuevos_hoy = ids_hoy - set(df_filtrado[df_filtrado["Fecha_Descarga"] == fecha_prev]["Order ID"].unique())
        df_nuevos_corte = df_corte[df_corte["Order ID"].isin(ids_nuevos_hoy)].copy()
        st.subheader(f"Detalle de Casos Nuevos Ingresados en {pd.Timestamp(fecha_sel).strftime('%d/%m/%Y')} ({len(df_nuevos_corte)} ODS)")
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
                    "Order ID", "Region_Nombre", "Tienda_Nombre", "Service Provider", "Changed by",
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
            nivel_tienda, "Region_Nombre", "Service Provider", "Changed by", "Order ID", "Service type",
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
        "Region", "Tienda", "Centro", "Changed_By", "Order ID", "Service_Type", "Categoria", "Modelo",
        "Estado_In_Progress", "Desde", "Dias_Sin_Cambio", "Cortes_Iguales", "Process_Days", "Ultima_Nota"
    ]
    st.dataframe(df_est_sel[cols_est_show], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 6: TRAZABILIDAD HISTÓRICA POR ORDEN / CLIENTE / REFERENCIA
# ==============================================================================
with tab_traza:
    st.subheader("🔎 Trazabilidad Descarga por Descarga")
    criterio = st.text_input("Buscar por Order ID, Cliente, Modelo, Usuario o Centro de Servicio:")
    if criterio.strip():
        q = criterio.strip()
        mask = (
            df["Order ID"].str.contains(q, case=False, na=False)
            | df["END USER NAME"].str.contains(q, case=False, na=False)
            | df["Model Number"].str.contains(q, case=False, na=False)
            | df["Service Provider"].str.contains(q, case=False, na=False)
            | df["Changed by"].str.contains(q, case=False, na=False)
        )
        hist = df[mask].sort_values(["Order ID", "Fecha_Descarga"]).copy()
        if hist.empty:
            st.warning("No se encontraron registros con ese criterio de búsqueda.")
        else:
            hist["Fecha_Descarga"] = hist["Fecha_Descarga"].dt.strftime("%d/%m/%Y")
            cols_h = [
                c for c in [
                    "Fecha_Descarga", "Order ID", "Region_Nombre", "Tienda_Nombre",
                    "Service Provider", "Changed by", "Service type", "Order Status", "In Progress",
                    "Parts 1 status", "Process_Days_Raw", "Category", "Model Number", "END USER NAME", "Notes"
                ] if c in hist.columns
            ]
            st.dataframe(hist[cols_h], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 7 (NUEVA): ESTANCAMIENTO POR USUARIO (`Changed by`) Y REGIÓN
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
        "Changed_By", "Region", "Tienda", "Centro", "Order ID", "Service_Type", "Categoria", "Modelo",
        "Estado_In_Progress", "Desde", "Dias_Sin_Cambio", "Cortes_Iguales", "Process_Days", "Ultima_Nota"
    ]
    st.dataframe(df_est_usr_sel[cols_est_usr_show], use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 8 (NUEVA): DIAGNÓSTICO AUTOMÁTICO Y RESUMEN DE ÓRDENES POR ANTIGÜEDAD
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

        # Tarjetas KPI del segmento filtrado
        dg1, dg2, dg3, dg4, dg5 = st.columns(5)
        dg1.metric(f"Órdenes ({filtro_antig})", f"{n_diag:,}", delta=f"{pct_backlog:.1f}% del corte", delta_color="off")
        dg2.metric("Promedio / Máximo Días", f"{prom_d_diag:.1f} d", delta=f"Máx: {max_d_diag} días", delta_color="inverse")
        dg3.metric("Repuestos Open", f"{rep_open_n:,}", delta=f"{rep_open_n / max(n_diag, 1) * 100:.1f}% del grupo", delta_color="inverse")
        dg4.metric("Con Trámite RMA / Cambio", f"{rma_n:,}", delta=f"Sin stock en notas: {sin_inv_n}", delta_color="off")
        dg5.metric("Alerta Cliente / DP / SIC", f"{riesgo_cli_n:,}", delta="Prioridad contención", delta_color="inverse")

        # Cuadro doble: Qué está pasando + Qué se recomienda realizar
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

        # Tabla resumen estructurada por cuello de botella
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

        # Detalle completo abajo + descarga CSV
        df_diag_sorted = df_diag.sort_values(by="Process_Days_Valid", ascending=False)
        cols_diag_show = [
            c for c in [
                "Order ID", "Process_Days_Valid", "Order Status", "In Progress", "Parts 1 status",
                "Changed by", "Changed on", "Region_Nombre", "Tienda_Nombre", "Service Provider",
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
