# app_emg_cloud_sin_base.py
# EMG Cloud App sin base de datos: carga temporal, análisis, gráficas RQA/MDF y descarga.
# Pensada para Streamlit Cloud cuando NO se usará Supabase/PostgreSQL.
# No guarda archivos ni proyectos de forma permanente.
# v24 dashboard: reposo basal automático desde archivo, manual separado y análisis interactivo opcional.
# Autor: Carlos Manuel Escobar Galindo / MERGO - INTERFA-C

from io import BytesIO
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

try:
    import plotly.graph_objects as go
except ModuleNotFoundError:
    go = None

try:
    from scipy.signal import butter, filtfilt, iirnotch
except ModuleNotFoundError:
    butter = filtfilt = iirnotch = None


# =====================================================
# CONFIGURACIÓN
# =====================================================

st.set_page_config(
    page_title="EMG Research Cloud App",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.metric-card {
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 18px 20px;
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
    min-height: 112px;
}
.metric-title {
    font-size: 0.88rem;
    color: #475569;
    margin-bottom: 6px;
}
.metric-value-green {
    font-size: 2.0rem;
    font-weight: 800;
    color: #059669;
}
.metric-value-blue {
    font-size: 2.0rem;
    font-weight: 800;
    color: #2563eb;
}
.metric-value-orange {
    font-size: 2.0rem;
    font-weight: 800;
    color: #ea580c;
}
.metric-value-red {
    font-size: 2.0rem;
    font-weight: 800;
    color: #dc2626;
}
.info-box {
    border: 1px solid #bfdbfe;
    border-radius: 12px;
    padding: 12px 16px;
    background: #eff6ff;
    color: #1e3a8a;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# FUNCIONES BÁSICAS
# =====================================================

def read_opensignals_txt(uploaded_file):
    """
    Lee archivos .txt exportados desde OpenSignals/PLUX.
    Detecta:
    - Header JSON
    - Frecuencia de muestreo
    - Nombres de columnas
    - Valores convertidos en mV cuando convertedValues=1
    """
    raw_bytes = uploaded_file.getvalue()
    text = raw_bytes.decode("utf-8", errors="ignore")
    lines = text.splitlines()

    header_json = None
    data_start_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()

        if stripped.startswith("# {") and stripped.endswith("}"):
            try:
                header_json = json.loads(stripped[2:].strip())
            except Exception:
                header_json = None

        if stripped.startswith("# EndOfHeader"):
            data_start_idx = i + 1
            break

    if data_start_idx is None:
        raise ValueError("No se encontró '# EndOfHeader'. Verifica que sea un TXT válido de OpenSignals.")

    metadata = {}
    columns = None
    sampling_rate = None
    labels = None

    if header_json:
        first_device = list(header_json.keys())[0]
        dev_info = header_json[first_device]
        metadata = dev_info
        columns = dev_info.get("column", None)
        sampling_rate = dev_info.get("sampling rate", None)
        labels = dev_info.get("label", None)

    data_text = "\n".join(lines[data_start_idx:])
    from io import StringIO

    df = pd.read_csv(
        StringIO(data_text),
        sep=r"\s+",
        header=None,
        engine="python"
    )

    # Si el header trae columnas, usar esos nombres.
    if columns and len(columns) == df.shape[1]:
        df.columns = columns
    else:
        df.columns = [f"Columna_{i+1}" for i in range(df.shape[1])]

    # Crear una columna tiempo si existe nSeq.
    if "nSeq" in df.columns and sampling_rate:
        df.insert(0, "Tiempo_s", pd.to_numeric(df["nSeq"], errors="coerce") / float(sampling_rate))

    return df, metadata


def read_emg_uploaded(uploaded_file):
    if uploaded_file is None:
        return None

    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        df, metadata = read_opensignals_txt(uploaded_file)
        return df

    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file, sep=None, engine="python")

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    raise ValueError("Formato no compatible. Usa TXT de OpenSignals, CSV o Excel.")


def read_emg_uploaded_with_metadata(uploaded_file):
    if uploaded_file is None:
        return None, {}

    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        return read_opensignals_txt(uploaded_file)

    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file, sep=None, engine="python"), {}

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file), {}

    raise ValueError("Formato no compatible. Usa TXT de OpenSignals, CSV o Excel.")


def convert_to_uv(series, original_unit, convert_mv_to_uv=False, final_scale_factor=1.0):
    s = pd.to_numeric(series, errors="coerce")

    # Solo convertir si el usuario lo activa explícitamente.
    if original_unit == "mV" and convert_mv_to_uv:
        s = s * 1000.0

    # Factor manual para corregir escala cuando el archivo venga en otra unidad.
    # Ejemplo: si todo sale 1000 veces más grande, usar 0.001.
    return s * float(final_scale_factor)


def calculate_rms(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.square(x))))


def moving_rms(x, window_samples):
    x = pd.Series(x).fillna(0).astype(float)
    squared = x ** 2
    return np.sqrt(squared.rolling(window=window_samples, min_periods=1, center=True).mean())


def detect_time_columns(cols):
    names = ["tiempo", "time", "t", "segundos", "seconds", "s", "muestra", "sample"]
    return [c for c in cols if str(c).strip().lower() in names]


def create_time_values(df, fs, time_col_option, time_mode):
    if time_col_option == "Crear tiempo desde frecuencia de muestreo":
        return np.arange(len(df)) / fs

    raw = pd.to_numeric(df[time_col_option], errors="coerce").to_numpy()

    if time_mode == "La columna está en segundos":
        return raw
    if time_mode == "La columna está en milisegundos":
        return raw / 1000.0
    if time_mode == "La columna está en número de muestra":
        return raw / fs

    finite = raw[np.isfinite(raw)]
    if len(finite) > 10:
        diffs = np.diff(finite[:min(len(finite), 200)])
        median_step = np.nanmedian(diffs)
        if 0.9 <= median_step <= 1.1 and np.nanmax(finite) > 100:
            return raw / fs
    return raw


def estimate_mvc_from_segment(signal_uv, fs, window_ms=500, remove_dc=True, dc_method="Mediana"):
    window_samples = max(1, int(fs * window_ms / 1000))
    sig = pd.to_numeric(pd.Series(signal_uv), errors="coerce").astype(float).interpolate(limit_direction="both")
    if remove_dc:
        sig = remove_dc_offset(sig, method=dc_method)
    rms_series = moving_rms(sig, window_samples)
    return float(np.nanmax(rms_series))


def estimate_mvc_full_file(cmv_df, channel_cols, original_unit, fs, window_ms=500,
                           convert_mv_to_uv=False, final_scale_factor=1.0,
                           remove_dc=True, dc_method="Mediana"):
    """
    Estima CMV como el mayor RMS móvil encontrado en TODO el archivo CMV para cada canal.
    Es la opción más robusta cuando el archivo CMV contiene una secuencia completa
    de contracciones y no se desea depender de cortes por bloques.
    """
    out = {}
    for muscle, col in channel_cols.items():
        if col in cmv_df.columns:
            sig = convert_to_uv(cmv_df[col], original_unit, convert_mv_to_uv, final_scale_factor)
            out[muscle] = estimate_mvc_from_segment(
                sig, fs, window_ms, remove_dc=remove_dc, dc_method=dc_method
            )
        else:
            out[muscle] = np.nan
    return out


def estimate_mvc_sequential(cmv_df, channel_cols, original_unit, fs, window_ms=500,
                            convert_mv_to_uv=False, final_scale_factor=1.0,
                            remove_dc=True, dc_method="Mediana",
                            n_sequence_segments=None):
    """
    CMV secuencial progresiva:
    - El archivo completo se divide en N tramos.
    - Tramo 1 = contracción máxima del Canal 1.
    - Tramo 2 = contracción máxima del Canal 2.
    - Tramo 3 = contracción máxima del Canal 3.
    - etc.

    IMPORTANTE:
    N debe corresponder al número real de canales EMG del archivo CMV, no necesariamente
    al número escrito en la barra lateral.
    """
    muscles = list(channel_cols.keys())
    n_rows = len(cmv_df)

    if n_sequence_segments is None:
        n_sequence_segments = len(muscles)

    n_sequence_segments = max(1, int(n_sequence_segments))
    block_size = n_rows // n_sequence_segments if n_sequence_segments else n_rows

    out = {}
    debug_rows = []

    for i, muscle in enumerate(muscles):
        col = channel_cols[muscle]

        if col is None or col not in cmv_df.columns:
            out[muscle] = np.nan
            debug_rows.append({
                "Músculo/canal": muscle,
                "Columna CMV": col,
                "Tramo usado": np.nan,
                "Inicio fila": np.nan,
                "Fin fila": np.nan,
                "CMV RMS (µV)": np.nan,
                "Observación": "Columna no encontrada en archivo CMV"
            })
            continue

        # Si hay más músculos seleccionados que tramos reales, no inventar tramos.
        if i >= n_sequence_segments:
            out[muscle] = np.nan
            debug_rows.append({
                "Músculo/canal": muscle,
                "Columna CMV": col,
                "Tramo usado": np.nan,
                "Inicio fila": np.nan,
                "Fin fila": np.nan,
                "CMV RMS (µV)": np.nan,
                "Observación": "No existe tramo secuencial para este canal"
            })
            continue

        start = i * block_size
        end = (i + 1) * block_size if i < n_sequence_segments - 1 else n_rows

        segment = convert_to_uv(
            cmv_df[col].iloc[start:end],
            original_unit,
            convert_mv_to_uv,
            final_scale_factor
        )

        val = estimate_mvc_from_segment(
            segment,
            fs,
            window_ms,
            remove_dc=remove_dc,
            dc_method=dc_method
        )

        out[muscle] = val
        debug_rows.append({
            "Músculo/canal": muscle,
            "Columna CMV": col,
            "Tramo usado": i + 1,
            "Inicio fila": start,
            "Fin fila": end,
            "CMV RMS (µV)": val,
            "Observación": "OK"
        })

    # Guardar detalle para mostrarlo en la app si se desea.
    try:
        st.session_state["cmv_sequential_debug"] = pd.DataFrame(debug_rows)
    except Exception:
        pass

    return out


def estimate_mvc_simultaneous(cmv_df, channel_cols, original_unit, fs, window_ms=500, convert_mv_to_uv=False, final_scale_factor=1.0, remove_dc=True, dc_method="Mediana"):
    out = {}
    for muscle, col in channel_cols.items():
        if col in cmv_df.columns:
            sig = convert_to_uv(cmv_df[col], original_unit, convert_mv_to_uv, final_scale_factor)
            out[muscle] = estimate_mvc_from_segment(sig, fs, window_ms, remove_dc=remove_dc, dc_method=dc_method)
    return out


def rms_interval_metrics(rms_curve, pctmvc_curve, mask):
    rms_seg = pd.to_numeric(pd.Series(rms_curve[mask]), errors="coerce").dropna()
    pct_seg = pd.to_numeric(pd.Series(pctmvc_curve[mask]), errors="coerce").dropna() if pctmvc_curve is not None else pd.Series(dtype=float)

    out = {}
    if not rms_seg.empty:
        out.update({
            "RMS promedio (µV)": float(rms_seg.mean()),
            "RMS mediana (µV)": float(rms_seg.median()),
            "RMS desviación estándar (µV)": float(rms_seg.std(ddof=1)),
            "RMS mínimo (µV)": float(rms_seg.min()),
            "RMS máximo (µV)": float(rms_seg.max()),
            "RMS percentil 5 (µV)": float(np.percentile(rms_seg, 5)),
            "RMS percentil 95 (µV)": float(np.percentile(rms_seg, 95)),
        })

    if not pct_seg.empty:
        out.update({
            "Promedio de activación (%CMV)": float(pct_seg.mean()),
            "Mediana de activación (%CMV)": float(pct_seg.median()),
            "Desviación estándar (%CMV)": float(pct_seg.std(ddof=1)),
            "Mínimo (%CMV)": float(pct_seg.min()),
            "Máximo (%CMV)": float(pct_seg.max()),
            "Percentil 5 (%CMV)": float(np.percentile(pct_seg, 5)),
            "Percentil 95 (%CMV)": float(np.percentile(pct_seg, 95)),
            "Tiempo sobre 10% CMV (%)": float((pct_seg > 10).mean() * 100),
            "Tiempo sobre 20% CMV (%)": float((pct_seg > 20).mean() * 100),
            "Tiempo sobre 50% CMV (%)": float((pct_seg > 50).mean() * 100),
        })

    return out



def cmv_window_metrics(signal_uv, rms_values, fs, start_s, end_s):
    """
    Métricas para una ventana seleccionada del archivo CMV.
    No depende de compute_metrics; usa funciones existentes del script.
    """
    sig = pd.to_numeric(pd.Series(signal_uv), errors="coerce").dropna()
    rms = pd.to_numeric(pd.Series(rms_values), errors="coerce").dropna()

    out = {
        "Inicio ventana CMV (s)": float(start_s),
        "Fin ventana CMV (s)": float(end_s),
        "Duración ventana (s)": float(max(0, end_s - start_s)),
    }

    if not sig.empty:
        sig_np = sig.to_numpy(dtype=float)
        out.update({
            "Media señal CMV (µV)": float(np.nanmean(sig_np)),
            "Mediana señal CMV (µV)": float(np.nanmedian(sig_np)),
            "Desviación estándar señal CMV (µV)": float(np.nanstd(sig_np, ddof=1)) if len(sig_np) > 1 else np.nan,
            "Mínimo señal CMV (µV)": float(np.nanmin(sig_np)),
            "Máximo señal CMV (µV)": float(np.nanmax(sig_np)),
            "Percentil 5 señal CMV (µV)": float(np.nanpercentile(sig_np, 5)),
            "Percentil 95 señal CMV (µV)": float(np.nanpercentile(sig_np, 95)),
            "IEMG (µV·s)": float(np.trapezoid(np.abs(sig_np), dx=1/fs)) if fs else np.nan,
        })

        try:
            out["MDF (Hz)"] = median_frequency(sig_np, fs)
        except Exception:
            out["MDF (Hz)"] = np.nan

        try:
            out["MNF (Hz)"] = mean_frequency(sig_np, fs)
        except Exception:
            out["MNF (Hz)"] = np.nan

        try:
            det, rr = rqa_percent_det(sig_np)
            out["DET (%)"] = det
            out["Recurrencia (%)"] = rr
        except Exception:
            out["DET (%)"] = np.nan
            out["Recurrencia (%)"] = np.nan

    if not rms.empty:
        rms_np = rms.to_numpy(dtype=float)
        out.update({
            "RMS medio de la ventana CMV (µV)": float(np.nanmean(rms_np)),
            "Pico RMS de la ventana CMV (µV)": float(np.nanmax(rms_np)),
            "RMS mediana de la ventana CMV (µV)": float(np.nanmedian(rms_np)),
            "RMS percentil 95 de la ventana CMV (µV)": float(np.nanpercentile(rms_np, 95)),
        })

    return out



def estimate_rest_from_file(rest_df, rest_channel_map, original_unit, fs,
                            convert_mv_to_uv=False, final_scale_factor=1.0,
                            remove_dc=True, dc_method="Mediana",
                            window_ms=500):
    """
    Calcula reposo basal RMS automáticamente por canal usando todo el archivo de reposo.
    """
    out = {}
    rows = []
    win = max(1, int(fs * window_ms / 1000))

    for muscle, col in rest_channel_map.items():
        if col is None or col not in rest_df.columns:
            out[muscle] = np.nan
            rows.append({
                "Músculo/canal": muscle,
                "Columna reposo": col,
                "Reposo basal RMS automático (µV)": np.nan,
                "Observación": "Columna no encontrada"
            })
            continue

        sig = convert_to_uv(rest_df[col], original_unit, convert_mv_to_uv, final_scale_factor)
        if remove_dc:
            sig = remove_dc_offset(sig, method=dc_method)

        sig = pd.to_numeric(pd.Series(sig), errors="coerce").interpolate(limit_direction="both").fillna(0)
        rms_curve = moving_rms(sig, win)
        rest_val = float(np.nanmedian(rms_curve)) if len(rms_curve) else np.nan

        out[muscle] = rest_val
        rows.append({
            "Músculo/canal": muscle,
            "Columna reposo": col,
            "Reposo basal RMS automático (µV)": rest_val,
            "Observación": "OK"
        })

    return out, pd.DataFrame(rows)




def median_frequency(signal_uv, fs):
    x = pd.to_numeric(pd.Series(signal_uv), errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 8 or not fs:
        return np.nan

    x = x - np.mean(x)
    n = len(x)
    xw = x * np.hanning(n)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    power = np.abs(np.fft.rfft(xw)) ** 2

    total_power = np.sum(power)
    if total_power <= 0:
        return np.nan

    cumulative = np.cumsum(power)
    idx = np.searchsorted(cumulative, total_power / 2)
    idx = min(idx, len(freqs) - 1)
    return float(freqs[idx])


def mean_frequency(signal_uv, fs):
    x = pd.to_numeric(pd.Series(signal_uv), errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 8 or not fs:
        return np.nan

    x = x - np.mean(x)
    n = len(x)
    xw = x * np.hanning(n)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    power = np.abs(np.fft.rfft(xw)) ** 2

    total_power = np.sum(power)
    if total_power <= 0:
        return np.nan

    return float(np.sum(freqs * power) / total_power)


def rqa_percent_det(signal_uv, emb_dim=10, delay=4, radius_pct=10.0, lmin=2, max_points=700):
    x = pd.to_numeric(pd.Series(signal_uv), errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < (emb_dim - 1) * delay + 20:
        return np.nan, np.nan

    sd = np.std(x)
    if sd == 0 or np.isnan(sd):
        return np.nan, np.nan

    x = (x - np.mean(x)) / sd
    m = len(x) - (emb_dim - 1) * delay
    if m <= 10:
        return np.nan, np.nan

    embedded = np.column_stack([x[i * delay:i * delay + m] for i in range(emb_dim)])

    if len(embedded) > max_points:
        idx = np.linspace(0, len(embedded) - 1, max_points).astype(int)
        embedded = embedded[idx]

    diff = embedded[:, None, :] - embedded[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    diameter = np.nanmax(dist)
    if diameter <= 0 or np.isnan(diameter):
        return np.nan, np.nan

    eps = (radius_pct / 100.0) * diameter
    R = dist <= eps
    np.fill_diagonal(R, False)

    recurrence_points = int(np.sum(R))
    if recurrence_points == 0:
        return 0.0, 0.0

    det_points = 0
    n = R.shape[0]

    for offset in range(-(n - 1), n):
        diag = np.diagonal(R, offset=offset)
        if len(diag) < lmin:
            continue

        run = 0
        for val in diag:
            if val:
                run += 1
            else:
                if run >= lmin:
                    det_points += run
                run = 0
        if run >= lmin:
            det_points += run

    percent_det = (det_points / recurrence_points) * 100.0
    recurrence_rate = (recurrence_points / (n * n)) * 100.0
    return float(percent_det), float(recurrence_rate)


def fatigue_window_analysis(signal_uv, time_values, effective_fs, window_s=5, step_s=2.5,
                            emb_dim=10, delay=4, radius_pct=10.0, lmin=2,
                            moving_average_n=3):
    signal_uv = pd.to_numeric(pd.Series(signal_uv), errors="coerce").to_numpy(dtype=float)
    time_values = np.asarray(time_values, dtype=float)

    if len(signal_uv) != len(time_values) or len(signal_uv) < 10:
        return pd.DataFrame()

    t_min = np.nanmin(time_values)
    t_max = np.nanmax(time_values)
    rows = []

    start = t_min
    while start + window_s <= t_max:
        end = start + window_s
        mask = (time_values >= start) & (time_values < end)
        seg = signal_uv[mask]

        if len(seg) >= max(20, int(fs * 0.5)):
            det, rr = rqa_percent_det(
                seg, emb_dim=emb_dim, delay=delay, radius_pct=radius_pct, lmin=lmin
            )
            rows.append({
                "Inicio de ventana (s)": float(start),
                "Fin de ventana (s)": float(end),
                "Centro de ventana (s)": float((start + end) / 2),
                "Centro de ventana (min)": float((start + end) / 120),
                "RMS por ventana (µV)": calculate_rms(seg),
                "Frecuencia mediana MDF/MDN (Hz)": median_frequency(seg, fs),
                "Frecuencia media MNF (Hz)": mean_frequency(seg, fs),
                "Determinismo RQA - %DET (%)": det,
                "Tasa de recurrencia RQA - REC (%)": rr,
            })

        start += step_s

    out = pd.DataFrame(rows)
    if not out.empty:
        out["Media móvil de %DET (%)"] = out["Determinismo RQA - %DET (%)"].rolling(window=moving_average_n, min_periods=1).mean()
        out["Media móvil de MDF/MDN (Hz)"] = out["Frecuencia mediana MDF/MDN (Hz)"].rolling(window=moving_average_n, min_periods=1).mean()
        out["Media móvil de RMS (µV)"] = out["RMS por ventana (µV)"].rolling(window=moving_average_n, min_periods=1).mean()

    return out



def clean_artifacts_zscore(signal, z_threshold=6.0, method="Interpolación lineal"):
    """
    Detecta picos extremos usando z-score robusto y los reemplaza.
    Útil para artefactos breves de transmisión o movimiento.
    """
    s = pd.to_numeric(pd.Series(signal), errors="coerce").astype(float)
    x = s.to_numpy()

    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or np.isnan(mad):
        return s

    robust_z = 0.6745 * (x - med) / mad
    artifact_mask = np.abs(robust_z) > z_threshold

    cleaned = s.copy()
    if artifact_mask.any():
        cleaned.iloc[np.where(artifact_mask)[0]] = np.nan
        if method == "Interpolación lineal":
            cleaned = cleaned.interpolate(method="linear", limit_direction="both")
        elif method == "Mediana local":
            cleaned = cleaned.fillna(cleaned.rolling(window=21, min_periods=1, center=True).median())
        else:
            cleaned = cleaned.fillna(med)

    return cleaned


def apply_bandpass_filter(signal, fs, lowcut=20.0, highcut=450.0, order=4):
    """
    Filtro pasa-banda típico para EMG superficial.
    Requiere scipy. Si scipy no está instalado, devuelve la señal original.
    """
    x = pd.to_numeric(pd.Series(signal), errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)

    if butter is None or filtfilt is None:
        return pd.Series(x)

    nyq = 0.5 * fs
    low = max(lowcut / nyq, 0.0001)
    high = min(highcut / nyq, 0.999)

    if low >= high:
        return pd.Series(x)

    try:
        b, a = butter(int(order), [low, high], btype="band")
        y = filtfilt(b, a, x)
        return pd.Series(y)
    except Exception:
        return pd.Series(x)


def apply_notch_filter(signal, fs, line_freq=60.0, q=30.0):
    """
    Filtro notch para interferencia eléctrica 50/60 Hz.
    Requiere scipy. Si scipy no está instalado, devuelve la señal original.
    """
    x = pd.to_numeric(pd.Series(signal), errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)

    if iirnotch is None or filtfilt is None:
        return pd.Series(x)

    try:
        b, a = iirnotch(w0=float(line_freq), Q=float(q), fs=float(fs))
        y = filtfilt(b, a, x)
        return pd.Series(y)
    except Exception:
        return pd.Series(x)



def remove_dc_offset(signal, method="Mediana"):
    """
    Elimina el componente DC/offset de la señal.
    Esto es clave cuando el archivo trae valores crudos alrededor de 32768
    o cuando la señal tiene línea base desplazada. El RMS debe calcularse
    sobre la señal centrada, no sobre el offset.
    """
    s = pd.to_numeric(pd.Series(signal), errors="coerce").astype(float)
    s = s.interpolate(limit_direction="both")

    if method == "Media":
        baseline = np.nanmean(s)
    else:
        baseline = np.nanmedian(s)

    if np.isnan(baseline):
        baseline = 0.0

    return s - baseline


def looks_like_raw_adc_or_offset(signal):
    """
    Detección simple para advertir si la señal parece tener offset enorme.
    """
    s = pd.to_numeric(pd.Series(signal), errors="coerce").dropna()
    if s.empty:
        return False
    return abs(float(np.nanmedian(s))) > 1000


def process_emg_signal(signal_uv, fs,
                       remove_dc=True, dc_method="Mediana",
                       use_bandpass=False, lowcut=20.0, highcut=450.0, filter_order=4,
                       use_notch=False, line_freq=60.0, notch_q=30.0,
                       use_artifact_clean=False, artifact_z=6.0, artifact_method="Interpolación lineal"):
    """
    Procesa la señal EMG antes del cálculo RMS:
    1) Interpolación de NaN
    2) Limpieza de picos/artefactos
    3) Filtro pasa-banda
    4) Filtro notch
    """
    x = pd.to_numeric(pd.Series(signal_uv), errors="coerce").astype(float)
    x = x.interpolate(limit_direction="both")

    if remove_dc:
        x = remove_dc_offset(x, method=dc_method)

    if use_artifact_clean:
        x = clean_artifacts_zscore(x, z_threshold=artifact_z, method=artifact_method)

    if use_bandpass:
        x = apply_bandpass_filter(x, fs, lowcut=lowcut, highcut=highcut, order=filter_order)

    if use_notch:
        x = apply_notch_filter(x, fs, line_freq=line_freq, q=notch_q)

    return pd.Series(x)


def smooth_curve(values, window_samples=1):
    """
    Suaviza una curva ya calculada, por ejemplo RMS o %CMV.
    """
    s = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    if window_samples <= 1:
        return s
    return s.rolling(window=int(window_samples), min_periods=1, center=True).mean()


def render_metric_card(title, value, suffix="", color="green"):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        val = "—"
    else:
        val = f"{value:.2f}{suffix}"
    color_class = {
        "green": "metric-value-green",
        "blue": "metric-value-blue",
        "orange": "metric-value-orange",
        "red": "metric-value-red"
    }.get(color, "metric-value-green")

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="{color_class}">{val}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def interval_pctcmv_highlights(pctmvc_dict, time_values, start_t, end_t):
    """
    Calcula métricas destacadas para el intervalo global de %CMV.
    """
    mask = (time_values >= start_t) & (time_values <= end_t)
    if not pctmvc_dict:
        return {}

    all_values = []
    for _, values in pctmvc_dict.items():
        seg = pd.to_numeric(pd.Series(values[mask]), errors="coerce").dropna()
        if not seg.empty:
            all_values.extend(seg.tolist())

    if not all_values:
        return {}

    arr = np.array(all_values, dtype=float)
    duration = float(end_t - start_t)
    return {
        "mean_pct": float(np.nanmean(arr)),
        "max_pct": float(np.nanmax(arr)),
        "p95_pct": float(np.nanpercentile(arr, 95)),
        "time_above_20_s": float(duration * np.nanmean(arr > 20)),
        "time_above_50_s": float(duration * np.nanmean(arr > 50)),
    }


def dataframe_to_excel_bytes(sheets):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            if isinstance(df, pd.DataFrame):
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    return output.getvalue()


def make_matplotlib_plot(time_values, y_values, title, y_label, start_time=None, end_time=None):
    if plt is None:
        raise ModuleNotFoundError("Falta matplotlib. Instala con: pip install matplotlib")

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(time_values, y_values, linewidth=1.0)
    if start_time is not None and end_time is not None:
        ax.axvspan(start_time, end_time, alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def make_rqa_det_plot(fatigue_df, muscle):
    if plt is None:
        raise ModuleNotFoundError("Falta matplotlib. Instala con: pip install matplotlib")

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(
        fatigue_df["Centro de ventana (min)"],
        fatigue_df["Determinismo RQA - %DET (%)"],
        marker="o",
        linewidth=1.0,
        label="%DET"
    )
    if "Media móvil de %DET (%)" in fatigue_df.columns:
        ax.plot(
            fatigue_df["Centro de ventana (min)"],
            fatigue_df["Media móvil de %DET (%)"],
            linewidth=2.0,
            label="Media móvil %DET"
        )
    ax.set_title(f"Fatiga por RQA - Determinismo %DET - {muscle}")
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Determinismo RQA - %DET (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_mdf_plot(fatigue_df, muscle):
    if plt is None:
        raise ModuleNotFoundError("Falta matplotlib. Instala con: pip install matplotlib")

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(
        fatigue_df["Centro de ventana (min)"],
        fatigue_df["Frecuencia mediana MDF/MDN (Hz)"],
        marker="o",
        linewidth=1.0,
        label="MDF/MDN"
    )
    if "Media móvil de MDF/MDN (Hz)" in fatigue_df.columns:
        ax.plot(
            fatigue_df["Centro de ventana (min)"],
            fatigue_df["Media móvil de MDF/MDN (Hz)"],
            linewidth=2.0,
            label="Media móvil MDF/MDN"
        )
    ax.set_title(f"Fatiga por frecuencia mediana MDF/MDN - {muscle}")
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Frecuencia mediana (Hz)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def make_pctcmv_plot(time_values, pct_values, muscle, start_time=None, end_time=None, thresholds=None):
    if plt is None:
        raise ModuleNotFoundError("Falta matplotlib. Instala con: pip install matplotlib")

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(time_values, pct_values, linewidth=1.0, label="%CMV")
    if start_time is not None and end_time is not None:
        ax.axvspan(start_time, end_time, alpha=0.2, label="Intervalo seleccionado")

    if thresholds:
        for th in thresholds:
            ax.axhline(th, color="red", linestyle="--", linewidth=1.0, label=f"Umbral {th:g}% CMV")

    ax.set_title(f"Activación normalizada - %CMV - {muscle}")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Activación (%CMV)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig



def diagnose_scale_and_cmv(muscle, rms_curve, mvc_val):
    """
    Devuelve alertas cuando los valores parecen inconsistentes.
    """
    warnings = []
    rms_median = float(np.nanmedian(rms_curve)) if len(rms_curve) else np.nan
    rms_p95 = float(np.nanpercentile(rms_curve, 95)) if len(rms_curve) else np.nan
    rms_max = float(np.nanmax(rms_curve)) if len(rms_curve) else np.nan

    if np.isfinite(rms_median) and rms_median > 10000:
        warnings.append(
            f"{muscle}: RMS mediano muy alto ({rms_median:,.1f} µV). "
            "Revisa si activaste mV→µV por error o usa factor de escala 0.001."
        )

    if np.isfinite(rms_max) and rms_max > 100000:
        warnings.append(
            f"{muscle}: RMS máximo extremadamente alto ({rms_max:,.1f} µV). "
            "Puede ser dato crudo ADC, doble conversión o artefacto."
        )

    if mvc_val and mvc_val > 0:
        if np.isfinite(rms_p95) and mvc_val < rms_p95:
            warnings.append(
                f"{muscle}: la CMV ({mvc_val:,.2f} µV) es menor que el P95 RMS de la tarea ({rms_p95:,.2f} µV). "
                "Esto suele indicar CMV mal segmentada, canal equivocado o unidades distintas entre tarea y CMV."
            )
        if mvc_val < 10:
            warnings.append(
                f"{muscle}: la CMV es muy pequeña ({mvc_val:.2f} µV). "
                "Verifica si el archivo CMV está en otra escala o si la CMV secuencial fue asignada al tramo incorrecto."
            )

    return warnings



def interval_pctcmv_highlights_single(pct_values, time_values, start_t, end_t):
    """
    Calcula métricas destacadas SOLO para el músculo/canal seleccionado.
    Evita mezclar datos de otros canales.
    """
    mask = (time_values >= start_t) & (time_values <= end_t)
    seg = pd.to_numeric(pd.Series(np.asarray(pct_values)[mask]), errors="coerce").dropna()

    if seg.empty:
        return {}

    duration = float(end_t - start_t)
    return {
        "mean_pct": float(seg.mean()),
        "max_pct": float(seg.max()),
        "p95_pct": float(np.percentile(seg, 95)),
        "time_above_10_s": float(duration * (seg > 10).mean()),
        "time_above_20_s": float(duration * (seg > 20).mean()),
        "time_above_50_s": float(duration * (seg > 50).mean()),
    }


def get_glossary_df():
    return pd.DataFrame([
        {"Métrica": "RMS promedio (µV)", "Significado": "Promedio de la curva RMS en el intervalo después de corregir offset.", "Interpretación": "Activación muscular promedio."},
        {"Métrica": "Offset DC", "Significado": "Componente de línea base o valor constante de la señal.", "Interpretación": "Debe eliminarse antes del RMS para evitar valores artificialmente altos."},
        {"Métrica": "RMS percentil 95 (µV)", "Significado": "Percentil 95 de la curva RMS.", "Interpretación": "Carga alta típica sin depender del pico máximo."},
        {"Métrica": "%CMV", "Significado": "RMS normalizado contra la contracción máxima voluntaria.", "Interpretación": "Permite comparar entre participantes y músculos."},
        {"Métrica": "Reposo basal RMS (µV)", "Significado": "Valor de referencia en reposo ingresado manualmente o calculado previamente.", "Interpretación": "Sirve para documentar ruido basal o definir umbrales de activación."},
        {"Métrica": "MDF/MDN", "Significado": "Frecuencia mediana del espectro EMG.", "Interpretación": "Puede disminuir con fatiga."},
        {"Métrica": "%DET", "Significado": "Determinismo del análisis RQA.", "Interpretación": "Puede aumentar con sincronización motora asociada a fatiga."},
        {"Métrica": "REC", "Significado": "Tasa de recurrencia RQA.", "Interpretación": "Cantidad de estados recurrentes de la señal."},
        {"Métrica": "iEMG", "Significado": "EMG integrado.", "Interpretación": "Carga acumulada de actividad muscular."},
    ])


# =====================================================
# INTERFAZ
# =====================================================

st.title("📊 EMG Research Cloud App")
st.caption("App temporal para análisis EMG: acepta TXT OpenSignals/PLUX, Excel o CSV; visualiza, calcula y descarga. No guarda datos permanentemente.")

st.info(
    "Esta versión está pensada para Streamlit Cloud sin base de datos externa. "
    "Los archivos se procesan temporalmente en la sesión. Descarga tus resultados antes de cerrar o recargar la app."
)

with st.sidebar:
    st.header("Configuración de señal")
    fs = st.number_input("Frecuencia de muestreo (Hz)", min_value=1.0, value=1000.0, step=100.0)
    original_unit = st.selectbox(
        "Unidad original de la señal",
        ["mV", "µV"],
        help="Los TXT convertidos de OpenSignals/PLUX pueden venir ya convertidos."
    )

    convert_mv_to_uv = st.checkbox(
        "Convertir mV → µV",
        value=False,
        help="Actívalo solo si el archivo realmente está en milivoltios. Si los RMS o CMV salen exageradamente altos, déjalo desactivado."
    )

    final_scale_factor = st.number_input(
        "Factor de escala final",
        min_value=0.000001,
        max_value=1000000.0,
        value=1.0,
        step=0.001,
        format="%.6f",
        help="Usa 1.0 normalmente. Si los RMS salen 1000 veces más altos, prueba 0.001. Si salen 1000 veces más bajos, prueba 1000."
    )

    num_channels = st.number_input("Número de canales", min_value=1, max_value=8, value=8, step=1)

    st.subheader("Corrección de línea base")
    remove_dc = st.checkbox(
        "Eliminar offset DC antes de calcular RMS",
        value=True,
        help="Déjalo activado. Evita RMS gigantes cuando la señal trae offset o valores crudos del equipo."
    )
    dc_method = st.selectbox("Método para eliminar offset", ["Mediana", "Media"], index=0)

    st.subheader("Suavizado / limpieza")
    smoothing_enabled = st.checkbox("Activar suavizado de curvas", value=True)
    rms_window_ms = st.number_input("Ventana RMS móvil (ms)", min_value=50, max_value=3000, value=500, step=50)
    display_smooth_ms = st.number_input("Suavizado visual RMS/%CMV (ms)", min_value=0, max_value=3000, value=300, step=50)

    use_artifact_clean = st.checkbox("Detectar y limpiar picos extremos", value=False)
    artifact_z = st.slider("Umbral de artefacto (z robusto)", min_value=2.0, max_value=12.0, value=6.0, step=0.5)
    artifact_method = st.selectbox("Reemplazo de artefactos", ["Interpolación lineal", "Mediana local", "Mediana global"])

    use_bandpass = st.checkbox("Filtro pasa-banda EMG", value=False, help="Recomendado si la señal cruda tiene mucho ruido. Requiere scipy.")
    lowcut = st.number_input("Frecuencia pasa-alta (Hz)", min_value=1.0, max_value=100.0, value=20.0, step=1.0)
    highcut = st.number_input("Frecuencia pasa-baja (Hz)", min_value=50.0, max_value=1000.0, value=450.0, step=10.0)
    filter_order = st.number_input("Orden del filtro", min_value=2, max_value=8, value=4, step=1)

    use_notch = st.checkbox("Notch 50/60 Hz", value=False, help="Útil para interferencia eléctrica.")
    line_freq = st.selectbox("Frecuencia de línea", [50.0, 60.0], index=1)
    notch_q = st.number_input("Ancho/Q notch", min_value=5.0, max_value=80.0, value=30.0, step=5.0)

    st.subheader("Nombres de canales")
    channel_names = []
    for i in range(1, int(num_channels) + 1):
        channel_names.append(st.text_input(f"Canal {i}", value=f"Canal {i}"))

    st.subheader("Fatiga/RQA")
    fatigue_window_s = st.number_input("Ventana fatiga (s)", min_value=1.0, max_value=120.0, value=5.0, step=1.0)
    fatigue_step_s = st.number_input("Paso fatiga (s)", min_value=0.5, max_value=120.0, value=2.5, step=0.5)
    rqa_emb_dim = st.number_input("RQA dimensión", min_value=2, max_value=20, value=10, step=1)
    rqa_delay = st.number_input("RQA delay", min_value=1, max_value=20, value=4, step=1)
    rqa_radius_pct = st.number_input("RQA radio ε (% diámetro)", min_value=1.0, max_value=30.0, value=10.0, step=1.0)

    st.subheader("Umbrales %CMV")
    use_default_thresholds = st.checkbox("Usar umbrales 10%, 20% y 50% CMV", value=True)
    custom_threshold_text = st.text_input(
        "Agregar umbrales personalizados (%CMV)",
        value="",
        help="Escribe valores separados por coma. Ejemplo: 15, 25, 40"
    )

    pctcmv_thresholds = []
    if use_default_thresholds:
        pctcmv_thresholds.extend([10.0, 20.0, 50.0])

    if custom_threshold_text.strip():
        try:
            custom_values = [
                float(x.strip()) for x in custom_threshold_text.split(",")
                if x.strip() != ""
            ]
            pctcmv_thresholds.extend(custom_values)
        except ValueError:
            st.warning("Algún umbral personalizado no es numérico. Usa formato como: 15, 25, 40")

    pctcmv_thresholds = sorted(list(set([x for x in pctcmv_thresholds if x >= 0])))



    st.info(
        f"Conversión mV→µV: {'ACTIVADA' if convert_mv_to_uv else 'DESACTIVADA'} | "
        f"Factor escala: {final_scale_factor:g} | "
        f"Offset DC: {'ELIMINADO' if remove_dc else 'NO eliminado'}"
    )
    if use_bandpass and butter is None:
        st.warning("El filtro pasa-banda requiere scipy. Instala con: pip install scipy")
    if use_notch and iirnotch is None:
        st.warning("El filtro notch requiere scipy. Instala con: pip install scipy")

tabs = st.tabs([
    "1. Cargar archivos",
    "2. Analizar EMG",
    "3. Comparar participantes",
    "4. Glosario"
])

with tabs[0]:
    st.header("Cargar archivos temporales")

    col1, col2, col3 = st.columns(3)
    with col1:
        participant_code = st.text_input("Código del participante", value="P001")
    with col2:
        condition_name = st.text_input("Condición/tarea", value="Tarea_1")
    with col3:
        st.write("")

    task_file = st.file_uploader("Archivo de tarea EMG", type=["txt", "xlsx", "xls", "csv"], key="task_file")
    cmv_file = st.file_uploader("Archivo CMV/MVC opcional", type=["txt", "xlsx", "xls", "csv"], key="cmv_file")
    rest_file = st.file_uploader("Archivo reposo opcional", type=["txt", "xlsx", "xls", "csv"], key="rest_file")

    st.caption("Los archivos no se guardan permanentemente. Solo se usan mientras la sesión está activa.")

with tabs[1]:
    st.header("Análisis EMG")

    if task_file is None:
        st.warning("Primero carga un archivo de tarea EMG en la pestaña 1.")
    else:
        df, task_metadata = read_emg_uploaded_with_metadata(task_file)

        detected_fs = None
        effective_fs = fs

        if task_metadata:
            st.success("Archivo TXT de OpenSignals detectado correctamente.")
            detected_fs = task_metadata.get("sampling rate", None)
            detected_labels = task_metadata.get("label", None)
            detected_columns = task_metadata.get("column", None)

            if detected_fs:
                try:
                    effective_fs = float(detected_fs)
                except Exception:
                    effective_fs = fs

            col_meta1, col_meta2 = st.columns(2)
            with col_meta1:
                st.write(f"**Frecuencia detectada en TXT:** {detected_fs} Hz" if detected_fs else "**Frecuencia detectada:** no disponible")
                st.write(f"**Frecuencia usada por la app:** {effective_fs} Hz")
            with col_meta2:
                if detected_labels:
                    st.write("**Músculos/canales detectados:** " + ", ".join(detected_labels))

            if detected_fs and float(detected_fs) != float(fs):
                st.info(
                    f"La barra lateral tiene {fs} Hz, pero el TXT indica {detected_fs} Hz. "
                    f"Para este archivo la app usará automáticamente {effective_fs} Hz."
                )
        else:
            effective_fs = fs

        st.subheader("Vista previa del archivo de tarea")
        st.dataframe(df.head(10), use_container_width=True)

        cols = df.columns.tolist()
        possible_time_cols = detect_time_columns(cols)
        time_options = ["Crear tiempo desde frecuencia de muestreo"] + cols

        if "Tiempo_s" in cols:
            default_time_index = time_options.index("Tiempo_s")
        elif possible_time_cols:
            default_time_index = time_options.index(possible_time_cols[0])
        else:
            default_time_index = 0

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            time_col_option = st.selectbox("Columna de tiempo", time_options, index=default_time_index)
        with col_t2:
            time_mode = st.selectbox(
                "Interpretación del tiempo",
                ["Automático", "La columna está en número de muestra", "La columna está en segundos", "La columna está en milisegundos"]
            )

        time_values = create_time_values(df, effective_fs, time_col_option, time_mode)

        st.subheader("Verificación del eje tiempo")
        raw_duration_s = float(np.nanmax(time_values) - np.nanmin(time_values))
        st.info(
            f"Duración inicial calculada: {raw_duration_s:.3f} segundos "
            f"({raw_duration_s / 60:.2f} minutos)."
        )

        time_correction_mode = st.selectbox(
            "Corrección del eje tiempo",
            [
                "Usar tiempo calculado automáticamente",
                "Forzar duración total conocida de OpenSignals",
                "Forzar frecuencia real de muestreo"
            ],
            index=0,
            help="Si OpenSignals muestra 05:27.2, escribe 327.2 segundos en la opción de duración total."
        )

        if time_correction_mode == "Forzar duración total conocida de OpenSignals":
            real_duration_s = st.number_input(
                "Duración real mostrada por OpenSignals (segundos)",
                min_value=0.1,
                value=float(raw_duration_s) if raw_duration_s > 0 else 1.0,
                step=0.1,
                help="Ejemplo: 05:27.2 = 327.2 segundos"
            )
            time_values = np.linspace(0, float(real_duration_s), len(df))
            effective_fs = (len(df) - 1) / float(real_duration_s) if real_duration_s > 0 and len(df) > 1 else effective_fs
            st.success(
                f"Eje tiempo corregido a {real_duration_s:.2f} s. "
                f"Frecuencia efectiva usada: {effective_fs:.3f} Hz."
            )

        elif time_correction_mode == "Forzar frecuencia real de muestreo":
            forced_fs = st.number_input(
                "Frecuencia real para reconstruir tiempo (Hz)",
                min_value=1.0,
                value=float(detected_fs) if detected_fs else float(fs),
                step=1.0
            )
            effective_fs = float(forced_fs)
            time_values = np.arange(len(df)) / effective_fs
            st.success(
                f"Eje tiempo reconstruido con {effective_fs:.3f} Hz. "
                f"Duración final: {float(np.nanmax(time_values)):.2f} s."
            )

        final_duration_s = float(np.nanmax(time_values) - np.nanmin(time_values))
        st.info(
            f"Duración final usada por la app: {final_duration_s:.3f} segundos "
            f"({final_duration_s / 60:.2f} minutos)."
        )

        emg_cols = cols if time_col_option == "Crear tiempo desde frecuencia de muestreo" else [c for c in cols if c != time_col_option]

        # En TXT de OpenSignals, nSeq y DI no son EMG. Se excluyen automáticamente.
        emg_cols = [
            c for c in emg_cols
            if str(c).strip().lower() not in ["nseq", "di", "digital", "digital io", "tiempo_s", "tiempo", "time"]
        ]

        if not emg_cols:
            st.error("No se encontraron columnas EMG válidas. Revisa el archivo o la selección de tiempo.")
            st.stop()

        st.subheader("Asignación de columnas")
        channel_map = {}
        for i, name in enumerate(channel_names):
            default_col = emg_cols[i] if i < len(emg_cols) else emg_cols[0]
            channel_map[name] = st.selectbox(f"{name}", emg_cols, index=emg_cols.index(default_col), key=f"map_{name}")

        selected_muscles = st.multiselect(
            "Canales/músculos a analizar",
            list(channel_map.keys()),
            default=list(channel_map.keys())[:min(8, len(channel_map))]
        )

        selected_channel_map = {m: channel_map[m] for m in selected_muscles}

        cmv_by_channel = {}
        if cmv_file is not None:
            cmv_df = read_emg_uploaded(cmv_file)
            st.subheader("CMV/MVC")

            cmv_emg_cols = [
                c for c in cmv_df.columns
                if str(c).strip().lower() not in ["nseq", "di", "digital", "digital io", "tiempo_s", "tiempo", "time"]
            ]
            if len(cmv_emg_cols) < len(selected_muscles):
                st.warning(
                    f"El archivo CMV tiene {len(cmv_emg_cols)} columnas EMG detectadas, "
                    f"pero seleccionaste {len(selected_muscles)} canales. "
                    "Puedes seguir, pero los canales sin columna real de CMV deberán corregirse manualmente o no analizarse."
                )
            cmv_mode = st.selectbox(
                "Forma de registro CMV",
                [
                    "Secuencial progresiva: Canal 1, luego Canal 2, luego Canal 3, etc.",
                    "Simultánea: todos los canales al mismo tiempo",
                    "Exploratoria: máximo RMS de todo el archivo por canal"
                ],
                index=0,
                help="Usa la primera opción si registraste la CMV por orden: primero Canal 1, luego Canal 2, etc."
            )

            cmv_window_ms = st.number_input("Ventana RMS para CMV (ms)", min_value=100, max_value=2000, value=500, step=100)

            cmv_emg_cols = [
                c for c in cmv_df.columns
                if str(c).strip().lower() not in ["nseq", "di", "digital", "digital io", "tiempo_s", "tiempo", "time"]
            ]

            st.markdown("**Asignación independiente de columnas CMV**")
            st.caption(
                "Aquí se asigna qué columna del archivo CMV corresponde a cada canal/músculo. "
                "Esto es independiente de la asignación del archivo de tarea."
            )

            cmv_channel_map = {}
            for i, muscle in enumerate(selected_muscles):
                if cmv_emg_cols:
                    default_idx = min(i, len(cmv_emg_cols) - 1)
                    cmv_channel_map[muscle] = st.selectbox(
                        f"Columna CMV para {muscle}",
                        cmv_emg_cols,
                        index=default_idx,
                        key=f"cmv_col_map_{muscle}"
                    )
                else:
                    cmv_channel_map[muscle] = None

            n_sequence_segments = st.number_input(
                "Número de tramos secuenciales en el archivo CMV",
                min_value=1,
                max_value=16,
                value=min(len(cmv_emg_cols), len(selected_muscles)) if len(cmv_emg_cols) > 0 else len(selected_muscles),
                step=1,
                help="Debe coincidir con cuántas contracciones máximas registraste en orden. Ejemplo: si registraste Canal 1 a Canal 6, coloca 6."
            )

            if cmv_mode.startswith("Secuencial"):
                cmv_by_channel = estimate_mvc_sequential(
                    cmv_df, cmv_channel_map, original_unit, effective_fs, cmv_window_ms,
                    convert_mv_to_uv, final_scale_factor, remove_dc, dc_method,
                    n_sequence_segments=n_sequence_segments
                )
            elif cmv_mode.startswith("Simultánea"):
                cmv_by_channel = estimate_mvc_simultaneous(
                    cmv_df, cmv_channel_map, original_unit, effective_fs, cmv_window_ms,
                    convert_mv_to_uv, final_scale_factor, remove_dc, dc_method
                )
            else:
                cmv_by_channel = estimate_mvc_full_file(
                    cmv_df, cmv_channel_map, original_unit, effective_fs, cmv_window_ms,
                    convert_mv_to_uv, final_scale_factor, remove_dc, dc_method
                )

            cmv_table = pd.DataFrame([
                {"Músculo/canal": k, "CMV RMS (µV)": v} for k, v in cmv_by_channel.items()
            ])
            st.dataframe(cmv_table, use_container_width=True)
            st.success("Estos valores automáticos de CMV serán usados para calcular %CMV, salvo que actives reemplazo manual.")

            st.markdown("---")
            st.subheader("Análisis interactivo del archivo de Contracción Máxima Voluntaria (CMV)")
            st.info(
                "Este módulo revisa el archivo CMV cargado. Primero muestra la ventana automática "
                "detectada para el canal elegido y luego permite cambiarla manualmente para recalcular la CMV."
            )

            cmv_analysis_muscle = st.selectbox(
                "Seleccionar músculo/canal para revisar CMV",
                selected_muscles,
                key="cmv_analysis_muscle_visible"
            )

            # Usar la asignación independiente del archivo CMV.
            cmv_col_selected = cmv_channel_map.get(cmv_analysis_muscle, None)

            if cmv_col_selected is None or cmv_col_selected not in cmv_df.columns:
                st.warning(
                    f"No se encontró columna CMV para {cmv_analysis_muscle}. "
                    "Revisa la asignación independiente de columnas CMV."
                )
            else:
                cmv_signal_uv = convert_to_uv(
                    cmv_df[cmv_col_selected],
                    original_unit,
                    convert_mv_to_uv,
                    final_scale_factor
                )

                if remove_dc:
                    cmv_signal_uv = remove_dc_offset(cmv_signal_uv, method=dc_method)

                cmv_signal_uv = np.asarray(cmv_signal_uv, dtype=float)
                cmv_time = np.arange(len(cmv_signal_uv)) / effective_fs

                cmv_rms_window_samples = max(1, int(effective_fs * cmv_window_ms / 1000))
                cmv_rms_series = moving_rms(pd.Series(cmv_signal_uv), cmv_rms_window_samples)
                cmv_rms_array = np.asarray(cmv_rms_series, dtype=float)

                if len(cmv_rms_array) > 0 and np.isfinite(cmv_rms_array).any():
                    auto_peak_idx = int(np.nanargmax(cmv_rms_array))
                else:
                    auto_peak_idx = 0

                auto_window_duration_s = st.number_input(
                    "Duración de ventana automática CMV (s)",
                    min_value=0.5,
                    max_value=10.0,
                    value=3.0,
                    step=0.5,
                    key=f"cmv_auto_window_duration_{cmv_analysis_muscle}"
                )

                auto_start_s = max(0.0, (auto_peak_idx / effective_fs) - auto_window_duration_s / 2)
                auto_end_s = min(float(np.nanmax(cmv_time)), auto_start_s + auto_window_duration_s)

                st.success(
                    f"Ventana automática detectada para {cmv_analysis_muscle}: "
                    f"{auto_start_s:.2f} s a {auto_end_s:.2f} s"
                )

                cmv_interval_mode = st.radio(
                    "Modo de selección de ventana CMV",
                    ["Usar ventana automática", "Seleccionar manualmente"],
                    horizontal=True,
                    key=f"cmv_interval_mode_visible_{cmv_analysis_muscle}"
                )

                if cmv_interval_mode == "Seleccionar manualmente":
                    col_cmv_i1, col_cmv_i2 = st.columns(2)
                    with col_cmv_i1:
                        cmv_start_s = st.number_input(
                            "Inicio ventana CMV (s)",
                            min_value=0.0,
                            max_value=float(np.nanmax(cmv_time)),
                            value=float(auto_start_s),
                            step=0.1,
                            key=f"cmv_start_visible_{cmv_analysis_muscle}"
                        )
                    with col_cmv_i2:
                        cmv_end_s = st.number_input(
                            "Fin ventana CMV (s)",
                            min_value=0.0,
                            max_value=float(np.nanmax(cmv_time)),
                            value=float(auto_end_s),
                            step=0.1,
                            key=f"cmv_end_visible_{cmv_analysis_muscle}"
                        )
                else:
                    cmv_start_s = auto_start_s
                    cmv_end_s = auto_end_s

                if cmv_end_s < cmv_start_s:
                    cmv_start_s, cmv_end_s = cmv_end_s, cmv_start_s

                cmv_mask = (cmv_time >= cmv_start_s) & (cmv_time <= cmv_end_s)
                cmv_interval_signal = cmv_signal_uv[cmv_mask]
                cmv_interval_rms = cmv_rms_array[cmv_mask]

                cmv_rms_mean = float(np.nanmean(cmv_interval_rms)) if len(cmv_interval_rms) else np.nan
                cmv_rms_peak = float(np.nanmax(cmv_interval_rms)) if len(cmv_interval_rms) else np.nan

                cmv_interval_metrics = cmv_window_metrics(
                    cmv_interval_signal,
                    cmv_interval_rms,
                    effective_fs,
                    cmv_start_s,
                    cmv_end_s
                )

                cmv_interval_metrics["Músculo/canal"] = cmv_analysis_muscle
                cmv_interval_metrics["Columna CMV"] = cmv_col_selected

                if go is not None:
                    fig_cmv = go.Figure()

                    fig_cmv.add_trace(go.Scatter(
                        x=cmv_time,
                        y=cmv_signal_uv,
                        mode="lines",
                        name="EMG CMV corregida",
                        line=dict(width=1),
                        opacity=0.45
                    ))

                    fig_cmv.add_trace(go.Scatter(
                        x=cmv_time,
                        y=cmv_rms_array,
                        mode="lines",
                        name="RMS CMV",
                        line=dict(width=2.3)
                    ))

                    fig_cmv.add_vrect(
                        x0=cmv_start_s,
                        x1=cmv_end_s,
                        fillcolor="rgba(255, 99, 71, 0.16)",
                        line_width=0,
                        layer="below"
                    )
                    fig_cmv.add_vline(x=cmv_start_s, line_dash="dot", line_color="red")
                    fig_cmv.add_vline(x=cmv_end_s, line_dash="dot", line_color="red")

                    fig_cmv.update_layout(
                        title=f"CMV interactiva - {cmv_analysis_muscle}",
                        xaxis_title="Tiempo (s)",
                        yaxis_title="Señal / RMS (µV)",
                        hovermode="x unified",
                        height=520,
                        xaxis=dict(rangeslider=dict(visible=False))
                    )

                    st.plotly_chart(fig_cmv, use_container_width=True, key=f"fig_cmv_visible_{cmv_analysis_muscle}")
                else:
                    st.warning("Instala Plotly para ver esta gráfica interactiva: pip install plotly")

                st.subheader("Resultados de la ventana CMV seleccionada")

                cmv_c1, cmv_c2, cmv_c3, cmv_c4 = st.columns(4)
                with cmv_c1:
                    render_metric_card("RMS medio CMV", cmv_rms_mean, " µV", "green")
                with cmv_c2:
                    render_metric_card("Pico RMS CMV", cmv_rms_peak, " µV", "blue")
                with cmv_c3:
                    render_metric_card("MDF", cmv_interval_metrics.get("MDF (Hz)"), " Hz", "orange")
                with cmv_c4:
                    render_metric_card("DET", cmv_interval_metrics.get("DET (%)"), " %", "red")

                cmv_results_df = pd.DataFrame([cmv_interval_metrics])
                cmv_results_df = cmv_results_df.rename(columns={
                    "mean_uv": "Media señal CMV (µV)",
                    "median_uv": "Mediana señal CMV (µV)",
                    "std_uv": "Desviación estándar CMV (µV)",
                    "min_uv": "Mínimo señal CMV (µV)",
                    "max_uv": "Máximo señal CMV (µV)",
                    "rms_uv": "RMS señal CMV (µV)",
                    "iemg_uv_s": "IEMG (µV·s)",
                    "duration_s": "Duración ventana (s)",
                    "mdf_hz": "MDF (Hz)",
                    "mnf_hz": "MNF (Hz)",
                    "det_pct": "DET (%)",
                    "recurrence_rate_pct": "Recurrencia (%)",
                    "n_contractions": "Número de contracciones"
                })

                st.dataframe(cmv_results_df, use_container_width=True)

                if st.button(
                    f"Usar esta ventana como CMV final para {cmv_analysis_muscle}",
                    key=f"use_cmv_window_{cmv_analysis_muscle}"
                ):
                    cmv_by_channel[cmv_analysis_muscle] = cmv_rms_peak
                    st.success(
                        f"CMV final actualizada para {cmv_analysis_muscle}: "
                        f"{cmv_rms_peak:.4f} µV RMS"
                    )


            if "cmv_sequential_debug" in st.session_state:
                with st.expander("Ver detalle del cálculo secuencial de CMV", expanded=True):
                    st.caption("Revisa que Canal 1 use tramo 1, Canal 2 use tramo 2, y que cada canal esté usando su columna CMV correcta.")
                    st.dataframe(st.session_state["cmv_sequential_debug"], use_container_width=True)

            if not cmv_table.empty and cmv_table["CMV RMS (µV)"].median() < 10:
                st.warning(
                    "La CMV estimada parece muy baja. Revisa si el archivo CMV está en otra unidad, "
                    "si está mal asignado el modo secuencial/simultáneo o si el canal no corresponde."
                )

        rest_by_channel = {}
        rest_auto_df = pd.DataFrame()

        # Reposo basal automático desde archivo, si fue cargado.
        if rest_file is not None:
            st.markdown("---")
            st.subheader("Reposo basal automático desde archivo")

            rest_df, rest_metadata = read_emg_uploaded_with_metadata(rest_file)

            rest_cols = list(rest_df.columns)
            rest_emg_cols = [
                c for c in rest_cols
                if str(c).strip().lower() not in ["nseq", "di", "digital", "digital io", "tiempo_s", "tiempo", "time"]
            ]

            st.caption(
                "La app calcula el reposo basal automáticamente usando el RMS del archivo de reposo. "
                "Por defecto se usa la mediana del RMS móvil de todo el archivo para reducir el efecto de picos aislados."
            )

            with st.expander("Asignación de columnas del archivo de reposo", expanded=False):
                rest_channel_map = {}
                for i, muscle in enumerate(selected_muscles):
                    if rest_emg_cols:
                        default_idx = min(i, len(rest_emg_cols) - 1)
                        rest_channel_map[muscle] = st.selectbox(
                            f"Columna reposo para {muscle}",
                            rest_emg_cols,
                            index=default_idx,
                            key=f"rest_col_map_{muscle}"
                        )
                    else:
                        rest_channel_map[muscle] = None
            rest_by_channel, rest_auto_df = estimate_rest_from_file(
                rest_df,
                rest_channel_map,
                original_unit,
                effective_fs,
                convert_mv_to_uv,
                final_scale_factor,
                remove_dc,
                dc_method,
                rms_window_ms
            )

            st.dataframe(rest_auto_df, use_container_width=True)
            st.success("Estos valores automáticos de reposo basal serán usados, salvo que actives reemplazo manual de reposo.")

            with st.expander("Análisis interactivo opcional del archivo de reposo", expanded=False):
                st.caption(
                    "Úsalo solo si quieres revisar visualmente el reposo basal o seleccionar una ventana específica."
                )

                rest_analysis_muscle = st.selectbox(
                    "Seleccionar músculo/canal para revisar reposo",
                    selected_muscles,
                    key="rest_analysis_muscle"
                )

                rest_col_selected = rest_channel_map.get(rest_analysis_muscle, None)

                if rest_col_selected is None or rest_col_selected not in rest_df.columns:
                    st.warning("No se encontró la columna de reposo para este músculo/canal.")
                else:
                    rest_signal_uv = convert_to_uv(
                        rest_df[rest_col_selected],
                        original_unit,
                        convert_mv_to_uv,
                        final_scale_factor
                    )

                    if remove_dc:
                        rest_signal_uv = remove_dc_offset(rest_signal_uv, method=dc_method)

                    rest_signal_uv = np.asarray(rest_signal_uv, dtype=float)
                    rest_time = np.arange(len(rest_signal_uv)) / effective_fs
                    rest_win = max(1, int(effective_fs * rms_window_ms / 1000))
                    rest_rms_series = moving_rms(pd.Series(rest_signal_uv), rest_win)
                    rest_rms_array = np.asarray(rest_rms_series, dtype=float)

                    rest_start_s, rest_end_s = st.slider(
                        f"Ventana de reposo para {rest_analysis_muscle} (s)",
                        min_value=float(np.nanmin(rest_time)),
                        max_value=float(np.nanmax(rest_time)),
                        value=(float(np.nanmin(rest_time)), float(np.nanmax(rest_time))),
                        step=max(float(np.nanmax(rest_time) - np.nanmin(rest_time)) / 1000, 0.001),
                        key=f"rest_interval_{rest_analysis_muscle}"
                    )

                    rest_mask = (rest_time >= rest_start_s) & (rest_time <= rest_end_s)
                    rest_selected_rms = rest_rms_array[rest_mask]
                    rest_selected_val = float(np.nanmedian(rest_selected_rms)) if len(rest_selected_rms) else np.nan

                    if go is not None:
                        fig_rest = go.Figure()
                        fig_rest.add_trace(go.Scatter(
                            x=rest_time,
                            y=rest_signal_uv,
                            mode="lines",
                            name="EMG reposo corregida",
                            line=dict(width=1),
                            opacity=0.45
                        ))
                        fig_rest.add_trace(go.Scatter(
                            x=rest_time,
                            y=rest_rms_array,
                            mode="lines",
                            name="RMS reposo",
                            line=dict(width=2.2)
                        ))
                        fig_rest.add_vrect(
                            x0=rest_start_s,
                            x1=rest_end_s,
                            fillcolor="rgba(46, 204, 113, 0.15)",
                            line_width=0,
                            layer="below"
                        )
                        fig_rest.update_layout(
                            title=f"Reposo interactivo - {rest_analysis_muscle}",
                            xaxis_title="Tiempo (s)",
                            yaxis_title="Señal / RMS (µV)",
                            hovermode="x unified",
                            height=480,
                            xaxis=dict(rangeslider=dict(visible=False))
                        )
                        st.plotly_chart(fig_rest, use_container_width=True, key=f"fig_rest_{rest_analysis_muscle}")

                    rcol1, rcol2 = st.columns(2)
                    with rcol1:
                        render_metric_card("Reposo basal automático", rest_by_channel.get(rest_analysis_muscle), " µV", "green")
                    with rcol2:
                        render_metric_card("Reposo ventana seleccionada", rest_selected_val, " µV", "blue")

                    if st.button(
                        f"Usar esta ventana como reposo basal final para {rest_analysis_muscle}",
                        key=f"use_rest_window_{rest_analysis_muscle}"
                    ):
                        rest_by_channel[rest_analysis_muscle] = rest_selected_val
                        st.success(
                            f"Reposo basal final actualizado para {rest_analysis_muscle}: "
                            f"{rest_selected_val:.4f} µV RMS"
                        )
        else:
            st.info("No se cargó archivo de reposo. El reposo basal quedará vacío salvo que lo ingreses manualmente.")

        with st.expander("Ingresar CMV y/o reposo basal manualmente", expanded=False):
            st.caption(
                "La CMV manual y el reposo manual son independientes. "
                "Puedes activar solo CMV manual, solo reposo manual o ninguno."
            )

            use_manual_cmv = st.checkbox(
                "Usar valores manuales de CMV en lugar de los automáticos",
                value=False,
                key="use_manual_cmv"
            )

            use_manual_rest = st.checkbox(
                "Usar valores manuales de reposo basal en lugar de los automáticos",
                value=False,
                key="use_manual_rest"
            )

            manual_rows = []
            for muscle in selected_muscles:
                auto_cmv = cmv_by_channel.get(muscle, np.nan)
                auto_rest = rest_by_channel.get(muscle, np.nan)

                st.markdown(f"**{muscle}**")
                st.caption(
                    f"CMV automática calculada: "
                    f"{auto_cmv:.4f} µV RMS" if pd.notna(auto_cmv) else "CMV automática calculada: no disponible"
                )
                st.caption(
                    f"Reposo basal automático: "
                    f"{auto_rest:.4f} µV RMS" if pd.notna(auto_rest) else "Reposo basal automático: no disponible"
                )

                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    manual_cmv = st.number_input(
                        f"CMV manual para {muscle} (µV RMS)",
                        min_value=0.0,
                        value=float(auto_cmv) if pd.notna(auto_cmv) and auto_cmv > 0 else 0.0,
                        step=1.0,
                        key=f"manual_cmv_{muscle}"
                    )
                with col_m2:
                    manual_rest = st.number_input(
                        f"Reposo basal manual para {muscle} (µV RMS)",
                        min_value=0.0,
                        value=float(auto_rest) if pd.notna(auto_rest) and auto_rest > 0 else 0.0,
                        step=0.5,
                        key=f"manual_rest_{muscle}"
                    )

                if use_manual_cmv and manual_cmv > 0:
                    cmv_by_channel[muscle] = manual_cmv

                if use_manual_rest and manual_rest > 0:
                    rest_by_channel[muscle] = manual_rest

                manual_rows.append({
                    "Músculo/canal": muscle,
                    "CMV automática calculada (µV RMS)": auto_cmv,
                    "Usar CMV manual": use_manual_cmv,
                    "CMV manual ingresada (µV RMS)": manual_cmv if use_manual_cmv else np.nan,
                    "CMV final usada (µV RMS)": cmv_by_channel.get(muscle, np.nan),
                    "Reposo basal automático (µV RMS)": auto_rest,
                    "Usar reposo manual": use_manual_rest,
                    "Reposo basal manual ingresado (µV RMS)": manual_rest if use_manual_rest else np.nan,
                    "Reposo basal final usado (µV RMS)": rest_by_channel.get(muscle, np.nan)
                })

            manual_df = pd.DataFrame(manual_rows)
            st.dataframe(manual_df, use_container_width=True)

        min_time = float(np.nanmin(time_values))
        max_time = float(np.nanmax(time_values))
        step = max((max_time - min_time) / 2000, 0.001)

        summary_interval = st.slider(
            "Intervalo general para resumen final (s)",
            min_value=min_time,
            max_value=max_time,
            value=(min_time, max_time),
            step=step,
            key="summary_interval"
        )

        rms_window_samples = max(1, int(effective_fs * rms_window_ms / 1000))
        all_metrics = []
        all_fatigue = []
        pctmvc_dict = {}

        for muscle in selected_muscles:
            st.markdown("---")
            st.subheader(muscle)

            col = selected_channel_map[muscle]
            signal_uv_raw = convert_to_uv(df[col], original_unit, convert_mv_to_uv, final_scale_factor)

            if looks_like_raw_adc_or_offset(signal_uv_raw) and not remove_dc:
                st.warning(
                    f"{muscle}: la señal parece tener un offset muy alto. Activa 'Eliminar offset DC' para evitar RMS gigantes."
                )

            signal_uv = process_emg_signal(
                signal_uv_raw,
                effective_fs,
                remove_dc=remove_dc,
                dc_method=dc_method,
                use_bandpass=use_bandpass,
                lowcut=lowcut,
                highcut=highcut,
                filter_order=filter_order,
                use_notch=use_notch,
                line_freq=line_freq,
                notch_q=notch_q,
                use_artifact_clean=use_artifact_clean,
                artifact_z=artifact_z,
                artifact_method=artifact_method
            )

            rms_curve = moving_rms(signal_uv, rms_window_samples)
            display_smooth_samples = max(1, int(effective_fs * display_smooth_ms / 1000)) if smoothing_enabled else 1
            rms_curve = smooth_curve(rms_curve, display_smooth_samples)

            mvc_val = cmv_by_channel.get(muscle, None)
            pct_curve = (rms_curve / mvc_val) * 100 if mvc_val and mvc_val > 0 else None
            if pct_curve is not None and smoothing_enabled:
                pct_curve = smooth_curve(pct_curve, display_smooth_samples)
            if pct_curve is not None:
                pctmvc_dict[muscle] = pct_curve

            diagnostic_warnings = diagnose_scale_and_cmv(muscle, rms_curve, mvc_val)
            for warn_msg in diagnostic_warnings:
                st.warning(warn_msg)

            interval = st.slider(
                f"Intervalo para {muscle} (s)",
                min_value=min_time,
                max_value=max_time,
                value=summary_interval,
                step=step,
                key=f"interval_{muscle}"
            )
            start_t, end_t = interval
            mask = (time_values >= start_t) & (time_values <= end_t)

            fig = make_matplotlib_plot(
                time_values, rms_curve, f"Curva RMS - {muscle}", "RMS (µV)", start_t, end_t
            )
            st.pyplot(fig)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
            st.download_button(
                f"Descargar gráfica RMS - {muscle}",
                data=buf.getvalue(),
                file_name=f"{participant_code}_{condition_name}_{muscle}_RMS.png",
                mime="image/png",
                key=f"png_rms_{muscle}"
            )
            if plt is not None:
                plt.close(fig)

            if pct_curve is not None:
                fig_pct_channel = make_pctcmv_plot(time_values, pct_curve, muscle, start_t, end_t, thresholds=pctcmv_thresholds)
                st.pyplot(fig_pct_channel)
                pct_buf = BytesIO()
                fig_pct_channel.savefig(pct_buf, format="png", dpi=300, bbox_inches="tight")
                st.download_button(
                    f"Descargar gráfica %CMV - {muscle}",
                    data=pct_buf.getvalue(),
                    file_name=f"{participant_code}_{condition_name}_{muscle}_pctCMV.png",
                    mime="image/png",
                    key=f"png_pctcmv_{muscle}"
                )
                if plt is not None:
                    plt.close(fig_pct_channel)
            else:
                st.warning(f"No se puede graficar %CMV para {muscle} porque falta CMV. Carga archivo CMV o ingresa CMV manual.")

            metrics = rms_interval_metrics(rms_curve, pct_curve, mask)
            metrics_row = {
                "Participante": participant_code,
                "Condición/tarea": condition_name,
                "Músculo/canal": muscle,
                "Inicio intervalo (s)": start_t,
                "Fin intervalo (s)": end_t,
                "CMV RMS (µV)": mvc_val if mvc_val else np.nan,
                "Reposo basal RMS (µV)": rest_by_channel.get(muscle, np.nan),
                **metrics
            }
            all_metrics.append(metrics_row)
            st.dataframe(pd.DataFrame([metrics_row]), use_container_width=True)

            fatigue_df = fatigue_window_analysis(
                signal_uv, time_values, effective_fs,
                window_s=fatigue_window_s,
                step_s=fatigue_step_s,
                emb_dim=int(rqa_emb_dim),
                delay=int(rqa_delay),
                radius_pct=float(rqa_radius_pct),
                lmin=2
            )

            if not fatigue_df.empty:
                fatigue_df.insert(0, "Músculo/canal", muscle)
                fatigue_df.insert(0, "Condición/tarea", condition_name)
                fatigue_df.insert(0, "Participante", participant_code)
                all_fatigue.append(fatigue_df)

                with st.expander(f"Fatiga MDF/RQA - {muscle}", expanded=False):
                    st.dataframe(fatigue_df, use_container_width=True)

                    fig_det = make_rqa_det_plot(fatigue_df, muscle)
                    st.pyplot(fig_det)
                    det_buffer = BytesIO()
                    fig_det.savefig(det_buffer, format="png", dpi=300, bbox_inches="tight")
                    st.download_button(
                        f"Descargar gráfica RQA %DET - {muscle}",
                        data=det_buffer.getvalue(),
                        file_name=f"{participant_code}_{condition_name}_{muscle}_RQA_DET.png",
                        mime="image/png",
                        key=f"png_det_{muscle}"
                    )
                    if plt is not None:
                        plt.close(fig_det)

                    fig_mdf = make_mdf_plot(fatigue_df, muscle)
                    st.pyplot(fig_mdf)
                    mdf_buffer = BytesIO()
                    fig_mdf.savefig(mdf_buffer, format="png", dpi=300, bbox_inches="tight")
                    st.download_button(
                        f"Descargar gráfica MDF_MDN - {muscle}",
                        data=mdf_buffer.getvalue(),
                        file_name=f"{participant_code}_{condition_name}_{muscle}_MDF_MDN.png",
                        mime="image/png",
                        key=f"png_mdf_{muscle}"
                    )
                    if plt is not None:
                        plt.close(fig_mdf)

        if pctmvc_dict:
            st.subheader("Dashboard interactivo %CMV por músculo")
            st.caption("Primero elige el canal/músculo. Luego define el intervalo con inicio/fin manual o, opcionalmente, con selección sobre la gráfica.")

            available_dashboard_muscles = list(pctmvc_dict.keys())

            col_dash_a, col_dash_b = st.columns([1, 2])
            with col_dash_a:
                dashboard_muscle = st.selectbox(
                    "Canal/músculo a visualizar",
                    available_dashboard_muscles,
                    index=0,
                    key="dashboard_muscle_pctcmv_visible"
                )
            with col_dash_b:
                st.info(f"Canal activo en el dashboard: **{dashboard_muscle}**")

            selected_pct_values = np.asarray(pctmvc_dict[dashboard_muscle], dtype=float)

            interval_method = st.radio(
                "Forma de elegir intervalo",
                [
                    "Ingresar inicio y fin manualmente",
                    "Usar slider",
                    "Intentar seleccionar en la gráfica"
                ],
                horizontal=True,
                key=f"interval_method_{dashboard_muscle}"
            )

            default_start, default_end = summary_interval

            if interval_method == "Usar slider":
                pct_start, pct_end = st.slider(
                    f"Intervalo para calcular resumen %CMV - {dashboard_muscle} (s)",
                    min_value=min_time,
                    max_value=max_time,
                    value=(float(default_start), float(default_end)),
                    step=step,
                    key=f"pct_interval_slider_{dashboard_muscle}"
                )
            else:
                col_start, col_end = st.columns(2)
                with col_start:
                    pct_start = st.number_input(
                        f"Inicio del intervalo - {dashboard_muscle} (s)",
                        min_value=float(min_time),
                        max_value=float(max_time),
                        value=float(default_start),
                        step=float(max(step, 0.01)),
                        key=f"pct_start_manual_{dashboard_muscle}"
                    )
                with col_end:
                    pct_end = st.number_input(
                        f"Fin del intervalo - {dashboard_muscle} (s)",
                        min_value=float(min_time),
                        max_value=float(max_time),
                        value=float(default_end),
                        step=float(max(step, 0.01)),
                        key=f"pct_end_manual_{dashboard_muscle}"
                    )

            if pct_end < pct_start:
                pct_start, pct_end = pct_end, pct_start

            pct_mask = (time_values >= pct_start) & (time_values <= pct_end)

            if go is not None:
                fig_pct = go.Figure()
                fig_pct.add_trace(go.Scatter(
                    x=time_values,
                    y=selected_pct_values,
                    mode="lines",
                    name=dashboard_muscle,
                    line=dict(width=2)
                ))

                fig_pct.add_vrect(
                    x0=pct_start,
                    x1=pct_end,
                    fillcolor="rgba(30, 144, 255, 0.14)",
                    line_width=0,
                    layer="below"
                )

                fig_pct.add_vline(x=pct_start, line_dash="dot", line_color="black")
                fig_pct.add_vline(x=pct_end, line_dash="dot", line_color="black")

                if pctcmv_thresholds:
                    for th in pctcmv_thresholds:
                        fig_pct.add_hline(
                            y=th,
                            line_dash="dash",
                            line_color="red",
                            annotation_text=f"{th:g}% CMV",
                            annotation_position="top left"
                        )

                fig_pct.update_layout(
                    title=f"RMS normalizado a %CMV - {dashboard_muscle}",
                    xaxis_title="Tiempo (s)",
                    yaxis_title="%CMV",
                    hovermode="x unified",
                    dragmode="select" if interval_method == "Intentar seleccionar en la gráfica" else "zoom",
                    height=500,
                    margin=dict(l=40, r=30, t=70, b=60),
                    xaxis=dict(
                        range=[min_time, max_time],
                        fixedrange=False,
                        type="linear",
                        showgrid=True,
                        zeroline=False,
                        rangeslider=dict(visible=False)
                    ),
                    yaxis=dict(
                        fixedrange=False,
                        rangemode="tozero",
                        showgrid=True,
                        zeroline=False
                    ),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    )
                )

                if interval_method == "Intentar seleccionar en la gráfica":
                    st.caption(
                        "Modo experimental: arrastra un rectángulo sobre la curva. "
                        "Si tu versión de Streamlit captura la selección, la app usará el rango X seleccionado. "
                        "Si no, usa las cajas manuales de inicio/fin."
                    )
                    try:
                        selected_event = st.plotly_chart(
                            fig_pct,
                            use_container_width=True,
                            key=f"plot_pct_select_{dashboard_muscle}",
                            on_select="rerun",
                            selection_mode=("box", "lasso")
                        )
                        points = []
                        if selected_event and "selection" in selected_event:
                            points = selected_event["selection"].get("points", [])
                        if points:
                            selected_x = [p.get("x") for p in points if p.get("x") is not None]
                            if selected_x:
                                pct_start = float(min(selected_x))
                                pct_end = float(max(selected_x))
                                pct_mask = (time_values >= pct_start) & (time_values <= pct_end)
                                st.success(f"Intervalo tomado desde la gráfica: {pct_start:.2f} s a {pct_end:.2f} s")
                    except TypeError:
                        st.plotly_chart(fig_pct, use_container_width=True, key=f"plot_pct_{dashboard_muscle}")
                        st.warning("Tu versión de Streamlit no captura selección sobre gráfica. Usa inicio/fin manual.")
                else:
                    st.plotly_chart(fig_pct, use_container_width=True, key=f"plot_pct_{dashboard_muscle}")
            else:
                st.warning("Instala Plotly para ver la gráfica interactiva: pip install plotly")

            pct_seg = pd.to_numeric(pd.Series(selected_pct_values[pct_mask]), errors="coerce").dropna()

            pct_summary_rows = []
            if not pct_seg.empty:
                pct_summary_rows.append({
                    "Participante": participant_code,
                    "Condición/tarea": condition_name,
                    "Músculo/canal": dashboard_muscle,
                    "Inicio intervalo %CMV (s)": pct_start,
                    "Fin intervalo %CMV (s)": pct_end,
                    "Promedio de activación (%CMV)": float(pct_seg.mean()),
                    "Mediana de activación (%CMV)": float(pct_seg.median()),
                    "Desviación estándar (%CMV)": float(pct_seg.std(ddof=1)),
                    "Mínimo (%CMV)": float(pct_seg.min()),
                    "Máximo (%CMV)": float(pct_seg.max()),
                    "Percentil 95 (%CMV)": float(np.percentile(pct_seg, 95)),
                    "Tiempo sobre 10% CMV (%)": float((pct_seg > 10).mean() * 100),
                    "Tiempo sobre 20% CMV (%)": float((pct_seg > 20).mean() * 100),
                    "Tiempo sobre 50% CMV (%)": float((pct_seg > 50).mean() * 100),
                })

            pct_summary_df = pd.DataFrame(pct_summary_rows)

            highlights = interval_pctcmv_highlights_single(selected_pct_values, time_values, pct_start, pct_end)
            if highlights:
                st.subheader(f"Datos destacados del intervalo seleccionado - {dashboard_muscle}")
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    render_metric_card("%CMV medio", highlights.get("mean_pct"), " %", "green")
                with c2:
                    render_metric_card("%CMV máximo", highlights.get("max_pct"), " %", "blue")
                with c3:
                    render_metric_card("Tiempo > 20% CMV", highlights.get("time_above_20_s"), " s", "orange")
                with c4:
                    render_metric_card("Tiempo > 50% CMV", highlights.get("time_above_50_s"), " s", "red")

            st.subheader(f"Tabla del intervalo %CMV - {dashboard_muscle}")
            st.dataframe(pct_summary_df, use_container_width=True)


            st.markdown("---")
            st.subheader("Señales EMG normalizadas a %CMV - todos los canales")
            st.caption(
                "Esta gráfica permite comparar todos los músculos/canales en la misma escala. "
                "Puedes activar o desactivar canales desde la leyenda. El intervalo seleccionado se mantiene sombreado."
            )

            if go is not None:
                fig_all_pct = go.Figure()

                for muscle_name, values in pctmvc_dict.items():
                    fig_all_pct.add_trace(go.Scatter(
                        x=time_values,
                        y=np.asarray(values, dtype=float),
                        mode="lines",
                        name=muscle_name,
                        line=dict(width=2 if muscle_name == dashboard_muscle else 1.6),
                        opacity=1.0 if muscle_name == dashboard_muscle else 0.75
                    ))

                # Sombreado suave del intervalo actual.
                fig_all_pct.add_vrect(
                    x0=pct_start,
                    x1=pct_end,
                    fillcolor="rgba(255, 127, 80, 0.10)",
                    line_width=0,
                    layer="below"
                )

                fig_all_pct.add_vline(x=pct_start, line_dash="dot", line_color="black")
                fig_all_pct.add_vline(x=pct_end, line_dash="dot", line_color="black")

                if pctcmv_thresholds:
                    for th in pctcmv_thresholds:
                        fig_all_pct.add_hline(
                            y=th,
                            line_dash="dash",
                            line_color="red",
                            annotation_text=f"{th:g}% CMV",
                            annotation_position="top left"
                        )

                fig_all_pct.update_layout(
                    title="Señales EMG normalizadas a %CMV",
                    xaxis_title="Tiempo (s)",
                    yaxis_title="%CMV",
                    hovermode="x unified",
                    height=600,
                    margin=dict(l=50, r=150, t=70, b=70),
                    plot_bgcolor="rgba(255, 245, 240, 0.85)",
                    paper_bgcolor="white",
                    xaxis=dict(
                        range=[min_time, max_time],
                        fixedrange=False,
                        type="linear",
                        showgrid=True,
                        zeroline=False,
                        rangeslider=dict(visible=False)
                    ),
                    yaxis=dict(
                        fixedrange=False,
                        rangemode="tozero",
                        showgrid=True,
                        zeroline=False
                    ),
                    legend=dict(
                        title="Músculo/canal",
                        orientation="v",
                        yanchor="top",
                        y=1,
                        xanchor="left",
                        x=1.02
                    )
                )

                st.plotly_chart(
                    fig_all_pct,
                    use_container_width=True,
                    key=f"plot_all_pct_{dashboard_muscle}"
                )
            else:
                st.warning("Instala Plotly para ver la gráfica interactiva: pip install plotly")

        if all_metrics:
            summary_df = pd.DataFrame(all_metrics)
            st.subheader("Resumen final")
            st.dataframe(summary_df, use_container_width=True)

            sheets = {
                "resultados_emg": summary_df,
                "umbrales_pctCMV": pd.DataFrame({"Umbral %CMV": pctcmv_thresholds}),
                "procesamiento": pd.DataFrame([{
                    "Conversión mV a µV": convert_mv_to_uv,
                    "Factor escala final": final_scale_factor,
                    "Eliminar offset DC": remove_dc,
                    "Método offset DC": dc_method,
                    "Suavizado activado": smoothing_enabled,
                    "Frecuencia de muestreo usada (Hz)": effective_fs,
                    "Ventana RMS (ms)": rms_window_ms,
                    "Suavizado visual (ms)": display_smooth_ms,
                    "Limpieza de artefactos": use_artifact_clean,
                    "Umbral z artefactos": artifact_z,
                    "Método artefactos": artifact_method,
                    "Filtro pasa-banda": use_bandpass,
                    "Pasa-alta (Hz)": lowcut,
                    "Pasa-baja (Hz)": highcut,
                    "Orden filtro": filter_order,
                    "Notch": use_notch,
                    "Frecuencia notch": line_freq,
                    "Q notch": notch_q
                }]),
                "glosario": get_glossary_df(),
            }

            if "pct_summary_df" in locals() and isinstance(pct_summary_df, pd.DataFrame) and not pct_summary_df.empty:
                sheets["resumen_pctCMV"] = pct_summary_df

            if all_fatigue:
                sheets["fatiga_mdf_rqa"] = pd.concat(all_fatigue, ignore_index=True)

            if cmv_by_channel:
                sheets["cmv"] = pd.DataFrame([{"Músculo/canal": k, "CMV RMS (µV)": v} for k, v in cmv_by_channel.items()])

            if "manual_df" in locals() and isinstance(manual_df, pd.DataFrame):
                sheets["cmv_y_reposo_manual"] = manual_df

            excel_bytes = dataframe_to_excel_bytes(sheets)
            st.download_button(
                "Descargar Excel completo",
                data=excel_bytes,
                file_name=f"{participant_code}_{condition_name}_resultados_EMG.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

            st.session_state["last_results"] = summary_df

with tabs[2]:
    st.header("Comparar participantes")
    st.caption("Carga aquí Excel descargados previamente por diferentes estudiantes/participantes.")

    comparison_files = st.file_uploader(
        "Subir Excel de resultados para comparar",
        type=["xlsx"],
        accept_multiple_files=True,
        key="comparison_files"
    )

    if comparison_files:
        frames = []
        for f in comparison_files:
            try:
                temp = pd.read_excel(f, sheet_name="resultados_emg")
                frames.append(temp)
            except Exception:
                st.warning(f"No se pudo leer {f.name}. Asegúrate de subir el Excel descargado por esta app.")

        if frames:
            comp_df = pd.concat(frames, ignore_index=True)
            st.dataframe(comp_df, use_container_width=True)

            participants = sorted(comp_df["Participante"].dropna().unique().tolist())
            muscles = sorted(comp_df["Músculo/canal"].dropna().unique().tolist())
            conditions = sorted(comp_df["Condición/tarea"].dropna().unique().tolist())

            numeric_cols = comp_df.select_dtypes(include=[np.number]).columns.tolist()
            metric_cols = [c for c in numeric_cols if c not in ["Inicio intervalo (s)", "Fin intervalo (s)", "CMV RMS (µV)"]]

            col1, col2, col3 = st.columns(3)
            with col1:
                p_sel = st.multiselect("Participantes", participants, default=participants)
            with col2:
                m_sel = st.multiselect("Músculos/canales", muscles, default=muscles)
            with col3:
                metric = st.selectbox("Métrica", metric_cols)

            cond_sel = st.multiselect("Condiciones/tareas", conditions, default=conditions)

            filtered = comp_df[
                comp_df["Participante"].isin(p_sel)
                & comp_df["Músculo/canal"].isin(m_sel)
                & comp_df["Condición/tarea"].isin(cond_sel)
            ]

            pivot = filtered.pivot_table(
                index=["Participante", "Condición/tarea"],
                columns="Músculo/canal",
                values=metric,
                aggfunc="mean"
            ).reset_index()

            st.subheader("Tabla cruzada")
            st.dataframe(pivot, use_container_width=True)

            if go is not None:
                fig_comp = go.Figure()
                for muscle in m_sel:
                    sub = filtered[filtered["Músculo/canal"] == muscle].copy()
                    sub["Etiqueta"] = sub["Participante"].astype(str) + " | " + sub["Condición/tarea"].astype(str)
                    fig_comp.add_trace(go.Bar(x=sub["Etiqueta"], y=sub[metric], name=muscle))
                fig_comp.update_layout(
                    title=f"Comparación de {metric}",
                    xaxis_title="Participante | condición",
                    yaxis_title=metric,
                    barmode="group",
                    height=560
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            st.download_button(
                "Descargar comparación en Excel",
                data=dataframe_to_excel_bytes({"comparacion": filtered, "tabla_cruzada": pivot}),
                file_name="comparacion_participantes_EMG.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

with tabs[3]:
    st.header("Glosario de métricas")
    st.dataframe(get_glossary_df(), use_container_width=True)
