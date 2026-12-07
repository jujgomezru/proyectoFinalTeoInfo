"""Funciones comunes para analizar los registros MIT-BIH.

Las ideas se explican paso a paso en notebooks/latidos_fc_filtros.ipynb.
Las posiciones de los latidos van siempre en muestras.
"""

from pathlib import Path

import numpy as np
import wfdb
from scipy import signal
from scipy.ndimage import uniform_filter1d

DATOS = Path(__file__).resolve().parent / "data" / "mitdb"
FS = 360
VENTANA = 10 * FS  # ventanas de 10 s
SIMBOLOS_LATIDO = list("NLRBAaJSVrFejnE/fQ?")


# ---------------------------------------------------------------- Datos

def lista_registros():
    return (DATOS / "RECORDS").read_text().split()


def cargar(nombre):
    """Devuelve (señales en mV, nombres de canal), con el canal principal primero.

    El principal es MLII; si el registro no lo tiene, es el primero del archivo.
    """
    registro = wfdb.read_record(DATOS / nombre, layout="uniform")
    x = registro.signals.values
    canales = [c.logical.name for c in registro.metadata.channels]
    if canales[1] == "MLII":
        x, canales = x[:, ::-1], canales[::-1]
    return x, canales


def cargar_anotaciones(nombre):
    """Devuelve (latidos, todas las anotaciones)."""
    anot = wfdb.read_annotations(DATOS / nombre, annotator="atr")
    return anot.sample[np.isin(anot.symbol, SIMBOLOS_LATIDO)], anot


def muestras_validas(anot, n):
    """Falso en los tramos de flutter ventricular ([ a ]), que no tienen latidos anotados."""
    valida = np.ones(n, dtype=bool)
    inicio = None
    for muestra, simbolo in zip(anot.sample, anot.symbol):
        if simbolo == "[":
            inicio = muestra
        elif simbolo == "]" and inicio is not None:
            valida[inicio:muestra + 1] = False
            inicio = None
    if inicio is not None:
        valida[inicio:] = False
    return valida


# -------------------------------------------------- Espectro y filtros

def nivel_interferencia(x, f0):
    """Pico de la PSD en f0 ± 0.5 Hz sobre la mediana de sus vecinos, en dB."""
    f, p = signal.welch(x, FS, nperseg=VENTANA)
    d = np.abs(f - f0)
    return 10 * np.log10(p[d <= 0.5].max() / np.median(p[(d > 1.5) & (d < 5)]))


def pasa_altas(x, fc=0.5):
    """Butterworth de orden 2, de fase cero."""
    sos = signal.butter(2, fc, btype="highpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def notch(x, f0, q=30):
    """Notch de segundo orden, de fase cero."""
    b, a = signal.iirnotch(f0, q, fs=FS)
    return signal.filtfilt(b, a, x, axis=0)


def configuraciones(x, f0):
    """C0: sin filtros; C1: pasa altas; C2: notch; C3: ambos."""
    x_pa = pasa_altas(x)
    return {"C0": x, "C1": x_pa, "C2": notch(x, f0), "C3": notch(x_pa, f0)}


# ------------------------------------------------- Detección de latidos

def detectar_umbral_fijo(x, fraccion=0.5, refractario=0.25):
    """Máximos por encima de un umbral a media altura, calculado en cada ventana."""
    u = np.empty(len(x))
    for i in range(0, len(x), VENTANA):
        v = x[i:i + VENTANA]
        u[i:i + VENTANA] = v.mean() + fraccion * (v.max() - v.mean())
    return signal.find_peaks(x, height=u, distance=int(refractario * FS))[0]


def realzar_qrs(x):
    """Pasa banda de 5-15 Hz, derivada, cuadrado e integración en 150 ms."""
    sos = signal.butter(2, [5, 15], btype="bandpass", fs=FS, output="sos")
    derivada = np.gradient(signal.sosfiltfilt(sos, x)) * FS
    return uniform_filter1d(derivada ** 2, int(0.15 * FS))


def detectar_adaptativo(x):
    """Detector basado en Pan y Tompkins (1985), simplificado.

    x puede tener un canal o varios en columnas; en ese caso se promedian sus
    señales realzadas, normalizadas por su desviación estándar.
    """
    canales = [realzar_qrs(c) for c in np.atleast_2d(x.T)]
    y = np.mean([c / c.std() for c in canales], axis=0)
    picos = signal.find_peaks(y, distance=int(0.2 * FS))[0]

    # Niveles iniciales de QRS y de ruido, con los primeros 2 s
    nivel_qrs, nivel_ruido = y[:2 * FS].max() / 3, y[:2 * FS].mean() / 2
    latidos, pendientes = [], []  # pendientes: picos descartados tras el último latido
    for p in picos:
        umbral = nivel_ruido + 0.25 * (nivel_qrs - nivel_ruido)

        # Si pasó demasiado tiempo sin latidos, se busca atrás con medio umbral
        if len(latidos) > 2 and pendientes:
            rr = np.mean(np.diff(latidos[-9:]))
            if p - latidos[-1] > 1.66 * rr:
                mejor = max(pendientes, key=lambda k: y[k])
                if y[mejor] > umbral / 2:
                    latidos.append(mejor)
                    nivel_qrs = 0.25 * y[mejor] + 0.75 * nivel_qrs
                    pendientes = []
                    umbral = nivel_ruido + 0.25 * (nivel_qrs - nivel_ruido)

        if y[p] > umbral and (not latidos or p - latidos[-1] > 0.2 * FS):
            latidos.append(p)
            nivel_qrs = 0.125 * y[p] + 0.875 * nivel_qrs
            pendientes = []
        else:
            nivel_ruido = 0.125 * y[p] + 0.875 * nivel_ruido
            pendientes.append(p)
    return np.array(latidos, dtype=int)


def comparar_latidos(detectados, anotados, tolerancia=0.15):
    """Empareja uno a uno a ±150 ms y devuelve (VP, FP, FN)."""
    tol = tolerancia * FS
    i = j = vp = 0
    while i < len(detectados) and j < len(anotados):
        d = detectados[i] - anotados[j]
        if abs(d) <= tol:
            vp, i, j = vp + 1, i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return vp, len(detectados) - vp, len(anotados) - vp


# --------------------------------------------------- Frecuencia cardiaca

def fc_por_rr(latidos):
    """60 / RR medio, en lpm; NaN si hay menos de dos latidos."""
    return 60 * FS / np.diff(latidos).mean() if len(latidos) > 1 else np.nan


def autocorrelacion(x):
    """rho[k] para k >= 0. Con varios canales en columnas, promedia sus rho."""
    rhos = []
    for c in np.atleast_2d(x.T):
        c = c - c.mean()
        r = signal.correlate(c, c, method="fft")[len(c) - 1:]
        rhos.append(r / r[0] if r[0] > 0 else r)
    return np.mean(rhos, axis=0)


def fc_por_autocorrelacion(x, fc_min=40, fc_max=200, fraccion=0.9):
    """FC según el primer pico de rho que alcance `fraccion` del máximo.

    Con fraccion=1 se usa el máximo, que a veces cae en el doble del período.
    """
    k_min, k_max = int(60 * FS / fc_max), int(60 * FS / fc_min)
    rho = autocorrelacion(x)[k_min:k_max + 1]
    k = np.argmax(rho)
    if fraccion < 1:
        picos = signal.find_peaks(rho, height=fraccion * rho[k])[0]
        if len(picos):
            k = min(k, picos[0])
    return 60 * FS / (k_min + k)


def fc_por_ventanas(latidos, n):
    """FC por RR en cada ventana de 10 s de un registro de n muestras."""
    return np.array([fc_por_rr(latidos[(latidos >= i) & (latidos < i + VENTANA)])
                     for i in range(0, n - VENTANA + 1, VENTANA)])


def fc_autocorrelacion_por_ventanas(x, fraccion=0.9):
    """FC por autocorrelación en cada ventana de 10 s."""
    return np.array([fc_por_autocorrelacion(x[i:i + VENTANA], fraccion=fraccion)
                     for i in range(0, len(x) - VENTANA + 1, VENTANA)])
