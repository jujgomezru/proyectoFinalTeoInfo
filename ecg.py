"""Funciones del proyecto. Cada una se explica en notebooks/latidos_fc_filtros.ipynb.

Convenciones:
- Las posiciones de los latidos van en muestras, y la frecuencia cardiaca (FC), en lpm.
- Una señal puede tener un canal (vector) o varios (uno por columna).
- Todos los filtros son causales: recorren la señal una sola vez, hacia adelante.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb
from matplotlib.ticker import MultipleLocator
from scipy import signal

DATOS = Path(__file__).resolve().parent / "data" / "mitdb"
FS = 360           # frecuencia de muestreo (Hz)
VENTANA = 10 * FS  # ventana de análisis: 10 s


def _canales(x):
    """Lista de canales de una señal de una o varias columnas."""
    return [x] if x.ndim == 1 else list(x.T)


# ------------------------------------------------------ Datos y referencia

SIMBOLOS_LATIDO = list("NLRBAaJSVrFejnE/fQ?")


def lista_registros():
    return (DATOS / "RECORDS").read_text().split()


def cargar(nombre):
    """Devuelve (señal en mV con dos columnas, nombres de los canales).

    El canal principal va primero: MLII o, si no existe, el primero del archivo.
    """
    registro = wfdb.read_record(DATOS / nombre, layout="uniform")
    x = registro.signals.values
    canales = [c.logical.name for c in registro.metadata.channels]
    if canales[1] == "MLII":
        x, canales = x[:, ::-1], canales[::-1]
    return x, canales


def cargar_anotaciones(nombre):
    """Devuelve (posiciones de los latidos, todas las anotaciones)."""
    anot = wfdb.read_annotations(DATOS / nombre, annotator="atr")
    return anot.sample[np.isin(anot.symbol, SIMBOLOS_LATIDO)], anot


# --------------------------------------------------------- Papel de ECG

def dibujar_ecg(eje, x, inicio=0, cuadro=(0.2, 0.5), color="#1a1a1a", **linea):
    """Traza un canal (mV) sobre papel de ECG. Se puede repetir para superponer señales.

    cuadro: segundos y milivoltios de cada cuadro grande, que se divide en 5 x 5.
    """
    dt, dv = cuadro
    t = inicio + np.arange(len(x)) / FS
    eje.plot(t, x, color=color, **{"linewidth": 1.1, **linea})
    abajo, arriba = eje.dataLim.y0, eje.dataLim.y1
    eje.set(xlim=(inicio, inicio + len(x) / FS), ylabel="Amplitud (mV)",
            ylim=(np.floor(abajo / dv) * dv, np.ceil(arriba / dv) * dv))
    eje.xaxis.set_major_locator(MultipleLocator(dt))
    eje.xaxis.set_minor_locator(MultipleLocator(dt / 5))
    eje.yaxis.set_major_locator(MultipleLocator(dv))
    eje.yaxis.set_minor_locator(MultipleLocator(dv / 5))
    if dt == 0.2:  # papel normal: solo se rotulan los segundos enteros
        eje.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}" if abs(v - round(v)) < 1e-6 else "")
    eje.grid(which="major", color="#eeb4b4", linewidth=0.8)
    eje.grid(which="minor", color="#f8e0e0", linewidth=0.4)
    eje.tick_params(which="both", length=0)


def graficar_ecg(tiras, titulos, inicio=0, ancho=13):
    """Una tira de papel de ECG por elemento, con cuadros cuadrados. Devuelve (fig, ejes).

    Cada tira es una lista de trazos: (señal de un canal, opciones de la línea).
    """
    duracion = len(tiras[0][0][0]) / FS
    limites = []
    for trazos in tiras:
        abajo = min(x.min() for x, _ in trazos)
        arriba = max(x.max() for x, _ in trazos)
        # Espacio arriba para las marcas de los latidos
        limites.append((np.floor(abajo / 0.5) * 0.5, np.ceil((arriba + 0.35) / 0.5) * 0.5))
    altos = [(b - a) * 0.4 * ancho / duracion for a, b in limites]
    fig, ejes = plt.subplots(len(tiras), 1, figsize=(ancho + 0.8, sum(altos) + 0.4 * len(tiras) + 0.8),
                             sharex=True, squeeze=False, height_ratios=altos)
    ejes = ejes[:, 0]
    for eje, trazos, titulo, limite in zip(ejes, tiras, titulos, limites):
        for x, linea in trazos:
            dibujar_ecg(eje, x, inicio, **linea)
        eje.set_ylim(limite)
        eje.set_aspect(0.4)  # 0.2 s mide lo mismo que 0.5 mV
        eje.set_title(titulo)
    ejes[-1].set_xlabel("Tiempo (s)")
    return fig, ejes


def ver_ecg(nombre, inicio=0, duracion=10, titulo=None):
    """Muestra un tramo (en segundos) de los dos canales, con el símbolo de cada latido."""
    x, canales = cargar(nombre)
    _, anot = cargar_anotaciones(nombre)
    a, b = int(inicio * FS), int((inicio + duracion) * FS)
    _, ejes = graficar_ecg([[(x[a:b, c], {})] for c in range(2)],
                           [f"{titulo or 'Registro ' + nombre}, {c}" for c in canales], inicio)
    for eje in ejes:
        for n, simbolo in zip(anot.sample, anot.symbol):
            if a <= n < b:
                eje.text(n / FS, eje.get_ylim()[1] - 0.06, simbolo, ha="center", va="top", clip_on=True)
    plt.show()


# ------------------------------------------------------------- Espectro

def nivel_interferencia(x, f0):
    """Pico de la PSD en f0 ± 0.5 Hz sobre la mediana de sus vecinos, en dB."""
    f, p = signal.welch(x, FS, nperseg=10 * FS)
    d = np.abs(f - f0)
    return 10 * np.log10(p[d <= 0.5].max() / np.median(p[(d > 1.5) & (d < 5)]))


def clasificar_interferencia(x, minimo=3):
    """Devuelve (clase, f0 del notch) según el canal principal.

    Si ni 30 ni 60 Hz sobresalen al menos `minimo` dB, el notch se deja en 60 Hz.
    """
    principal = _canales(x)[0]
    n30, n60 = nivel_interferencia(principal, 30), nivel_interferencia(principal, 60)
    if max(n30, n60) < minimo:
        return "Sin interferencia", 60
    return ("30 Hz", 30) if n30 > n60 else ("60 Hz", 60)


def potencia_banda(x, f_min=0, f_max=FS / 2):
    """Integral de la PSD de un canal entre f_min y f_max, en mV². No incluye la media."""
    f, p = signal.welch(x - x.mean(), FS, nperseg=60 * FS, detrend=False)
    banda = (f >= f_min) & (f <= f_max)
    return np.trapezoid(p[banda], f[banda])


def atenuacion(x, y, f_min, f_max):
    """Potencia de x sobre potencia de y en una banda, en dB."""
    return 10 * np.log10(potencia_banda(x, f_min, f_max) / potencia_banda(y, f_min, f_max))


# -------------------------------------------------------------- Filtros

def filtrar(sos, x):
    """Aplica un filtro causal. El estado inicial evita el salto del comienzo."""
    salida = []
    for c in _canales(x):
        y, _ = signal.sosfilt(sos, c, zi=signal.sosfilt_zi(sos) * c[0])
        salida.append(y)
    return salida[0] if x.ndim == 1 else np.column_stack(salida)


def diseno_pasa_altas(fc=0.5, orden=2):
    """Butterworth."""
    return signal.butter(orden, fc, btype="highpass", fs=FS, output="sos")


def diseno_notch(f0, q=30):
    """Notch de orden 2, con ancho de banda f0 / q."""
    return signal.tf2sos(*signal.iirnotch(f0, q, fs=FS))


def configuraciones(x, f0):
    """C0: sin filtros. C1: pasa altas. C2: notch. C3: pasa altas y notch."""
    x_pa = filtrar(diseno_pasa_altas(), x)
    return {"C0": x, "C1": x_pa,
            "C2": filtrar(diseno_notch(f0), x), "C3": filtrar(diseno_notch(f0), x_pa)}


# ------------------------------------------------------ Método 1: umbral

def altura_relativa(x):
    """Distancia a la mediana de la ventana, entre 0 y 1. Promedia los canales.

    No depende del signo: en algunos canales el QRS apunta hacia abajo.
    """
    alturas = [np.abs(c - np.median(c)) for c in _canales(x)]
    y = np.mean([a / max(a.max(), 1e-9) for a in alturas], axis=0)
    return y / max(y.max(), 1e-9)


def detectar_umbral(x, ventana=VENTANA, fraccion=0.5, refractario=0.25):
    """Máximos que superan una fracción de la altura máxima de cada ventana."""
    y = np.concatenate([altura_relativa(x[i:i + ventana])
                        for i in range(0, len(x), ventana)])
    return signal.find_peaks(y, height=fraccion, distance=max(1, int(refractario * FS)))[0]


# --------------------------------------------- Método 2: autocorrelación

FC_MIN, FC_MAX = 40, 200  # rango de búsqueda (lpm)


def autocorrelacion(x):
    """rho[k] para k >= 0. Promedia los canales."""
    rhos = []
    for c in _canales(x):
        c = c - c.mean()
        r = signal.correlate(c, c, method="fft")[len(c) - 1:]
        rhos.append(r / r[0] if r[0] > 0 else r)
    return np.mean(rhos, axis=0)


def fc_por_autocorrelacion(x, fraccion=0.9):
    """FC del primer pico de rho que alcanza una fracción del pico más alto del rango.

    Solo cuentan los máximos locales, no los bordes del rango; NaN si no hay ninguno.
    """
    k_min, k_max = int(60 * FS / FC_MAX), int(60 * FS / FC_MIN)
    rho = autocorrelacion(x)
    picos = signal.find_peaks(rho[k_min - 1:k_max + 2])[0] + k_min - 1
    if len(picos) == 0:
        return np.nan
    maximo = rho[picos].max()
    suficientes = picos[rho[picos] >= min(fraccion * maximo, maximo)]
    return 60 * FS / suficientes[0]


# ------------------------------------------------ Método 3: Pan-Tompkins

PASA_BANDA = signal.butter(2, [5, 15], btype="bandpass", fs=FS, output="sos")
INTEGRACION = int(0.15 * FS)


def realzar_qrs(x, pasa_banda=True):
    """Pasa banda, derivada, cuadrado y promedio móvil. Promedia los canales."""
    salida = []
    for c in _canales(x):
        y = filtrar(PASA_BANDA, c) if pasa_banda else c
        y = np.diff(y, prepend=y[0]) ** 2
        y = signal.lfilter(np.ones(INTEGRACION) / INTEGRACION, 1, y)
        salida.append(y / y.std())
    return np.mean(salida, axis=0)


def retraso_qrs(pasa_banda=True):
    """Retraso de realzar_qrs, en muestras: promedio móvil y pasa banda (en 10 Hz)."""
    retraso = (INTEGRACION - 1) / 2
    if pasa_banda:
        f = np.array([9.9, 10.1])
        _, h = signal.freqz_sos(PASA_BANDA, worN=f, fs=FS)
        retraso -= np.diff(np.unwrap(np.angle(h)))[0] / np.diff(2 * np.pi * f / FS)[0]
    return int(round(retraso))


def detectar_pan_tompkins(x, pasa_banda=True):
    """Pan y Tompkins (1985), simplificado: umbral que se adapta con cada pico."""
    y = realzar_qrs(x, pasa_banda)
    picos = signal.find_peaks(y, distance=int(0.2 * FS))[0]
    nivel_qrs, nivel_ruido = y[:2 * FS].max() / 3, y[:2 * FS].mean() / 2
    latidos, descartados = [], []  # descartados: picos rechazados tras el último latido
    for p in picos:
        umbral = nivel_ruido + 0.25 * (nivel_qrs - nivel_ruido)

        # Búsqueda hacia atrás: demasiado tiempo sin latidos
        if len(latidos) > 2 and descartados:
            rr = np.mean(np.diff(latidos[-9:]))
            mejor = max(descartados, key=lambda k: y[k])
            if p - latidos[-1] > 1.66 * rr and y[mejor] > umbral / 2:
                latidos.append(mejor)
                descartados = []
                nivel_qrs = 0.25 * y[mejor] + 0.75 * nivel_qrs
                umbral = nivel_ruido + 0.25 * (nivel_qrs - nivel_ruido)

        if y[p] > umbral and (not latidos or p - latidos[-1] > 0.2 * FS):
            latidos.append(p)
            descartados = []
            nivel_qrs = 0.125 * y[p] + 0.875 * nivel_qrs
        else:
            descartados.append(p)
            nivel_ruido = 0.125 * y[p] + 0.875 * nivel_ruido
    latidos = np.array(latidos, dtype=int) - retraso_qrs(pasa_banda)
    return latidos[latidos >= 0]


# ------------------------------------------------- Frecuencia cardiaca

def fc_por_rr(latidos):
    """60 / RR medio; NaN si hay menos de dos latidos."""
    return 60 * FS / np.diff(latidos).mean() if len(latidos) > 1 else np.nan


def inicios(n, ventana=VENTANA):
    """Comienzo de cada ventana completa en una señal de n muestras."""
    return np.arange(0, n - ventana + 1, ventana)


def fc_por_ventanas(latidos, n, ventana=VENTANA):
    """FC por RR en cada ventana."""
    return np.array([fc_por_rr(latidos[(latidos >= i) & (latidos < i + ventana)])
                     for i in inicios(n, ventana)])


METODOS = ["Umbral", "Autocorrelación", "Pan-Tompkins"]


def aplicar_metodos(x, ventana=VENTANA):
    """Aplica los tres métodos a un registro.

    Devuelve (latidos por método, FC por ventana y método). La autocorrelación no
    aparece en el primero, porque no detecta latidos.
    """
    latidos = {"Umbral": detectar_umbral(x, ventana),
               "Pan-Tompkins": detectar_pan_tompkins(x)}
    fc = {m: fc_por_ventanas(d, len(x), ventana) for m, d in latidos.items()}
    fc["Autocorrelación"] = np.array([fc_por_autocorrelacion(x[i:i + ventana])
                                      for i in inicios(len(x), ventana)])
    return latidos, {m: fc[m] for m in METODOS}


# ----------------------------------------------------------- Evaluación

def emparejar(detectados, anotados, tolerancia=0.15):
    """Empareja uno a uno a ±150 ms.

    Devuelve dos vectores lógicos: qué detecciones son correctas y qué latidos
    anotados se encontraron.
    """
    correctas = np.zeros(len(detectados), dtype=bool)
    encontrados = np.zeros(len(anotados), dtype=bool)
    i = j = 0
    while i < len(detectados) and j < len(anotados):
        d = detectados[i] - anotados[j]
        if abs(d) <= tolerancia * FS:
            correctas[i] = encontrados[j] = True
            i, j = i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return correctas, encontrados


def muestras_validas(anot, n):
    """Falso en el flutter ventricular ([ a ]), donde no hay latidos anotados."""
    valida = np.ones(n, dtype=bool)
    comienzos = anot.sample[np.array(anot.symbol) == "["]
    finales = anot.sample[np.array(anot.symbol) == "]"]
    for a in comienzos:
        despues = finales[finales > a]
        valida[a:despues[0] + 1 if len(despues) else n] = False
    return valida


RITMOS = {"N": "Sinusal", "P": "Marcapasos", "AFIB": "Fibrilación auricular",
          "AFL": "Aleteo auricular", "B": "Bigeminismo ventricular", "T": "Trigeminismo ventricular",
          "SBR": "Bradicardia sinusal", "PREX": "Preexcitación", "BII": "Bloqueo AV de 2.º grado",
          "NOD": "Ritmo nodal", "VT": "Taquicardia ventricular", "SVTA": "Taquicardia supraventricular",
          "IVR": "Ritmo idioventricular", "AB": "Bigeminismo auricular", "VFL": "Flutter ventricular"}


def ritmo_por_ventana(anot, n):
    """Ritmo que anotaron los cardiólogos en cada ventana de 10 s."""
    simbolos = np.array(anot.symbol)
    cambios = [(m, nota.strip("\0")[1:]) for m, s, nota in zip(anot.sample, simbolos, anot.aux_note)
               if s == "+" and nota.startswith("(")]
    comienzos = np.array([m for m, _ in cambios])
    comienzos[0] = 0  # el primer ritmo se anota unas muestras después del inicio
    ectopicos = anot.sample[np.isin(simbolos, list("AaJSVFejnErQ?"))]
    ritmos = []
    for i in inicios(n):
        primero, ultimo = np.searchsorted(comienzos, [i, i + VENTANA - 1], side="right") - 1
        ritmo = RITMOS[cambios[primero][1]]
        if any(cambios[k][1] != cambios[primero][1] for k in range(primero, ultimo + 1)):
            ritmo = "Cambio de ritmo"
        elif ritmo == "Sinusal" and np.any((ectopicos >= i) & (ectopicos < i + VENTANA)):
            ritmo = "Sinusal con ectópicos"
        ritmos.append(ritmo)
    return np.array(ritmos)
