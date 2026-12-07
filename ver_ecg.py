import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb
from matplotlib.ticker import MultipleLocator

DATOS = Path(__file__).resolve().parent / "data" / "mitdb"


def graficar(nombre, inicio=0.0, duracion=10.0):
    registro = wfdb.read_record(DATOS / nombre, layout="uniform")
    fs = registro.metadata.fs
    n0, n1 = int(inicio * fs), int((inicio + duracion) * fs)
    x = registro.signals.values[n0:n1]
    if n0 < 0 or len(x) == 0:
        raise ValueError("El tramo pedido está fuera del registro")
    t = np.arange(n0, n0 + len(x)) / fs

    anot = wfdb.read_annotations(DATOS / nombre, annotator="atr")
    marcas = [(n / fs, s) for n, s in zip(anot.sample, anot.symbol) if n0 <= n < n1]

    canales = [c.logical.name for c in registro.metadata.channels]
    # Límites comunes en múltiplos de 0.5 mV, con espacio arriba para los símbolos.
    abajo = np.floor(x.min() / 0.5) * 0.5
    arriba = np.ceil((x.max() + 0.3) / 0.5) * 0.5

    # Tamaño de la figura según la escala: 0.2 s mide lo mismo que 0.5 mV.
    ancho = min(13.0, 4.5 * duracion / (0.4 * (arriba - abajo)))
    alto = ancho * 0.4 * (arriba - abajo) / duracion
    fig, ejes = plt.subplots(len(canales), 1, sharex=True, layout="constrained",
                             figsize=(ancho + 1, len(canales) * (alto + 0.4) + 0.8))
    for i, (eje, canal) in enumerate(zip(ejes, canales)):
        eje.set(xlim=(inicio, inicio + duracion), ylim=(abajo, arriba),
                ylabel="Amplitud (mV)")
        eje.set_title(f"Canal {canal}", loc="left", fontsize=11)
        eje.set_aspect(0.4)  # cuadros cuadrados

        eje.xaxis.set_major_locator(MultipleLocator(0.2))
        eje.yaxis.set_major_locator(MultipleLocator(0.5))
        eje.xaxis.set_major_formatter(
            lambda v, _: f"{v:.0f}" if abs(v - round(v)) < 1e-6 else "")
        if duracion <= 15:  # en tramos largos los cuadros pequeños no se distinguen
            eje.xaxis.set_minor_locator(MultipleLocator(0.04))
            eje.yaxis.set_minor_locator(MultipleLocator(0.1))
        eje.grid(which="major", color="#eeb4b4", linewidth=0.8)
        eje.grid(which="minor", color="#f8e0e0", linewidth=0.4)
        eje.tick_params(which="both", length=0)
        eje.spines[:].set_color("#eeb4b4")
        eje.set_axisbelow(True)

        eje.plot(t, x[:, i], color="#1a1a1a", linewidth=1.1)
        for tiempo, simbolo in marcas:
            eje.text(tiempo, arriba - 0.06, simbolo, ha="center", va="top",
                     fontsize=10, color="#1a1a1a", clip_on=True)

    ejes[-1].set_xlabel("Tiempo (s)")
    fig.suptitle(f"Registro {nombre}", fontsize=13)
    return fig


def main():
    p = argparse.ArgumentParser(description="Visor de registros MIT-BIH")
    p.add_argument("registro", help="por ejemplo, 103")
    p.add_argument("--inicio", type=float, default=0.0, help="segundos")
    p.add_argument("--duracion", type=float, default=10.0, help="segundos")
    p.add_argument("--guardar", type=Path, help="guardar en un archivo en vez de mostrar")
    a = p.parse_args()

    fig = graficar(a.registro, a.inicio, a.duracion)
    if a.guardar:
        a.guardar.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.guardar, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
