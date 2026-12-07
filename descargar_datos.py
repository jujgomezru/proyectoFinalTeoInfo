import hashlib
import time
import urllib.request
from pathlib import Path

SERVIDORES = [
    "https://physionet.org/files/mitdb/1.0.0/",
    "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/",
]
DESTINO = Path(__file__).resolve().parent / "data" / "mitdb"
EXTENSIONES = ["hea", "dat", "atr"]
INTENTOS = 3


def sha256(contenido):
    return hashlib.sha256(contenido).hexdigest()


def descargar(nombre, suma=None):
    error = None
    for intento in range(INTENTOS):
        for servidor in SERVIDORES:
            try:
                with urllib.request.urlopen(servidor + nombre, timeout=30) as r:
                    contenido = r.read()
                if suma is None or sha256(contenido) == suma:
                    return contenido
                error = "la suma SHA-256 no coincide"
            except OSError as e:
                error = e
        time.sleep(2**intento)
    raise RuntimeError(f"No se pudo descargar {nombre}: {error}")


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)

    lineas = descargar("SHA256SUMS.txt").decode().splitlines()
    sumas = {nombre: suma for suma, nombre in (l.split(maxsplit=1) for l in lineas if l)}

    lista = descargar("RECORDS", sumas["RECORDS"])
    (DESTINO / "RECORDS").write_bytes(lista)
    registros = lista.decode().split()

    nuevos = 0
    for i, registro in enumerate(registros, start=1):
        for extension in EXTENSIONES:
            nombre = f"{registro}.{extension}"
            ruta = DESTINO / nombre
            if ruta.exists() and sha256(ruta.read_bytes()) == sumas[nombre]:
                continue
            ruta.write_bytes(descargar(nombre, sumas[nombre]))
            nuevos += 1

    total = len(registros) * len(EXTENSIONES)


if __name__ == "__main__":
    main()
