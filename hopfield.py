"""Memoria asociativa bipolar. Ejecute con --help para ver las entradas."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

LETRAS = {
    "A": ["0011100", "0100010", "1000001", "1000001", "1111111", "1000001", "1000001"],
    "B": ["1111110", "1000001", "1000001", "1111110", "1000001", "1000001", "1111110"],
}
SALIDA = Path(__file__).parent / "resultados"


def bipolar(filas):
    """Convierte 7 filas de siete bits a un vector de -1 y +1."""
    if len(filas) != 7 or any(len(f) != 7 or set(f) - set("01") for f in filas):
        raise ValueError("Se requieren 7 filas de 7 caracteres 0 o 1.")
    return np.array([1 if bit == "1" else -1 for fila in filas for bit in fila])


def entrenar(patrones):
    """Regla de Hebb normalizada. La diagonal nula evita autoenlaces."""
    p = np.array(patrones, dtype=float)
    w = p.T @ p / p.shape[1]
    np.fill_diagonal(w, 0)
    return w


def recuperar(w, entrada, limite=100):
    """Un barrido visita cada neurona una vez en orden de lectura."""
    s = entrada.copy()
    historial = [s.copy()]
    for _ in range(limite):
        for i in range(s.size):
            # La fila usa los bits que ya se actualizaron en este barrido.
            h = w[i] @ s
            if abs(h) > 1e-12:
                s[i] = 1 if h > 0 else -1
        historial.append(s.copy())
        if np.array_equal(historial[-2], s):
            return historial
    raise RuntimeError("Se alcanzó el límite sin confirmar estabilidad.")


def energia(w, s):
    return -float(s @ w @ s) / 2


def distorsionar(p, cantidad, rng):
    s = p.copy()
    posiciones = rng.choice(s.size, cantidad, replace=False)
    s[posiciones] *= -1
    return s


def mostrar(nombre, historia, w, patrones):
    for t, s in enumerate(historia):
        print(f"Barrido {t} | E = {energia(w, s):.3f}")
        for fila in s.reshape(7, 7):
            print(" ".join("#" if b == 1 else "." for b in fila))
    iguales = [k for k, p in patrones.items() if np.array_equal(historia[-1], p)]
    print("Patrón final:", ", ".join(iguales) if iguales else "otro estado estable")
    fig, axes = plt.subplots(1, len(historia), figsize=(2.25*len(historia), 2.52), squeeze=False)
    for t, (ax, s) in enumerate(zip(axes[0], historia)):
        ax.imshow(s.reshape(7, 7), cmap=ListedColormap(["#f3f4f2","#164a50"]), vmin=-1, vmax=1)
        ax.set(title="Entrada" if t == 0 else f"Barrido {t}", xlabel=f"E = {energia(w,s):.2f}")
        ax.set_xticks(np.arange(-.5,7,1), minor=True)
        ax.set_yticks(np.arange(-.5,7,1), minor=True)
        ax.grid(which="minor",color="white",linewidth=.75)
        ax.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
    fig.tight_layout()
    fig.savefig(SALIDA/f"hopfield_{nombre}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def pruebas(w, patrones):
    """100 máscaras nuevas por letra y nivel, semilla fija para reproducir la tabla."""
    rng = np.random.default_rng(2026)
    with (SALIDA/"ruido.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["bits_invertidos","letra","intentos","recuperada","otra_letra","otro_estado"])
        for n in (0, 5, 10, 15, 20, 24):
            for k, p in patrones.items():
                cuenta = [0,0,0]
                for _ in range(100):
                    fin = recuperar(w,distorsionar(p,n,rng))[-1]
                    if np.array_equal(fin,p):
                        cuenta[0] += 1
                    elif any(np.array_equal(fin,v) for v in patrones.values()):
                        cuenta[1] += 1
                    else:
                        cuenta[2] += 1
                writer.writerow([n,k,100,*cuenta])


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--letra", choices=LETRAS, default="A")
    arg.add_argument("--ruido", type=int, default=10, help="Bits que se invierten (0 a 49)")
    arg.add_argument("--semilla", type=int, default=17)
    arg.add_argument("--entrada", help="Archivo de texto con 7 filas de 7 ceros o unos")
    arg.add_argument("--pruebas", action="store_true", help="Genera la tabla de robustez")
    a = arg.parse_args()
    if not 0 <= a.ruido <= 49:
        arg.error("--ruido debe estar entre 0 y 49")
    p = {k:bipolar(v) for k,v in LETRAS.items()}
    w = entrenar(list(p.values()))
    if a.entrada:
        entrada = bipolar(Path(a.entrada).read_text(encoding="utf-8-sig").splitlines())
    else:
        entrada = distorsionar(p[a.letra],a.ruido,np.random.default_rng(a.semilla))
    SALIDA.mkdir(exist_ok=True)
    mostrar("manual" if a.entrada else a.letra, recuperar(w,entrada), w, p)
    if a.pruebas:
        pruebas(w,p)


if __name__ == "__main__":
    main()
