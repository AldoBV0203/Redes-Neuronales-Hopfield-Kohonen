"""Mapa autoorganizado de cuatro prototipos para puntos del plano."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SALIDA = Path(__file__).parent / "resultados"
REJILLA = np.array([[0,0],[0,1],[1,0],[1,1]])
COLORES = ["#166378","#ab6428","#7155a0","#567240"]


def datos():
    rng = np.random.default_rng(73)
    centros = np.array([[-2,-2],[-2,2],[2,-2],[2,2]])
    x = np.vstack([rng.normal(c,.45,size=(50,2)) for c in centros])
    return x, np.repeat(np.arange(4),50)


def asignar(x,w):
    """Índice de la BMU y distancia euclidiana de cada punto a ella."""
    d = np.linalg.norm(x[:,None,:]-w[None,:,:], axis=2)
    ganadoras = d.argmin(axis=1)
    return ganadoras, d[np.arange(len(x)),ganadoras]


def entrenar(x, epocas=60):
    rng = np.random.default_rng(19)
    w = rng.uniform(-1,1,(4,2))
    inicial = w.copy()
    errores = [asignar(x,w)[1].mean()]
    for ep in range(epocas):
        # Decaimiento geométrico; los valores inicial y final se alcanzan.
        t = ep / max(1,epocas-1)
        alfa = .45 * (.03/.45)**t
        sigma = 1.2 * (.25/1.2)**t
        for i in rng.permutation(len(x)):
            bmu = np.argmin(np.sum((w-x[i])**2,axis=1))
            d2 = np.sum((REJILLA-REJILLA[bmu])**2,axis=1)
            influencia = np.exp(-d2/(2*sigma**2))
            w += alfa * influencia[:,None] * (x[i]-w)
        errores.append(asignar(x,w)[1].mean())
    return inicial, w, errores


def dibujar(x, inicial, final, errores):
    fig, axes = plt.subplots(1,2,figsize=(7.7,3.55),sharex=True,sharey=True)
    for ax,w,titulo in zip(axes,(inicial,final),("Antes del entrenamiento","Después de 60 épocas")):
        ganadoras,_ = asignar(x,w)
        colores = [COLORES[i] for i in ganadoras]
        ax.scatter(*x.T,c=colores,s=10,alpha=.65,edgecolors="none")
        for i in range(4):
            for j in range(i):
                if np.abs(REJILLA[i]-REJILLA[j]).sum()==1:
                    ax.plot(*w[[i,j]].T,color="#3a424c",lw=1.25,zorder=2)
        ax.scatter(*w.T,s=64,marker="D",c="white",edgecolors="#1a212b",zorder=3)
        for i,xy in enumerate(w):
            ax.annotate(f"N{i+1}",xy,xytext=(5,6),textcoords="offset points",fontsize=9,
                        bbox=dict(fc="white",ec="none",alpha=.85,pad=.6))
        ax.set(title=titulo,xlabel="Coordenada x",aspect="equal",xlim=(-3.6,3.6),ylim=(-3.6,3.6))
    axes[0].set_ylabel("Coordenada y")
    fig.tight_layout()
    fig.savefig(SALIDA/"som_mapa.png",dpi=220,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,2.65))
    ax.plot(errores,color="#166378",lw=2)
    ax.scatter([0,len(errores)-1],[errores[0],errores[-1]],color="#ab6428",zorder=3)
    ax.set(xlabel="Época",ylabel="Distancia media a la BMU",xlim=(-1,61))
    ax.grid(axis="y",alpha=.25)
    fig.tight_layout()
    fig.savefig(SALIDA/"som_error.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main():
    SALIDA.mkdir(exist_ok=True)
    x, grupos = datos()
    inicial, final, errores = entrenar(x)
    ganadoras,_ = asignar(x,final)
    with (SALIDA/"som_centros.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["nodo","x","y","ocupacion","origen_1","origen_2","origen_3","origen_4"])
        for i,w in enumerate(final):
            mascara = ganadoras==i
            writer.writerow([i+1,*w,int(mascara.sum()),*np.bincount(grupos[mascara],minlength=4)])
    np.savetxt(SALIDA/"som_error.csv",np.column_stack([np.arange(len(errores)), errores]),
               delimiter=",",header="epoca,error_cuantizacion",comments="",fmt=["%d","%.8f"])
    print(f"Error medio inicial: {errores[0]:.4f} | final: {errores[-1]:.4f}")
    print("Puntos por nodo:",np.bincount(ganadoras,minlength=4))
    dibujar(x,inicial,final,errores)


if __name__ == "__main__":
    main()
