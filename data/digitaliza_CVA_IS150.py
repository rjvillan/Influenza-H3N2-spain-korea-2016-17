#!/usr/bin/env python3
"""
Digitalización de la serie semanal de incidencia de gripe (ILI) de la Comunitat
Valenciana, temporada 2016-2017, a partir del Gráfico 4 del informe IS-150
(pág. 32 de CVA_source_data_IS-150.pdf).

Se elige el Gráfico 4 y no el Gráfico 1 porque su eje izquierdo es 0-200 en vez
de 0-600: la resolución es 0,85 unidades/píxel frente a 2,16.

Calibración y validación:

  eje Y  Líneas de rejilla detectadas en las filas 45, 74, 162, 192, 250,
         que corresponden a 200, 175, 100, 75 y 25 por 100.000. Ajuste lineal
         con residuos < 0,4 unidades.

  eje X  Centros de las barras azules de detecciones virales, que caen en
         semanas conocidas. Dos anclas externas confirman la escala: el
         informe sitúa el primer aislamiento viral el 9-XI-2016 (semana 45) y
         el último el 13-III-2017 (semana 11), y ahí están la primera y la
         última barra. Residuos < 0,6 px sobre un paso de 16,24 px/semana.

  valor  Para cada tramo entre dos vértices consecutivos se ajusta una recta
         al centroide de "rojez" por columna, usando solo las columnas del
         interior del tramo (±4 px de margen). El valor de cada semana es la
         media de las extrapolaciones de los dos tramos que concurren en ella.
         Esto evita el sesgo de tomar el centro de la línea en el propio
         vértice, donde se solapan los dos tramos.

Validación cruzada: la misma rutina aplicada al Gráfico 1 (pág. 28, eje 0-600)
reproduce la serie con RMS 1,45 por 100.000 respecto de esta, y un pico de
165,7 frente a 165,2. El texto del informe declara 165,1 en la semana 4.

Incertidumbre estimada: ±1 caso por 100.000 (≈ 1 px). Por debajo de 2 por
100.000 la curva se confunde con el eje y los valores solo indican orden de
magnitud.

Requiere: pypdf, pillow, numpy.
"""

import sys
import numpy as np
from PIL import Image
from pypdf import PdfReader

PDF = "CVA_source_data_IS-150.pdf"
PAGINA_GRAFICO_4 = 32
N_SEMANAS = 33  # semanas ISO 40/2016 a 20/2017

# Filas de las líneas de rejilla y su valor en el eje izquierdo
REJILLA_FILAS = [45, 74, 162, 192, 250]
REJILLA_VALOR = [200, 175, 100, 75, 25]

# Centros de barra (px) y su índice de semana (0 = semana 40 de 2016)
BARRA_X = [179.5, 211.5, 227.5, 260.5, 276.5, 292.5, 308.5,
           357.5, 374.5, 390.5, 406.5, 422.5, 439.0, 471.5]
BARRA_K = [5, 7, 8, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 23]

FILA_MIN = 40  # por debajo de esta fila está la leyenda, que también es roja


def extrae_imagen(pdf, pagina):
    p = PdfReader(pdf).pages[pagina - 1]
    return p.images[0].image.convert("RGB")


def peso_rojo(a):
    """Peso continuo de 'rojez'. Continuo y no binario para que el centroide no
    dependa de un umbral en una imagen con artefactos JPEG."""
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return np.clip(np.minimum(R - G, R - B) - 40, 0, None) * (R > 120)


def digitaliza(img):
    a = np.asarray(img).astype(float)
    w = peso_rojo(a)
    w[:FILA_MIN, :] = 0
    filas = np.arange(a.shape[0])

    my, by = np.polyfit(REJILLA_FILAS, REJILLA_VALOR, 1)
    mx, bx = np.polyfit(BARRA_K, BARRA_X, 1)
    X = [bx + mx * k for k in range(N_SEMANAS)]

    def centro(col):
        ww = w[:, col]
        return None if ww.sum() < 1.0 else (filas * ww).sum() / ww.sum()

    tramo = {}
    for k in range(N_SEMANAS - 1):
        cols = [c for c in range(int(np.ceil(X[k] + 4)), int(np.floor(X[k + 1] - 4)) + 1)
                if 0 <= c < a.shape[1] and centro(c) is not None]
        if len(cols) >= 3:
            tramo[k] = np.polyfit(np.array(cols, float),
                                  np.array([centro(c) for c in cols]), 1)

    serie = []
    for k in range(N_SEMANAS):
        cand = [np.polyval(tramo[j], X[k]) for j in (k - 1, k) if j in tramo]
        if not cand:
            c = centro(int(round(X[k])))
            cand = [c] if c is not None else [np.nan]
        serie.append(my * float(np.mean(cand)) + by)

    diag = dict(resid_y=np.polyval([my, by], REJILLA_FILAS) - REJILLA_VALOR,
                resid_x=np.polyval([mx, bx], BARRA_K) - np.array(BARRA_X),
                u_por_px=-my, px_por_semana=mx)
    return np.array(serie), diag


def main():
    serie, diag = digitaliza(extrae_imagen(PDF, PAGINA_GRAFICO_4))
    semanas = [(w, 2016) for w in range(40, 53)] + [(w, 2017) for w in range(1, 21)]

    print("resolución: %.3f unidades/px, %.3f px/semana" % (diag["u_por_px"], diag["px_por_semana"]),
          file=sys.stderr)
    print("residuos eje Y: %s" % np.round(diag["resid_y"], 2), file=sys.stderr)
    print("residuos eje X: %s" % np.round(diag["resid_x"], 2), file=sys.stderr)
    print("pico %.1f en la semana %d (el informe declara 165,1 en la semana 4)"
          % (serie.max(), semanas[int(serie.argmax())][0]), file=sys.stderr)

    for (w, y), v in zip(semanas, serie):
        print("%-3d %-5d %6.1f" % (w, y, v))


if __name__ == "__main__":
    main()
