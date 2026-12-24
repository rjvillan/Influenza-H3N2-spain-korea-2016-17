"""Common-biology LR test with the wide seed box."""
import numpy as np
from multiprocessing import Pool
from redo_korea import _lr

if __name__ == '__main__':
    jobs = [(t, None, s) for t in ('ESP', 'ROK', 'JOINT') for s in range(21, 29)]
    with Pool(24) as pool:
        out = pool.map(_lr, jobs)
    best = {}
    for tag, c, rep in out:
        if tag not in best or c < best[tag][0]:
            best[tag] = (c, rep)
    for tag in ('ESP', 'ROK', 'JOINT'):
        c, rep = best[tag]
        print(f"{tag:5}: chi2 = {c:7.1f}  eps = {rep['eps']:.3f}  gam = {rep['gam']:.3f}  T_g = {rep['Tg_days']:.2f} d"
              + "".join(f"  Reff_{r} = {rep[f'Reff_{r}']:.3f}" for r in ('ESP', 'ROK') if f'Reff_{r}' in rep), flush=True)
    lr = best['JOINT'][0] - best['ESP'][0] - best['ROK'][0]
    phi_p = (best['ESP'][0] + best['ROK'][0]) / (33 + 53 - 2 * 7)
    print(f"LR = {lr:.1f}  frente a 5,99 nominal y {5.99*phi_p:.1f} inflado (phi conjunto {phi_p:.2f})")
    print(f"-> biologia comun {'RECHAZADA' if lr > 5.99*phi_p else 'NO rechazada'} con el umbral inflado")
