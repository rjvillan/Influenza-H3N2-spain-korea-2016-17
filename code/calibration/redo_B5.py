"""Row B of the robustness table, rel = 5 % only (the 20-X-2026 run of
redo_sensitivities_wide.py was orphaned after the 3 % line)."""
import model as M
import noise as N
from final_sensitivities import vb_box, sigma_rok, fit, profile_ci

REF = {'ROK': (1.3124, 1.8905)}
LO = 1e-12
if __name__ == '__main__':
    der = lambda th, reg: M.derived(th, N.CFG[reg])['r_per_week'][0]
    pct = lambda v, ref: 100 * (v / ref - 1)
    for rel in (0.05,):
        sig = sigma_rok(rel)
        c0, th, _ = fit('ROK', sig, N.DATA['ROK'], vb_box('ROK', LO), seeds=(1, 2, 3, 4))
        phi = c0 / (53 - 5)
        _, _, ci = profile_ci('ROK', sig, N.DATA['ROK'], vb_box('ROK', LO), phi)
        r = der(th, 'ROK')
        print(f"   rel {100*rel:.0f} %: r = {r:.4f} ({pct(r, REF['ROK'][0]):+.2f} %)  Reff = {th[0]:.4f} "
              f"({pct(th[0], REF['ROK'][1]):+.2f} %)  phi = {phi:.2f}  IC95 x phi [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)
