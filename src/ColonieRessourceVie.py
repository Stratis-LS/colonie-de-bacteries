from dataclasses import dataclass
import os
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class Cellule:
    masse: float
    duree_vie: float        # âge auquel la cellule meurt
    age: float = 0.0        # compteur d'âge
    nb_divisions: int = 0   # nombre de fois où elle a été mère


def tirer_duree_vie(tau, k=10):
    """Loi Gamma de moyenne tau (tau = None : cellule immortelle)."""
    return np.inf if tau is None else np.random.gamma(k, tau / k)


def simuler(T=40.0, dt=0.01, lam=1.0, x0=1.0, R0=8.0, K=2.0, c=1.0,
            kmin=1.5, tau=None, eta=0.8):
    cellules = [Cellule(x0, tirer_duree_vie(tau))]
    R, masse_perdue = R0, 0.0
    temps, masses, ressources, effectifs = [0.0], [x0], [R0], [1]

    for i in range(1, int(T / dt) + 1):
        n = len(cellules)
        phi = R / (K + R)
        if c * phi * n * dt > R:            # on ne consomme pas plus que R
            phi = R / (c * n * dt)

        # 1) croissance et vieillissement
        for cel in cellules:
            cel.masse += phi * dt
            cel.age += dt
        R = max(R - c * phi * n * dt, 0.0)

        # 2) mort : une fraction eta de la cellule redevient ressource
        mortes = sum(cel.masse for cel in cellules if cel.age >= cel.duree_vie)
        cellules = [cel for cel in cellules if cel.age < cel.duree_vie]
        R += eta * c * mortes
        masse_perdue += (1 - eta) * mortes

        # 3) division, seulement si masse >= kmin
        filles = []
        proba = 1 - np.exp(-lam * phi * dt)
        for cel in cellules:
            if cel.masse >= kmin and np.random.random() < proba:
                cel.masse /= 2              # la mère garde son âge
                cel.nb_divisions += 1
                filles.append(Cellule(cel.masse, tirer_duree_vie(tau)))
        cellules += filles

        M = sum(cel.masse for cel in cellules)
        # bilan : R + c*(masse vivante + masse perdue) est constant
        assert np.isclose(R + c * (M + masse_perdue), R0 + c * x0)

        temps.append(i * dt)
        masses.append(M)
        ressources.append(R)
        effectifs.append(len(cellules))

    return temps, masses, ressources, effectifs


def tracer(resultat, titre, fichier):
    temps, masses, ressources, effectifs = resultat
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(temps, masses, label="Masse vivante M(t)")
    a.plot(temps, ressources, "--", label="Ressource R(t)")
    a.legend()
    b.step(temps, effectifs, where="post")
    b.set_ylabel("Nombre de cellules Z(t)")
    for axe in (a, b):
        axe.set_xlabel("Temps t")
        axe.grid()
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(fichier, dpi=200)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    np.random.seed(2026)
    tracer(simuler(tau=None), "Ressources limitées et seuil kmin",
           "figures/ressources.png")
    np.random.seed(2026)
    tracer(simuler(tau=4.0), "Seuil kmin, durée de vie et recyclage",
           "figures/vie_recyclage.png")
    plt.show()
