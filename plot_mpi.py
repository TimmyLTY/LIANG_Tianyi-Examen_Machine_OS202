"""
plot_mpi.py — Visualisation des résultats MPI (étapes 3 et 4)
==============================================================
Génère des graphiques PNG dans le répertoire results/ :
  - mpi_step3_comparison.png : comparaison étape 2 vs étape 3 (temps calcul + comm)
  - mpi_step4_heatmap.png    : heatmap temps total en fonction de (nprocs, threads)
  - mpi_step4_breakdown.png  : barres empilées calc vs comm pour étape 4

Usage :
    python3 plot_mpi.py

Les fichiers résultats doivent être dans results/
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import Patch

RESULTS_DIR = "results"

# ------------------------------------------------------------------ #
#  Parsers                                                            #
# ------------------------------------------------------------------ #
def parse_step2(n_bodies):
    """Parse step2 results for given n_bodies string (e.g. '1000')."""
    data = {}
    for fname in os.listdir(RESULTS_DIR):
        m = re.match(rf"step2_{n_bodies}_grid\d+x\d+x\d+_threads(\d+|auto)\.txt", fname)
        if m:
            t = m.group(1)
            fpath = os.path.join(RESULTS_DIR, fname)
            with open(fpath) as f:
                for line in f:
                    if line.startswith("Moyenne"):
                        val = float(re.search(r"([\d.]+) ms", line).group(1))
                        data[t] = val
    return data

def parse_step3(n_bodies):
    """Returns dict[threads] = (calc_ms, comm_ms, total_ms)"""
    data = {}
    for fname in os.listdir(RESULTS_DIR):
        m = re.match(rf"step3_{n_bodies}_grid\d+x\d+x\d+_threads(\d+|auto)\.txt", fname)
        if m:
            t = m.group(1)
            calc = comm = total = None
            fpath = os.path.join(RESULTS_DIR, fname)
            with open(fpath) as f:
                for line in f:
                    if line.startswith("Calc moy"):
                        calc = float(re.search(r"([\d.]+) ms", line).group(1))
                    elif line.startswith("Comm moy"):
                        comm = float(re.search(r"([\d.]+) ms", line).group(1))
                    elif line.startswith("Total/pas"):
                        total = float(re.search(r"([\d.]+) ms", line).group(1))
            if calc is not None:
                data[t] = (calc, comm, total)
    return data

def parse_step4():
    """Returns dict[(procs, threads)] = (calc_ms, comm_ms, total_ms)"""
    data = {}
    for fname in os.listdir(RESULTS_DIR):
        m = re.match(r"step4_\w+_grid\d+x\d+x\d+_procs(\d+)_threads(\d+|auto)\.txt", fname)
        if m:
            p, t = m.group(1), m.group(2)
            calc = comm = total = None
            fpath = os.path.join(RESULTS_DIR, fname)
            with open(fpath) as f:
                for line in f:
                    if line.startswith("Calc local moy"):
                        calc = float(re.search(r"([\d.]+) ms", line).group(1))
                    elif line.startswith("Comm moy"):
                        comm = float(re.search(r"([\d.]+) ms", line).group(1))
                    elif line.startswith("Total/pas"):
                        total = float(re.search(r"([\d.]+) ms", line).group(1))
            if calc is not None:
                data[(int(p), t)] = (calc, comm, total)
    return data


# ------------------------------------------------------------------ #
#  Plot 1 : Étape 2 vs Étape 3 — Comparaison pour 1000 et 5000 corps #
# ------------------------------------------------------------------ #
def plot_step3_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    fig.suptitle("Étape 3 — Séparation MPI : comparaison avec étape 2\n"
                 "(rang 1 = calcul, rang 0 = affichage simulé)", fontsize=12, fontweight='bold')

    for ax, nb in zip(axes, ["1000", "5000"]):
        s2 = parse_step2(nb)
        s3 = parse_step3(nb)

        threads_common = sorted(set(s2.keys()) & set(s3.keys()), key=int)
        x = np.arange(len(threads_common))
        width = 0.30

        t2_vals = [s2[t] for t in threads_common]
        t3_calc = [s3[t][0] for t in threads_common]
        t3_comm = [s3[t][1] for t in threads_common]

        b1 = ax.bar(x - width/2, t2_vals, width, label='Étape 2 (calc)', color='#2196F3', alpha=0.85)
        b2 = ax.bar(x + width/2, t3_calc, width, label='Étape 3 — calc (rang 1)', color='#FF9800', alpha=0.85)
        b3 = ax.bar(x + width/2, t3_comm, width, bottom=t3_calc,
                    label='Étape 3 — comm MPI', color='#F44336', alpha=0.85)

        ax.set_xlabel("Threads Numba (NUMBA_NUM_THREADS)", fontsize=10)
        ax.set_ylabel("Temps moyen / pas (ms)", fontsize=10)
        ax.set_title(f"{nb} corps", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in threads_common])
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

        # Annoter les valeurs
        for bar in b1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7)
        for c, comm, bar in zip(t3_calc, t3_comm, b2):
            total = c + comm
            ax.text(bar.get_x() + bar.get_width()/2, total + 0.3,
                    f'{total:.1f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "mpi_step3_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Sauvegardé : {out}")


# ------------------------------------------------------------------ #
#  Plot 2 : Étape 4 — Décomposition calc / comm                      #
# ------------------------------------------------------------------ #
def plot_step4_breakdown():
    s4 = parse_step4()
    if not s4:
        print("  Aucune donnée step4 trouvée.")
        return

    # Trier par (procs, threads)
    keys   = sorted(s4.keys(), key=lambda k: (k[0], int(k[1]) if k[1].isdigit() else 99))
    labels = [f"P={p},T={t}" for p, t in keys]
    calcs  = [s4[k][0] for k in keys]
    comms  = [s4[k][1] for k in keys]
    totals = [s4[k][2] for k in keys]

    fig, ax = plt.subplots(figsize=(11, 5))
    x     = np.arange(len(keys))
    width = 0.6

    b_calc = ax.bar(x, calcs, width, label='Calcul local (prange)', color='#2196F3', alpha=0.85)
    b_comm = ax.bar(x, comms, width, bottom=calcs, label='Communication MPI (Allreduce)', color='#F44336', alpha=0.85)

    # Ligne de référence : step2 T=4 (29.81 ms)
    ref_step2_t4 = 29.81
    ax.axhline(ref_step2_t4, color='green', linestyle='--', linewidth=1.5,
               label=f'Étape 2 (T=4) = {ref_step2_t4} ms (référence)')
    # Ligne de référence : step4 P=1 T=4
    ref_step4_p1 = totals[0] if keys[0] == (1, '4') else None
    if ref_step4_p1:
        ax.axhline(ref_step4_p1, color='orange', linestyle=':', linewidth=1.5,
                   label=f'Étape 4 — P=1,T=4 = {ref_step4_p1:.1f} ms')

    ax.set_xlabel("Configuration (Processus MPI × Threads Numba)", fontsize=10)
    ax.set_ylabel("Temps moyen / pas (ms)", fontsize=10)
    ax.set_title("Étape 4 — MPI parallèle Ghost Cells (5000 corps)\n"
                 "Décomposition : calcul local vs communication Allreduce", fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    # Annotations valeurs totales
    for i, (c, comm, total) in enumerate(zip(calcs, comms, totals)):
        ax.text(i, total + 1.5, f'{total:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "mpi_step4_breakdown.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Sauvegardé : {out}")


# ------------------------------------------------------------------ #
#  Plot 3 : Speedup global (toutes étapes) — 5000 corps             #
# ------------------------------------------------------------------ #
def plot_global_speedup():
    """Vue d'ensemble : speedup de toutes les étapes par rapport à step1 séquentiel."""
    # Données step1/step2 (mesurées)
    T_seq   = 776.69  # step1 (séquentiel @njit) — référence absolue

    # step2 (prange, 5000 corps)
    s2  = {1: 113.18, 2: 57.80, 4: 29.81, 8: 22.26}
    # step3 calc (prange, 5000 corps, processus dédié)
    s3  = {1: 325.59, 2: 164.17, 4: 88.85, 8: 62.74}
    # step4 total (5000 corps)
    s4_p1 = {4: 42.18}
    s4_p2 = {1: 166.79, 2: 88.29, 4: 61.34}
    s4_p4 = {1: 144.70, 2: 87.79}

    fig, ax = plt.subplots(figsize=(10, 6))

    th = sorted(s2.keys())
    ax.plot(th, [T_seq/s2[t] for t in th], 'b-o', linewidth=2,
            label='Étape 2 (prange)', markersize=7)
    ax.plot(th, [T_seq/s3[t] for t in th], 'orange', linestyle='--', marker='s', linewidth=2,
            label='Étape 3 (calc MPI proc 1)', markersize=7)

    # Step4
    p2_th = sorted(s4_p2.keys())
    ax.plot(p2_th, [T_seq/s4_p2[t] for t in p2_th], 'r-^', linewidth=2,
            label='Étape 4 (P=2, total)', markersize=7)
    p4_th = sorted(s4_p4.keys())
    ax.plot(p4_th, [T_seq/s4_p4[t] for t in p4_th], 'm-D', linewidth=2,
            label='Étape 4 (P=4, total)', markersize=7)

    # Idéal
    th_ideal = sorted(set(th) | set(p2_th) | set(p4_th))
    s2_1 = T_seq / s2[1]  # speedup à T=1 étape 2
    ax.plot(th_ideal, [s2_1 * t for t in th_ideal], 'k:', linewidth=1, label='Idéal linéaire (depuis T=1 étape 2)')

    ax.set_xlabel("Threads Numba (NUMBA_NUM_THREADS)", fontsize=11)
    ax.set_ylabel(f"Speedup $S = T_{{\\mathrm{{step1}}}} / T$  (référence = {T_seq:.0f} ms)", fontsize=10)
    ax.set_title("Vue d'ensemble — Speedup toutes étapes, 5000 corps", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xticks(th_ideal)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "mpi_global_speedup.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Sauvegardé : {out}")


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Génération des graphiques MPI (étapes 3 et 4)...")
    plot_step3_comparison()
    plot_step4_breakdown()
    plot_global_speedup()
    print("Terminé. Fichiers dans results/")
