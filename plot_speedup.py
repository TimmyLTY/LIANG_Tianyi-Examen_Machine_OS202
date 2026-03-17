"""
Génération des graphiques d'accélération (speedup)
=====================================================
Ce script lit les fichiers de résultats de l'étape 1 et l'étape 2,
calcule l'accélération par rapport à la version séquentielle (étape 1),
et génère des graphiques PNG dans le répertoire results/.

Usage :
    python3 plot_speedup.py
"""

import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ------------------------------------------------------------------ #
#  Lecture des fichiers de résultats                                  #
# ------------------------------------------------------------------ #

def parse_mean_time(filepath):
    """Extrait la moyenne du temps de calcul (ms) d'un fichier de résultats."""
    with open(filepath, 'r') as f:
        for line in f:
            m = re.search(r'Moyenne\s*:\s*([\d.]+)', line)
            if m:
                return float(m.group(1))
    return None

def parse_threads(filepath):
    """Extrait le nombre de threads depuis le nom de fichier ou le contenu."""
    m = re.search(r'threads(\d+|auto)', filepath)
    if m:
        val = m.group(1)
        return val if val == 'auto' else int(val)
    with open(filepath, 'r') as f:
        for line in f:
            m2 = re.search(r'NUMBA_NUM_THREADS\s*:\s*(\S+)', line)
            if m2:
                val = m2.group(1)
                return val if val == 'auto' else int(val)
    return 'auto'

def parse_n_bodies(filepath):
    """Extrait le nombre de corps depuis le contenu du fichier."""
    with open(filepath, 'r') as f:
        for line in f:
            m = re.search(r'(\d+)\s+corps', line)
            if m:
                return int(m.group(1))
    # Depuis le nom de fichier
    m = re.search(r'_(\d+)_', os.path.basename(filepath))
    if m:
        return int(m.group(1))
    return None


def collect_results(results_dir="results"):
    step1 = {}   # step1[n_bodies] = mean_time_ms
    step2 = {}   # step2[(n_bodies, n_threads)] = mean_time_ms

    for fname in sorted(os.listdir(results_dir)):
        fpath = os.path.join(results_dir, fname)
        if not fname.endswith('.txt'):
            continue

        n_bodies = parse_n_bodies(fpath)
        mean_t   = parse_mean_time(fpath)
        if n_bodies is None or mean_t is None:
            continue

        if fname.startswith('step1_'):
            step1[n_bodies] = mean_t
            print(f"  [step1] {n_bodies} corps -> {mean_t:.2f} ms")

        elif fname.startswith('step2_'):
            n_threads = parse_threads(fpath)
            step2[(n_bodies, str(n_threads))] = mean_t
            print(f"  [step2] {n_bodies} corps, threads={n_threads} -> {mean_t:.2f} ms")

    return step1, step2


# ------------------------------------------------------------------ #
#  Graphique : temps de calcul par nombre de threads                  #
# ------------------------------------------------------------------ #

def plot_time_vs_threads(step1, step2, results_dir="results"):
    all_n_bodies = sorted(set(list(step1.keys()) +
                              [nb for (nb, _) in step2.keys()]))

    for n_bodies in all_n_bodies:
        # Récupère les données de step2 pour ce nombre de corps
        data = {}
        for (nb, nt), t in step2.items():
            if nb == n_bodies:
                try:
                    key = int(nt)
                except ValueError:
                    key = 0   # 'auto' -> 0 pour tri
                data[key] = t

        if not data and n_bodies not in step1:
            continue

        threads_sorted = sorted(data.keys())
        times = [data[t] for t in threads_sorted]
        labels = [str(t) if t != 0 else 'auto' for t in threads_sorted]

        # Référence séquentielle (étape 1)
        ref_time = step1.get(n_bodies, None)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"N-corps = {n_bodies} — Grille 20×20×1", fontsize=13)

        # --- Subplot 1 : Temps moyen par nombre de threads ---
        ax1 = axes[0]
        if ref_time is not None:
            ax1.axhline(ref_time, color='red', linestyle='--',
                        label=f'Étape 1 (séquentiel) : {ref_time:.1f} ms')
        if times:
            ax1.bar(labels, times, color='steelblue', alpha=0.8)
        ax1.set_xlabel("Nombre de threads (NUMBA_NUM_THREADS)", fontsize=11)
        ax1.set_ylabel("Temps moyen par pas (ms)", fontsize=11)
        ax1.set_title("Temps de calcul", fontsize=11)
        ax1.legend()
        ax1.grid(axis='y', linestyle='--', alpha=0.5)

        # --- Subplot 2 : Accélération (speedup) ---
        ax2 = axes[1]
        if ref_time is not None and times:
            speedups = [ref_time / t for t in times]
            ax2.bar(labels, speedups, color='darkorange', alpha=0.8)
            # Ligne d'accélération idéale
            if threads_sorted and threads_sorted[0] != 0:
                ideal_labels = labels
                ideal_speedups = [t if t != 0 else 1 for t in threads_sorted]
                ax2.plot(ideal_labels, ideal_speedups, 'k--o',
                         markersize=4, label='Idéal (linéaire)')
            ax2.set_xlabel("Nombre de threads (NUMBA_NUM_THREADS)", fontsize=11)
            ax2.set_ylabel("Accélération (speedup = T₁/Tₙ)", fontsize=11)
            ax2.set_title("Accélération par rapport à l'étape 1", fontsize=11)
            ax2.legend()
            ax2.grid(axis='y', linestyle='--', alpha=0.5)
        else:
            ax2.text(0.5, 0.5, "Données insuffisantes\n(manque étape 1 ou étape 2)",
                     ha='center', va='center', transform=ax2.transAxes)

        plt.tight_layout()
        out_png = os.path.join(results_dir, f"speedup_{n_bodies}.png")
        plt.savefig(out_png, dpi=150)
        plt.close()
        print(f"  Graphique sauvegardé : {out_png}")


# ------------------------------------------------------------------ #
#  Graphique : comparaison 1000 vs 5000 corps                        #
# ------------------------------------------------------------------ #

def plot_scalability(step1, step2, results_dir="results"):
    """Compare le speedup pour 1000 vs 5000 corps sur le même graphique."""
    all_n_bodies = sorted(set([nb for (nb, _) in step2.keys()]))
    if not all_n_bodies:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("Comparaison du speedup Numba selon le nombre de corps", fontsize=12)

    colors = plt.cm.tab10.colors
    for idx, n_bodies in enumerate(all_n_bodies):
        ref_time = step1.get(n_bodies, None)
        if ref_time is None:
            continue
        data = {int(nt) if nt != 'auto' else 0: t
                for (nb, nt), t in step2.items() if nb == n_bodies}
        threads_sorted = sorted(data.keys())
        speedups = [ref_time / data[t] for t in threads_sorted]
        labels = [str(t) if t != 0 else 'auto' for t in threads_sorted]
        ax.plot(labels, speedups, 'o-', color=colors[idx],
                label=f'{n_bodies} corps', linewidth=2, markersize=6)

    # Ligne idéale (basée sur les threads entiers)
    int_threads = sorted(set(int(nt) for (_, nt) in step2.keys()
                             if nt.isdigit()))
    if int_threads:
        ideal_labels = [str(t) for t in int_threads]
        ideal_vals = int_threads
        ax.plot(ideal_labels, ideal_vals, 'k--', label='Idéal (linéaire)',
                linewidth=1.5, alpha=0.6)

    ax.set_xlabel("Nombre de threads (NUMBA_NUM_THREADS)", fontsize=11)
    ax.set_ylabel("Accélération (speedup = T₁/Tₙ)", fontsize=11)
    ax.legend()
    ax.grid(linestyle='--', alpha=0.5)
    plt.tight_layout()
    out_png = os.path.join(results_dir, "speedup_comparison.png")
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"  Graphique comparaison sauvegardé : {out_png}")


if __name__ == "__main__":
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    print("Lecture des résultats...")
    step1, step2 = collect_results(results_dir)
    print()
    print("Génération des graphiques...")
    plot_time_vs_threads(step1, step2, results_dir)
    plot_scalability(step1, step2, results_dir)
    print()
    print("Terminé.")
