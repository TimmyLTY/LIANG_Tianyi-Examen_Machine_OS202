# Simulation de Galaxie à N-Corps par Parallélisation (OS202) LIANG Tianyi

Ce dépôt contient Examen Machine du cours **OS202 - Systèmes Distribués et Parallélisme**. L'objectif du projet est de simuler l'évolution gravitationnelle d'une galaxie en utilisant des approches de parallélisation afin d’accélérer les calculs intensifs liés au problème à $N$ corps. 

## Contenu du projet

- **Code de base et Visualisation** : Générateur de galaxie, simulation sur grille séquentielle, visualisation 3D en OpenGL (`visualizer3d.py`).
- **Étape 1 & 2 : Multi-Threading JIT (Numba)** (`step1_measure_time.py`, `step2_numba_parallel.py`) : Accélération majeure de la boucle de calcul des forces gravitationnelles en exploitant les cœurs locaux via Numba (`@njit(parallel=True)`).
- **Étape 3 : Pipeline Distribué (MPI)** (`step3_mpi_display.py`, `step3_bench.py`) : Architecture Producteur/Consommateur séparant le module d'affichage graphique (Rang 0) et le calcul lourd (Rang 1) à travers `mpi4py`.
- **Étape 4 : Décomposition du Domaine Spatiale avec Ghost Cells** (`step4_mpi_parallel.py`) : Parallélisation distribuée de l'espace physique avec communication collective (`MPI_Allreduce`) et duplication par cellules frontalières.
- **Scripts d'Analyse** (`plot_speedup.py`, `plot_mpi.py`) : Tracé des métriques de temps d'exécution et du surcoût de communication de MPI, résultats exportés dans le dossier `results/`.
- **Rapport Scientifique** : Un bilan complet au format LaTeX (non fourni dans ces sources de base, mais qui référence tous les résultats calculés sur Apple Silicon ARM).

## Pré-requis

Pour exécuter la simulation, il est nécessaire d'installer les bibliothèques suivantes :
```bash
pip install numpy numba mpi4py PyOpenGL pygame
```

## Exécution

Démarrage de la simulation en mode numba (Ex. 1) :
```bash
python step2_numba_parallel.py
```

Démarrage du processus séparé MPI (Ex. 2) :
```bash
mpirun -np 2 python step3_mpi_display.py
```

## Résultats clés

- Numba permet d'atteindre des gains de performance de l'ordre de **$30\times$ - $35\times$** sur une charge de $5000$ étoiles par rapport à l'implémentation Python native.
- Les tests ont démontré que le protocole `MPI` sur un seul système à mémoire partagée génère une perte de performances (\textit{Thread starvation contextuelle}) due à une collision de l'allocation des threads.
