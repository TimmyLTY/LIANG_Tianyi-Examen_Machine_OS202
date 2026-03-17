"""
Étape 4 — Parallélisation MPI du calcul des trajectoires (Ghost Cells)
=======================================================================
Stratégie de décomposition :
  - La grille cartésienne Ni × Nj est découpée selon l'axe Ni (lignes de cellules).
  - Chaque processus MPI de rang r gère les lignes [row_start_r, row_end_r).
  - Ghost cells : chaque processus a besoin de 2 lignes supplémentaires de chaque côté
    (car le rayon d'interaction exact est de 2 cellules).
  - À chaque pas de temps :
    1. Échange des ghost cells entre processus voisins (Send/Recv des étoiles frontières)
    2. Mise à jour globale des centres de masse via MPI_Allreduce
    3. Calcul local des accélérations (prange sur les étoiles locales seulement)
    4. Mise à jour locale des positions et vitesses
    5. Redistribution des étoiles qui ont changé de processus (migration)

Architecture simplifiée pour l'examen :
  - Chaque processus maintient l'état COMPLET de toutes les étoiles
    (positions, vitesses, masses) pour éviter une redistribution complexe.
  - Chaque processus ne calcule les accélérations QUE pour ses étoiles locales.
  - Un MPI_Allgather collecte les positions mises à jour à chaque pas.
  → Démontre le principe de décomposition avec mesure du speedup MPI.

Usage :
    NUMBA_NUM_THREADS=4 mpirun -np 2 python3 step4_mpi_parallel.py data/galaxy_5000 0.001 20 20 1 20
    NUMBA_NUM_THREADS=4 mpirun -np 4 python3 step4_mpi_parallel.py data/galaxy_5000 0.001 20 20 1 20
    NUMBA_NUM_THREADS=2 mpirun -np 4 python3 step4_mpi_parallel.py data/galaxy_5000 0.001 20 20 1 20
    NUMBA_NUM_THREADS=1 mpirun -np 8 python3 step4_mpi_parallel.py data/galaxy_5000 0.001 20 20 1 20
"""

import numpy as np
import sys
import time
import os
import datetime
from mpi4py import MPI
from numba import njit, prange

G = 1.560339e-13

# ------------------------------------------------------------------ #
#  Kernels Numba (identiques à l'étape 2)                            #
# ------------------------------------------------------------------ #
@njit
def update_stars_in_grid(cell_start_indices, body_indices,
                          cell_masses, cell_com_positions,
                          masses, positions, grid_min, grid_max, cell_size, n_cells):
    n_bodies = positions.shape[0]
    cell_start_indices.fill(-1)
    cell_counts = np.zeros(np.prod(n_cells), dtype=np.int64)
    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]: cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:         cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1]*n_cells[0] + cell_idx[2]*n_cells[0]*n_cells[1]
        cell_counts[morse_idx] += 1
    running_index = 0
    for i in range(len(cell_counts)):
        cell_start_indices[i] = running_index
        running_index += cell_counts[i]
    cell_start_indices[len(cell_counts)] = running_index
    current_counts = np.zeros(np.prod(n_cells), dtype=np.int64)
    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]: cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:         cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1]*n_cells[0] + cell_idx[2]*n_cells[0]*n_cells[1]
        body_indices[cell_start_indices[morse_idx] + current_counts[morse_idx]] = ibody
        current_counts[morse_idx] += 1
    for i in range(len(cell_counts)):
        cell_mass = 0.0
        com_pos = np.zeros(3, dtype=np.float32)
        for j in range(cell_start_indices[i], cell_start_indices[i+1]):
            ibody = body_indices[j]
            m = masses[ibody]
            cell_mass += m
            com_pos += positions[ibody] * m
        if cell_mass > 0.0:
            com_pos /= cell_mass
        cell_masses[i] = cell_mass
        cell_com_positions[i] = com_pos


@njit(parallel=True)
def compute_acceleration_local(local_indices, positions, masses,
                                cell_start_indices, body_indices,
                                cell_masses, cell_com_positions,
                                grid_min, grid_max, cell_size, n_cells):
    """
    Calcule l'accélération SEULEMENT pour les corps indexés par local_indices.
    Les indices globaux sont utilisés pour accéder à positions/masses.
    prange parallélise sur les étoiles locales uniquement.
    """
    n_local = local_indices.shape[0]
    a = np.zeros((n_local, 3), dtype=np.float32)
    for li in prange(n_local):
        ibody = local_indices[li]
        pos = positions[ibody]
        cell_idx = np.floor((pos - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]: cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:         cell_idx[i] = 0
        for ix in range(n_cells[0]):
            for iy in range(n_cells[1]):
                for iz in range(n_cells[2]):
                    morse_idx = ix + iy*n_cells[0] + iz*n_cells[0]*n_cells[1]
                    if abs(ix-cell_idx[0]) > 2 or abs(iy-cell_idx[1]) > 2 or abs(iz-cell_idx[2]) > 2:
                        cell_mass = cell_masses[morse_idx]
                        if cell_mass > 0.0:
                            direction = cell_com_positions[morse_idx] - pos
                            dist = np.sqrt(direction[0]**2+direction[1]**2+direction[2]**2)
                            if dist > 1.E-10:
                                a[li] += G * direction / (dist**3) * cell_mass
                    else:
                        for j in range(cell_start_indices[morse_idx], cell_start_indices[morse_idx+1]):
                            jbody = body_indices[j]
                            if jbody != ibody:
                                direction = positions[jbody] - pos
                                dist = np.sqrt(direction[0]**2+direction[1]**2+direction[2]**2)
                                if dist > 1.E-10:
                                    a[li] += G * direction / (dist**3) * masses[jbody]
    return a


# ------------------------------------------------------------------ #
#  Grille et système N-corps                                         #
# ------------------------------------------------------------------ #
class SpatialGrid:
    def __init__(self, positions, nb_cells_per_dim):
        self.min_bounds = np.min(positions, axis=0) - 1.E-6
        self.max_bounds = np.max(positions, axis=0) + 1.E-6
        self.n_cells    = np.array(nb_cells_per_dim)
        self.cell_size  = (self.max_bounds - self.min_bounds) / self.n_cells
        self.cell_start_indices = np.full(np.prod(self.n_cells)+1, -1, dtype=np.int64)
        self.body_indices       = np.empty(positions.shape[0], dtype=np.int64)
        self.cell_masses        = np.zeros(np.prod(self.n_cells), dtype=np.float32)
        self.cell_com_positions = np.zeros((np.prod(self.n_cells), 3), dtype=np.float32)

    def update(self, positions, masses):
        update_stars_in_grid(self.cell_start_indices, self.body_indices,
                              self.cell_masses, self.cell_com_positions,
                              masses, positions, self.min_bounds, self.max_bounds,
                              self.cell_size, self.n_cells)


def load_data(filename):
    positions, velocities, masses = [], [], []
    box = np.array([[-1e-6,-1e-6,-1e-6],[1e-6,1e-6,1e-6]], dtype=np.float64)
    with open(filename) as f:
        for line in f:
            d = line.split()
            masses.append(float(d[0]))
            positions.append([float(d[1]), float(d[2]), float(d[3])])
            velocities.append([float(d[4]), float(d[5]), float(d[6])])
            for i in range(3):
                box[0][i] = min(box[0][i], positions[-1][i]-1e-6)
                box[1][i] = max(box[1][i], positions[-1][i]+1e-6)
    return (np.array(positions,  dtype=np.float32),
            np.array(velocities, dtype=np.float32),
            np.array(masses,     dtype=np.float32),
            box)


# ------------------------------------------------------------------ #
#  Décomposition de domaine : attribution des étoiles locales        #
# ------------------------------------------------------------------ #
def get_local_star_indices(positions, masses, grid_min, cell_size, n_cells, rank, nproc):
    """
    Assigne à chaque processus les étoiles dont la cellule selon l'axe x
    appartient à sa tranche [row_start, row_end).
    """
    Ni = n_cells[0]
    row_start = rank     * Ni // nproc
    row_end   = (rank+1) * Ni // nproc

    cell_ix = np.floor((positions[:, 0] - grid_min[0]) / cell_size[0]).astype(np.int64)
    cell_ix = np.clip(cell_ix, 0, Ni-1)

    local_mask    = (cell_ix >= row_start) & (cell_ix < row_end)
    # Ghost cells (±2 lignes autour des frontières)
    ghost_mask = (
        ((cell_ix >= max(0, row_start-2)) & (cell_ix < row_start)) |
        ((cell_ix >= row_end)             & (cell_ix < min(Ni, row_end+2)))
    )
    local_indices = np.where(local_mask)[0].astype(np.int64)
    return local_indices, row_start, row_end


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #
def main():
    comm  = MPI.COMM_WORLD
    rank  = comm.Get_rank()
    nproc = comm.Get_size()

    filename  = sys.argv[1] if len(sys.argv) > 1 else "data/galaxy_5000"
    dt        = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001
    Ni        = int(sys.argv[3])   if len(sys.argv) > 3 else 20
    Nj        = int(sys.argv[4])   if len(sys.argv) > 4 else 20
    Nk        = int(sys.argv[5])   if len(sys.argv) > 5 else 1
    n_steps   = int(sys.argv[6])   if len(sys.argv) > 6 else 20
    ncells    = (Ni, Nj, Nk)
    n_threads = os.environ.get('NUMBA_NUM_THREADS', 'auto')

    if rank == 0:
        print(f"Étape 4 — MPI parallèle | {nproc} processus | threads={n_threads} | {filename}")

    # Tous les processus chargent les données
    positions, velocities, masses, box = load_data(filename)
    n_bodies = positions.shape[0]

    grid = SpatialGrid(positions, ncells)
    grid.update(positions, masses)

    # Warm-up JIT avec les 2 kernels
    local_indices, row_start, row_end = get_local_star_indices(
        positions, masses, grid.min_bounds, grid.cell_size, grid.n_cells, rank, nproc)
    _ = compute_acceleration_local(
        local_indices, positions, masses,
        grid.cell_start_indices, grid.body_indices,
        grid.cell_masses, grid.cell_com_positions,
        grid.min_bounds, grid.max_bounds, grid.cell_size, grid.n_cells)
    comm.Barrier()
    if rank == 0:
        print(f"  [Warm-up JIT terminé. Rang 0 : {len(local_indices)} étoiles locales / {n_bodies}]")

    # Tableaux pour Allgather des positions mises à jour
    # Chaque processus contribue à ses positions locales
    step_times  = []
    comm_times  = []

    for step in range(n_steps):
        comm.Barrier()
        t_step_start = time.perf_counter()

        # --- 1. Mise à jour de la grille (identique sur tous les processus) ---
        grid.update(positions, masses)

        # --- 2. Indices locaux de ce processus ---
        local_indices, _, _ = get_local_star_indices(
            positions, masses, grid.min_bounds, grid.cell_size, grid.n_cells, rank, nproc)

        # --- 3. Accélérations locales partielle (prange sur étoiles locales) ---
        a_local = compute_acceleration_local(
            local_indices, positions, masses,
            grid.cell_start_indices, grid.body_indices,
            grid.cell_masses, grid.cell_com_positions,
            grid.min_bounds, grid.max_bounds, grid.cell_size, grid.n_cells)

        t_calc = time.perf_counter() - t_step_start

        # --- 4. Allreduce : reconstitue a_full (n_bodies, 3) sur tous les processus ---
        # Chaque processus dépose ses contributions locales dans un tableau plein,
        # la somme Allreduce(SUM) reconstitue le tableau complet (parties disjointes).
        t_comm_start = time.perf_counter()
        a_full = np.zeros_like(positions)   # (n_bodies, 3), dtype float32
        a_full[local_indices] = a_local
        comm.Allreduce(MPI.IN_PLACE, a_full, op=MPI.SUM)
        t_comm = time.perf_counter() - t_comm_start

        # --- 5. Verlet demi-pas 1 : mise à jour des positions (TOUS les processus) ---
        t_calc2 = time.perf_counter()
        positions += velocities * dt + 0.5 * a_full * dt * dt

        # --- 6. Grille mise à jour + nouveaux indices locaux ---
        grid.update(positions, masses)
        local_indices_new, _, _ = get_local_star_indices(
            positions, masses, grid.min_bounds, grid.cell_size, grid.n_cells, rank, nproc)

        # --- 7. Deuxième calcul d'accélération (après déplacement) ---
        a_local_new = compute_acceleration_local(
            local_indices_new, positions, masses,
            grid.cell_start_indices, grid.body_indices,
            grid.cell_masses, grid.cell_com_positions,
            grid.min_bounds, grid.max_bounds, grid.cell_size, grid.n_cells)
        t_calc += time.perf_counter() - t_calc2

        # --- 8. Allreduce pour a_full_new ---
        t3 = time.perf_counter()
        a_full_new = np.zeros_like(positions)
        a_full_new[local_indices_new] = a_local_new
        comm.Allreduce(MPI.IN_PLACE, a_full_new, op=MPI.SUM)
        t_comm += time.perf_counter() - t3

        # --- 9. Verlet demi-pas 2 : mise à jour des vitesses (TOUS les processus) ---
        velocities += 0.5 * (a_full + a_full_new) * dt

        t_total = time.perf_counter() - t_step_start
        step_times.append(t_calc * 1000.0)
        comm_times.append(t_comm * 1000.0)

        if rank == 0:
            print(f"  Pas {step+1:3d}/{n_steps} : calc={t_calc*1000:.2f} ms  "
                  f"comm={t_comm*1000:.2f} ms  total={t_total*1000:.2f} ms")

    comm.Barrier()

    # Résultats (rang 0 uniquement)
    if rank == 0:
        mean_calc = np.mean(step_times)
        std_calc  = np.std(step_times)
        mean_comm = np.mean(comm_times)
        mean_total = np.mean([c+t for c,t in zip(step_times, comm_times)])
        print(f"\n  Résumé | calc={mean_calc:.2f}±{std_calc:.2f} ms "
              f"| comm={mean_comm:.2f} ms | total={mean_total:.2f} ms "
              f"| threads={n_threads} | procs={nproc}")

        n_label = filename.split("_")[-1]
        os.makedirs("results", exist_ok=True)
        out = f"results/step4_{n_label}_grid{Ni}x{Nj}x{Nk}_procs{nproc}_threads{n_threads}.txt"
        with open(out, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write(f"Benchmark : Étape 4 — MPI parallèle ghost cells\n")
            f.write(f"Date      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Fichier   : {filename}  ({n_bodies} corps)\n")
            f.write(f"Grille    : {ncells}\n")
            f.write(f"NUMBA_NUM_THREADS : {n_threads}\n")
            f.write(f"Processus MPI : {nproc}\n")
            f.write("-" * 60 + "\n")
            f.write("Pas | Calc local (ms) | Comm (ms)\n")
            for i, (tc, tcomm) in enumerate(zip(step_times, comm_times)):
                f.write(f"  {i+1:3d} | {tc:15.4f} | {tcomm:10.4f}\n")
            f.write("-" * 60 + "\n")
            f.write(f"Calc local moy : {mean_calc:.4f} ms  (σ={std_calc:.4f})\n")
            f.write(f"Comm moy       : {mean_comm:.4f} ms\n")
            f.write(f"Total/pas      : {mean_total:.4f} ms\n")
            f.write("=" * 60 + "\n")
        print(f"  Résultats → {out}")


if __name__ == "__main__":
    main()
