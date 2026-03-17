"""
Étape 2 - Parallélisation Numba (parallel=True + prange)
=========================================================
Modifications par rapport à l'étape 1 :
  1. compute_acceleration : @njit(parallel=True) + la boucle externe
     « for ibody in range(n_bodies) » remplacée par « for ibody in prange(n_bodies) »
     => Chaque corps est indépendant : lecture seule des positions/masses des autres corps,
        écriture exclusive dans a[ibody,:]. Pas de conflit de données → parallélisme sûr.

  2. update_stars_in_grid : RESTE séquentiel (@njit sans parallel=True)
     => Les compteurs cell_counts et current_counts sont accédés en écriture par plusieurs
        corps pouvant appartenir à la même cellule → risque de data race avec prange.
        On pourrait utiliser des atomiques, mais la boucle est rapide (<< compute_acceleration).

Usage :
    NUMBA_NUM_THREADS=1 python3 step2_numba_parallel.py data/galaxy_1000 0.001 20 20 1 20
    NUMBA_NUM_THREADS=2 python3 step2_numba_parallel.py data/galaxy_5000 0.001 20 20 1 20
    NUMBA_NUM_THREADS=4 python3 step2_numba_parallel.py data/galaxy_5000 0.001 20 20 1 20
    NUMBA_NUM_THREADS=8 python3 step2_numba_parallel.py data/galaxy_5000 0.001 20 20 1 20
"""

import numpy as np
import sys
import time
import os
from numba import njit, prange

G = 1.560339e-13

# ------------------------------------------------------------------ #
#  INCHANGÉ par rapport à l'étape 1 (boucles non parallélisables)    #
# ------------------------------------------------------------------ #
@njit
def update_stars_in_grid(cell_start_indices, body_indices,
                          cell_masses, cell_com_positions,
                          masses, positions, grid_min, grid_max,
                          cell_size, n_cells):
    n_bodies = positions.shape[0]
    cell_start_indices.fill(-1)
    cell_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)
    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1]*n_cells[0] + cell_idx[2]*n_cells[0]*n_cells[1]
        cell_counts[morse_idx] += 1
    running_index = 0
    for i in range(len(cell_counts)):
        cell_start_indices[i] = running_index
        running_index += cell_counts[i]
    cell_start_indices[len(cell_counts)] = running_index
    current_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)
    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1]*n_cells[0] + cell_idx[2]*n_cells[0]*n_cells[1]
        index_in_cell = cell_start_indices[morse_idx] + current_counts[morse_idx]
        body_indices[index_in_cell] = ibody
        current_counts[morse_idx] += 1
    for i in range(len(cell_counts)):
        cell_mass = 0.0
        com_position = np.zeros(3, dtype=np.float32)
        start_idx = cell_start_indices[i]
        end_idx = cell_start_indices[i+1]
        for j in range(start_idx, end_idx):
            ibody = body_indices[j]
            m = masses[ibody]
            cell_mass += m
            com_position += positions[ibody] * m
        if cell_mass > 0.0:
            com_position /= cell_mass
        cell_masses[i] = cell_mass
        cell_com_positions[i] = com_position

# ------------------------------------------------------------------ #
#  MODIFIÉ : parallel=True + prange sur la boucle externe des corps  #
# ------------------------------------------------------------------ #
@njit(parallel=True)
def compute_acceleration(positions, masses,
                          cell_start_indices, body_indices,
                          cell_masses, cell_com_positions,
                          grid_min, grid_max,
                          cell_size, n_cells):
    n_bodies = positions.shape[0]
    a = np.zeros_like(positions)
    # Boucle principale sur les corps — PARALLÉLISÉE
    for ibody in prange(n_bodies):          # <-- prange ici
        pos = positions[ibody]
        cell_idx = np.floor((pos - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        for ix in range(n_cells[0]):
            for iy in range(n_cells[1]):
                for iz in range(n_cells[2]):
                    morse_idx = ix + iy*n_cells[0] + iz*n_cells[0]*n_cells[1]
                    if (abs(ix-cell_idx[0]) > 2) or (abs(iy-cell_idx[1]) > 2) or (abs(iz-cell_idx[2]) > 2):
                        cell_com = cell_com_positions[morse_idx]
                        cell_mass = cell_masses[morse_idx]
                        if cell_mass > 0.0:
                            direction = cell_com - pos
                            distance = np.sqrt(direction[0]**2 + direction[1]**2 + direction[2]**2)
                            if distance > 1.E-10:
                                inv_dist3 = 1.0 / (distance ** 3)
                                a[ibody,:] += G * direction[:] * inv_dist3 * cell_mass
                    else:
                        start_idx = cell_start_indices[morse_idx]
                        end_idx = cell_start_indices[morse_idx+1]
                        for j in range(start_idx, end_idx):
                            jbody = body_indices[j]
                            if jbody != ibody:
                                direction = positions[jbody] - pos
                                distance = np.sqrt(direction[0]**2 + direction[1]**2 + direction[2]**2)
                                if distance > 1.E-10:
                                    inv_dist3 = 1.0 / (distance ** 3)
                                    a[ibody,:] += G * direction[:] * inv_dist3 * masses[jbody]
    return a


class SpatialGrid:
    def __init__(self, positions, nb_cells_per_dim):
        self.min_bounds = np.min(positions, axis=0) - 1.E-6
        self.max_bounds = np.max(positions, axis=0) + 1.E-6
        self.n_cells = np.array(nb_cells_per_dim)
        self.cell_size = (self.max_bounds - self.min_bounds) / self.n_cells
        self.cell_start_indices = np.full(np.prod(self.n_cells) + 1, -1, dtype=np.int64)
        self.body_indices = np.empty(shape=(positions.shape[0],), dtype=np.int64)
        self.cell_masses = np.zeros(shape=(np.prod(self.n_cells),), dtype=np.float32)
        self.cell_com_positions = np.zeros(shape=(np.prod(self.n_cells), 3), dtype=np.float32)

    def update(self, positions, masses):
        update_stars_in_grid(self.cell_start_indices, self.body_indices,
                              self.cell_masses, self.cell_com_positions,
                              masses, positions, self.min_bounds, self.max_bounds,
                              self.cell_size, self.n_cells)

class NBodySystem:
    def __init__(self, filename, ncells_per_dir=(10, 10, 10)):
        positions = []
        velocities = []
        masses = []
        self.max_mass = 0.
        self.box = np.array([[-1.E-6,-1.E-6,-1.E-6],[1.E-6,1.E-6,1.E-6]], dtype=np.float64)
        with open(filename, "r") as fich:
            line = fich.readline()
            while line:
                data = line.split()
                masses.append(float(data[0]))
                positions.append([float(data[1]), float(data[2]), float(data[3])])
                velocities.append([float(data[4]), float(data[5]), float(data[6])])
                self.max_mass = max(self.max_mass, masses[-1])
                for i in range(3):
                    self.box[0][i] = min(self.box[0][i], positions[-1][i]-1.E-6)
                    self.box[1][i] = max(self.box[1][i], positions[-1][i]+1.E-6)
                line = fich.readline()
        self.positions  = np.array(positions, dtype=np.float32)
        self.velocities = np.array(velocities, dtype=np.float32)
        self.masses     = np.array(masses, dtype=np.float32)
        self.grid = SpatialGrid(self.positions, ncells_per_dir)
        self.grid.update(self.positions, self.masses)

    def update_positions(self, dt):
        a = compute_acceleration(self.positions, self.masses,
                                  self.grid.cell_start_indices, self.grid.body_indices,
                                  self.grid.cell_masses, self.grid.cell_com_positions,
                                  self.grid.min_bounds, self.grid.max_bounds,
                                  self.grid.cell_size, self.grid.n_cells)
        self.positions += self.velocities * dt + 0.5 * a * dt * dt
        self.grid.update(self.positions, self.masses)
        a_new = compute_acceleration(self.positions, self.masses,
                                      self.grid.cell_start_indices, self.grid.body_indices,
                                      self.grid.cell_masses, self.grid.cell_com_positions,
                                      self.grid.min_bounds, self.grid.max_bounds,
                                      self.grid.cell_size, self.grid.n_cells)
        self.velocities += 0.5 * (a + a_new) * dt


def run_benchmark(filename, ncells_per_dir=(20, 20, 1), dt=0.001, n_steps=20):
    n_bodies = sum(1 for _ in open(filename))
    n_threads = os.environ.get('NUMBA_NUM_THREADS', 'auto')
    print(f"  Fichier      : {filename}  ({n_bodies} corps)")
    print(f"  Grille       : {ncells_per_dir}")
    print(f"  Threads      : {n_threads}")
    print(f"  dt           : {dt}")
    print(f"  Pas de temps : {n_steps}")
    print()

    system = NBodySystem(filename, ncells_per_dir=ncells_per_dir)

    print("  [JIT warm-up en cours...]")
    t_warmup = time.perf_counter()
    system.update_positions(dt)
    t_warmup = time.perf_counter() - t_warmup
    print(f"  [Warm-up JIT terminé : {t_warmup*1000:.1f} ms]")
    print()

    step_times = []
    for step in range(n_steps):
        t0 = time.perf_counter()
        system.update_positions(dt)
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0
        step_times.append(elapsed_ms)
        print(f"  Pas {step+1:3d}/{n_steps} : {elapsed_ms:8.2f} ms")

    mean_t = np.mean(step_times)
    std_t  = np.std(step_times)
    min_t  = np.min(step_times)
    max_t  = np.max(step_times)

    print()
    print(f"  --- Résultats ---")
    print(f"  Moyenne  : {mean_t:.2f} ms  (Threads = {n_threads})")
    print(f"  Écart-type: {std_t:.2f} ms")
    print(f"  Min      : {min_t:.2f} ms")
    print(f"  Max      : {max_t:.2f} ms")

    return step_times, mean_t, std_t, min_t, max_t


def save_results(output_file, label, filename, ncells_per_dir, dt, n_steps,
                 step_times, mean_t, std_t, min_t, max_t):
    n_bodies = sum(1 for _ in open(filename))
    import datetime
    n_threads = os.environ.get('NUMBA_NUM_THREADS', 'auto')
    with open(output_file, 'a') as f:
        f.write("=" * 60 + "\n")
        f.write(f"Benchmark : {label}\n")
        f.write(f"Date      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Fichier   : {filename}  ({n_bodies} corps)\n")
        f.write(f"Grille    : {ncells_per_dir}\n")
        f.write(f"dt        : {dt}\n")
        f.write(f"Pas       : {n_steps}\n")
        f.write(f"NUMBA_NUM_THREADS : {n_threads}\n")
        f.write("-" * 60 + "\n")
        f.write("Pas | Temps (ms)\n")
        for i, t in enumerate(step_times):
            f.write(f"  {i+1:3d} | {t:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write(f"Moyenne   : {mean_t:.4f} ms\n")
        f.write(f"Écart-type: {std_t:.4f} ms\n")
        f.write(f"Min       : {min_t:.4f} ms\n")
        f.write(f"Max       : {max_t:.4f} ms\n")
        f.write("=" * 60 + "\n\n")
    print(f"\n  Résultats sauvegardés dans : {output_file}")


if __name__ == "__main__":
    filename  = sys.argv[1] if len(sys.argv) > 1 else "data/galaxy_1000"
    dt        = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001
    Ni        = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    Nj        = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    Nk        = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    n_steps   = int(sys.argv[6]) if len(sys.argv) > 6 else 20
    ncells = (Ni, Nj, Nk)

    n_bodies_label = filename.split("_")[-1]
    n_threads = os.environ.get('NUMBA_NUM_THREADS', 'auto')
    label = f"Étape 2 — prange — {n_bodies_label} corps — grille {ncells} — threads {n_threads}"

    print("=" * 60)
    print(f"  ÉTAPE 2 : Parallélisation Numba (prange) — threads={n_threads}")
    print("=" * 60)
    print()

    step_times, mean_t, std_t, min_t, max_t = run_benchmark(
        filename, ncells_per_dir=ncells, dt=dt, n_steps=n_steps
    )

    os.makedirs("results", exist_ok=True)
    output_file = f"results/step2_{n_bodies_label}_grid{Ni}x{Nj}x{Nk}_threads{n_threads}.txt"
    save_results(output_file, label, filename, ncells, dt, n_steps,
                 step_times, mean_t, std_t, min_t, max_t)
