"""
Étape 3 — Benchmark MPI (sans affichage SDL) — mesure du temps de calcul + communication.
===========================================================================================
  - Rang 0 : simule l'affichage (reçoit les positions, mesure la latence MPI)
  - Rang 1 : calcule + envoie les positions (parallel=True + prange)

Usage :
    NUMBA_NUM_THREADS=4 mpirun -np 2 python3 step3_bench.py data/galaxy_1000 0.001 20 20 1 30
    NUMBA_NUM_THREADS=4 mpirun -np 2 python3 step3_bench.py data/galaxy_5000 0.001 20 20 1 30
    NUMBA_NUM_THREADS=8 mpirun -np 2 python3 step3_bench.py data/galaxy_5000 0.001 20 20 1 30
"""

import numpy as np
import sys
import time
import os
import datetime
from mpi4py import MPI
from numba import njit, prange

G = 1.560339e-13

@njit
def update_stars_in_grid(cell_start_indices, body_indices,
                          cell_masses, cell_com_positions,
                          masses, positions, grid_min, grid_max, cell_size, n_cells):
    n_bodies = positions.shape[0]
    cell_start_indices.fill(-1)
    cell_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)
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
    current_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)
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
        com_position = np.zeros(3, dtype=np.float32)
        for j in range(cell_start_indices[i], cell_start_indices[i+1]):
            ibody = body_indices[j]
            m = masses[ibody]
            cell_mass += m
            com_position += positions[ibody] * m
        if cell_mass > 0.0:
            com_position /= cell_mass
        cell_masses[i] = cell_mass
        cell_com_positions[i] = com_position

@njit(parallel=True)
def compute_acceleration(positions, masses,
                          cell_start_indices, body_indices,
                          cell_masses, cell_com_positions,
                          grid_min, grid_max, cell_size, n_cells):
    n_bodies = positions.shape[0]
    a = np.zeros_like(positions)
    for ibody in prange(n_bodies):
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
                                a[ibody] += G * direction / (dist**3) * cell_mass
                    else:
                        for j in range(cell_start_indices[morse_idx], cell_start_indices[morse_idx+1]):
                            jbody = body_indices[j]
                            if jbody != ibody:
                                direction = positions[jbody] - pos
                                dist = np.sqrt(direction[0]**2+direction[1]**2+direction[2]**2)
                                if dist > 1.E-10:
                                    a[ibody] += G * direction / (dist**3) * masses[jbody]
    return a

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

class NBodySystem:
    def __init__(self, filename, ncells_per_dir=(10,10,10)):
        positions, velocities, masses = [], [], []
        self.max_mass = 0.
        self.box = np.array([[-1e-6,-1e-6,-1e-6],[1e-6,1e-6,1e-6]], dtype=np.float64)
        with open(filename) as f:
            for line in f:
                d = line.split()
                masses.append(float(d[0]))
                positions.append([float(d[1]), float(d[2]), float(d[3])])
                velocities.append([float(d[4]), float(d[5]), float(d[6])])
                self.max_mass = max(self.max_mass, masses[-1])
                for i in range(3):
                    self.box[0][i] = min(self.box[0][i], positions[-1][i]-1e-6)
                    self.box[1][i] = max(self.box[1][i], positions[-1][i]+1e-6)
        self.positions  = np.array(positions,  dtype=np.float32)
        self.velocities = np.array(velocities, dtype=np.float32)
        self.masses     = np.array(masses,     dtype=np.float32)
        self.grid = SpatialGrid(self.positions, ncells_per_dir)
        self.grid.update(self.positions, self.masses)

    def step(self, dt):
        a = compute_acceleration(self.positions, self.masses,
                                  self.grid.cell_start_indices, self.grid.body_indices,
                                  self.grid.cell_masses, self.grid.cell_com_positions,
                                  self.grid.min_bounds, self.grid.max_bounds,
                                  self.grid.cell_size, self.grid.n_cells)
        self.positions  += self.velocities * dt + 0.5 * a * dt * dt
        self.grid.update(self.positions, self.masses)
        a_new = compute_acceleration(self.positions, self.masses,
                                      self.grid.cell_start_indices, self.grid.body_indices,
                                      self.grid.cell_masses, self.grid.cell_com_positions,
                                      self.grid.min_bounds, self.grid.max_bounds,
                                      self.grid.cell_size, self.grid.n_cells)
        self.velocities += 0.5*(a + a_new) * dt
        return self.positions


def main():
    comm  = MPI.COMM_WORLD
    rank  = comm.Get_rank()
    nproc = comm.Get_size()
    if nproc != 2:
        if rank == 0:
            print("ERREUR : lancez avec -np 2")
        sys.exit(1)

    filename  = sys.argv[1] if len(sys.argv) > 1 else "data/galaxy_1000"
    dt        = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001
    Ni, Nj, Nk = (int(sys.argv[i]) if len(sys.argv) > i else d
                   for i, d in zip([3,4,5],[20,20,1]))
    n_steps   = int(sys.argv[6]) if len(sys.argv) > 6 else 30
    ncells    = (Ni, Nj, Nk)
    n_threads = os.environ.get('NUMBA_NUM_THREADS', 'auto')
    TAG_POS   = 10
    TAG_CTRL  = 20

    if rank == 0:
        # --- Rang 0 : réception simulée (sans SDL) ---
        meta = np.empty(1, dtype=np.int64)
        comm.Recv(meta, source=1, tag=0)
        n_bodies = int(meta[0])
        pos_buf  = np.empty((n_bodies, 3), dtype=np.float32)
        ctrl     = np.array([1], dtype=np.int32)
        recv_times = []
        for step in range(n_steps):
            t0 = time.perf_counter()
            comm.Recv(pos_buf, source=1, tag=TAG_POS)
            recv_times.append((time.perf_counter()-t0)*1000.0)
            comm.Send(ctrl, dest=1, tag=TAG_CTRL)
        print(f"[Rang 0] Réception MPI moy : {np.mean(recv_times):.3f} ms")

    else:
        # --- Rang 1 : calcul + envoi ---
        system   = NBodySystem(filename, ncells_per_dir=ncells)
        n_bodies = system.positions.shape[0]
        system.step(dt)   # warm-up JIT
        meta = np.array([n_bodies], dtype=np.int64)
        comm.Send(meta, dest=0, tag=0)

        step_times, comm_times = [], []
        ctrl = np.empty(1, dtype=np.int32)

        for step in range(n_steps):
            t0 = time.perf_counter()
            pos = system.step(dt)
            t1 = time.perf_counter()
            tc = time.perf_counter()
            comm.Send(pos.copy(), dest=0, tag=TAG_POS)
            comm.Recv(ctrl, source=0, tag=TAG_CTRL)
            td = time.perf_counter()
            step_times.append((t1-t0)*1000.0)
            comm_times.append((td-tc)*1000.0)
            print(f"[Rang 1] Pas {step+1:3d}/{n_steps} "
                  f"calc={step_times[-1]:.2f} ms  comm={comm_times[-1]:.2f} ms")

        mean_calc = np.mean(step_times)
        mean_comm = np.mean(comm_times)
        std_calc  = np.std(step_times)
        print(f"\n[Rang 1] Résumé | calc={mean_calc:.2f}±{std_calc:.2f} ms"
              f" | comm={mean_comm:.2f} ms | threads={n_threads}")

        n_label = filename.split("_")[-1]
        os.makedirs("results", exist_ok=True)
        out = f"results/step3_{n_label}_grid{Ni}x{Nj}x{Nk}_threads{n_threads}.txt"
        with open(out, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write(f"Benchmark : Étape 3 — MPI bench — {n_label} corps\n")
            f.write(f"Date      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Fichier   : {filename}  ({n_bodies} corps)\n")
            f.write(f"Grille    : {ncells}\n")
            f.write(f"NUMBA_NUM_THREADS : {n_threads}\n")
            f.write(f"Processus MPI : 2\n")
            f.write("-" * 60 + "\n")
            f.write("Pas | Calcul (ms) | Comm (ms)\n")
            for i, (tc2, tcomm) in enumerate(zip(step_times, comm_times)):
                f.write(f"  {i+1:3d} | {tc2:10.4f} | {tcomm:8.4f}\n")
            f.write("-" * 60 + "\n")
            f.write(f"Calc moy   : {mean_calc:.4f} ms  (σ={std_calc:.4f})\n")
            f.write(f"Comm moy   : {mean_comm:.4f} ms\n")
            f.write(f"Total/pas  : {mean_calc+mean_comm:.4f} ms\n")
            f.write("=" * 60 + "\n")
        print(f"[Rang 1] Résultats → {out}")

if __name__ == "__main__":
    main()
