"""
Étape 3 — Séparation affichage / calcul avec MPI (version complète avec SDL2)
==============================================================================
Architecture :
  - Processus 0 (rang 0)  : gère l'affichage SDL2+OpenGL via visualizer3d
  - Processus 1 (rang 1)  : effectue le calcul des trajectoires (Numba prange)

Communication :
  - Rang 1 envoie les positions à rang 0 à chaque pas de temps (comm.Send / comm.Recv)
  - Rang 0 envoie un signal "continuer" (ACK) ou "quitter" (si fenêtre fermée)

IMPORTANT : Le processus d'affichage (rang 0) ne fait PAS de calcul.
            Le processus de calcul (rang 1) ne crée PAS de fenêtre SDL.

Usage :
    mpirun -np 2 python3 step3_mpi_display.py data/galaxy_5000 0.001 20 20 1
    mpirun -np 2 python3 step3_mpi_display.py data/galaxy_1000 0.001 20 20 1

Notes macOS :
    Si SDL2 ne s'ouvre pas depuis mpirun, utiliser :
    NUMBA_NUM_THREADS=4 mpirun --oversubscribe -np 2 python3 step3_mpi_display.py data/galaxy_5000 0.001 20 20 1
"""

import numpy as np
import sys
import time
import os
from mpi4py import MPI
from numba import njit, prange

G = 1.560339e-13

# ---------------------------------------------------------------- #
#  Fonctions numba (identiques à l'étape 2 — parallel=True)        #
# ---------------------------------------------------------------- #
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
        index_in_cell = cell_start_indices[morse_idx] + current_counts[morse_idx]
        body_indices[index_in_cell] = ibody
        current_counts[morse_idx] += 1
    for i in range(len(cell_counts)):
        cell_mass = 0.0
        com_position = np.zeros(3, dtype=np.float32)
        start_idx = cell_start_indices[i]
        end_idx   = cell_start_indices[i+1]
        for j in range(start_idx, end_idx):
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
                    if (abs(ix-cell_idx[0]) > 2) or (abs(iy-cell_idx[1]) > 2) or (abs(iz-cell_idx[2]) > 2):
                        cell_com  = cell_com_positions[morse_idx]
                        cell_mass = cell_masses[morse_idx]
                        if cell_mass > 0.0:
                            direction = cell_com - pos
                            distance  = np.sqrt(direction[0]**2 + direction[1]**2 + direction[2]**2)
                            if distance > 1.E-10:
                                a[ibody,:] += G * direction[:] / (distance**3) * cell_mass
                    else:
                        start_idx = cell_start_indices[morse_idx]
                        end_idx   = cell_start_indices[morse_idx+1]
                        for j in range(start_idx, end_idx):
                            jbody = body_indices[j]
                            if jbody != ibody:
                                direction = positions[jbody] - pos
                                distance  = np.sqrt(direction[0]**2 + direction[1]**2 + direction[2]**2)
                                if distance > 1.E-10:
                                    a[ibody,:] += G * direction[:] / (distance**3) * masses[jbody]
    return a


class SpatialGrid:
    def __init__(self, positions, nb_cells_per_dim):
        self.min_bounds = np.min(positions, axis=0) - 1.E-6
        self.max_bounds = np.max(positions, axis=0) + 1.E-6
        self.n_cells    = np.array(nb_cells_per_dim)
        self.cell_size  = (self.max_bounds - self.min_bounds) / self.n_cells
        self.cell_start_indices = np.full(np.prod(self.n_cells)+1, -1, dtype=np.int64)
        self.body_indices       = np.empty(shape=(positions.shape[0],), dtype=np.int64)
        self.cell_masses        = np.zeros(shape=(np.prod(self.n_cells),), dtype=np.float32)
        self.cell_com_positions = np.zeros(shape=(np.prod(self.n_cells), 3), dtype=np.float32)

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


def generate_star_color(mass):
    if mass > 5.0:   return (150, 180, 255)
    elif mass > 2.0: return (255, 255, 255)
    elif mass >= 1.0:return (255, 255, 200)
    else:            return (255, 150, 100)


# ---------------------------------------------------------------- #
#  Main MPI                                                         #
# ---------------------------------------------------------------- #
def main():
    comm  = MPI.COMM_WORLD
    rank  = comm.Get_rank()
    nproc = comm.Get_size()

    if nproc != 2:
        if rank == 0:
            print("ERREUR : ce script doit être lancé avec exactement 2 processus MPI.")
            print("  -> mpirun -np 2 python3 step3_mpi_display.py ...")
        MPI.Finalize()
        sys.exit(1)

    # Arguments communs
    filename = sys.argv[1] if len(sys.argv) > 1 else "data/galaxy_1000"
    dt       = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001
    Ni       = int(sys.argv[3])   if len(sys.argv) > 3 else 20
    Nj       = int(sys.argv[4])   if len(sys.argv) > 4 else 20
    Nk       = int(sys.argv[5])   if len(sys.argv) > 5 else 1
    ncells   = (Ni, Nj, Nk)

    # Tags MPI
    TAG_POS  = 10  # Données de positions (rang 1 → rang 0)
    TAG_CTRL = 20  # Signal de contrôle : 1 = continuer, 0 = quitter (rang 0 → rang 1)

    # ============================================================
    #  PROCESSUS 0 : Affichage
    # ============================================================
    if rank == 0:
        import visualizer3d

        # Recevoir les métadonnées initiales depuis rang 1
        meta  = np.empty(1, dtype=np.int64)
        comm.Recv(meta, source=1, tag=0)
        n_bodies = int(meta[0])

        init_data = np.empty((n_bodies, 7), dtype=np.float32)  # pos(3)+mass(1)+col(3)
        comm.Recv(init_data, source=1, tag=1)

        positions    = init_data[:, :3].copy()
        masses       = init_data[:, 3].copy()
        colors_float = init_data[:, 4:7]
        colors  = [(int(r), int(g), int(b)) for r, g, b in colors_float * 255]
        max_mass = float(np.max(masses))

        # Boîtes englobantes (reçues séparément)
        box = np.empty((2, 3), dtype=np.float64)
        comm.Recv(box, source=1, tag=2)

        intensity = np.clip(masses / max_mass, 0.5, 1.0)
        visu = visualizer3d.Visualizer3D(
            positions, colors, intensity,
            [[box[0][0], box[1][0]], [box[0][1], box[1][1]], [box[0][2], box[1][2]]]
        )

        running = True
        new_pos = positions.copy()
        t_render_total = 0.0
        n_steps = 0

        while running:
            # Recevoir les nouvelles positions depuis le processus de calcul
            recv_buf = np.empty_like(positions)
            comm.Recv(recv_buf, source=1, tag=TAG_POS)

            t0 = time.perf_counter()
            visu.update_points(recv_buf)
            # Gestion des événements SDL et rendu
            running_sdl = visu._handle_events()
            visu._render()
            t_render_total += time.perf_counter() - t0
            n_steps += 1

            # Envoyer ACK ou signal de sortie
            ctrl = np.array([1 if running_sdl else 0], dtype=np.int32)
            comm.Send(ctrl, dest=1, tag=TAG_CTRL)
            running = bool(running_sdl)

        visu.cleanup()
        if n_steps > 0:
            print(f"\n[Rang 0] Temps d'affichage moyen : {t_render_total/n_steps*1000:.2f} ms/pas ({n_steps} pas)")

    # ============================================================
    #  PROCESSUS 1 : Calcul
    # ============================================================
    else:  # rank == 1
        system = NBodySystem(filename, ncells_per_dir=ncells)
        n_bodies = system.positions.shape[0]

        # Warm-up JIT
        print(f"[Rang 1] Warm-up JIT (1 pas)...")
        system.step(dt)
        print(f"[Rang 1] Warm-up terminé. N_bodies={n_bodies}")

        # Envoyer les métadonnées initiales au processus d'affichage
        meta = np.array([n_bodies], dtype=np.int64)
        comm.Send(meta, dest=0, tag=0)

        colors_f = np.array([[r/255., g/255., b/255.]
                              for r, g, b in [generate_star_color(m)
                                              for m in system.masses.tolist()]], dtype=np.float32)
        init_data = np.concatenate([system.positions,
                                    system.masses[:, np.newaxis],
                                    colors_f], axis=1)
        comm.Send(init_data.astype(np.float32), dest=0, tag=1)
        comm.Send(system.box.astype(np.float64), dest=0, tag=2)

        # Boucle de simulation
        running  = True
        step_times = []
        ctrl = np.empty(1, dtype=np.int32)

        while running:
            t0  = time.perf_counter()
            pos = system.step(dt)
            t1  = time.perf_counter()
            step_times.append((t1 - t0) * 1000.0)

            # Envoyer les positions au processus d'affichage
            comm.Send(pos.copy(), dest=0, tag=TAG_POS)

            # Attendre l'ACK de l'affichage
            comm.Recv(ctrl, source=0, tag=TAG_CTRL)
            running = bool(ctrl[0])

        # Résumé
        if step_times:
            mean_t = np.mean(step_times[1:]) if len(step_times) > 1 else step_times[0]
            std_t  = np.std(step_times[1:])  if len(step_times) > 1 else 0.0
            n_threads = os.environ.get('NUMBA_NUM_THREADS', 'auto')
            print(f"\n[Rang 1] Temps de calcul moyen : {mean_t:.2f} ± {std_t:.2f} ms/pas "
                  f"({len(step_times)} pas, threads={n_threads})")


if __name__ == "__main__":
    main()
