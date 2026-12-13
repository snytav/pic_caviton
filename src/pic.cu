// ============================================================================
//  pic.cu -- 2D3V electrostatic PIC code for beam-driven Langmuir turbulence
//            and caviton physics in a flux-tube geometry.
//
//  Implements the baseline model of Section 4 of caviton.tex:
//    * 2D3V electrostatic PIC (x transverse periodic, z axial open)
//    * Boris rotation in B0 = B0 zhat
//    * Spectral Poisson solve: FFT along x, tridiagonal solve along z
//    * Background electrons, ions, and an injected relativistic electron beam
//    * Open axial reservoirs, damping buffer, beam injection at z=0
//    * MPI domain decomposition (2D Cartesian) + CUDA particle kernels
//    * Diagnostics: field energetics, spectra, caviton census, heat flux,
//      beam angular spread, electron velocity distributions, snapshots
//
//  Units: lengths in lambda_De0, time in 1/omega_pe0, velocity in v_Te0,
//         potential in T_e0/e, density in n0.
//
//  Notes:
//    * Fields are replicated on every rank (reference/scoping implementation).
//      Charge is deposited locally and MPI_Allreduce'd; the Poisson solve is
//      then repeated identically on all ranks.  The production upgrade is a
//      2D pencil transpose solver.
//    * Particle migration is staged through the host.  For nranks==1 the
//      boundary filter runs entirely on the GPU.  A production upgrade is a
//      GPU compaction + GPU-aware MPI exchange.
//    * HDF5 is not installed on the target test machine, so snapshots use a
//      small documented binary format (see tools/read_snapshot.py).
//
//  Build: see Makefile.   Run: mpirun -np <px*pz> ./pic configs/<file>.cfg
// ============================================================================

#include <mpi.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do {                                                     \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error '%s' at %s:%d\n",                          \
                cudaGetErrorString(e_), __FILE__, __LINE__);                   \
        MPI_Abort(MPI_COMM_WORLD, 1);                                          \
    }                                                                          \
} while (0)

#define CUFFT_CHECK(x) do {                                                    \
    cufftResult e_ = (x);                                                      \
    if (e_ != CUFFT_SUCCESS) {                                                 \
        fprintf(stderr, "cuFFT error %d at %s:%d\n", (int)e_,                  \
                __FILE__, __LINE__);                                           \
        MPI_Abort(MPI_COMM_WORLD, 1);                                          \
    }                                                                          \
} while (0)

#define MPI_CHECK(x) do {                                                      \
    int e_ = (x);                                                              \
    if (e_ != MPI_SUCCESS) {                                                   \
        fprintf(stderr, "MPI error %d at %s:%d\n", e_, __FILE__, __LINE__);    \
        MPI_Abort(MPI_COMM_WORLD, 1);                                          \
    }                                                                          \
} while (0)

static constexpr double PI = 3.14159265358979323846264338327950288;

// Create a directory path recursively without std::filesystem, so that the
// code still builds with older host compilers found on cluster login nodes.
static void make_directories(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    size_t i = 0;
    if (path[0] == '/') {
        cur = "/";
        i = 1;
    }
    for (; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/') {
            if (!cur.empty() && cur != "/") {
                if (mkdir(cur.c_str(), 0777) != 0 && errno != EEXIST) {
                    fprintf(stderr, "Cannot create directory %s: %s\n",
                            cur.c_str(), std::strerror(errno));
                    MPI_Abort(MPI_COMM_WORLD, 5);
                }
            }
            if (i < path.size()) cur.push_back('/');
        } else {
            cur.push_back(path[i]);
        }
    }
}

// ----------------------------------------------------------------------------
//  Configuration
// ----------------------------------------------------------------------------
struct Config {
    int nx = 64;
    int nz = 65;
    double dx = 0.5;
    double dz = 0.5;
    int nsteps = 200;
    double dt = 0.05;
    int ppc = 16;               // macroparticles per cell per unit density

    double mass_ratio = 1836.0; // m_i/m_e
    double ion_charge  = 1.0;
    double ti_ratio    = 0.1;   // T_i/T_e

    double b_field = 0.0;       // Omega_ce / omega_pe

    bool   beam_enable = false;
    bool   beam_preload = false;
    double beam_density = 0.01; // n_b/n_0
    double beam_v = 20.0;       // v_b / v_Te0
    double beam_dtheta = 0.05;  // rad

    bool   reservoirs = true;
    double t_left = 1.0;
    double t_right = 1.0;
    double phi_left = 0.0;
    double phi_right = 0.0;

    double buffer_width = 0.0;  // in lambda_De
    double damp_rate = 0.0;     // velocity damping rate in buffer

    // Caviton census.  The density field is smoothed over a 3x3 stencil and
    // compared to the local (x-averaged) background; a census hit must be a
    // strict local minimum, deeper than both a relative depth and a multiple
    // of the local density rms, and sit in a strong field.
    double caviton_depth = 0.20; // relative depletion vs. row background
    double caviton_noise = 3.0;  // minimum depletion in local rms units
    double caviton_field = 0.20; // |E| threshold

    // Window (in diagnostic samples) for the phase-averaged W/nTe.  0 selects
    // one plasma period, 2*pi/(dt*diag_every), automatically.
    int w_avg_samples = 0;

    int px = 1;
    int pz = 1;

    bool ion_mobile = true;
    bool neutralize_initial = true;
    bool z_periodic = false;

    std::string init_mode = "uniform"; // uniform | gradient | langmuir
    double langmuir_amplitude = 0.02;
    int    langmuir_mode = 1;

    int seed = 12345;
    int diag_every = 10;
    int snapshot_every = 100;
    int sort_every = 0;

    std::string outdir = "out";
};

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static bool parse_bool(const std::string& v) {
    return (v == "1" || v == "true" || v == "yes" || v == "on");
}

static Config read_config(const std::string& path) {
    Config c;
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "Cannot open config file: %s\n", path.c_str());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    std::string line;
    while (std::getline(in, line)) {
        size_t h = line.find('#');
        if (h != std::string::npos) line = line.substr(0, h);
        line = trim(line);
        if (line.empty()) continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (k == "nx") c.nx = std::stoi(v);
        else if (k == "nz") c.nz = std::stoi(v);
        else if (k == "dx") c.dx = std::stod(v);
        else if (k == "dz") c.dz = std::stod(v);
        else if (k == "nsteps") c.nsteps = std::stoi(v);
        else if (k == "dt") c.dt = std::stod(v);
        else if (k == "ppc") c.ppc = std::stoi(v);
        else if (k == "mass_ratio") c.mass_ratio = std::stod(v);
        else if (k == "ion_charge") c.ion_charge = std::stod(v);
        else if (k == "ti_ratio") c.ti_ratio = std::stod(v);
        else if (k == "b_field") c.b_field = std::stod(v);
        else if (k == "beam_enable") c.beam_enable = parse_bool(v);
        else if (k == "beam_preload") c.beam_preload = parse_bool(v);
        else if (k == "beam_density") c.beam_density = std::stod(v);
        else if (k == "beam_v") c.beam_v = std::stod(v);
        else if (k == "beam_dtheta") c.beam_dtheta = std::stod(v);
        else if (k == "reservoirs") c.reservoirs = parse_bool(v);
        else if (k == "t_left") c.t_left = std::stod(v);
        else if (k == "t_right") c.t_right = std::stod(v);
        else if (k == "phi_left") c.phi_left = std::stod(v);
        else if (k == "phi_right") c.phi_right = std::stod(v);
        else if (k == "buffer_width") c.buffer_width = std::stod(v);
        else if (k == "damp_rate") c.damp_rate = std::stod(v);
        else if (k == "caviton_depth") c.caviton_depth = std::stod(v);
        else if (k == "caviton_noise") c.caviton_noise = std::stod(v);
        else if (k == "caviton_field") c.caviton_field = std::stod(v);
        else if (k == "w_avg_samples") c.w_avg_samples = std::stoi(v);
        else if (k == "px") c.px = std::stoi(v);
        else if (k == "pz") c.pz = std::stoi(v);
        else if (k == "ion_mobile") c.ion_mobile = parse_bool(v);
        else if (k == "neutralize_initial") c.neutralize_initial = parse_bool(v);
        else if (k == "z_periodic") c.z_periodic = parse_bool(v);
        else if (k == "init_mode") c.init_mode = v;
        else if (k == "langmuir_amplitude") c.langmuir_amplitude = std::stod(v);
        else if (k == "langmuir_mode") c.langmuir_mode = std::stoi(v);
        else if (k == "seed") c.seed = std::stoi(v);
        else if (k == "diag_every") c.diag_every = std::stoi(v);
        else if (k == "snapshot_every") c.snapshot_every = std::stoi(v);
        else if (k == "sort_every") c.sort_every = std::stoi(v);
        else if (k == "outdir") c.outdir = v;
        else {
            fprintf(stderr, "Warning: unknown config key '%s'\n", k.c_str());
        }
    }
    if (c.nx < 8 || c.nz < 3) {
        fprintf(stderr, "Grid too small: nx=%d nz=%d\n", c.nx, c.nz);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    if (c.dx <= 0.0 || c.dz <= 0.0 || c.dt <= 0.0) {
        fprintf(stderr, "dx, dz, dt must be positive\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    return c;
}

// ----------------------------------------------------------------------------
//  Domain decomposition
// ----------------------------------------------------------------------------
struct Grid {
    int Nx = 0, Nz = 0;
    double dx = 0, dz = 0;
    double Lx = 0, Lz = 0;
    int px = 1, pz = 1;
    int rank = 0, nranks = 1;
    int coord_x = 0, coord_z = 0;
    int local_nx = 0, local_nz = 0;
    double x0 = 0, x1 = 0, z0 = 0, z1 = 0;
    int dims[2] = {1, 1};
    int periods[2] = {0, 0};
    int coords[2] = {0, 0};
    MPI_Comm comm = MPI_COMM_NULL;
    size_t nfield = 0;
};

static void setup_grid(Grid& g, const Config& c, int world_rank, int world_size) {
    (void)world_rank;
    g.Nx = c.nx;
    g.Nz = c.nz;
    g.dx = c.dx;
    g.dz = c.dz;
    g.Lx = g.Nx * g.dx;
    g.Lz = (g.Nz - 1) * g.dz;
    g.px = c.px;
    g.pz = c.pz;
    if (g.px * g.pz != world_size) {
        fprintf(stderr, "px*pz=%d must equal MPI size=%d\n", g.px * g.pz,
                world_size);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    if (g.Nx % g.px != 0 || (g.Nz - 1) % g.pz != 0) {
        fprintf(stderr, "Nx=%d must divide px=%d and Nz-1=%d must divide pz=%d\n",
                g.Nx, g.px, g.Nz - 1, g.pz);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    g.dims[0] = g.px;
    g.dims[1] = g.pz;
    g.periods[0] = 0; // x periodicity is applied manually (wrap)
    g.periods[1] = 0; // open axial direction
    MPI_CHECK(MPI_Cart_create(MPI_COMM_WORLD, 2, g.dims, g.periods, 0,
                              &g.comm));
    MPI_CHECK(MPI_Comm_rank(g.comm, &g.rank));
    MPI_CHECK(MPI_Comm_size(g.comm, &g.nranks));
    MPI_CHECK(MPI_Cart_coords(g.comm, g.rank, 2, g.coords));
    g.coord_x = g.coords[0];
    g.coord_z = g.coords[1];
    g.local_nx = g.Nx / g.px;
    g.local_nz = (g.Nz - 1) / g.pz;
    g.x0 = g.coord_x * g.local_nx * g.dx;
    g.x1 = g.x0 + g.local_nx * g.dx;
    g.z0 = g.coord_z * g.local_nz * g.dz;
    g.z1 = g.z0 + g.local_nz * g.dz;
    g.nfield = (size_t)g.Nx * (size_t)g.Nz;
}

// ----------------------------------------------------------------------------
//  Particle species
// ----------------------------------------------------------------------------
struct Species {
    std::string name;
    double charge = 0.0;       // in units of e
    double mass_ratio = 1.0;   // m/m_e
    double density = 1.0;      // n/n0
    double t_ratio = 1.0;      // T/T_e0
    double drift[3] = {0, 0, 0};
    double weight = 1.0;       // real particles per macro (per unit y)
    bool is_beam = false;
    bool is_background = false;

    float *d_x = nullptr, *d_z = nullptr;
    float *d_vx = nullptr, *d_vy = nullptr, *d_vz = nullptr;
    float *s_x = nullptr, *s_z = nullptr;   // scratch for GPU compaction
    float *s_vx = nullptr, *s_vy = nullptr, *s_vz = nullptr;
    int n = 0;
    int cap = 0;
};

static void free_species(Species& s) {
    if (s.d_x) cudaFree(s.d_x);
    if (s.d_z) cudaFree(s.d_z);
    if (s.d_vx) cudaFree(s.d_vx);
    if (s.d_vy) cudaFree(s.d_vy);
    if (s.d_vz) cudaFree(s.d_vz);
    if (s.s_x) cudaFree(s.s_x);
    if (s.s_z) cudaFree(s.s_z);
    if (s.s_vx) cudaFree(s.s_vx);
    if (s.s_vy) cudaFree(s.s_vy);
    if (s.s_vz) cudaFree(s.s_vz);
    s.d_x = s.d_z = s.d_vx = s.d_vy = s.d_vz = nullptr;
    s.s_x = s.s_z = s.s_vx = s.s_vy = s.s_vz = nullptr;
    s.n = s.cap = 0;
}

static void alloc_storage(Species& s, int cap) {
    cap = std::max(cap, 1);
    size_t bytes = (size_t)cap * sizeof(float);
    CUDA_CHECK(cudaMalloc(&s.d_x, bytes));
    CUDA_CHECK(cudaMalloc(&s.d_z, bytes));
    CUDA_CHECK(cudaMalloc(&s.d_vx, bytes));
    CUDA_CHECK(cudaMalloc(&s.d_vy, bytes));
    CUDA_CHECK(cudaMalloc(&s.d_vz, bytes));
    CUDA_CHECK(cudaMalloc(&s.s_x, bytes));
    CUDA_CHECK(cudaMalloc(&s.s_z, bytes));
    CUDA_CHECK(cudaMalloc(&s.s_vx, bytes));
    CUDA_CHECK(cudaMalloc(&s.s_vy, bytes));
    CUDA_CHECK(cudaMalloc(&s.s_vz, bytes));
    s.cap = cap;
    s.n = 0;
}

static void ensure_capacity(Species& s, int need) {
    if (need <= s.cap) return;
    int newcap = std::max(need, (int)(s.cap * 1.5) + 1024);
    size_t bytes = (size_t)newcap * sizeof(float);
    float *nx = nullptr, *nz = nullptr, *nvx = nullptr, *nvy = nullptr,
          *nvz = nullptr;
    float *sx = nullptr, *sz = nullptr, *svx = nullptr, *svy = nullptr,
          *svz = nullptr;
    CUDA_CHECK(cudaMalloc(&nx, bytes));
    CUDA_CHECK(cudaMalloc(&nz, bytes));
    CUDA_CHECK(cudaMalloc(&nvx, bytes));
    CUDA_CHECK(cudaMalloc(&nvy, bytes));
    CUDA_CHECK(cudaMalloc(&nvz, bytes));
    CUDA_CHECK(cudaMalloc(&sx, bytes));
    CUDA_CHECK(cudaMalloc(&sz, bytes));
    CUDA_CHECK(cudaMalloc(&svx, bytes));
    CUDA_CHECK(cudaMalloc(&svy, bytes));
    CUDA_CHECK(cudaMalloc(&svz, bytes));
    if (s.n > 0) {
        size_t b = (size_t)s.n * sizeof(float);
        CUDA_CHECK(cudaMemcpy(nx, s.d_x, b, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(nz, s.d_z, b, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(nvx, s.d_vx, b, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(nvy, s.d_vy, b, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(nvz, s.d_vz, b, cudaMemcpyDeviceToDevice));
    }
    if (s.d_x) cudaFree(s.d_x);
    if (s.d_z) cudaFree(s.d_z);
    if (s.d_vx) cudaFree(s.d_vx);
    if (s.d_vy) cudaFree(s.d_vy);
    if (s.d_vz) cudaFree(s.d_vz);
    if (s.s_x) cudaFree(s.s_x);
    if (s.s_z) cudaFree(s.s_z);
    if (s.s_vx) cudaFree(s.s_vx);
    if (s.s_vy) cudaFree(s.s_vy);
    if (s.s_vz) cudaFree(s.s_vz);
    s.d_x = nx; s.d_z = nz; s.d_vx = nvx; s.d_vy = nvy; s.d_vz = nvz;
    s.s_x = sx; s.s_z = sz; s.s_vx = svx; s.s_vy = svy; s.s_vz = svz;
    s.cap = newcap;
}

static void upload_host(Species& s, const std::vector<float>& x,
                        const std::vector<float>& z,
                        const std::vector<float>& vx,
                        const std::vector<float>& vy,
                        const std::vector<float>& vz) {
    int n = (int)x.size();
    // Reserve headroom so the first reservoir/beam append does not trigger a
    // full reallocation of the five state and five scratch arrays.
    ensure_capacity(s, n + std::max(n / 8, 1024));
    if (n > 0) {
        size_t b = (size_t)n * sizeof(float);
        CUDA_CHECK(cudaMemcpy(s.d_x, x.data(), b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.d_z, z.data(), b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.d_vx, vx.data(), b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.d_vy, vy.data(), b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.d_vz, vz.data(), b, cudaMemcpyHostToDevice));
    }
    s.n = n;
}

static void append_host(Species& s, const std::vector<float>& x,
                        const std::vector<float>& z,
                        const std::vector<float>& vx,
                        const std::vector<float>& vy,
                        const std::vector<float>& vz) {
    int m = (int)x.size();
    if (m <= 0) return;
    ensure_capacity(s, s.n + m);
    size_t b = (size_t)m * sizeof(float);
    CUDA_CHECK(cudaMemcpy(s.d_x + s.n, x.data(), b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_z + s.n, z.data(), b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_vx + s.n, vx.data(), b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_vy + s.n, vy.data(), b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_vz + s.n, vz.data(), b, cudaMemcpyHostToDevice));
    s.n += m;
}

static void download_species(const Species& s, std::vector<float>& x,
                             std::vector<float>& z,
                             std::vector<float>& vx,
                             std::vector<float>& vy,
                             std::vector<float>& vz) {
    int n = s.n;
    x.resize(n); z.resize(n); vx.resize(n); vy.resize(n); vz.resize(n);
    if (n > 0) {
        size_t b = (size_t)n * sizeof(float);
        CUDA_CHECK(cudaMemcpy(x.data(), s.d_x, b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(z.data(), s.d_z, b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vx.data(), s.d_vx, b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vy.data(), s.d_vy, b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vz.data(), s.d_vz, b, cudaMemcpyDeviceToHost));
    }
}

static void global_sum_array(const Grid& g, double* d, size_t n) {
    if (g.nranks == 1 || n == 0) return;
    if (n > (size_t)INT32_MAX) {
        fprintf(stderr, "global_sum_array: array too large\n");
        MPI_Abort(MPI_COMM_WORLD, 4);
    }
    std::vector<double> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(double),
                          cudaMemcpyDeviceToHost));
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, h.data(), (int)n, MPI_DOUBLE,
                            MPI_SUM, g.comm));
    CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(double),
                          cudaMemcpyHostToDevice));
}

static double compensate_sum(const std::vector<double>& v) {
    double s = 0.0, c = 0.0;
    for (double x : v) {
        double y = x - c;
        double t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return s;
}

// ----------------------------------------------------------------------------
//  CUDA kernels
// ----------------------------------------------------------------------------
__global__ void deposit_kernel(const float* __restrict__ x,
                               const float* __restrict__ z,
                               int n, double charge, double weight,
                               double* __restrict__ rho,
                               int Nx, int Nz, double dx, double dz,
                               int z_periodic) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    double gx = (double)x[p] / dx;
    double gz = (double)z[p] / dz;
    int i = (int)floor(gx);
    double fx = gx - i;
    i = ((i % Nx) + Nx) % Nx;
    int j = (int)floor(gz);
    int jp;
    if (z_periodic) {
        j = ((j % Nz) + Nz) % Nz;
        jp = (j + 1) % Nz;
    } else {
        if (j < 0 || j > Nz - 2) return;
        jp = j + 1;
    }
    double fz = gz - (double)j;
    double q = charge * weight / (dx * dz);
    int ip = (i + 1) % Nx;
    atomicAdd(&rho[j * Nx + i],        q * (1.0 - fx) * (1.0 - fz));
    atomicAdd(&rho[jp * Nx + i],       q * (1.0 - fx) * fz);
    atomicAdd(&rho[j * Nx + ip],       q * fx * (1.0 - fz));
    atomicAdd(&rho[jp * Nx + ip],      q * fx * fz);
}

__global__ void push_kernel(float* __restrict__ x, float* __restrict__ z,
                            float* __restrict__ vx, float* __restrict__ vy,
                            float* __restrict__ vz, int n,
                            const double* __restrict__ Ex,
                            const double* __restrict__ Ez,
                            int Nx, int Nz, double dx, double dz,
                            double qm, double b, double dt,
                            double Lz, double buffer, double damp,
                            int z_periodic) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;

    double xx = (double)x[p];
    double zz = (double)z[p];
    double gx = xx / dx;
    double gz = zz / dz;
    int i = (int)floor(gx);
    double fx = gx - i;
    i = ((i % Nx) + Nx) % Nx;
    int j = (int)floor(gz);
    int jp;
    if (z_periodic) {
        j = ((j % Nz) + Nz) % Nz;
        jp = (j + 1) % Nz;
    } else {
        if (j < 0) j = 0;
        if (j > Nz - 2) j = Nz - 2;
        jp = j + 1;
    }
    double fz = gz - (double)j;
    int ip = (i + 1) % Nx;

    double w00 = (1.0 - fx) * (1.0 - fz);
    double w01 = (1.0 - fx) * fz;
    double w10 = fx * (1.0 - fz);
    double w11 = fx * fz;
    double ex = w00 * Ex[j * Nx + i]  + w10 * Ex[j * Nx + ip]
              + w01 * Ex[jp * Nx + i] + w11 * Ex[jp * Nx + ip];
    double ez = w00 * Ez[j * Nx + i]  + w10 * Ez[j * Nx + ip]
              + w01 * Ez[jp * Nx + i] + w11 * Ez[jp * Nx + ip];

    double vxp = (double)vx[p];
    double vyp = (double)vy[p];
    double vzp = (double)vz[p];

    // Boris rotation: half electric kick, rotation about B0 z, half kick.
    double half = 0.5 * dt;
    vxp += qm * ex * half;
    vzp += qm * ez * half;
    double tz = qm * b * half;
    double vprime_x = vxp + vyp * tz;
    double vprime_y = vyp - vxp * tz;
    double s = 2.0 * tz / (1.0 + tz * tz);
    double vpp_x = vxp + vprime_y * s;
    double vpp_y = vyp - vprime_x * s;
    vxp = vpp_x + qm * ex * half;
    vyp = vpp_y;
    vzp = vzp + qm * ez * half;

    xx += vxp * dt;
    zz += vzp * dt;

    // Simple absorptive buffer: damp velocity near axial ends.
    if (buffer > 0.0 && (zz < buffer || zz > Lz - buffer)) {
        double f = 1.0 - damp * dt;
        if (f < 0.0) f = 0.0;
        vxp *= f;
        vyp *= f;
        vzp *= f;
    }

    x[p] = (float)xx;
    z[p] = (float)zz;
    vx[p] = (float)vxp;
    vy[p] = (float)vyp;
    vz[p] = (float)vzp;
}

__global__ void filter_kernel(const float* __restrict__ x,
                              const float* __restrict__ z,
                              const float* __restrict__ vx,
                              const float* __restrict__ vy,
                              const float* __restrict__ vz, int n,
                              float* __restrict__ ox, float* __restrict__ oz,
                              float* __restrict__ ovx, float* __restrict__ ovy,
                              float* __restrict__ ovz, int* counter,
                              double Lx, double Lz, int z_periodic) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    double zz = (double)z[p];
    if (z_periodic) {
        zz -= Lz * floor(zz / Lz);
    } else {
        if (zz < 0.0 || zz >= Lz) return;
    }
    double xx = (double)x[p];
    xx -= Lx * floor(xx / Lx);
    int k = atomicAdd(counter, 1);
    ox[k] = (float)xx;
    oz[k] = (float)zz;
    ovx[k] = vx[p];
    ovy[k] = vy[p];
    ovz[k] = vz[p];
}

__global__ void fill_complex_kernel(const double* __restrict__ r,
                                    cufftDoubleComplex* __restrict__ z,
                                    size_t n, double offset) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    z[i].x = r[i] - offset;
    z[i].y = 0.0;
}

__global__ void tridiag_solve_kernel(
        const cufftDoubleComplex* __restrict__ rhoH,
        cufftDoubleComplex* __restrict__ phiH,
        double* __restrict__ cp, cufftDoubleComplex* __restrict__ dp,
        int Nx, int Nz, double Lx, double dz,
        double phiL, double phiR) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= Nx) return;

    int mm = (m <= Nx / 2) ? m : (m - Nx);
    double kx = 2.0 * PI * (double)mm / Lx;
    double k2 = kx * kx;
    double a = -1.0 / (dz * dz);
    double b = 2.0 / (dz * dz) + k2;
    double c = -1.0 / (dz * dz);

    // Unnormalized forward FFT: a constant phiL maps to Nx*phiL at k=0.
    double bc0 = (m == 0) ? (double)Nx * phiL : 0.0;
    double bc1 = (m == 0) ? (double)Nx * phiR : 0.0;

    int N = Nz - 2;
    if (N <= 0) {
        phiH[m].x = bc0; phiH[m].y = 0.0;
        phiH[(Nz - 1) * Nx + m].x = bc1;
        phiH[(Nz - 1) * Nx + m].y = 0.0;
        return;
    }

    double cp_prev = 0.0;
    cufftDoubleComplex dp_prev;
    dp_prev.x = 0.0; dp_prev.y = 0.0;
    for (int jj = 0; jj < N; ++jj) {
        int j = jj + 1;
        cufftDoubleComplex rhs = rhoH[j * Nx + m];
        if (jj == 0) rhs.x -= a * bc0;
        if (jj == N - 1) rhs.x -= c * bc1;
        double denom = b - a * cp_prev;
        double cpi = c / denom;
        cufftDoubleComplex dpi;
        dpi.x = (rhs.x - a * dp_prev.x) / denom;
        dpi.y = (rhs.y - a * dp_prev.y) / denom;
        cp[j * Nx + m] = cpi;
        dp[j * Nx + m] = dpi;
        cp_prev = cpi;
        dp_prev = dpi;
    }

    cufftDoubleComplex xnext;
    xnext.x = bc1; xnext.y = 0.0;
    for (int j = Nz - 2; j >= 1; --j) {
        double cpi = cp[j * Nx + m];
        cufftDoubleComplex dpi = dp[j * Nx + m];
        cufftDoubleComplex xj;
        xj.x = dpi.x - cpi * xnext.x;
        xj.y = dpi.y - cpi * xnext.y;
        phiH[j * Nx + m] = xj;
        xnext = xj;
    }
    phiH[m].x = bc0; phiH[m].y = 0.0;
    phiH[(Nz - 1) * Nx + m].x = bc1;
    phiH[(Nz - 1) * Nx + m].y = 0.0;
}

__global__ void phi_from_hat_kernel(const cufftDoubleComplex* __restrict__ h,
                                    double* __restrict__ phi, size_t n,
                                    double norm) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    phi[i] = h[i].x / norm;
}

__global__ void poisson_divide_kernel(cufftDoubleComplex* __restrict__ h,
                                   int Nx, int Nz, double Lx, double Lz) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= Nx || j >= Nz) return;
    int mm = (m <= Nx / 2) ? m : (m - Nx);
    int nn = (j <= Nz / 2) ? j : (j - Nz);
    double kx = 2.0 * PI * (double)mm / Lx;
    double kz = 2.0 * PI * (double)nn / Lz;
    double den = kx * kx + kz * kz;
    size_t idx = (size_t)j * Nx + m;
    if (den < 1e-30) {
        h[idx].x = 0.0;
        h[idx].y = 0.0;
    } else {
        h[idx].x /= den;
        h[idx].y /= den;
    }
}

__global__ void compute_E_kernel(const double* __restrict__ phi,
                                 double* __restrict__ Ex,
                                 double* __restrict__ Ez,
                                 int Nx, int Nz, double dx, double dz,
                                 int z_periodic) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Nx || j >= Nz) return;
    int ip = (i + 1) % Nx;
    int im = (i - 1 + Nx) % Nx;
    size_t idx = (size_t)j * Nx + i;
    Ex[idx] = -(phi[j * Nx + ip] - phi[j * Nx + im]) / (2.0 * dx);
    double ez;
    if (z_periodic) {
        int jp = (j + 1) % Nz;
        int jm = (j - 1 + Nz) % Nz;
        ez = -(phi[jp * Nx + i] - phi[jm * Nx + i]) / (2.0 * dz);
    } else if (j == 0) {
        ez = -(phi[(j + 1) * Nx + i] - phi[j * Nx + i]) / dz;
    } else if (j == Nz - 1) {
        ez = -(phi[j * Nx + i] - phi[(j - 1) * Nx + i]) / dz;
    } else {
        ez = -(phi[(j + 1) * Nx + i] - phi[(j - 1) * Nx + i]) / (2.0 * dz);
    }
    Ez[idx] = ez;
}

__global__ void field_stats_kernel(const double* __restrict__ Ex,
                                   const double* __restrict__ Ez,
                                   size_t n, double* sumE2,
                                   unsigned long long* maxbits) {
    __shared__ double ssum[256];
    __shared__ unsigned long long smax[256];
    int tid = threadIdx.x;
    double local = 0.0;
    unsigned long long lmax = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n;
         i += (size_t)blockDim.x * gridDim.x) {
        double ex = Ex[i];
        double ez = Ez[i];
        local += ex * ex + ez * ez;
        unsigned long long bx = (unsigned long long)__double_as_longlong(fabs(ex));
        unsigned long long bz = (unsigned long long)__double_as_longlong(fabs(ez));
        if (bx > lmax) lmax = bx;
        if (bz > lmax) lmax = bz;
    }
    ssum[tid] = local;
    smax[tid] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            ssum[tid] += ssum[tid + s];
            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(sumE2, ssum[0]);
        atomicMax(maxbits, smax[0]);
    }
}

__global__ void species_stats_kernel(const float* __restrict__ vx,
                                     const float* __restrict__ vy,
                                     const float* __restrict__ vz, int n,
                                     double mass, double weight,
                                     double* kin, double* qz) {
    __shared__ double sk[256];
    __shared__ double sq[256];
    int tid = threadIdx.x;
    double lk = 0.0, lq = 0.0;
    for (int p = blockIdx.x * blockDim.x + tid; p < n;
         p += blockDim.x * gridDim.x) {
        double x = vx[p], y = vy[p], z = vz[p];
        double v2 = x * x + y * y + z * z;
        double e = 0.5 * mass * v2 * weight;
        lk += e;
        lq += e * z;
    }
    sk[tid] = lk;
    sq[tid] = lq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sk[tid] += sk[tid + s];
            sq[tid] += sq[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(kin, sk[0]);
        atomicAdd(qz, sq[0]);
    }
}

__global__ void power_kernel(const cufftDoubleComplex* __restrict__ h,
                             double* __restrict__ power, int Nx, int Nz) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= Nx) return;
    double s = 0.0;
    for (int j = 0; j < Nz; ++j) {
        cufftDoubleComplex v = h[j * Nx + m];
        s += v.x * v.x + v.y * v.y;
    }
    power[m] = s / (double)Nz;
}


__device__ __forceinline__ void atomicMinDouble(double* addr, double val) {
    unsigned long long* a = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *a;
    for (;;) {
        double oldv = __longlong_as_double(old);
        if (val >= oldv) break;
        unsigned long long assumed = old;
        old = atomicCAS(a, assumed, (unsigned long long)__double_as_longlong(val));
        if (old == assumed) break;
    }
}

__global__ void smooth_density_kernel(const double* __restrict__ ne,
                                      double* __restrict__ nes,
                                      int Nx, int Nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Nx || j >= Nz) return;
    int im = (i - 1 + Nx) % Nx;
    int ip = (i + 1) % Nx;
    int jm = (j > 0) ? j - 1 : 0;
    int jp = (j < Nz - 1) ? j + 1 : Nz - 1;
    double s = 0.0;
    for (int jj = jm; jj <= jp; ++jj) {
        const double* row = ne + (size_t)jj * Nx;
        s += row[im] + row[i] + row[ip];
    }
    int cnt = 3 * (jp - jm + 1);
    nes[(size_t)j * Nx + i] = s / (double)cnt;
}

// Per-row mean and rms of the smoothed density.  One CUDA block per z row.
__global__ void row_mean_rms_kernel(const double* __restrict__ nes,
                                    double* __restrict__ bg,
                                    double* __restrict__ sd,
                                    int Nx, int Nz) {
    int j = blockIdx.x;
    if (j >= Nz) return;
    __shared__ double ssum[256];
    __shared__ double ssq[256];
    int tid = threadIdx.x;
    double sum = 0.0, sq = 0.0;
    const double* row = nes + (size_t)j * Nx;
    for (int i = tid; i < Nx; i += blockDim.x) {
        double v = row[i];
        sum += v;
        sq += v * v;
    }
    ssum[tid] = sum;
    ssq[tid] = sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            ssum[tid] += ssum[tid + s];
            ssq[tid] += ssq[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double m = ssum[0] / (double)Nx;
        double var = ssq[0] / (double)Nx - m * m;
        bg[j] = m;
        sd[j] = sqrt(var > 0.0 ? var : 0.0);
    }
}

// Census on the smoothed density.  A hit is a strict 4-neighbour minimum that
// is deeper than max(caviton_depth*bg, caviton_noise*sd) below the local
// background, with |E| above caviton_field.  This suppresses shot-noise minima
// that the raw-cell detector counted as cavitons.
__global__ void caviton_census_kernel(const double* __restrict__ nes,
                                      const double* __restrict__ bg,
                                      const double* __restrict__ sd,
                                      const double* __restrict__ Ex,
                                      const double* __restrict__ Ez,
                                      int Nx, int Nz, double depth_thr,
                                      double noise_k, double field_thr,
                                      int* count, double* min_depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Nx || j >= Nz) return;
    if (j < 1 || j > Nz - 2) return;
    size_t idx = (size_t)j * Nx + i;
    double n0 = nes[idx];
    int ip = (i + 1) % Nx;
    int im = (i - 1 + Nx) % Nx;
    bool is_min = (n0 < nes[j * Nx + ip]) && (n0 < nes[j * Nx + im])
               && (n0 < nes[(j + 1) * Nx + i])
               && (n0 < nes[(j - 1) * Nx + i]);
    double depth = bg[j] - n0;
    double need = fmax(depth_thr * bg[j], noise_k * sd[j]);
    double e2 = Ex[idx] * Ex[idx] + Ez[idx] * Ez[idx];
    if (is_min && depth > need && e2 > field_thr * field_thr) {
        atomicAdd(count, 1);
        double rel = (bg[j] > 1e-12) ? depth / bg[j] : 0.0;
        atomicMinDouble(min_depth, rel);
    }
}

// ----------------------------------------------------------------------------
//  Spectral Poisson solver: FFT along x, tridiagonal solve along z
// ----------------------------------------------------------------------------
struct PoissonWorkspace {
    cufftHandle plan = 0;
    cufftHandle plan2d = 0;
    cufftDoubleComplex *rhoH = nullptr;
    cufftDoubleComplex *phiH = nullptr;
    double *cp = nullptr;
    cufftDoubleComplex *dp = nullptr;
    double *power = nullptr;
};

static void setup_poisson(const Grid& g, const Config& c,
                          PoissonWorkspace& pw) {
    size_t n = g.nfield;
    CUDA_CHECK(cudaMalloc(&pw.rhoH, n * sizeof(cufftDoubleComplex)));
    CUDA_CHECK(cudaMalloc(&pw.phiH, n * sizeof(cufftDoubleComplex)));
    CUDA_CHECK(cudaMalloc(&pw.cp, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&pw.dp, n * sizeof(cufftDoubleComplex)));
    CUDA_CHECK(cudaMalloc(&pw.power, (size_t)g.Nx * sizeof(double)));
    (void)c;
    int nfft[1] = {g.Nx};
    int inembed[1] = {g.Nx};
    int onembed[1] = {g.Nx};
    CUFFT_CHECK(cufftPlanMany(&pw.plan, 1, nfft, inembed, 1, g.Nx,
                              onembed, 1, g.Nx, CUFFT_Z2Z, g.Nz));
    if (c.z_periodic) {
        // cuFFT 2D expects (rows, cols) in row-major order: rows are z,
        // columns are x for the rho[j*Nx + i] layout.
        CUFFT_CHECK(cufftPlan2d(&pw.plan2d, g.Nz, g.Nx, CUFFT_Z2Z));
    }
}

static void destroy_poisson(PoissonWorkspace& pw) {
    if (pw.plan) cufftDestroy(pw.plan);
    if (pw.plan2d) cufftDestroy(pw.plan2d);
    if (pw.rhoH) cudaFree(pw.rhoH);
    if (pw.phiH) cudaFree(pw.phiH);
    if (pw.cp) cudaFree(pw.cp);
    if (pw.dp) cudaFree(pw.dp);
    if (pw.power) cudaFree(pw.power);
    pw.plan = 0;
    pw.plan2d = 0;
    pw.rhoH = pw.phiH = nullptr;
    pw.cp = nullptr;
    pw.dp = nullptr;
    pw.power = nullptr;
}

static void solve_poisson(const Grid& g, const Config& c,
                          PoissonWorkspace& pw, double* d_rho,
                          double* d_phi, double* d_Ex, double* d_Ez) {
    int threads = 256;
    size_t n = g.nfield;
    int blocks = (int)((n + threads - 1) / threads);
    dim3 block2(16, 16);
    dim3 grid2((g.Nx + block2.x - 1) / block2.x,
               (g.Nz + block2.y - 1) / block2.y);

    fill_complex_kernel<<<blocks, threads>>>(d_rho, pw.rhoH, n, 0.0);

    if (c.z_periodic) {
        CUFFT_CHECK(cufftExecZ2Z(pw.plan2d, pw.rhoH, pw.rhoH,
                                 CUFFT_FORWARD));
        poisson_divide_kernel<<<grid2, block2>>>(pw.rhoH, g.Nx, g.Nz,
                                                 g.Lx, g.Lz);
        CUFFT_CHECK(cufftExecZ2Z(pw.plan2d, pw.rhoH, pw.rhoH,
                                 CUFFT_INVERSE));
        phi_from_hat_kernel<<<blocks, threads>>>(
            pw.rhoH, d_phi, n, (double)g.Nx * (double)g.Nz);
    } else {
        CUFFT_CHECK(cufftExecZ2Z(pw.plan, pw.rhoH, pw.rhoH, CUFFT_FORWARD));
        int tb = (g.Nx + threads - 1) / threads;
        tridiag_solve_kernel<<<tb, threads>>>(
            pw.rhoH, pw.phiH, pw.cp, pw.dp, g.Nx, g.Nz, g.Lx, g.dz,
            c.phi_left, c.phi_right);
        CUFFT_CHECK(cufftExecZ2Z(pw.plan, pw.phiH, pw.phiH, CUFFT_INVERSE));
        phi_from_hat_kernel<<<blocks, threads>>>(
            pw.phiH, d_phi, n, (double)g.Nx);
    }

    compute_E_kernel<<<grid2, block2>>>(d_phi, d_Ex, d_Ez, g.Nx, g.Nz,
                                        g.dx, g.dz, c.z_periodic ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
//  Initial particle loading
// ----------------------------------------------------------------------------
static void load_maxwellian(const Grid& g, const Config& c, Species& sp,
                            std::mt19937_64& rng) {
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<float> hx, hz, hvx, hvy, hvz;

    int nx_cells = g.local_nx;
    int nz_cells = g.local_nz;
    bool langmuir = (c.init_mode == "langmuir" && sp.is_background
                     && sp.charge < 0.0);
    double A = c.langmuir_amplitude;

    // For the Langmuir test, sample x with density proportional to
    // 1 + A cos(kx x).  Use an envelope 1+A in the rejection sampler so
    // the mean density remains exactly 1 (avoid clipping for A>0).
    double expected = sp.density * (double)c.ppc;
    if (langmuir) expected *= (1.0 + A);
    int base = (int)std::floor(expected);
    double frac = expected - base;
    double kx = 2.0 * PI * (double)c.langmuir_mode / g.Lx;
    double omega = std::sqrt(1.0 + 3.0 * kx * kx);

    for (int ix = 0; ix < nx_cells; ++ix) {
        for (int iz = 0; iz < nz_cells; ++iz) {
            int count = base;
            if (frac > 0.0 && uni(rng) < frac) count += 1;
            for (int k = 0; k < count; ++k) {
                double x = g.x0 + ((double)ix + uni(rng)) * g.dx;
                double z = g.z0 + ((double)iz + uni(rng)) * g.dz;
                if (langmuir) {
                    double prob = (1.0 + A * std::cos(kx * x)) / (1.0 + A);
                    if (uni(rng) > prob) continue;
                }
                double Te;
                if (c.init_mode == "gradient") {
                    Te = c.t_left + (c.t_right - c.t_left) * (z / g.Lz);
                    if (Te < 0.05) Te = 0.05;
                } else {
                    Te = 1.0;
                }
                double T = Te * sp.t_ratio;
                double sigma = std::sqrt(T / sp.mass_ratio);
                double vx = sp.drift[0] + sigma * norm(rng);
                double vy = sp.drift[1] + sigma * norm(rng);
                double vz = sp.drift[2] + sigma * norm(rng);
                if (langmuir && std::fabs(kx) > 1e-12) {
                    vx += (omega / kx) * A * std::cos(kx * x);
                }
                hx.push_back((float)x);
                hz.push_back((float)z);
                hvx.push_back((float)vx);
                hvy.push_back((float)vy);
                hvz.push_back((float)vz);
            }
        }
    }
    upload_host(sp, hx, hz, hvx, hvy, hvz);
}

static void load_beam_preload(const Grid& g, const Config& c, Species& sp,
                              std::mt19937_64& rng) {
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<float> hx, hz, hvx, hvy, hvz;
    double expected = sp.density * (double)c.ppc;
    int base = (int)std::floor(expected);
    double frac = expected - base;
    for (int ix = 0; ix < g.local_nx; ++ix) {
        for (int iz = 0; iz < g.local_nz; ++iz) {
            int count = base;
            if (frac > 0.0 && uni(rng) < frac) count += 1;
            for (int k = 0; k < count; ++k) {
                double x = g.x0 + ((double)ix + uni(rng)) * g.dx;
                double z = g.z0 + ((double)iz + uni(rng)) * g.dz;
                double tx = c.beam_dtheta * norm(rng);
                double ty = c.beam_dtheta * norm(rng);
                double ux = std::sin(tx);
                double uy = std::sin(ty);
                double uz2 = 1.0 - ux * ux - uy * uy;
                if (uz2 < 0.0) uz2 = 0.0;
                double uz = std::sqrt(uz2);
                hx.push_back((float)x);
                hz.push_back((float)z);
                hvx.push_back((float)(c.beam_v * ux));
                hvy.push_back((float)(c.beam_v * uy));
                hvz.push_back((float)(c.beam_v * uz));
            }
        }
    }
    upload_host(sp, hx, hz, hvx, hvy, hvz);
}

// ----------------------------------------------------------------------------
//  Particle boundary handling and MPI migration
// ----------------------------------------------------------------------------
static void gpu_filter_boundary(const Grid& g, const Config& c,
                                Species& sp) {
    if (sp.n == 0) return;
    int* d_counter = nullptr;
    CUDA_CHECK(cudaMalloc(&d_counter, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(int)));
    int threads = 256;
    int blocks = (sp.n + threads - 1) / threads;
    filter_kernel<<<blocks, threads>>>(
        sp.d_x, sp.d_z, sp.d_vx, sp.d_vy, sp.d_vz, sp.n,
        sp.s_x, sp.s_z, sp.s_vx, sp.s_vy, sp.s_vz, d_counter,
        g.Lx, g.Lz, c.z_periodic ? 1 : 0);
    int count = 0;
    CUDA_CHECK(cudaMemcpy(&count, d_counter, sizeof(int),
                          cudaMemcpyDeviceToHost));
    cudaFree(d_counter);
    std::swap(sp.d_x, sp.s_x);
    std::swap(sp.d_z, sp.s_z);
    std::swap(sp.d_vx, sp.s_vx);
    std::swap(sp.d_vy, sp.s_vy);
    std::swap(sp.d_vz, sp.s_vz);
    sp.n = count;
}

static int tile_of(const Grid& g, double x, double z, int& ix, int& iz) {
    double tx = g.Lx / (double)g.px;
    double tz = g.Lz / (double)g.pz;
    x -= g.Lx * std::floor(x / g.Lx);
    ix = (int)std::floor(x / tx);
    iz = (int)std::floor(z / tz);
    if (ix < 0) ix = 0;
    if (ix >= g.px) ix = g.px - 1;
    if (iz < 0) iz = 0;
    if (iz >= g.pz) iz = g.pz - 1;
    int coords[2] = {ix, iz};
    int dest = 0;
    MPI_CHECK(MPI_Cart_rank(g.comm, coords, &dest));
    return dest;
}

static void migrate_boundary(const Grid& g, const Config& c,
                             Species& sp) {
    if (sp.n == 0) return;
    std::vector<float> x, z, vx, vy, vz;
    download_species(sp, x, z, vx, vy, vz);
    int n = sp.n;

    std::vector<float> nx, nz, nvx, nvy, nvz;
    nx.reserve(n); nz.reserve(n); nvx.reserve(n); nvy.reserve(n);
    nvz.reserve(n);
    std::vector<std::vector<float>> send(g.nranks);
    for (int p = 0; p < n; ++p) {
        double zz = z[p];
        if (c.z_periodic) {
            zz -= g.Lz * std::floor(zz / g.Lz);
        } else {
            if (zz < 0.0 || zz >= g.Lz) continue;
        }
        double xx = x[p];
        xx -= g.Lx * std::floor(xx / g.Lx);
        int ix, iz;
        int dest = tile_of(g, xx, zz, ix, iz);
        if (dest == g.rank) {
            nx.push_back((float)xx); nz.push_back((float)zz);
            nvx.push_back(vx[p]); nvy.push_back(vy[p]); nvz.push_back(vz[p]);
        } else {
            auto& b = send[dest];
            b.push_back((float)xx);
            b.push_back((float)zz);
            b.push_back(vx[p]);
            b.push_back(vy[p]);
            b.push_back(vz[p]);
        }
    }

    std::vector<int> sendcounts(g.nranks, 0), recvcounts(g.nranks, 0);
    std::vector<int> sdispls(g.nranks, 0), rdispls(g.nranks, 0);
    for (int r = 0; r < g.nranks; ++r) sendcounts[r] = (int)send[r].size();
    MPI_CHECK(MPI_Alltoall(sendcounts.data(), 1, MPI_INT,
                           recvcounts.data(), 1, MPI_INT, g.comm));
    int total_send = 0, total_recv = 0;
    for (int r = 0; r < g.nranks; ++r) {
        sdispls[r] = total_send; total_send += sendcounts[r];
        rdispls[r] = total_recv; total_recv += recvcounts[r];
    }
    std::vector<float> sendbuf(total_send), recvbuf(total_recv);
    for (int r = 0; r < g.nranks; ++r) {
        std::copy(send[r].begin(), send[r].end(), sendbuf.begin() + sdispls[r]);
    }
    MPI_CHECK(MPI_Alltoallv(sendbuf.data(), sendcounts.data(), sdispls.data(),
                            MPI_FLOAT, recvbuf.data(), recvcounts.data(),
                            rdispls.data(), MPI_FLOAT, g.comm));
    for (int r = 0; r < g.nranks; ++r) {
        int cnt = recvcounts[r] / 5;
        for (int k = 0; k < cnt; ++k) {
            int base = rdispls[r] + 5 * k;
            nx.push_back(recvbuf[base + 0]);
            nz.push_back(recvbuf[base + 1]);
            nvx.push_back(recvbuf[base + 2]);
            nvy.push_back(recvbuf[base + 3]);
            nvz.push_back(recvbuf[base + 4]);
        }
    }
    upload_host(sp, nx, nz, nvx, nvy, nvz);
}

static void filter_or_migrate(const Grid& g, const Config& c, Species& sp) {
    if (g.nranks == 1) gpu_filter_boundary(g, c, sp);
    else migrate_boundary(g, c, sp);
}

// ----------------------------------------------------------------------------
//  Beam and reservoir injection
// ----------------------------------------------------------------------------
static int stochastic_count(double expected, std::mt19937_64& rng) {
    if (expected <= 0.0) return 0;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    return (int)std::floor(expected + uni(rng));
}

static void inject_beam(const Grid& g, const Config& c, Species& beam,
                        std::mt19937_64& rng) {
    if (!c.beam_enable) return;
    if (g.z0 > 1e-12) return;
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double expected = c.beam_density * c.beam_v * c.dt * (double)c.ppc
                    * (double)g.local_nx / c.dz;
    int count = stochastic_count(expected, rng);
    if (count <= 0) return;
    std::vector<float> hx(count), hz(count), hvx(count), hvy(count),
                       hvz(count);
    for (int k = 0; k < count; ++k) {
        double x = g.x0 + uni(rng) * (double)g.local_nx * g.dx;
        double tx = c.beam_dtheta * norm(rng);
        double ty = c.beam_dtheta * norm(rng);
        double ux = std::sin(tx);
        double uy = std::sin(ty);
        double uz2 = 1.0 - ux * ux - uy * uy;
        if (uz2 < 0.0) uz2 = 0.0;
        double uz = std::sqrt(uz2);
        hx[k] = (float)x;
        hz[k] = (float)(1e-6 * c.dz);
        hvx[k] = (float)(c.beam_v * ux);
        hvy[k] = (float)(c.beam_v * uy);
        hvz[k] = (float)(c.beam_v * uz);
    }
    append_host(beam, hx, hz, hvx, hvy, hvz);
}

static void inject_reservoir(const Grid& g, const Config& c, Species& sp,
                             std::mt19937_64& rng, bool left) {
    if (!c.reservoirs) return;
    if (left && g.z0 > 1e-12) return;
    if (!left && g.z1 < g.Lz - 1e-12) return;
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double baseT = left ? c.t_left : c.t_right;
    double T = baseT * sp.t_ratio;
    double vth = std::sqrt(T / sp.mass_ratio);
    double expected = sp.density * vth / std::sqrt(2.0 * PI) * c.dt
                    * (double)c.ppc * (double)g.local_nx / c.dz;
    int count = stochastic_count(expected, rng);
    if (count <= 0) return;
    std::vector<float> hx(count), hz(count), hvx(count), hvy(count),
                       hvz(count);
    for (int k = 0; k < count; ++k) {
        double x = g.x0 + uni(rng) * (double)g.local_nx * g.dx;
        double vz = std::fabs(vth * norm(rng));
        if (!left) vz = -vz;
        hx[k] = (float)x;
        hz[k] = left ? 0.0f : (float)(g.Lz - 1e-6 * c.dz);
        hvx[k] = (float)(vth * norm(rng));
        hvy[k] = (float)(vth * norm(rng));
        hvz[k] = (float)vz;
    }
    append_host(sp, hx, hz, hvx, hvy, hvz);
}

// ----------------------------------------------------------------------------
//  Diagnostics
// ----------------------------------------------------------------------------
static void compute_densities(const Grid& g, const Config& c,
                              const Species& electrons,
                              const Species& ions, const Species& beam,
                              double* d_ne, double* d_ni) {
    CUDA_CHECK(cudaMemset(d_ne, 0, g.nfield * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_ni, 0, g.nfield * sizeof(double)));
    int threads = 256;
    auto deposit_all = [&](const Species& sp, double* out, double charge) {
        if (sp.n <= 0) return;
        int blocks = (sp.n + threads - 1) / threads;
        deposit_kernel<<<blocks, threads>>>(sp.d_x, sp.d_z, sp.n, charge,
                                            sp.weight, out, g.Nx, g.Nz,
                                            g.dx, g.dz,
                                            c.z_periodic ? 1 : 0);
    };
    deposit_all(electrons, d_ne, 1.0);
    deposit_all(beam, d_ne, 1.0);
    deposit_all(ions, d_ni, 1.0);
    CUDA_CHECK(cudaGetLastError());
    global_sum_array(g, d_ne, g.nfield);
    global_sum_array(g, d_ni, g.nfield);
}

static void field_stats(const Grid& g, const double* d_Ex, const double* d_Ez,
                        double& sumE2, double& maxE) {
    double* d_sum = nullptr;
    unsigned long long* d_max = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_max, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_max, 0, sizeof(unsigned long long)));
    int threads = 256;
    int blocks = 1024;
    field_stats_kernel<<<blocks, threads>>>(d_Ex, d_Ez, g.nfield, d_sum, d_max);
    CUDA_CHECK(cudaMemcpy(&sumE2, d_sum, sizeof(double),
                          cudaMemcpyDeviceToHost));
    unsigned long long bits = 0;
    CUDA_CHECK(cudaMemcpy(&bits, d_max, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    cudaFree(d_sum);
    cudaFree(d_max);
    sumE2 *= 0.5 * g.dx * g.dz;
    union { unsigned long long u; double d; } cv;
    cv.u = bits;
    maxE = cv.d;
}

static void species_stats(const Grid& g, const Species& sp,
                          double& kin, double& qz) {
    kin = 0.0;
    qz = 0.0;
    if (sp.n <= 0) return;
    double* d_kin = nullptr;
    double* d_qz = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kin, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_qz, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_kin, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_qz, 0, sizeof(double)));
    int threads = 256;
    int blocks = std::min(1024, (sp.n + threads - 1) / threads);
    species_stats_kernel<<<blocks, threads>>>(
        sp.d_vx, sp.d_vy, sp.d_vz, sp.n, sp.mass_ratio, sp.weight,
        d_kin, d_qz);
    CUDA_CHECK(cudaMemcpy(&kin, d_kin, sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&qz, d_qz, sizeof(double),
                          cudaMemcpyDeviceToHost));
    cudaFree(d_kin);
    cudaFree(d_qz);
    if (g.nranks > 1) {
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &kin, 1, MPI_DOUBLE, MPI_SUM,
                                g.comm));
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &qz, 1, MPI_DOUBLE, MPI_SUM,
                                g.comm));
    }
}

static int caviton_census(const Grid& g, const Config& c,
                          const double* d_ne, const double* d_Ex,
                          const double* d_Ez) {
    size_t n = g.nfield;
    double* d_nes = nullptr;
    double* d_bg = nullptr;
    double* d_sd = nullptr;
    int* d_count = nullptr;
    double* d_min = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nes, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_bg, (size_t)g.Nz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sd, (size_t)g.Nz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_min, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(int)));
    double big = 1e30;
    CUDA_CHECK(cudaMemcpy(d_min, &big, sizeof(double),
                          cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((g.Nx + block.x - 1) / block.x,
              (g.Nz + block.y - 1) / block.y);

    smooth_density_kernel<<<grid, block>>>(d_ne, d_nes, g.Nx, g.Nz);
    row_mean_rms_kernel<<<g.Nz, 256>>>(d_nes, d_bg, d_sd, g.Nx, g.Nz);
    caviton_census_kernel<<<grid, block>>>(d_nes, d_bg, d_sd, d_Ex, d_Ez,
                                           g.Nx, g.Nz, c.caviton_depth,
                                           c.caviton_noise, c.caviton_field,
                                           d_count, d_min);

    int count = 0;
    CUDA_CHECK(cudaMemcpy(&count, d_count, sizeof(int),
                          cudaMemcpyDeviceToHost));
    cudaFree(d_nes);
    cudaFree(d_bg);
    cudaFree(d_sd);
    cudaFree(d_count);
    cudaFree(d_min);
    return count;
}

static void write_spectra(const Grid& g, PoissonWorkspace& pw,
                          const double* d_ne, const double* d_phi,
                          const std::string& outdir, int step) {
    size_t n = g.nfield;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    fill_complex_kernel<<<blocks, threads>>>(d_ne, pw.rhoH, n, 1.0);
    CUFFT_CHECK(cufftExecZ2Z(pw.plan, pw.rhoH, pw.rhoH, CUFFT_FORWARD));
    int tb = (g.Nx + threads - 1) / threads;
    power_kernel<<<tb, threads>>>(pw.rhoH, pw.power, g.Nx, g.Nz);
    std::vector<double> pne(g.Nx);
    CUDA_CHECK(cudaMemcpy(pne.data(), pw.power, g.Nx * sizeof(double),
                          cudaMemcpyDeviceToHost));

    fill_complex_kernel<<<blocks, threads>>>(d_phi, pw.phiH, n, 0.0);
    CUFFT_CHECK(cufftExecZ2Z(pw.plan, pw.phiH, pw.phiH, CUFFT_FORWARD));
    power_kernel<<<tb, threads>>>(pw.phiH, pw.power, g.Nx, g.Nz);
    std::vector<double> pphi(g.Nx);
    CUDA_CHECK(cudaMemcpy(pphi.data(), pw.power, g.Nx * sizeof(double),
                          cudaMemcpyDeviceToHost));

    if (g.rank == 0) {
        char fn[1024];
        snprintf(fn, sizeof(fn), "%s/spectra_ne_%06d.dat", outdir.c_str(),
                 step);
        FILE* f = fopen(fn, "w");
        if (f) {
            fprintf(f, "# kx power_ne\n");
            for (int m = 0; m < g.Nx; ++m) {
                int mm = (m <= g.Nx / 2) ? m : (m - g.Nx);
                double kx = 2.0 * PI * (double)mm / g.Lx;
                fprintf(f, "%.10e %.10e\n", kx, pne[m]);
            }
            fclose(f);
        }
        snprintf(fn, sizeof(fn), "%s/spectra_phi_%06d.dat", outdir.c_str(),
                 step);
        f = fopen(fn, "w");
        if (f) {
            fprintf(f, "# kx power_phi\n");
            for (int m = 0; m < g.Nx; ++m) {
                int mm = (m <= g.Nx / 2) ? m : (m - g.Nx);
                double kx = 2.0 * PI * (double)mm / g.Lx;
                fprintf(f, "%.10e %.10e\n", kx, pphi[m]);
            }
            fclose(f);
        }
    }
}

struct SnapHeader {
    char magic[8];
    int32_t nx, nz, nranks, step;
    double dx, dz, time, Lx, Lz;
};

static void write_snapshot(const Grid& g, const Config& c, int step,
                           double time, const Species& electrons,
                           const Species& ions, const Species& beam,
                           double* d_rho, double* d_phi, double* d_Ex,
                           double* d_Ez, double* d_ne, double* d_ni,
                           PoissonWorkspace& pw) {
    compute_densities(g, c, electrons, ions, beam, d_ne, d_ni);
    if (g.rank == 0) {
        size_t n = g.nfield;
        std::vector<double> rho(n), phi(n), ex(n), ez(n), ne(n), ni(n);
        CUDA_CHECK(cudaMemcpy(rho.data(), d_rho, n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(phi.data(), d_phi, n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ex.data(), d_Ex, n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ez.data(), d_Ez, n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ne.data(), d_ne, n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ni.data(), d_ni, n * sizeof(double),
                              cudaMemcpyDeviceToHost));

        char fn[1024];
        snprintf(fn, sizeof(fn), "%s/snapshots/snapshot_%06d.bin",
                 c.outdir.c_str(), step);
        FILE* f = fopen(fn, "wb");
        if (!f) {
            fprintf(stderr, "Cannot write %s\n", fn);
            MPI_Abort(MPI_COMM_WORLD, 5);
        }
        SnapHeader h;
        memset(&h, 0, sizeof(h));
        memcpy(h.magic, "PIC2D3V", 7);
        h.nx = g.Nx; h.nz = g.Nz; h.nranks = g.nranks; h.step = step;
        h.dx = g.dx; h.dz = g.dz; h.time = time;
        h.Lx = g.Lx; h.Lz = g.Lz;
        fwrite(&h, sizeof(h), 1, f);
        fwrite(rho.data(), sizeof(double), n, f);
        fwrite(phi.data(), sizeof(double), n, f);
        fwrite(ex.data(), sizeof(double), n, f);
        fwrite(ez.data(), sizeof(double), n, f);
        fwrite(ne.data(), sizeof(double), n, f);
        fwrite(ni.data(), sizeof(double), n, f);
        fclose(f);
    }
    write_spectra(g, pw, d_ne, d_phi, c.outdir, step);
}

static void write_histograms(const Grid& g, const Config& c,
                             const Species& electrons, const Species& beam,
                             int step) {
    const int NB = 64;
    std::vector<double> hist(NB, 0.0);
    if (electrons.n > 0) {
        std::vector<float> x, z, vx, vy, vz;
        download_species(electrons, x, z, vx, vy, vz);
        double vmax = std::max(6.0, 1.3 * c.beam_v);
        for (int p = 0; p < electrons.n; ++p) {
            double v = vz[p];
            int k = (int)std::floor((v + vmax) / (2.0 * vmax) * NB);
            if (k >= 0 && k < NB) hist[k] += electrons.weight;
        }
    }
    if (g.nranks > 1) {
        std::vector<double> hist_recv(NB, 0.0);
        MPI_CHECK(MPI_Reduce(hist.data(), hist_recv.data(), NB, MPI_DOUBLE,
                             MPI_SUM, 0, g.comm));
        if (g.rank == 0) hist.swap(hist_recv);
    }

    const int NZB = 32;
    std::vector<double> sumang(NZB, 0.0), cnt(NZB, 0.0);
    if (beam.n > 0) {
        std::vector<float> x, z, vx, vy, vz;
        download_species(beam, x, z, vx, vy, vz);
        for (int p = 0; p < beam.n; ++p) {
            int k = (int)std::floor((double)z[p] / g.Lz * NZB);
            if (k < 0) k = 0;
            if (k >= NZB) k = NZB - 1;
            double vpar = std::max(1e-6, (double)std::fabs(vz[p]));
            double a2 = ((double)vx[p] * vx[p] + (double)vy[p] * vy[p])
                      / (vpar * vpar);
            sumang[k] += a2;
            cnt[k] += 1.0;
        }
    }
    if (g.nranks > 1) {
        std::vector<double> sumang_recv(NZB, 0.0), cnt_recv(NZB, 0.0);
        MPI_CHECK(MPI_Reduce(sumang.data(), sumang_recv.data(), NZB,
                             MPI_DOUBLE, MPI_SUM, 0, g.comm));
        MPI_CHECK(MPI_Reduce(cnt.data(), cnt_recv.data(), NZB, MPI_DOUBLE,
                             MPI_SUM, 0, g.comm));
        if (g.rank == 0) {
            sumang.swap(sumang_recv);
            cnt.swap(cnt_recv);
        }
    }

    if (g.rank == 0) {
        char fn[1024];
        snprintf(fn, sizeof(fn), "%s/vdist_%06d.dat", c.outdir.c_str(), step);
        FILE* f = fopen(fn, "w");
        if (f) {
            double vmax = std::max(6.0, 1.3 * c.beam_v);
            fprintf(f, "# v_parallel f_e (arb.)\n");
            for (int k = 0; k < NB; ++k) {
                double v = -vmax + (k + 0.5) * 2.0 * vmax / NB;
                fprintf(f, "%.8e %.8e\n", v, hist[k]);
            }
            fclose(f);
        }
        snprintf(fn, sizeof(fn), "%s/beam_spread_%06d.dat", c.outdir.c_str(),
                 step);
        f = fopen(fn, "w");
        if (f) {
            fprintf(f, "# z theta_rms n_beam\n");
            for (int k = 0; k < NZB; ++k) {
                double z = (k + 0.5) * g.Lz / NZB;
                double rms = (cnt[k] > 0.0) ? std::sqrt(sumang[k] / cnt[k])
                                            : 0.0;
                fprintf(f, "%.8e %.8e %.1f\n", z, rms, cnt[k]);
            }
            fclose(f);
        }
    }
}

static void sort_species_by_cell(const Grid& g, Species& sp) {
    if (sp.n <= 1) return;
    std::vector<float> x, z, vx, vy, vz;
    download_species(sp, x, z, vx, vy, vz);
    int n = sp.n;
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        double xa = x[a]; xa -= g.Lx * std::floor(xa / g.Lx);
        double xb = x[b]; xb -= g.Lx * std::floor(xb / g.Lx);
        int ja = (int)std::floor(z[a] / g.dz);
        int jb = (int)std::floor(z[b] / g.dz);
        int ia = (int)std::floor(xa / g.dx);
        int ib = (int)std::floor(xb / g.dx);
        return (ja * g.Nx + ia) < (jb * g.Nx + ib);
    });
    std::vector<float> nx(n), nz(n), nvx(n), nvy(n), nvz(n);
    for (int k = 0; k < n; ++k) {
        int p = idx[k];
        nx[k] = x[p]; nz[k] = z[p];
        nvx[k] = vx[p]; nvy[k] = vy[p]; nvz[k] = vz[p];
    }
    upload_host(sp, nx, nz, nvx, nvy, nvz);
}

static void write_diag(const Grid& g, const Config& c, int step, double time,
                       const Species& electrons, const Species& ions,
                       const Species& beam, const double* d_phi,
                       const double* d_Ex, const double* d_Ez,
                       const double* d_ne, const double* d_ni,
                       bool header) {
    double sumE2 = 0.0, maxE = 0.0;
    field_stats(g, d_Ex, d_Ez, sumE2, maxE);

    double kin = 0.0, qz = 0.0;
    double ke = 0.0, qe = 0.0;
    double ki = 0.0, qi = 0.0;
    double kb = 0.0, qb = 0.0;
    species_stats(g, electrons, ke, qe);
    species_stats(g, ions, ki, qi);
    species_stats(g, beam, kb, qb);
    kin = ke + ki + kb;
    qz = qe + qi + qb;

    compute_densities(g, c, electrons, ions, beam,
                      const_cast<double*>(d_ne), const_cast<double*>(d_ni));
    int cav = caviton_census(g, c, d_ne, d_Ex, d_Ez);

    long long ne = electrons.n, ni = ions.n, nb = beam.n;
    if (g.nranks > 1) {
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &ne, 1, MPI_LONG_LONG, MPI_SUM,
                                g.comm));
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &ni, 1, MPI_LONG_LONG, MPI_SUM,
                                g.comm));
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &nb, 1, MPI_LONG_LONG, MPI_SUM,
                                g.comm));
    }

    // k=1 potential mode (useful for the Langmuir dispersion test).
    double phi_k1_re = 0.0, phi_k1_im = 0.0;
    if (g.rank == 0) {
        std::vector<double> phi(g.nfield);
        CUDA_CHECK(cudaMemcpy(phi.data(), d_phi,
                              g.nfield * sizeof(double),
                              cudaMemcpyDeviceToHost));
        double kx = 2.0 * PI / g.Lx;
        std::vector<double> cosx(g.Nx), sinx(g.Nx);
        for (int i = 0; i < g.Nx; ++i) {
            double x = i * g.dx;
            cosx[i] = std::cos(kx * x);
            sinx[i] = -std::sin(kx * x);
        }
        double re = 0.0, im = 0.0;
        for (int j = 0; j < g.Nz; ++j) {
            for (int i = 0; i < g.Nx; ++i) {
                double v = phi[(size_t)j * g.Nx + i];
                re += v * cosx[i];
                im += v * sinx[i];
            }
        }
        phi_k1_re = re / (double)g.Nz;
        phi_k1_im = im / (double)g.Nz;
    }

    double area = g.Lx * g.Lz;
    double W = sumE2 / area;
    double qflux = qz / area;
    double dTdz = (c.init_mode == "gradient")
                ? (c.t_right - c.t_left) / g.Lz : 0.0;
    double chi = (std::fabs(dTdz) > 1e-12) ? -qflux / dTdz : 0.0;
    double total = sumE2 + kin;

    // Phase-averaged field energy density.  W/nTe oscillates at 2*omega_pe,
    // so a single sample is not a meaningful saturation level.  Keep a
    // boxcar of the last `win` diagnostic samples, with `win` defaulting to
    // one plasma period 2*pi/(dt*diag_every).
    static std::vector<double> w_hist;
    if (header) w_hist.clear();
    int win = c.w_avg_samples;
    if (win <= 0) {
        double per = 2.0 * PI / std::max(c.dt * (double)c.diag_every, 1e-9);
        win = (int)std::ceil(per);
        if (win < 1) win = 1;
    }
    w_hist.push_back(W);
    if ((int)w_hist.size() > win) w_hist.erase(w_hist.begin());
    double w_avg = 0.0;
    for (double v : w_hist) w_avg += v;
    w_avg /= (double)w_hist.size();

    if (!std::isfinite(total) || !std::isfinite(maxE)) {
        fprintf(stderr, "Non-finite diagnostic at step %d (rank %d)\n",
                step, g.rank);
        MPI_Abort(MPI_COMM_WORLD, 6);
    }

    if (g.rank == 0) {
        char fn[1024];
        snprintf(fn, sizeof(fn), "%s/diag.csv", c.outdir.c_str());
        FILE* f = fopen(fn, header ? "w" : "a");
        if (!f) return;
        if (header) {
            fprintf(f, "step,time,field_energy,kinetic_energy,total_energy,"
                       "W_over_nTe,maxE,qz,chi_eff,cavitons,"
                       "n_electron,n_ion,n_beam,phi_k1_re,phi_k1_im,"
                       "phi_k1_abs,W_over_nTe_avg\n");
        }
        double phi_k1_abs = std::sqrt(phi_k1_re * phi_k1_re
                                    + phi_k1_im * phi_k1_im);
        fprintf(f, "%d,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,"
                   "%.10e,%d,%lld,%lld,%lld,%.10e,%.10e,%.10e,%.10e\n",
                step, time, sumE2, kin, total, W, maxE, qflux, chi, cav,
                ne, ni, nb, phi_k1_re, phi_k1_im, phi_k1_abs, w_avg);
        fclose(f);
    }
}

int main(int argc, char** argv) {
    MPI_CHECK(MPI_Init(&argc, &argv));
    int world_rank = 0, world_size = 1;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size));

    if (argc < 2) {
        if (world_rank == 0)
            fprintf(stderr, "Usage: mpirun -np <px*pz> ./pic <config>\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    std::string cfg_path = argv[1];
    Config c = read_config(cfg_path);

    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        fprintf(stderr, "No CUDA devices found\n");
        MPI_Abort(MPI_COMM_WORLD, 7);
    }

    // Default to one rank per device, wrapping when there are fewer devices
    // than ranks (as on a workstation with a single GPU).  PIC_DEVICE
    // overrides the choice; this is convenient on a cluster where
    // CUDA_VISIBLE_DEVICES already restricts the job to one accelerator.
    int dev = world_rank % ndev;
    const char* dev_env = std::getenv("PIC_DEVICE");
    if (dev_env != nullptr && dev_env[0] != '\0') {
        char* end = nullptr;
        long req = std::strtol(dev_env, &end, 10);
        if (end == dev_env || *end != '\0' || req < 0 || req >= ndev) {
            if (world_rank == 0) {
                fprintf(stderr, "Invalid PIC_DEVICE='%s' (%d visible device%s)\n",
                        dev_env, ndev, ndev == 1 ? "" : "s");
            }
            MPI_Abort(MPI_COMM_WORLD, 7);
        }
        dev = (int)req;
    }
    CUDA_CHECK(cudaSetDevice(dev));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 6) {
        if (world_rank == 0) {
            fprintf(stderr,
                    "GPU %s has compute capability %d.%d; the double "
                    "atomicAdd used by the deposition requires 6.0 or newer\n",
                    prop.name, prop.major, prop.minor);
        }
        MPI_Abort(MPI_COMM_WORLD, 7);
    }
    if (world_rank == 0) {
        int drv = 0, rt = 0;
        CUDA_CHECK(cudaDriverGetVersion(&drv));
        CUDA_CHECK(cudaRuntimeGetVersion(&rt));
        printf("CUDA device %d: %s (sm_%d%d), %.1f GiB, driver %d.%d, "
               "runtime %d.%d\n",
               dev, prop.name, prop.major, prop.minor,
               (double)prop.totalGlobalMem / 1073741824.0,
               drv / 1000, (drv % 1000) / 10,
               rt / 1000, (rt % 1000) / 10);
        fflush(stdout);
    }

    Grid g;
    setup_grid(g, c, world_rank, world_size);

    if (g.rank == 0) {
        make_directories(c.outdir + "/snapshots");
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Global fields (replicated on every rank).
    double *d_rho = nullptr, *d_phi = nullptr, *d_Ex = nullptr,
           *d_Ez = nullptr, *d_ne = nullptr, *d_ni = nullptr;
    size_t nf = g.nfield;

    // Conservative device-memory estimate before the first large allocation:
    // ten float arrays per particle (five state plus five sort/compaction
    // scratch), the six replicated field arrays, and the FFT workspace.
    // The beam adds a few percent of the background particle count.
    {
        size_t cells = (size_t)g.local_nx * (size_t)g.local_nz;
        size_t np_bg = cells * (size_t)std::max(c.ppc, 1);
        double np_est = 2.0 * (double)np_bg * 1.15;
        size_t part_bytes = (size_t)(np_est * 10.0 * (double)sizeof(float));
        size_t field_bytes =
            6 * nf * sizeof(double)
            + nf * (2 * sizeof(cufftDoubleComplex) + sizeof(double)
                    + sizeof(cufftDoubleComplex));
        size_t est = part_bytes + field_bytes;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (world_rank == 0) {
            printf("Memory estimate: %.2f GiB (particles %.2f, fields %.2f); "
                   "free %.2f of %.2f GiB\n",
                   (double)est / 1073741824.0,
                   (double)part_bytes / 1073741824.0,
                   (double)field_bytes / 1073741824.0,
                   (double)free_b / 1073741824.0,
                   (double)total_b / 1073741824.0);
            fflush(stdout);
        }
        if (est > free_b) {
            if (world_rank == 0) {
                fprintf(stderr,
                        "Insufficient GPU memory: need about %.2f GiB but "
                        "only %.2f GiB are free.  Reduce nx, nz, or ppc, or "
                        "use fewer ranks per device.\n",
                        (double)est / 1073741824.0,
                        (double)free_b / 1073741824.0);
            }
            MPI_Abort(MPI_COMM_WORLD, 8);
        } else if (est > (size_t)(0.85 * (double)free_b)) {
            if (world_rank == 0) {
                fprintf(stderr,
                        "Warning: the memory estimate uses %.0f%% of the free "
                        "GPU memory; injection growth may exhaust it.\n",
                        100.0 * (double)est / (double)free_b);
            }
        }
    }

    CUDA_CHECK(cudaMalloc(&d_rho, nf * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_phi, nf * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Ex, nf * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Ez, nf * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ne, nf * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ni, nf * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_rho, 0, nf * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_phi, 0, nf * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_Ex, 0, nf * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_Ez, 0, nf * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_ne, 0, nf * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_ni, 0, nf * sizeof(double)));

    PoissonWorkspace pw;
    setup_poisson(g, c, pw);

    // Species: background electrons, ions, relativistic beam electrons.
    Species electrons;
    electrons.name = "electron";
    electrons.charge = -1.0;
    electrons.mass_ratio = 1.0;
    electrons.density = c.ion_charge;
    electrons.t_ratio = 1.0;
    electrons.weight = c.dx * c.dz / (double)c.ppc;
    electrons.is_background = true;

    Species ions;
    ions.name = "ion";
    ions.charge = c.ion_charge;
    ions.mass_ratio = c.mass_ratio;
    ions.density = 1.0;
    ions.t_ratio = c.ti_ratio;
    ions.weight = c.dx * c.dz / (double)c.ppc;
    ions.is_background = true;

    Species beam;
    beam.name = "beam";
    beam.charge = -1.0;
    beam.mass_ratio = 1.0;
    beam.density = c.beam_density;
    beam.t_ratio = 0.0;
    beam.weight = c.dx * c.dz / (double)c.ppc;
    beam.is_beam = true;

    std::mt19937_64 rng((uint64_t)c.seed + 1000003ull * (uint64_t)g.rank);

    load_maxwellian(g, c, electrons, rng);
    load_maxwellian(g, c, ions, rng);
    if (c.beam_preload) load_beam_preload(g, c, beam, rng);

    if (g.rank == 0) {
        printf("2D3V PIC: Nx=%d Nz=%d dx=%.4f dz=%.4f Lx=%.3f Lz=%.3f\n",
               g.Nx, g.Nz, g.dx, g.dz, g.Lx, g.Lz);
        printf("MPI: %d ranks, grid %d x %d, tile %d x %d\n", g.nranks,
               g.px, g.pz, g.local_nx, g.local_nz);
        printf("Particles (rank 0): e=%d i=%d b=%d, weight=%.6e\n",
               electrons.n, ions.n, beam.n, electrons.weight);
        fflush(stdout);
    }

    auto deposit_charge = [&](Species& sp) {
        if (sp.n <= 0) return;
        int threads = 256;
        int blocks = (sp.n + threads - 1) / threads;
        deposit_kernel<<<blocks, threads>>>(sp.d_x, sp.d_z, sp.n, sp.charge,
                                            sp.weight, d_rho, g.Nx, g.Nz,
                                            g.dx, g.dz,
                                            c.z_periodic ? 1 : 0);
    };

    CUDA_CHECK(cudaMemset(d_rho, 0, nf * sizeof(double)));
    deposit_charge(electrons);
    deposit_charge(ions);
    deposit_charge(beam);
    if (c.neutralize_initial && c.init_mode != "langmuir") {
        CUDA_CHECK(cudaMemset(d_rho, 0, nf * sizeof(double)));
    }
    global_sum_array(g, d_rho, nf);
    solve_poisson(g, c, pw, d_rho, d_phi, d_Ex, d_Ez);

    write_diag(g, c, 0, 0.0, electrons, ions, beam, d_phi, d_Ex,
               d_Ez, d_ne, d_ni, true);
    if (c.snapshot_every > 0) {
        write_snapshot(g, c, 0, 0.0, electrons, ions, beam, d_rho, d_phi,
                       d_Ex, d_Ez, d_ne, d_ni, pw);
        write_histograms(g, c, electrons, beam, 0);
    }

    auto t_start = std::chrono::steady_clock::now();
    long long particle_updates = 0;
    for (int step = 1; step <= c.nsteps; ++step) {
        CUDA_CHECK(cudaMemset(d_rho, 0, nf * sizeof(double)));
        deposit_charge(electrons);
        deposit_charge(ions);
        deposit_charge(beam);
        global_sum_array(g, d_rho, nf);
        solve_poisson(g, c, pw, d_rho, d_phi, d_Ex, d_Ez);

        auto push_species = [&](Species& sp) {
            if (sp.n <= 0) return;
            int threads = 256;
            int blocks = (sp.n + threads - 1) / threads;
            double qm = sp.charge / sp.mass_ratio;
            push_kernel<<<blocks, threads>>>(
                sp.d_x, sp.d_z, sp.d_vx, sp.d_vy, sp.d_vz, sp.n,
                d_Ex, d_Ez, g.Nx, g.Nz, g.dx, g.dz, qm, c.b_field,
                c.dt, g.Lz, c.buffer_width, c.damp_rate,
                c.z_periodic ? 1 : 0);
        };

        push_species(electrons);
        if (c.ion_mobile) push_species(ions);
        push_species(beam);
        CUDA_CHECK(cudaGetLastError());

        filter_or_migrate(g, c, electrons);
        if (c.ion_mobile) filter_or_migrate(g, c, ions);
        filter_or_migrate(g, c, beam);

        inject_beam(g, c, beam, rng);
        inject_reservoir(g, c, electrons, rng, true);
        inject_reservoir(g, c, electrons, rng, false);
        if (c.ion_mobile) {
            inject_reservoir(g, c, ions, rng, true);
            inject_reservoir(g, c, ions, rng, false);
        }

        if (c.sort_every > 0 && step % c.sort_every == 0) {
            sort_species_by_cell(g, electrons);
            if (c.ion_mobile) sort_species_by_cell(g, ions);
            sort_species_by_cell(g, beam);
        }

        double time = step * c.dt;
        particle_updates += (long long)electrons.n + (long long)beam.n;
        if (c.ion_mobile) particle_updates += (long long)ions.n;
        if (c.diag_every > 0 && step % c.diag_every == 0) {
            write_diag(g, c, step, time, electrons, ions, beam, d_phi,
                       d_Ex, d_Ez, d_ne, d_ni, false);
        }
        if (c.snapshot_every > 0 && step % c.snapshot_every == 0) {
            write_snapshot(g, c, step, time, electrons, ions, beam, d_rho,
                           d_phi, d_Ex, d_Ez, d_ne, d_ni, pw);
            write_histograms(g, c, electrons, beam, step);
        }
        if (g.rank == 0 && (step % 100 == 0 || step == c.nsteps)) {
            auto now = std::chrono::steady_clock::now();
            double el = std::chrono::duration<double>(now - t_start).count();
            printf("step %d/%d  t=%.3f  elapsed=%.2fs  e=%d i=%d b=%d\n",
                   step, c.nsteps, time, el, electrons.n, ions.n, beam.n);
            fflush(stdout);
        }
    }

    if (g.rank == 0) {
        auto now = std::chrono::steady_clock::now();
        double el = std::chrono::duration<double>(now - t_start).count();
        double rate = el > 0.0 ? (double)particle_updates / el : 0.0;
        printf("Run complete in %.3f s (%.3e particle-steps/s)\n", el, rate);
    }

    free_species(electrons);
    free_species(ions);
    free_species(beam);
    destroy_poisson(pw);
    cudaFree(d_rho);
    cudaFree(d_phi);
    cudaFree(d_Ex);
    cudaFree(d_Ez);
    cudaFree(d_ne);
    cudaFree(d_ni);
    MPI_CHECK(MPI_Comm_free(&g.comm));
    MPI_CHECK(MPI_Finalize());
    return 0;
}
