#ifndef VORTEXFLOW_ENGINE_VORTEXFLOW_H
#define VORTEXFLOW_ENGINE_VORTEXFLOW_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "rng.h"

#define LATTICE_DIRECTION_COUNT 9
#define GRID_NX 264
#define GRID_NY 50
#define GRID_CELL_COUNT (GRID_NX * GRID_NY)
#define CYLINDER_DIAMETER_CELLS 12.0f
#define CYLINDER_CENTER_X 36.0f
#define CYLINDER_CENTER_Y 25.1f
#define CHANNEL_HEIGHT_CELLS ((float) (GRID_NY - 2))
#define MEAN_INFLOW_SPEED 0.08f
#define MAX_BOUNDARY_LINKS 512
#define MAX_FLUID_CELLS GRID_CELL_COUNT

#define MAX_ENV_COUNT 512
#define MAX_JETS 8
#define MIN_JETS 2
#define MAX_REYNOLDS_LEVELS 8
#define REYNOLDS_MIN_SUPPORTED 20.0f
#define REYNOLDS_MAX_SUPPORTED 200.0f
#define MAX_WARMUP_STEPS 1000000
#define MAX_ACTION_INTERVAL 2000
#define MAX_EPISODE_STEPS 10000
#define MAX_PHASE_JITTER_STEPS 100000
#define WARMUP_RAMP_STEPS 5000
#define PI_F 3.14159265358979f

#define CELL_FLUID 0
#define CELL_WALL 1
#define CELL_CYLINDER 2
#define SOURCE_IS_SOLID -1

#define CONTROLLER_POLICY 0
#define CONTROLLER_ZERO 1
#define CONTROLLER_LIFT_FEEDBACK 2
#define CONTROLLER_COUNT 3

#define ACTION_LEVEL_COUNT 5
#define JET_ARC_DEG 20.0f
#define JET_MAX_SPEED (0.5f * MEAN_INFLOW_SPEED)
#define DIVERGENCE_SPEED 0.35f
#define DIVERGENCE_PENALTY 10.0f
#define TOP_JET_CENTER_DEG 90.0f
#define BOTTOM_JET_CENTER_DEG 270.0f

#define RING_RADIUS_COUNT 2
#define RING_ANGLE_COUNT 8
#define RING_PROBE_COUNT (RING_RADIUS_COUNT * RING_ANGLE_COUNT)
#define WAKE_PROBE_COLUMNS 4
#define WAKE_PROBE_ROWS 3
#define WAKE_PROBE_COUNT (WAKE_PROBE_COLUMNS * WAKE_PROBE_ROWS)
#define WAKE_PROBE_ROW_SPACING_DIAMETERS 0.75f
#define REWARD_WEIGHT_COUNT 2
#define WEIGHT_LIFT 0
#define WEIGHT_ACTUATION 1
#define OBS_RING_OFFSET 0
#define OBS_WAKE_OFFSET (OBS_RING_OFFSET + 2 * RING_PROBE_COUNT)
#define OBS_JET_OFFSET (OBS_WAKE_OFFSET + 2 * WAKE_PROBE_COUNT)
#define OBS_SIZE (OBS_JET_OFFSET + 6 + REWARD_WEIGHT_COUNT)
#define REYNOLDS_NORM_CENTER 100.0f
#define REYNOLDS_NORM_SCALE 50.0f

#define LIFT_PENALTY 0.2f
#define ACTUATION_PENALTY 0.1f
#define CONDITIONING_MAX_MULTIPLIER 2.0f

#define VORTEX_OK 0
#define VORTEX_ERROR_CONFIG -1

static const int lattice_cx[LATTICE_DIRECTION_COUNT] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const int lattice_cy[LATTICE_DIRECTION_COUNT] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
static const int lattice_opposite[LATTICE_DIRECTION_COUNT] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
static const float lattice_weight[LATTICE_DIRECTION_COUNT] = {4.0f / 9.0f,  1.0f / 9.0f,  1.0f / 9.0f,
                                                              1.0f / 9.0f,  1.0f / 9.0f,  1.0f / 36.0f,
                                                              1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

typedef struct {
    int cell_idx;
    int direction;
    int jet_idx;
    float normal_x, normal_y;
} BoundaryLink;

typedef struct {
    float x, y, cos_angle, sin_angle;
} Probe;

typedef struct {
    float drag_sum, drag_ref_sum, abs_lift_sum, actuation_sum, return_sum, action_steps, episodes, divergences;
} VortexLog;

typedef struct {
    float reynolds;
    float omega;
    float drag_ref;
    float *snapshot;
    float *scratch;
    float *ux, *uy;
} ReynoldsLevel;

typedef struct {
    float *populations[2];
    int current_buffer;
    float *ux, *uy;
    int level_idx;
    float jet_previous[MAX_JETS];
    float jet_target[MAX_JETS];
    float interval_drag, interval_lift;
    float interval_max_speed_sq;
    float reward_weights[REWARD_WEIGHT_COUNT];
    int episode_step;
    float episode_return;
    Rng rng;
    VortexLog log;
} VortexEnv;

typedef struct {
    int env_count;
    int jet_count;
    int controller;
    int reward_conditioning;
    int level_count;
    int warmup_steps;
    int warmup_average_steps;
    int action_interval;
    int episode_steps;
    int phase_jitter_steps;
    float reynolds_min, reynolds_max;
    float feedback_gain;
    uint8_t cell_type[GRID_CELL_COUNT];
    float inlet_ux[GRID_NY];
    int fluid_cell_count;
    int *fluid_cells;
    int *pull_source;
    int link_count;
    BoundaryLink links[MAX_BOUNDARY_LINKS];
    float jet_angle_rad[MAX_JETS];
    Probe ring_probes[MAX_JETS][RING_PROBE_COUNT];
    Probe wake_probes[WAKE_PROBE_COUNT];
    ReynoldsLevel levels[MAX_REYNOLDS_LEVELS];
    VortexEnv *envs;
    float *observations;
    const int32_t *actions;
    float *rewards;
    uint8_t *terminals;
} VortexBatch;

static inline int grid_index(int x, int y) {
    return y * GRID_NX + x;
}

static inline float force_to_coefficient(float force) {
    return 2.0f * force / (MEAN_INFLOW_SPEED * MEAN_INFLOW_SPEED * CYLINDER_DIAMETER_CELLS);
}

static int vortex_batch_validate_config(const VortexBatch *batch) {
    int counts_ok = batch->env_count > 0 && batch->env_count <= MAX_ENV_COUNT && batch->jet_count >= MIN_JETS &&
                    batch->jet_count <= MAX_JETS && batch->jet_count % 2 == 0 && batch->level_count > 0 && batch->level_count <= MAX_REYNOLDS_LEVELS;
    int steps_ok = batch->warmup_average_steps > 0 && batch->warmup_steps >= batch->warmup_average_steps &&
                   batch->warmup_steps <= MAX_WARMUP_STEPS && batch->action_interval > 0 &&
                   batch->action_interval <= MAX_ACTION_INTERVAL && batch->episode_steps > 0 &&
                   batch->episode_steps <= MAX_EPISODE_STEPS && batch->phase_jitter_steps >= 0 &&
                   batch->phase_jitter_steps <= MAX_PHASE_JITTER_STEPS;
    int reynolds_ok = isfinite(batch->reynolds_min) && isfinite(batch->reynolds_max) &&
                      batch->reynolds_min >= REYNOLDS_MIN_SUPPORTED && batch->reynolds_max >= batch->reynolds_min &&
                      batch->reynolds_max <= REYNOLDS_MAX_SUPPORTED;
    int modes_ok = batch->controller >= 0 && batch->controller < CONTROLLER_COUNT && isfinite(batch->feedback_gain) &&
                   (batch->reward_conditioning == 0 || batch->reward_conditioning == 1);
    return counts_ok && steps_ok && reynolds_ok && modes_ok ? VORTEX_OK : VORTEX_ERROR_CONFIG;
}

static void mark_cells(VortexBatch *batch) {
    float radius = 0.5f * CYLINDER_DIAMETER_CELLS;
    for (int cell_idx = 0; cell_idx < GRID_CELL_COUNT; cell_idx++) {
        int x = cell_idx % GRID_NX;
        int y = cell_idx / GRID_NX;
        float dx = (float) x - CYLINDER_CENTER_X;
        float dy = (float) y - CYLINDER_CENTER_Y;
        int wall = y == 0 || y == GRID_NY - 1;
        int cylinder = dx * dx + dy * dy <= radius * radius;
        batch->cell_type[cell_idx] = wall ? CELL_WALL : (cylinder ? CELL_CYLINDER : CELL_FLUID);
    }
    for (int y = 0; y < GRID_NY; y++) {
        // halfway bounce-back puts the walls at y = 0.5 and y = GRID_NY - 1.5
        float wall_distance = (float) y - 0.5f;
        float profile = 4.0f * wall_distance * (CHANNEL_HEIGHT_CELLS - wall_distance) /
                        (CHANNEL_HEIGHT_CELLS * CHANNEL_HEIGHT_CELLS);
        batch->inlet_ux[y] = batch->cell_type[grid_index(0, y)] == CELL_FLUID ? 1.5f * MEAN_INFLOW_SPEED * profile : 0.0f;
    }
}

static int jet_for_angle(const VortexBatch *batch, float angle_rad) {
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        float offset_rad = atan2f(sinf(angle_rad - batch->jet_angle_rad[jet_idx]), cosf(angle_rad - batch->jet_angle_rad[jet_idx]));
        if (fabsf(offset_rad) <= 0.5f * JET_ARC_DEG * PI_F / 180.0f) {
            return jet_idx;
        }
    }
    return -1;
}

// links run from a fluid cell back to the cylinder cell it pulls from; returns VORTEX_ERROR_CONFIG on overflow
static int build_links_and_pull_table(VortexBatch *batch) {
    batch->fluid_cell_count = 0;
    batch->link_count = 0;
    for (int cell_idx = 0; cell_idx < GRID_CELL_COUNT; cell_idx++) {
        int x = cell_idx % GRID_NX;
        if (batch->cell_type[cell_idx] != CELL_FLUID || x == 0 || x == GRID_NX - 1) {
            continue;
        }
        int fluid_idx = batch->fluid_cell_count++;
        batch->fluid_cells[fluid_idx] = cell_idx;
        for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
            int source_idx = grid_index(x - lattice_cx[direction], cell_idx / GRID_NX - lattice_cy[direction]);
            int source_type = batch->cell_type[source_idx];
            batch->pull_source[direction * MAX_FLUID_CELLS + fluid_idx] = source_type == CELL_FLUID ? source_idx : SOURCE_IS_SOLID;
            if (source_type != CELL_CYLINDER) {
                continue;
            }
            if (batch->link_count == MAX_BOUNDARY_LINKS) {
                return VORTEX_ERROR_CONFIG;
            }
            float normal_x = (float) (source_idx % GRID_NX) - CYLINDER_CENTER_X;
            float normal_y = (float) (source_idx / GRID_NX) - CYLINDER_CENTER_Y;
            float normal_length = sqrtf(normal_x * normal_x + normal_y * normal_y) + 1e-6f;
            BoundaryLink *link = &batch->links[batch->link_count++];
            link->cell_idx = cell_idx;
            link->direction = direction;
            link->normal_x = normal_x / normal_length;
            link->normal_y = normal_y / normal_length;
            link->jet_idx = jet_for_angle(batch, atan2f(normal_y, normal_x));
        }
    }
    return VORTEX_OK;
}

static void build_probes(VortexBatch *batch) {
    static const float ring_radii_diameters[RING_RADIUS_COUNT] = {0.75f, 1.25f};
    for (int probe_idx = 0; probe_idx < MAX_JETS * RING_PROBE_COUNT; probe_idx++) {
        int jet_idx = probe_idx / RING_PROBE_COUNT;
        int ring_idx = probe_idx % RING_PROBE_COUNT;
        float radius = ring_radii_diameters[ring_idx / RING_ANGLE_COUNT] * CYLINDER_DIAMETER_CELLS;
        float angle_rad = batch->jet_angle_rad[jet_idx] + 2.0f * PI_F * (float) (ring_idx % RING_ANGLE_COUNT) / RING_ANGLE_COUNT;
        Probe *probe = &batch->ring_probes[jet_idx][ring_idx];
        probe->cos_angle = cosf(angle_rad);
        probe->sin_angle = sinf(angle_rad);
        probe->x = CYLINDER_CENTER_X + radius * probe->cos_angle;
        probe->y = CYLINDER_CENTER_Y + radius * probe->sin_angle;
    }
    for (int probe_idx = 0; probe_idx < WAKE_PROBE_COUNT; probe_idx++) {
        Probe *probe = &batch->wake_probes[probe_idx];
        probe->x = CYLINDER_CENTER_X + (float) (1 + probe_idx / WAKE_PROBE_ROWS) * CYLINDER_DIAMETER_CELLS;
        probe->y = CYLINDER_CENTER_Y +
                   (float) (probe_idx % WAKE_PROBE_ROWS - 1) * WAKE_PROBE_ROW_SPACING_DIAMETERS * CYLINDER_DIAMETER_CELLS;
        probe->cos_angle = 1.0f;
        probe->sin_angle = 0.0f;
    }
}

static int vortex_batch_build_geometry(VortexBatch *batch) {
    // jets sit side by side on the top and bottom arcs, blowing across the flow so they produce no streamwise thrust
    int jets_per_side = batch->jet_count / 2;
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        int side_idx = jet_idx % jets_per_side;
        float center_deg = jet_idx < jets_per_side ? TOP_JET_CENTER_DEG : BOTTOM_JET_CENTER_DEG;
        float angle_deg = center_deg + ((float) side_idx - 0.5f * (float) (jets_per_side - 1)) * JET_ARC_DEG;
        batch->jet_angle_rad[jet_idx] = angle_deg * PI_F / 180.0f;
    }
    mark_cells(batch);
    build_probes(batch);
    return build_links_and_pull_table(batch);
}

static inline float equilibrium(int direction, float density, float ux, float uy) {
    float cu = (float) lattice_cx[direction] * ux + (float) lattice_cy[direction] * uy;
    return lattice_weight[direction] * density * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * (ux * ux + uy * uy));
}

static void initialize_flow(const VortexBatch *batch, float *populations) {
    memset(populations, 0, sizeof(float) * LATTICE_DIRECTION_COUNT * GRID_CELL_COUNT);
    for (int cell_idx = 0; cell_idx < GRID_CELL_COUNT; cell_idx++) {
        if (batch->cell_type[cell_idx] != CELL_FLUID) {
            continue;
        }
        for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
            populations[direction * GRID_CELL_COUNT + cell_idx] = lattice_weight[direction];
        }
    }
}

static void stream(const VortexBatch *batch, const float *source, float *destination) {
    for (int fluid_idx = 0; fluid_idx < batch->fluid_cell_count; fluid_idx++) {
        int cell_idx = batch->fluid_cells[fluid_idx];
        for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
            int source_idx = batch->pull_source[direction * MAX_FLUID_CELLS + fluid_idx];
            int bounce_idx = lattice_opposite[direction] * GRID_CELL_COUNT + cell_idx;
            destination[direction * GRID_CELL_COUNT + cell_idx] =
                source_idx == SOURCE_IS_SOLID ? source[bounce_idx] : source[direction * GRID_CELL_COUNT + source_idx];
        }
    }
}

// moving-wall correction on jet links, then momentum-exchange force on the cylinder
static void apply_cylinder_links(const VortexBatch *batch, const float *source, float *destination, const float *jet_speed,
                                 float *force_x, float *force_y) {
    float total_x = 0.0f;
    float total_y = 0.0f;
    for (int link_idx = 0; link_idx < batch->link_count; link_idx++) {
        const BoundaryLink *link = &batch->links[link_idx];
        int direction = link->direction;
        float wall_speed = link->jet_idx >= 0 ? jet_speed[link->jet_idx] : 0.0f;
        float wall_dot = wall_speed * ((float) lattice_cx[direction] * link->normal_x + (float) lattice_cy[direction] * link->normal_y);
        float *incoming = &destination[direction * GRID_CELL_COUNT + link->cell_idx];
        *incoming += 6.0f * lattice_weight[direction] * wall_dot;
        float outgoing = source[lattice_opposite[direction] * GRID_CELL_COUNT + link->cell_idx];
        total_x -= (float) lattice_cx[direction] * (outgoing + *incoming);
        total_y -= (float) lattice_cy[direction] * (outgoing + *incoming);
    }
    *force_x = total_x;
    *force_y = total_y;
}

// BGK collision (TRT at this viscosity barely damps acoustic modes); also stores the velocity field for probes
static float collide(const VortexBatch *batch, const ReynoldsLevel *level, float *populations, float *ux_field, float *uy_field) {
    float max_speed_sq = 0.0f;
    for (int fluid_idx = 0; fluid_idx < batch->fluid_cell_count; fluid_idx++) {
        int cell_idx = batch->fluid_cells[fluid_idx];
        float cell[LATTICE_DIRECTION_COUNT];
        float density = 0.0f, momentum_x = 0.0f, momentum_y = 0.0f;
        for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
            cell[direction] = populations[direction * GRID_CELL_COUNT + cell_idx];
            density += cell[direction];
            momentum_x += (float) lattice_cx[direction] * cell[direction];
            momentum_y += (float) lattice_cy[direction] * cell[direction];
        }
        float ux = momentum_x / density;
        float uy = momentum_y / density;
        ux_field[cell_idx] = ux;
        uy_field[cell_idx] = uy;
        max_speed_sq = fmaxf(max_speed_sq, ux * ux + uy * uy);
        for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
            float relaxation = level->omega * (cell[direction] - equilibrium(direction, density, ux, uy));
            populations[direction * GRID_CELL_COUNT + cell_idx] = cell[direction] - relaxation;
        }
    }
    return max_speed_sq;
}

static void cell_moments(const float *populations, int cell_idx, float *density, float *ux, float *uy) {
    float mass = 0.0f, momentum_x = 0.0f, momentum_y = 0.0f;
    for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
        float population = populations[direction * GRID_CELL_COUNT + cell_idx];
        mass += population;
        momentum_x += (float) lattice_cx[direction] * population;
        momentum_y += (float) lattice_cy[direction] * population;
    }
    *density = mass;
    *ux = momentum_x / mass;
    *uy = momentum_y / mass;
}

// Guo non-equilibrium extrapolation from the neighbouring column at the given boundary density and velocity
static void extrapolate_boundary(float *populations, int boundary_idx, int neighbour_idx, float density, float ux, float uy) {
    float neighbour_density, neighbour_ux, neighbour_uy;
    cell_moments(populations, neighbour_idx, &neighbour_density, &neighbour_ux, &neighbour_uy);
    for (int direction = 0; direction < LATTICE_DIRECTION_COUNT; direction++) {
        float neighbour_population = populations[direction * GRID_CELL_COUNT + neighbour_idx];
        float non_equilibrium = neighbour_population - equilibrium(direction, neighbour_density, neighbour_ux, neighbour_uy);
        populations[direction * GRID_CELL_COUNT + boundary_idx] = equilibrium(direction, density, ux, uy) + non_equilibrium;
    }
}

// velocity inlet takes its density from inside; pressure outlet takes its velocity from inside
static void apply_inlet_outlet(const VortexBatch *batch, float *populations, float inflow_scale) {
    for (int y = 1; y < GRID_NY - 1; y++) {
        int inlet_neighbour_idx = grid_index(1, y);
        int outlet_neighbour_idx = grid_index(GRID_NX - 2, y);
        float density, ux, uy;
        cell_moments(populations, inlet_neighbour_idx, &density, &ux, &uy);
        extrapolate_boundary(populations, grid_index(0, y), inlet_neighbour_idx, density, inflow_scale * batch->inlet_ux[y], 0.0f);
        cell_moments(populations, outlet_neighbour_idx, &density, &ux, &uy);
        extrapolate_boundary(populations, grid_index(GRID_NX - 1, y), outlet_neighbour_idx, 1.0f, ux, uy);
    }
}

// one lattice step from source to destination; returns the peak speed squared, drag and lift through the pointers
static float lattice_step(const VortexBatch *batch, const ReynoldsLevel *level, const float *source, float *destination,
                         float *ux_field, float *uy_field, const float *jet_speed, float inflow_scale, float *drag,
                         float *lift) {
    float force_x, force_y;
    stream(batch, source, destination);
    apply_cylinder_links(batch, source, destination, jet_speed, &force_x, &force_y);
    float max_speed_sq = collide(batch, level, destination, ux_field, uy_field);
    apply_inlet_outlet(batch, destination, inflow_scale);
    *drag = force_to_coefficient(force_x);
    *lift = force_to_coefficient(force_y);
    return max_speed_sq;
}

static void configure_level(VortexBatch *batch, int level_idx) {
    ReynoldsLevel *level = &batch->levels[level_idx];
    float fraction = batch->level_count > 1 ? (float) level_idx / (float) (batch->level_count - 1) : 0.5f;
    level->reynolds = batch->reynolds_min + fraction * (batch->reynolds_max - batch->reynolds_min);
    float viscosity = MEAN_INFLOW_SPEED * CYLINDER_DIAMETER_CELLS / level->reynolds;
    level->omega = 1.0f / (3.0f * viscosity + 0.5f);
}

// develops uncontrolled shedding once per Reynolds level and records its mean drag as the reward reference
static void warm_up_level(VortexBatch *batch, int level_idx) {
    ReynoldsLevel *level = &batch->levels[level_idx];
    float zero_jets[MAX_JETS] = {0};
    float *buffers[2] = {level->snapshot, level->scratch};
    double drag_sum = 0.0;
    configure_level(batch, level_idx);
    initialize_flow(batch, level->snapshot);
    initialize_flow(batch, level->scratch);
    for (int step_idx = 0; step_idx < batch->warmup_steps; step_idx++) {
        float drag, lift;
        // ramping the inflow up from rest avoids the pressure shock of an impulsive start
        float inflow_scale = fminf(1.0f, (float) (step_idx + 1) / (float) WARMUP_RAMP_STEPS);
        lattice_step(batch, level, buffers[step_idx % 2], buffers[(step_idx + 1) % 2], level->ux, level->uy, zero_jets,
                     inflow_scale, &drag, &lift);
        drag_sum += step_idx >= batch->warmup_steps - batch->warmup_average_steps ? drag : 0.0f;
    }
    if (batch->warmup_steps % 2 == 1) {
        memcpy(level->snapshot, level->scratch, sizeof(float) * LATTICE_DIRECTION_COUNT * GRID_CELL_COUNT);
    }
    level->drag_ref = (float) (drag_sum / batch->warmup_average_steps);
}

static void vortex_batch_warm_up(VortexBatch *batch) {
#pragma omp parallel for schedule(dynamic)
    for (int level_idx = 0; level_idx < batch->level_count; level_idx++) {
        warm_up_level(batch, level_idx);
    }
}

// advances one env by action_interval lattice steps with jet speeds ramping from previous to target
static void advance_env(VortexBatch *batch, VortexEnv *env, int lattice_steps) {
    const ReynoldsLevel *level = &batch->levels[env->level_idx];
    float jet_speed[MAX_JETS];
    double drag_sum = 0.0, lift_sum = 0.0;
    float max_speed_sq = 0.0f;
    for (int step_idx = 0; step_idx < lattice_steps; step_idx++) {
        float ramp = (float) (step_idx + 1) / (float) lattice_steps;
        for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
            jet_speed[jet_idx] = env->jet_previous[jet_idx] + ramp * (env->jet_target[jet_idx] - env->jet_previous[jet_idx]);
        }
        float drag, lift;
        float *source = env->populations[env->current_buffer];
        float *destination = env->populations[1 - env->current_buffer];
        float step_max_sq = lattice_step(batch, level, source, destination, env->ux, env->uy, jet_speed, 1.0f, &drag, &lift);
        max_speed_sq = fmaxf(max_speed_sq, step_max_sq);
        env->current_buffer = 1 - env->current_buffer;
        drag_sum += drag;
        lift_sum += lift;
    }
    env->interval_drag = (float) (drag_sum / lattice_steps);
    env->interval_lift = (float) (lift_sum / lattice_steps);
    env->interval_max_speed_sq = max_speed_sq;
    memcpy(env->jet_previous, env->jet_target, sizeof(env->jet_previous));
}

static void reset_env(VortexBatch *batch, VortexEnv *env) {
    env->level_idx = rng_below(&env->rng, batch->level_count);
    memcpy(env->populations[0], batch->levels[env->level_idx].snapshot, sizeof(float) * LATTICE_DIRECTION_COUNT * GRID_CELL_COUNT);
    env->current_buffer = 0;
    memset(env->jet_previous, 0, sizeof(env->jet_previous));
    memset(env->jet_target, 0, sizeof(env->jet_target));
    for (int weight_idx = 0; weight_idx < REWARD_WEIGHT_COUNT; weight_idx++) {
        env->reward_weights[weight_idx] = batch->reward_conditioning ? CONDITIONING_MAX_MULTIPLIER * rng_uniform_f32(&env->rng) : 1.0f;
    }
    env->episode_step = 0;
    env->episode_return = 0.0f;
    int jitter_steps = batch->phase_jitter_steps > 0 ? rng_below(&env->rng, batch->phase_jitter_steps + 1) : 0;
    advance_env(batch, env, batch->action_interval + jitter_steps);
}

static inline float sample_velocity(const float *field, float x, float y) {
    int x0 = (int) x;
    int y0 = (int) y;
    float fx = x - (float) x0;
    float fy = y - (float) y0;
    float bottom = field[grid_index(x0, y0)] * (1.0f - fx) + field[grid_index(x0 + 1, y0)] * fx;
    float top = field[grid_index(x0, y0 + 1)] * (1.0f - fx) + field[grid_index(x0 + 1, y0 + 1)] * fx;
    return bottom * (1.0f - fy) + top * fy;
}

static void write_observation(const VortexBatch *batch, const VortexEnv *env, int jet_idx, float *features) {
    for (int probe_idx = 0; probe_idx < RING_PROBE_COUNT; probe_idx++) {
        const Probe *probe = &batch->ring_probes[jet_idx][probe_idx];
        float ux = sample_velocity(env->ux, probe->x, probe->y);
        float uy = sample_velocity(env->uy, probe->x, probe->y);
        features[OBS_RING_OFFSET + 2 * probe_idx] = (ux * probe->cos_angle + uy * probe->sin_angle) / MEAN_INFLOW_SPEED;
        features[OBS_RING_OFFSET + 2 * probe_idx + 1] = (-ux * probe->sin_angle + uy * probe->cos_angle) / MEAN_INFLOW_SPEED;
    }
    for (int probe_idx = 0; probe_idx < WAKE_PROBE_COUNT; probe_idx++) {
        const Probe *probe = &batch->wake_probes[probe_idx];
        features[OBS_WAKE_OFFSET + 2 * probe_idx] = sample_velocity(env->ux, probe->x, probe->y) / MEAN_INFLOW_SPEED;
        features[OBS_WAKE_OFFSET + 2 * probe_idx + 1] = sample_velocity(env->uy, probe->x, probe->y) / MEAN_INFLOW_SPEED;
    }
    const ReynoldsLevel *level = &batch->levels[env->level_idx];
    float *jet_features = &features[OBS_JET_OFFSET];
    jet_features[0] = cosf(batch->jet_angle_rad[jet_idx]);
    jet_features[1] = sinf(batch->jet_angle_rad[jet_idx]);
    jet_features[2] = env->interval_drag - level->drag_ref;
    jet_features[3] = env->interval_lift;
    jet_features[4] = env->jet_previous[jet_idx] / JET_MAX_SPEED;
    jet_features[5] = (level->reynolds - REYNOLDS_NORM_CENTER) / REYNOLDS_NORM_SCALE;
    for (int weight_idx = 0; weight_idx < REWARD_WEIGHT_COUNT; weight_idx++) {
        jet_features[6 + weight_idx] = env->reward_weights[weight_idx];
    }
}

static void write_env_observations(VortexBatch *batch, int env_idx) {
    const VortexEnv *env = &batch->envs[env_idx];
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        size_t agent_idx = (size_t) env_idx * (size_t) batch->jet_count + (size_t) jet_idx;
        write_observation(batch, env, jet_idx, &batch->observations[agent_idx * OBS_SIZE]);
    }
}

// zero net mass flux: jet targets have their mean removed
static void set_jet_targets(VortexBatch *batch, VortexEnv *env, int env_idx) {
    float mean_speed = 0.0f;
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        int action = batch->actions[(size_t) env_idx * (size_t) batch->jet_count + (size_t) jet_idx];
        float policy_speed = JET_MAX_SPEED * (2.0f * (float) action / (float) (ACTION_LEVEL_COUNT - 1) - 1.0f);
        float feedback_speed = batch->feedback_gain * env->interval_lift * sinf(batch->jet_angle_rad[jet_idx]) * JET_MAX_SPEED;
        feedback_speed = fmaxf(-JET_MAX_SPEED, fminf(JET_MAX_SPEED, feedback_speed));
        float speed = batch->controller == CONTROLLER_POLICY ? policy_speed : 0.0f;
        speed = batch->controller == CONTROLLER_LIFT_FEEDBACK ? feedback_speed : speed;
        env->jet_target[jet_idx] = speed;
        mean_speed += speed / (float) batch->jet_count;
    }
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        env->jet_target[jet_idx] -= mean_speed;
    }
}

static float compute_reward(const VortexBatch *batch, const VortexEnv *env) {
    float actuation = 0.0f;
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        float relative_speed = env->jet_target[jet_idx] / JET_MAX_SPEED;
        actuation += relative_speed * relative_speed / (float) batch->jet_count;
    }
    float drag_reduction = batch->levels[env->level_idx].drag_ref - env->interval_drag;
    return drag_reduction - env->reward_weights[WEIGHT_LIFT] * LIFT_PENALTY * fabsf(env->interval_lift) -
           env->reward_weights[WEIGHT_ACTUATION] * ACTUATION_PENALTY * actuation;
}

static void update_log(const VortexBatch *batch, VortexEnv *env, int episode_over, int diverged) {
    env->log.return_sum += episode_over ? env->episode_return : 0.0f;
    env->log.episodes += (float) episode_over;
    env->log.divergences += (float) diverged;
    if (diverged) {
        return;
    }
    float actuation = 0.0f;
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        actuation += fabsf(env->jet_target[jet_idx]) / (JET_MAX_SPEED * (float) batch->jet_count);
    }
    env->log.drag_sum += env->interval_drag;
    env->log.drag_ref_sum += batch->levels[env->level_idx].drag_ref;
    env->log.abs_lift_sum += fabsf(env->interval_lift);
    env->log.actuation_sum += actuation;
    env->log.action_steps += 1.0f;
}

static void step_env(VortexBatch *batch, int env_idx) {
    VortexEnv *env = &batch->envs[env_idx];
    set_jet_targets(batch, env, env_idx);
    advance_env(batch, env, batch->action_interval);
    // NaN fails this comparison too, so a blown-up flow always counts as diverged
    int diverged = !(env->interval_max_speed_sq < DIVERGENCE_SPEED * DIVERGENCE_SPEED);
    float reward = diverged ? -DIVERGENCE_PENALTY : compute_reward(batch, env);
    env->episode_return += reward;
    env->episode_step++;
    int episode_over = diverged || env->episode_step >= batch->episode_steps;
    update_log(batch, env, episode_over, diverged);
    for (int jet_idx = 0; jet_idx < batch->jet_count; jet_idx++) {
        size_t agent_idx = (size_t) env_idx * (size_t) batch->jet_count + (size_t) jet_idx;
        batch->rewards[agent_idx] = reward;
        batch->terminals[agent_idx] = (uint8_t) episode_over;
    }
    if (episode_over) {
        reset_env(batch, env);
    }
    write_env_observations(batch, env_idx);
}

static void vortex_batch_reset(VortexBatch *batch) {
#pragma omp parallel for schedule(static)
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        reset_env(batch, &batch->envs[env_idx]);
        write_env_observations(batch, env_idx);
    }
}

static void vortex_batch_step(VortexBatch *batch) {
#pragma omp parallel for schedule(static)
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        step_env(batch, env_idx);
    }
}

#endif
