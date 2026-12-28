#ifndef SEAFLOW_ENGINE_SEAFLOW_H
#define SEAFLOW_ENGINE_SEAFLOW_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "rng.h"

#define MAX_SHIPS_PER_ENV 64
#define MAX_ISLANDS 8
#define MAX_REPLAY_STEPS 8192
#define MAX_ENV_COUNT 4096

#define MODE_SELFPLAY 0
#define MODE_REPLAY 1

#define CONTROLLER_POLICY 0
#define CONTROLLER_STRAIGHT 1
#define CONTROLLER_RULE_BASED 2
#define CONTROLLER_SBMPC 3
#define CONTROLLER_REPLAY 4
#define CONTROLLER_COUNT 5

#define ROLE_NONE 0
#define ROLE_GIVE_WAY 1
#define ROLE_STAND_ON 2
#define ROLE_HEAD_ON 3
#define ROLE_COUNT 4
#define ROLE_VIOLATED_FLAG 0x80u
#define ROLE_MASK 0x7fu

#define RUDDER_LEVEL_COUNT 7
#define SPEED_ACTION_COUNT 3
#define SPEED_ACTION_SLOWER 0
#define SPEED_ACTION_HOLD 1
#define SPEED_ACTION_FASTER 2
#define COURSE_LEVEL_COUNT RUDDER_LEVEL_COUNT
#define ACTION_COUNT (RUDDER_LEVEL_COUNT * SPEED_ACTION_COUNT)
#define RUDDER_LEVEL_CENTER 3

#define PI_F 3.14159265358979f
#define DEG_TO_RAD (PI_F / 180.0f)

#define DT_SECONDS 5.0f
#define PHYSICS_SUBSTEPS 5
#define MAX_RUDDER_DEG 35.0f
#define RUDDER_RATE_DEG_S 3.0f
#define SPEED_STEP_MPS 0.5f
#define MIN_SPEED_FRACTION 0.25f

#define LENGTH_MIN_M 30.0f
#define LENGTH_MAX_M 250.0f
#define MAX_SPEED_MIN_MPS 4.0f
#define MAX_SPEED_MAX_MPS 10.0f
#define NOMOTO_K_PRIME_MIN 0.3f
#define NOMOTO_K_PRIME_MAX 0.5f
#define NOMOTO_T_PRIME_MIN 1.5f
#define NOMOTO_T_PRIME_MAX 2.5f
#define SPEED_TIME_CONSTANT_PER_LENGTH_S 0.6f
#define INITIAL_SPEED_FRACTION_MIN 0.6f

#define COLLISION_LENGTH_FACTOR 0.35f
#define NEAR_MISS_BASE_M 150.0f
#define NEAR_MISS_LENGTH_FACTOR 1.0f
#define RISK_DCPA_M 800.0f
#define RISK_TCPA_S 600.0f
#define RELEASE_DCPA_FACTOR 2.0f
#define ENCOUNTER_RANGE_M 3000.0f
#define CLOSE_QUARTERS_DCPA_M 250.0f
#define CLOSE_QUARTERS_TCPA_S 180.0f
#define HEAD_ON_SECTOR_DEG 10.0f
#define ABAFT_BEAM_DEG 112.5f
#define STAND_ON_COURSE_TOLERANCE_DEG 10.0f
#define STAND_ON_SPEED_TOLERANCE_FRACTION 0.2f
#define PORT_TURN_TOLERANCE_DEG 10.0f
#define CROSS_AHEAD_RANGE_M 2000.0f
#define MIN_RELATIVE_SPEED_SQ 1e-4f

#define SPAWN_MARGIN_M 500.0f
#define SPAWN_CLEARANCE_M 800.0f
#define GOAL_MIN_M 2000.0f
#define GOAL_MAX_M 6000.0f
#define GOAL_RADIUS_M 250.0f
#define GOAL_BEYOND_MEET_MIN_M 1000.0f
#define GOAL_BEYOND_MEET_MAX_M 3000.0f
#define ISLAND_RADIUS_MIN_M 150.0f
#define ISLAND_RADIUS_MAX_M 700.0f
#define ISLAND_CLEARANCE_M 300.0f
#define ENCOUNTER_MEET_MIN_S 300.0f
#define ENCOUNTER_MEET_MAX_S 900.0f
#define HEAD_ON_JITTER_DEG 5.0f
#define CROSSING_ANGLE_MIN_DEG 30.0f
#define CROSSING_ANGLE_MAX_DEG 150.0f
#define OVERTAKING_JITTER_DEG 15.0f
#define OVERTAKING_SPEED_MARGIN_MPS 1.0f
#define ENCOUNTER_KIND_COUNT 3
#define MAX_SPAWN_ATTEMPTS 128

#define RULE_STARBOARD_OFFSET_DEG 30.0f
#define RULE_ISLAND_LOOKAHEAD_M 1500.0f
#define RULE_ISLAND_AVOID_DEG 45.0f
#define RULE_BOUNDARY_LOOKAHEAD_M 1500.0f
#define RULE_HEADING_GAIN 2.0f
#define RULE_EXTREMIS_RUDDER_LEVEL 0
#define RULE_MAX_HOLD_STEPS 60

#define SBMPC_SPEED_LEVEL_COUNT 3
#define SBMPC_KEEP_CANDIDATE (COURSE_LEVEL_COUNT * SBMPC_SPEED_LEVEL_COUNT)
#define SBMPC_CANDIDATE_COUNT (SBMPC_KEEP_CANDIDATE + 1)
#define SBMPC_HORIZON_S 600.0f
#define SBMPC_SAFE_DISTANCE_M 600.0f
#define SBMPC_TIME_DECAY_S 120.0f
#define SBMPC_HAZARD_LOOKAHEAD_M 1500.0f
#define SBMPC_SPEED_DEADBAND_MPS 0.25f
#define SBMPC_COLLISION_COST 40.0f
#define SBMPC_HAZARD_COST 20.0f
#define SBMPC_PORT_TURN_COST 1.0f
#define SBMPC_CROSS_AHEAD_COST 1.0f
#define SBMPC_STAND_ON_COST 1.0f
#define SBMPC_COURSE_COST 1.0f
#define SBMPC_SPEED_COST 0.5f
#define SBMPC_CHANGE_COST 0.1f

#define OBS_RANGE_M 6000.0f
#define PARTNER_SLOT_COUNT 12
#define PARTNER_FEATURE_COUNT 14
#define ISLAND_SLOT_COUNT 4
#define ISLAND_FEATURE_COUNT 5
#define EGO_FEATURE_COUNT 15
#define OBS_SIZE (EGO_FEATURE_COUNT + PARTNER_SLOT_COUNT * PARTNER_FEATURE_COUNT + ISLAND_SLOT_COUNT * ISLAND_FEATURE_COUNT)
#define SPEED_NORM_MPS 12.0f
#define LENGTH_NORM_M 300.0f
#define GOAL_NORM_M 5000.0f
#define YAW_RATE_NORM_RADPS 0.05f
#define TCPA_NORM_S 900.0f
#define TCPA_FEATURE_MIN -1.0f
#define TCPA_FEATURE_MAX 2.0f
#define BOUNDARY_NORM_M 2000.0f
#define ISLAND_RADIUS_NORM_M 1000.0f

#define WEIGHT_COLLISION 0
#define WEIGHT_COLREGS 1
#define WEIGHT_PROGRESS 2
#define WEIGHT_COMFORT 3
#define REWARD_WEIGHT_COUNT 4
#define REWARD_COLLISION 10.0f
#define REWARD_NEAR_MISS_FRACTION 0.01f
#define REWARD_COLREGS_STEP 0.02f
#define REWARD_CROSSING_AHEAD 0.5f
#define REWARD_PROGRESS_PER_M 0.001f
#define REWARD_GOAL 1.0f
#define REWARD_COMFORT 0.02f
#define REWARD_TIME 0.001f
#define CONDITIONING_MIN_MULTIPLIER 0.0f
#define CONDITIONING_MAX_MULTIPLIER 2.0f
#define CONDITIONING_SAFETY_MIN_MULTIPLIER 0.5f

#define SEAFLOW_OK 0
#define SEAFLOW_ERROR_CONFIG -1

// angles: heading counterclockwise from +x (east), radians; positive rudder and yaw rate turn to port
typedef struct {
    int active;
    int controller;
    float x_m, y_m, prev_x_m, prev_y_m;
    float heading_rad, speed_mps, yaw_rate_radps;
    float rudder_rad, rudder_target_rad, speed_target_mps;
    int speed_target_changed;
    float length_m, max_speed_mps, nomoto_k_per_s, nomoto_t_s, speed_time_constant_s;
    float goal_x_m, goal_y_m, goal_distance_m;
    float reward_weights[REWARD_WEIGHT_COUNT];
    int episode_steps;
    float episode_return;
    int rule_holding;
    int rule_hold_steps;
    float rule_hold_heading_rad;
    int sbmpc_prev_candidate;
    int expert_action;
} Ship;

typedef struct {
    float x_m, y_m, radius_m;
} Island;

typedef struct {
    int collided, grounded, offmap, near_miss, goal_reached;
    int colregs_violation_count, crossing_ahead_count;
    float progress_m, rudder_change_rad;
} ShipEvents;

typedef struct {
    float ship_episodes, collisions, groundings, offmaps, timeouts, goals, ship_hours, near_miss_steps;
    float encounters, encounters_violated, port_turn_steps, stand_on_steps, crossing_ahead_events, episode_return;
} SeaLog;

typedef struct {
    int ship_count;
    int step_count;
    int ego_idx;
    float *x_m, *y_m, *heading_rad, *speed_mps;
    uint8_t *valid;
    float length_m[MAX_SHIPS_PER_ENV];
} ReplayScenario;

typedef struct {
    Rng rng;
    Ship ships[MAX_SHIPS_PER_ENV];
    ShipEvents events[MAX_SHIPS_PER_ENV];
    Island islands[MAX_ISLANDS];
    int island_count;
    uint8_t encounter_role[MAX_SHIPS_PER_ENV][MAX_SHIPS_PER_ENV];
    float distance_m[MAX_SHIPS_PER_ENV][MAX_SHIPS_PER_ENV];
    float dcpa_m[MAX_SHIPS_PER_ENV][MAX_SHIPS_PER_ENV];
    float tcpa_s[MAX_SHIPS_PER_ENV][MAX_SHIPS_PER_ENV];
    float encounter_start_heading_rad[MAX_SHIPS_PER_ENV][MAX_SHIPS_PER_ENV];
    float encounter_start_speed_mps[MAX_SHIPS_PER_ENV][MAX_SHIPS_PER_ENV];
    int step_idx;
    ReplayScenario replay;
    SeaLog logs[CONTROLLER_COUNT];
} SeaEnv;

typedef struct {
    int env_count;
    int ships_per_env;
    int mode;
    int ego_controller;
    int other_controller;
    int reward_conditioning;
    int max_islands;
    int scenario_steps;
    float world_size_m;
    float encounter_spawn_probability;
    SeaEnv *envs;
    float *observations;
    const int32_t *actions;
    float *rewards;
    uint8_t *terminals;
    int32_t *expert_actions;
} SeaBatch;

static inline float wrap_angle(float angle_rad) {
    return atan2f(sinf(angle_rad), cosf(angle_rad));
}

static inline float uniform_range(Rng *rng, float lo, float hi) {
    return lo + (hi - lo) * rng_uniform_f32(rng);
}

// clockwise bearing of (dx, dy) from a bow pointing at heading_rad, in [0, 360) degrees
static inline float relative_bearing_deg(float heading_rad, float dx, float dy) {
    float bearing_deg = wrap_angle(heading_rad - atan2f(dy, dx)) / DEG_TO_RAD;
    return bearing_deg < 0.0f ? bearing_deg + 360.0f : bearing_deg;
}

static inline float near_miss_distance_m(const Ship *a, const Ship *b) {
    return NEAR_MISS_BASE_M + NEAR_MISS_LENGTH_FACTOR * 0.5f * (a->length_m + b->length_m);
}

static inline int ship_is_agent(const SeaBatch *batch, const Ship *ship) {
    return ship->active && (batch->mode == MODE_SELFPLAY || ship->controller != CONTROLLER_REPLAY);
}

static void sample_vessel(Rng *rng, Ship *ship, float length_m) {
    ship->length_m = length_m;
    ship->max_speed_mps = uniform_range(rng, MAX_SPEED_MIN_MPS, MAX_SPEED_MAX_MPS);
    float design_speed_mps = ship->max_speed_mps;
    ship->nomoto_k_per_s = uniform_range(rng, NOMOTO_K_PRIME_MIN, NOMOTO_K_PRIME_MAX) * design_speed_mps / ship->length_m;
    ship->nomoto_t_s = uniform_range(rng, NOMOTO_T_PRIME_MIN, NOMOTO_T_PRIME_MAX) * ship->length_m / design_speed_mps;
    ship->speed_time_constant_s = SPEED_TIME_CONSTANT_PER_LENGTH_S * ship->length_m;
}

static void sample_reward_weights(Rng *rng, Ship *ship, int reward_conditioning) {
    for (int weight_idx = 0; weight_idx < REWARD_WEIGHT_COUNT; weight_idx++) {
        int safety_weight = weight_idx == WEIGHT_COLLISION || weight_idx == WEIGHT_PROGRESS;
        float lo = safety_weight ? CONDITIONING_SAFETY_MIN_MULTIPLIER : CONDITIONING_MIN_MULTIPLIER;
        ship->reward_weights[weight_idx] = reward_conditioning ? uniform_range(rng, lo, CONDITIONING_MAX_MULTIPLIER) : 1.0f;
    }
}

static float position_clearance_m(const SeaBatch *batch, const SeaEnv *env, int ship_idx, float x_m, float y_m) {
    float world_size_m = batch->world_size_m;
    float clearance_m = fminf(fminf(x_m, world_size_m - x_m), fminf(y_m, world_size_m - y_m)) - SPAWN_MARGIN_M +
                        SPAWN_CLEARANCE_M;
    for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
        const Island *island = &env->islands[island_idx];
        float surface_m = hypotf(x_m - island->x_m, y_m - island->y_m) - island->radius_m - ISLAND_CLEARANCE_M;
        clearance_m = fminf(clearance_m, surface_m + SPAWN_CLEARANCE_M);
    }
    for (int other_idx = 0; other_idx < batch->ships_per_env; other_idx++) {
        const Ship *other = &env->ships[other_idx];
        if (other_idx == ship_idx || !other->active) {
            continue;
        }
        clearance_m = fminf(clearance_m, hypotf(x_m - other->x_m, y_m - other->y_m));
    }
    return clearance_m;
}

static int point_in_open_water(const SeaBatch *batch, const SeaEnv *env, float x_m, float y_m) {
    float world_size_m = batch->world_size_m;
    if (x_m < SPAWN_MARGIN_M || y_m < SPAWN_MARGIN_M || x_m > world_size_m - SPAWN_MARGIN_M ||
        y_m > world_size_m - SPAWN_MARGIN_M) {
        return 0;
    }
    for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
        const Island *island = &env->islands[island_idx];
        if (hypotf(x_m - island->x_m, y_m - island->y_m) < island->radius_m + ISLAND_CLEARANCE_M) {
            return 0;
        }
    }
    return 1;
}

static void sample_goal(SeaBatch *batch, SeaEnv *env, Ship *ship) {
    for (int attempt = 0; attempt < MAX_SPAWN_ATTEMPTS; attempt++) {
        float angle_rad = uniform_range(&env->rng, -PI_F, PI_F);
        float distance_m = uniform_range(&env->rng, GOAL_MIN_M, GOAL_MAX_M);
        ship->goal_x_m = ship->x_m + distance_m * cosf(angle_rad);
        ship->goal_y_m = ship->y_m + distance_m * sinf(angle_rad);
        if (point_in_open_water(batch, env, ship->goal_x_m, ship->goal_y_m)) {
            break;
        }
    }
    ship->goal_distance_m = hypotf(ship->goal_x_m - ship->x_m, ship->goal_y_m - ship->y_m);
}

static void reset_ship_motion(Ship *ship, float heading_rad, float speed_mps) {
    ship->heading_rad = heading_rad;
    ship->speed_mps = speed_mps;
    ship->speed_target_mps = speed_mps;
    ship->speed_target_changed = 0;
    ship->yaw_rate_radps = 0.0f;
    ship->rudder_rad = 0.0f;
    ship->rudder_target_rad = 0.0f;
    ship->prev_x_m = ship->x_m;
    ship->prev_y_m = ship->y_m;
    ship->episode_steps = 0;
    ship->episode_return = 0.0f;
    ship->rule_holding = 0;
    ship->sbmpc_prev_candidate = SBMPC_KEEP_CANDIDATE;
}

// best of MAX_SPAWN_ATTEMPTS by clearance; dense configs settle for the roomiest spot found
static void spawn_ship_random(SeaBatch *batch, SeaEnv *env, int ship_idx) {
    Ship *ship = &env->ships[ship_idx];
    float best_x_m = 0.5f * batch->world_size_m;
    float best_y_m = 0.5f * batch->world_size_m;
    float best_clearance_m = -INFINITY;
    for (int attempt = 0; attempt < MAX_SPAWN_ATTEMPTS && best_clearance_m < SPAWN_CLEARANCE_M; attempt++) {
        float x_m = uniform_range(&env->rng, SPAWN_MARGIN_M, batch->world_size_m - SPAWN_MARGIN_M);
        float y_m = uniform_range(&env->rng, SPAWN_MARGIN_M, batch->world_size_m - SPAWN_MARGIN_M);
        float clearance_m = position_clearance_m(batch, env, ship_idx, x_m, y_m);
        best_x_m = clearance_m > best_clearance_m ? x_m : best_x_m;
        best_y_m = clearance_m > best_clearance_m ? y_m : best_y_m;
        best_clearance_m = fmaxf(best_clearance_m, clearance_m);
    }
    ship->x_m = best_x_m;
    ship->y_m = best_y_m;
    sample_goal(batch, env, ship);
    float goal_heading_rad = atan2f(ship->goal_y_m - ship->y_m, ship->goal_x_m - ship->x_m);
    float speed_mps = uniform_range(&env->rng, INITIAL_SPEED_FRACTION_MIN, 1.0f) * ship->max_speed_mps;
    reset_ship_motion(ship, goal_heading_rad + uniform_range(&env->rng, -0.25f * PI_F, 0.25f * PI_F), speed_mps);
}

// places the ship on a collision course with a random agent: head-on, crossing or overtaking
static int spawn_ship_encounter(SeaBatch *batch, SeaEnv *env, int ship_idx) {
    Ship *ship = &env->ships[ship_idx];
    int target_idx = rng_below(&env->rng, batch->ships_per_env);
    const Ship *target = &env->ships[target_idx];
    if (target_idx == ship_idx || !target->active) {
        return 0;
    }
    float meet_s = uniform_range(&env->rng, ENCOUNTER_MEET_MIN_S, ENCOUNTER_MEET_MAX_S);
    float meet_x_m = target->x_m + target->speed_mps * cosf(target->heading_rad) * meet_s;
    float meet_y_m = target->y_m + target->speed_mps * sinf(target->heading_rad) * meet_s;
    int encounter_kind = rng_below(&env->rng, ENCOUNTER_KIND_COUNT);
    float speed_mps = uniform_range(&env->rng, INITIAL_SPEED_FRACTION_MIN, 1.0f) * ship->max_speed_mps;
    float relative_heading_rad = PI_F + uniform_range(&env->rng, -HEAD_ON_JITTER_DEG, HEAD_ON_JITTER_DEG) * DEG_TO_RAD;
    if (encounter_kind == 1) {
        float crossing_deg = uniform_range(&env->rng, CROSSING_ANGLE_MIN_DEG, CROSSING_ANGLE_MAX_DEG);
        relative_heading_rad = (rng_below(&env->rng, 2) ? 1.0f : -1.0f) * crossing_deg * DEG_TO_RAD;
    } else if (encounter_kind == 2) {
        relative_heading_rad = uniform_range(&env->rng, -OVERTAKING_JITTER_DEG, OVERTAKING_JITTER_DEG) * DEG_TO_RAD;
        speed_mps = fminf(ship->max_speed_mps, target->speed_mps + OVERTAKING_SPEED_MARGIN_MPS);
    }
    float heading_rad = wrap_angle(target->heading_rad + relative_heading_rad);
    float x_m = meet_x_m - speed_mps * cosf(heading_rad) * meet_s;
    float y_m = meet_y_m - speed_mps * sinf(heading_rad) * meet_s;
    int meet_in_water = point_in_open_water(batch, env, meet_x_m, meet_y_m);
    if (!meet_in_water || position_clearance_m(batch, env, ship_idx, x_m, y_m) < SPAWN_CLEARANCE_M) {
        return 0;
    }
    ship->x_m = x_m;
    ship->y_m = y_m;
    float beyond_m = uniform_range(&env->rng, GOAL_BEYOND_MEET_MIN_M, GOAL_BEYOND_MEET_MAX_M);
    ship->goal_x_m = meet_x_m + beyond_m * cosf(heading_rad);
    ship->goal_y_m = meet_y_m + beyond_m * sinf(heading_rad);
    if (!point_in_open_water(batch, env, ship->goal_x_m, ship->goal_y_m)) {
        ship->goal_x_m = meet_x_m;
        ship->goal_y_m = meet_y_m;
    }
    ship->goal_distance_m = hypotf(ship->goal_x_m - x_m, ship->goal_y_m - y_m);
    reset_ship_motion(ship, heading_rad, speed_mps);
    return 1;
}

static void clear_ship_encounters(SeaBatch *batch, SeaEnv *env, int ship_idx) {
    for (int other_idx = 0; other_idx < batch->ships_per_env; other_idx++) {
        env->encounter_role[ship_idx][other_idx] = ROLE_NONE;
        env->encounter_role[other_idx][ship_idx] = ROLE_NONE;
    }
}

static void respawn_ship(SeaBatch *batch, SeaEnv *env, int ship_idx) {
    Ship *ship = &env->ships[ship_idx];
    ship->active = 0;
    clear_ship_encounters(batch, env, ship_idx);
    sample_vessel(&env->rng, ship, uniform_range(&env->rng, LENGTH_MIN_M, LENGTH_MAX_M));
    sample_reward_weights(&env->rng, ship, batch->reward_conditioning);
    int wants_encounter = rng_uniform_f32(&env->rng) < batch->encounter_spawn_probability;
    int placed = 0;
    for (int attempt = 0; attempt < MAX_SPAWN_ATTEMPTS && wants_encounter && !placed; attempt++) {
        placed = spawn_ship_encounter(batch, env, ship_idx);
    }
    if (!placed) {
        spawn_ship_random(batch, env, ship_idx);
    }
    ship->active = 1;
}

static void generate_islands(SeaBatch *batch, SeaEnv *env) {
    env->island_count = batch->max_islands > 0 ? rng_below(&env->rng, batch->max_islands + 1) : 0;
    for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
        Island *island = &env->islands[island_idx];
        island->radius_m = uniform_range(&env->rng, ISLAND_RADIUS_MIN_M, ISLAND_RADIUS_MAX_M);
        island->x_m = uniform_range(&env->rng, island->radius_m, batch->world_size_m - island->radius_m);
        island->y_m = uniform_range(&env->rng, island->radius_m, batch->world_size_m - island->radius_m);
    }
}

static void load_replay_step(SeaBatch *batch, SeaEnv *env) {
    const ReplayScenario *replay = &env->replay;
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        Ship *ship = &env->ships[ship_idx];
        if (ship_idx == replay->ego_idx || ship_idx >= replay->ship_count) {
            continue;
        }
        size_t sample_idx = (size_t) ship_idx * (size_t) replay->step_count + (size_t) env->step_idx;
        ship->active = replay->valid[sample_idx];
        ship->prev_x_m = ship->x_m;
        ship->prev_y_m = ship->y_m;
        ship->x_m = replay->x_m[sample_idx];
        ship->y_m = replay->y_m[sample_idx];
        ship->heading_rad = replay->heading_rad[sample_idx];
        ship->speed_mps = replay->speed_mps[sample_idx];
    }
}

static void reset_replay_scenario(SeaBatch *batch, SeaEnv *env) {
    const ReplayScenario *replay = &env->replay;
    env->island_count = 0;
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        Ship *ship = &env->ships[ship_idx];
        memset(ship, 0, sizeof(*ship));
        if (ship_idx >= replay->ship_count) {
            continue;
        }
        ship->controller = ship_idx == replay->ego_idx ? batch->ego_controller : CONTROLLER_REPLAY;
        sample_vessel(&env->rng, ship, replay->length_m[ship_idx]);
        sample_reward_weights(&env->rng, ship, 0);
    }
    load_replay_step(batch, env);
    Ship *ego = &env->ships[replay->ego_idx];
    size_t ego_first = (size_t) replay->ego_idx * (size_t) replay->step_count;
    size_t ego_last = ego_first + (size_t) replay->step_count - 1;
    ego->active = 1;
    ego->x_m = replay->x_m[ego_first];
    ego->y_m = replay->y_m[ego_first];
    ego->max_speed_mps = fmaxf(ego->max_speed_mps, replay->speed_mps[ego_first]);
    ego->goal_x_m = replay->x_m[ego_last];
    ego->goal_y_m = replay->y_m[ego_last];
    ego->goal_distance_m = hypotf(ego->goal_x_m - ego->x_m, ego->goal_y_m - ego->y_m);
    reset_ship_motion(ego, replay->heading_rad[ego_first], replay->speed_mps[ego_first]);
}

static void reset_scenario(SeaBatch *batch, SeaEnv *env) {
    env->step_idx = 0;
    memset(env->encounter_role, 0, sizeof(env->encounter_role));
    if (batch->mode == MODE_REPLAY) {
        reset_replay_scenario(batch, env);
        return;
    }
    generate_islands(batch, env);
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        env->ships[ship_idx].active = 0;
        env->ships[ship_idx].controller = ship_idx == 0 ? batch->ego_controller : batch->other_controller;
    }
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        respawn_ship(batch, env, ship_idx);
    }
}

static int rudder_level_for_heading(const Ship *ship, float desired_heading_rad) {
    float heading_error_rad = wrap_angle(desired_heading_rad - ship->heading_rad);
    float rudder_deg = fmaxf(-MAX_RUDDER_DEG, fminf(MAX_RUDDER_DEG, RULE_HEADING_GAIN * heading_error_rad / DEG_TO_RAD));
    static const float rudder_levels_deg[RUDDER_LEVEL_COUNT] = {-35.0f, -20.0f, -10.0f, 0.0f, 10.0f, 20.0f, 35.0f};
    int best_level = RUDDER_LEVEL_CENTER;
    for (int level_idx = 0; level_idx < RUDDER_LEVEL_COUNT; level_idx++) {
        int closer = fabsf(rudder_levels_deg[level_idx] - rudder_deg) < fabsf(rudder_levels_deg[best_level] - rudder_deg);
        best_level = closer ? level_idx : best_level;
    }
    return best_level;
}

static float island_avoidance_heading(const SeaEnv *env, const Ship *ship, float desired_heading_rad) {
    float forward_x = cosf(ship->heading_rad);
    float forward_y = sinf(ship->heading_rad);
    for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
        const Island *island = &env->islands[island_idx];
        float dx = island->x_m - ship->x_m;
        float dy = island->y_m - ship->y_m;
        float ahead_m = dx * forward_x + dy * forward_y;
        float lateral_m = forward_x * dy - forward_y * dx;
        int in_path = ahead_m > 0.0f && ahead_m < RULE_ISLAND_LOOKAHEAD_M + island->radius_m &&
                      fabsf(lateral_m) < island->radius_m + ISLAND_CLEARANCE_M + ship->length_m;
        if (in_path) {
            return ship->heading_rad + (lateral_m > 0.0f ? -1.0f : 1.0f) * RULE_ISLAND_AVOID_DEG * DEG_TO_RAD;
        }
    }
    return desired_heading_rad;
}

static int pair_in_close_quarters(const SeaEnv *env, int ship_idx, int other_idx) {
    float tcpa_s = env->tcpa_s[ship_idx][other_idx];
    float near_miss_m = near_miss_distance_m(&env->ships[ship_idx], &env->ships[other_idx]);
    int converging = env->dcpa_m[ship_idx][other_idx] < CLOSE_QUARTERS_DCPA_M && tcpa_s > 0.0f && tcpa_s < CLOSE_QUARTERS_TCPA_S;
    return converging || env->distance_m[ship_idx][other_idx] < 2.0f * near_miss_m;
}

static int pair_has_collision_risk(const SeaEnv *env, int ship_idx, int other_idx) {
    float tcpa_s = env->tcpa_s[ship_idx][other_idx];
    return env->distance_m[ship_idx][other_idx] < ENCOUNTER_RANGE_M && env->dcpa_m[ship_idx][other_idx] < RISK_DCPA_M &&
           tcpa_s > 0.0f && tcpa_s < RISK_TCPA_S;
}

static float boundary_avoidance_heading(const SeaBatch *batch, const Ship *ship, float desired_heading_rad) {
    float ahead_x_m = ship->x_m + RULE_BOUNDARY_LOOKAHEAD_M * cosf(ship->heading_rad);
    float ahead_y_m = ship->y_m + RULE_BOUNDARY_LOOKAHEAD_M * sinf(ship->heading_rad);
    float world_size_m = batch->world_size_m;
    int leaving = ahead_x_m < SPAWN_MARGIN_M || ahead_y_m < SPAWN_MARGIN_M || ahead_x_m > world_size_m - SPAWN_MARGIN_M ||
                  ahead_y_m > world_size_m - SPAWN_MARGIN_M;
    float center_heading_rad = atan2f(0.5f * world_size_m - ship->y_m, 0.5f * world_size_m - ship->x_m);
    int goal_close = ship->goal_distance_m < RULE_BOUNDARY_LOOKAHEAD_M;
    return leaving && !goal_close ? center_heading_rad : desired_heading_rad;
}

// policy actions are autopilot course offsets from the goal bearing (positive = port), mapped onto rudder levels
static int policy_course_action(const Ship *ship, int action) {
    static const float course_offsets_deg[COURSE_LEVEL_COUNT] = {-90.0f, -45.0f, -20.0f, 0.0f, 20.0f, 45.0f, 90.0f};
    int course_level = action / SPEED_ACTION_COUNT;
    int speed_action = action % SPEED_ACTION_COUNT;
    float goal_bearing_rad = atan2f(ship->goal_y_m - ship->y_m, ship->goal_x_m - ship->x_m);
    float desired_heading_rad = goal_bearing_rad + course_offsets_deg[course_level] * DEG_TO_RAD;
    return rudder_level_for_heading(ship, desired_heading_rad) * SPEED_ACTION_COUNT + speed_action;
}

// rule-based COLREGs baseline: give way to starboard until passed, stand on while risk lasts, turn hard in extremis
static int rule_based_action(const SeaBatch *batch, const SeaEnv *env, Ship *ship, int ship_idx) {
    float desired_heading_rad = atan2f(ship->goal_y_m - ship->y_m, ship->goal_x_m - ship->x_m);
    int risky_give_way = 0;
    int pending_give_way = 0;
    int risky_stand_on = 0;
    float stand_on_heading_rad = ship->heading_rad;
    int in_extremis = 0;
    for (int other_idx = 0; other_idx < batch->ships_per_env; other_idx++) {
        unsigned role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
        if (other_idx == ship_idx || !env->ships[other_idx].active || role == ROLE_NONE) {
            continue;
        }
        float tcpa_s = env->tcpa_s[ship_idx][other_idx];
        int risk = pair_has_collision_risk(env, ship_idx, other_idx);
        int gives_way = role == ROLE_GIVE_WAY || role == ROLE_HEAD_ON;
        in_extremis |= env->dcpa_m[ship_idx][other_idx] < CLOSE_QUARTERS_DCPA_M && tcpa_s > 0.0f && tcpa_s < CLOSE_QUARTERS_TCPA_S;
        risky_give_way |= gives_way && risk;
        pending_give_way |= gives_way && tcpa_s > 0.0f;
        int stands_on = role == ROLE_STAND_ON && risk;
        stand_on_heading_rad = stands_on && !risky_stand_on ? env->encounter_start_heading_rad[ship_idx][other_idx] : stand_on_heading_rad;
        risky_stand_on |= stands_on;
    }
    if (risky_give_way && !ship->rule_holding) {
        ship->rule_holding = 1;
        ship->rule_hold_steps = 0;
        ship->rule_hold_heading_rad = ship->heading_rad - RULE_STARBOARD_OFFSET_DEG * DEG_TO_RAD;
    }
    ship->rule_hold_steps += ship->rule_holding;
    ship->rule_holding &= pending_give_way && (risky_give_way || ship->rule_hold_steps < RULE_MAX_HOLD_STEPS);
    desired_heading_rad = risky_stand_on ? stand_on_heading_rad : desired_heading_rad;
    desired_heading_rad = ship->rule_holding ? ship->rule_hold_heading_rad : desired_heading_rad;
    desired_heading_rad = island_avoidance_heading(env, ship, desired_heading_rad);
    desired_heading_rad = boundary_avoidance_heading(batch, ship, desired_heading_rad);
    if (in_extremis) {
        return RULE_EXTREMIS_RUDDER_LEVEL * SPEED_ACTION_COUNT + SPEED_ACTION_HOLD;
    }
    int speed_action = risky_stand_on || ship->rule_holding ? SPEED_ACTION_HOLD : SPEED_ACTION_FASTER;
    return rudder_level_for_heading(ship, desired_heading_rad) * SPEED_ACTION_COUNT + speed_action;
}

static float sbmpc_turn_seconds(const Ship *ship, float heading_change_rad) {
    float turn_rate_radps = ship->nomoto_k_per_s * ship->speed_mps / ship->max_speed_mps * MAX_RUDDER_DEG * DEG_TO_RAD;
    return fminf(SBMPC_HORIZON_S, fabsf(heading_change_rad) / turn_rate_radps + ship->nomoto_t_s);
}

static int point_outside_world(const SeaBatch *batch, float x_m, float y_m, float margin_m) {
    float world_size_m = batch->world_size_m;
    return x_m < margin_m || y_m < margin_m || x_m > world_size_m - margin_m || y_m > world_size_m - margin_m;
}

// checks the turn's end point, then a lookahead along the candidate heading from there
static int heading_leads_to_hazard(const SeaBatch *batch, const SeaEnv *env, const Ship *ship, float heading_rad) {
    float heading_change_rad = wrap_angle(heading_rad - ship->heading_rad);
    float turn_distance_m = ship->speed_mps * sbmpc_turn_seconds(ship, heading_change_rad);
    float chord_heading_rad = ship->heading_rad + 0.5f * heading_change_rad;
    float turn_end_x_m = ship->x_m + turn_distance_m * cosf(chord_heading_rad);
    float turn_end_y_m = ship->y_m + turn_distance_m * sinf(chord_heading_rad);
    float forward_x = cosf(heading_rad);
    float forward_y = sinf(heading_rad);
    float ahead_x_m = turn_end_x_m + SBMPC_HAZARD_LOOKAHEAD_M * forward_x;
    float ahead_y_m = turn_end_y_m + SBMPC_HAZARD_LOOKAHEAD_M * forward_y;
    int goal_far = ship->goal_distance_m > SBMPC_HAZARD_LOOKAHEAD_M;
    int blocked = point_outside_world(batch, turn_end_x_m, turn_end_y_m, 0.0f) ||
                  (goal_far && point_outside_world(batch, ahead_x_m, ahead_y_m, SPAWN_MARGIN_M));
    for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
        const Island *island = &env->islands[island_idx];
        float dx = island->x_m - turn_end_x_m;
        float dy = island->y_m - turn_end_y_m;
        float ahead_m = dx * forward_x + dy * forward_y;
        float lateral_m = forward_x * dy - forward_y * dx;
        float clearance_m = island->radius_m + ISLAND_CLEARANCE_M + ship->length_m;
        blocked |= hypotf(dx, dy) < clearance_m;
        blocked |= ahead_m > 0.0f && ahead_m < SBMPC_HAZARD_LOOKAHEAD_M + island->radius_m && fabsf(lateral_m) < clearance_m;
    }
    return blocked;
}

static float clamped_cpa_m(float dx_m, float dy_m, float dvx_mps, float dvy_mps, float max_time_s, float *tcpa_s) {
    float relative_speed_sq = fmaxf(dvx_mps * dvx_mps + dvy_mps * dvy_mps, MIN_RELATIVE_SPEED_SQ);
    *tcpa_s = fmaxf(0.0f, fminf(max_time_s, -(dx_m * dvx_mps + dy_m * dvy_mps) / relative_speed_sq));
    return hypotf(dx_m + dvx_mps * *tcpa_s, dy_m + dvy_mps * *tcpa_s);
}

static float sbmpc_proximity_cost(float dcpa_m, float tcpa_s) {
    return fmaxf(0.0f, 1.0f - dcpa_m / SBMPC_SAFE_DISTANCE_M) * SBMPC_TIME_DECAY_S / (SBMPC_TIME_DECAY_S + tcpa_s);
}

// own ship turns along the chord at its full-rudder rate, then holds the candidate; others keep course and speed
static float sbmpc_traffic_cost(const SeaBatch *batch, const SeaEnv *env, int ship_idx, float heading_rad, float speed_mps) {
    const Ship *ship = &env->ships[ship_idx];
    float heading_change_rad = wrap_angle(heading_rad - ship->heading_rad);
    float turn_s = sbmpc_turn_seconds(ship, heading_change_rad);
    float chord_heading_rad = ship->heading_rad + 0.5f * heading_change_rad;
    float turn_vx = ship->speed_mps * cosf(chord_heading_rad);
    float turn_vy = ship->speed_mps * sinf(chord_heading_rad);
    float own_vx = speed_mps * cosf(heading_rad);
    float own_vy = speed_mps * sinf(heading_rad);
    float collision_cost = 0.0f;
    int port_turn = 0;
    int crosses_ahead = 0;
    for (int other_idx = 0; other_idx < batch->ships_per_env; other_idx++) {
        const Ship *other = &env->ships[other_idx];
        if (other_idx == ship_idx || !other->active) {
            continue;
        }
        float other_forward_x = cosf(other->heading_rad);
        float other_forward_y = sinf(other->heading_rad);
        float other_vx = other->speed_mps * other_forward_x;
        float other_vy = other->speed_mps * other_forward_y;
        float dx = other->x_m - ship->x_m;
        float dy = other->y_m - ship->y_m;
        float turn_tcpa_s;
        float turn_dcpa_m = clamped_cpa_m(dx, dy, other_vx - turn_vx, other_vy - turn_vy, turn_s, &turn_tcpa_s);
        float after_dx = dx + (other_vx - turn_vx) * turn_s;
        float after_dy = dy + (other_vy - turn_vy) * turn_s;
        float after_tcpa_s;
        float after_dcpa_m = clamped_cpa_m(after_dx, after_dy, other_vx - own_vx, other_vy - own_vy, SBMPC_HORIZON_S - turn_s, &after_tcpa_s);
        collision_cost = fmaxf(collision_cost, sbmpc_proximity_cost(turn_dcpa_m, turn_tcpa_s));
        collision_cost = fmaxf(collision_cost, sbmpc_proximity_cost(after_dcpa_m, turn_s + after_tcpa_s));
        unsigned role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
        int gives_way = role == ROLE_GIVE_WAY || role == ROLE_HEAD_ON;
        if (!gives_way || !pair_has_collision_risk(env, ship_idx, other_idx)) {
            continue;
        }
        float course_change_rad = wrap_angle(heading_rad - env->encounter_start_heading_rad[ship_idx][other_idx]);
        port_turn |= course_change_rad > PORT_TURN_TOLERANCE_DEG * DEG_TO_RAD;
        float cpa_dx = after_dx + (other_vx - own_vx) * after_tcpa_s;
        float cpa_dy = after_dy + (other_vy - own_vy) * after_tcpa_s;
        float own_ahead_at_cpa_m = -(cpa_dx * other_forward_x + cpa_dy * other_forward_y);
        crosses_ahead |= role == ROLE_GIVE_WAY && after_tcpa_s > 0.0f && own_ahead_at_cpa_m > 0.0f && after_dcpa_m < CROSS_AHEAD_RANGE_M;
    }
    return SBMPC_COLLISION_COST * collision_cost + SBMPC_PORT_TURN_COST * (float) port_turn +
           SBMPC_CROSS_AHEAD_COST * (float) crosses_ahead;
}

// scenario-based MPC baseline: the policy's course offsets x three speeds, plus keeping course and speed
static int sbmpc_action(const SeaBatch *batch, const SeaEnv *env, Ship *ship, int ship_idx) {
    static const float course_offsets_deg[COURSE_LEVEL_COUNT] = {-90.0f, -45.0f, -20.0f, 0.0f, 20.0f, 45.0f, 90.0f};
    static const float speed_fractions[SBMPC_SPEED_LEVEL_COUNT] = {0.4f, 0.7f, 1.0f};
    float goal_bearing_rad = atan2f(ship->goal_y_m - ship->y_m, ship->goal_x_m - ship->x_m);
    float keep_heading_rad = ship->heading_rad;
    float keep_speed_mps = ship->speed_target_mps;
    int stands_on = 0;
    for (int other_idx = 0; other_idx < batch->ships_per_env; other_idx++) {
        unsigned role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
        int risky_stand_on = role == ROLE_STAND_ON && env->ships[other_idx].active &&
                             pair_has_collision_risk(env, ship_idx, other_idx) && !pair_in_close_quarters(env, ship_idx, other_idx);
        keep_heading_rad = risky_stand_on && !stands_on ? env->encounter_start_heading_rad[ship_idx][other_idx] : keep_heading_rad;
        keep_speed_mps = risky_stand_on && !stands_on ? env->encounter_start_speed_mps[ship_idx][other_idx] : keep_speed_mps;
        stands_on |= risky_stand_on;
    }
    int best_candidate = SBMPC_KEEP_CANDIDATE;
    float best_cost = INFINITY;
    float best_heading_rad = keep_heading_rad;
    float best_speed_mps = keep_speed_mps;
    for (int candidate = 0; candidate < SBMPC_CANDIDATE_COUNT; candidate++) {
        int keeps_course = candidate == SBMPC_KEEP_CANDIDATE;
        float heading_rad = keeps_course ? keep_heading_rad
                                         : goal_bearing_rad + course_offsets_deg[candidate / SBMPC_SPEED_LEVEL_COUNT] * DEG_TO_RAD;
        float speed_mps = keeps_course ? keep_speed_mps : speed_fractions[candidate % SBMPC_SPEED_LEVEL_COUNT] * ship->max_speed_mps;
        float cost = sbmpc_traffic_cost(batch, env, ship_idx, heading_rad, speed_mps);
        cost += SBMPC_HAZARD_COST * (float) heading_leads_to_hazard(batch, env, ship, heading_rad);
        cost += SBMPC_STAND_ON_COST * (float) (stands_on && !keeps_course);
        cost += SBMPC_COURSE_COST * (1.0f - cosf(heading_rad - goal_bearing_rad));
        cost += SBMPC_SPEED_COST * (1.0f - speed_mps / ship->max_speed_mps);
        cost += SBMPC_CHANGE_COST * (float) (candidate != ship->sbmpc_prev_candidate);
        int better = cost < best_cost;
        best_cost = better ? cost : best_cost;
        best_candidate = better ? candidate : best_candidate;
        best_heading_rad = better ? heading_rad : best_heading_rad;
        best_speed_mps = better ? speed_mps : best_speed_mps;
    }
    ship->sbmpc_prev_candidate = best_candidate;
    int speed_action = best_speed_mps > ship->speed_target_mps + SBMPC_SPEED_DEADBAND_MPS ? SPEED_ACTION_FASTER : SPEED_ACTION_HOLD;
    speed_action = best_speed_mps < ship->speed_target_mps - SBMPC_SPEED_DEADBAND_MPS ? SPEED_ACTION_SLOWER : speed_action;
    float best_offset_deg = wrap_angle(best_heading_rad - goal_bearing_rad) / DEG_TO_RAD;
    int course_level = RUDDER_LEVEL_CENTER;
    for (int level_idx = 0; level_idx < COURSE_LEVEL_COUNT; level_idx++) {
        int closer = fabsf(course_offsets_deg[level_idx] - best_offset_deg) < fabsf(course_offsets_deg[course_level] - best_offset_deg);
        course_level = closer ? level_idx : course_level;
    }
    ship->expert_action = course_level * SPEED_ACTION_COUNT + speed_action;
    return rudder_level_for_heading(ship, best_heading_rad) * SPEED_ACTION_COUNT + speed_action;
}

static int straight_action(const SeaEnv *env, int ship_idx) {
    const Ship *ship = &env->ships[ship_idx];
    float goal_heading_rad = atan2f(ship->goal_y_m - ship->y_m, ship->goal_x_m - ship->x_m);
    return rudder_level_for_heading(ship, goal_heading_rad) * SPEED_ACTION_COUNT + SPEED_ACTION_FASTER;
}

static void apply_actions(SeaBatch *batch, SeaEnv *env, const int32_t *env_actions) {
    static const float rudder_levels_deg[RUDDER_LEVEL_COUNT] = {-35.0f, -20.0f, -10.0f, 0.0f, 10.0f, 20.0f, 35.0f};
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        Ship *ship = &env->ships[ship_idx];
        if (!ship->active || ship->controller == CONTROLLER_REPLAY) {
            continue;
        }
        int action = env_actions[ship_idx];
        action = ship->controller == CONTROLLER_POLICY ? policy_course_action(ship, action) : action;
        action = ship->controller == CONTROLLER_RULE_BASED ? rule_based_action(batch, env, ship, ship_idx) : action;
        action = ship->controller == CONTROLLER_STRAIGHT ? straight_action(env, ship_idx) : action;
        action = ship->controller == CONTROLLER_SBMPC ? sbmpc_action(batch, env, ship, ship_idx) : action;
        size_t agent_idx = (size_t) (env - batch->envs) * (size_t) batch->ships_per_env + (size_t) ship_idx;
        batch->expert_actions[agent_idx] = ship->controller == CONTROLLER_SBMPC ? ship->expert_action : batch->expert_actions[agent_idx];
        int rudder_level = action / SPEED_ACTION_COUNT;
        int speed_action = action % SPEED_ACTION_COUNT;
        ship->rudder_target_rad = rudder_levels_deg[rudder_level] * DEG_TO_RAD;
        float speed_delta_mps = (float) (speed_action - SPEED_ACTION_HOLD) * SPEED_STEP_MPS;
        float new_target_mps = fmaxf(MIN_SPEED_FRACTION * ship->max_speed_mps,
                                     fminf(ship->max_speed_mps, ship->speed_target_mps + speed_delta_mps));
        ship->speed_target_changed = new_target_mps != ship->speed_target_mps;
        ship->speed_target_mps = new_target_mps;
    }
}

// first-order Nomoto steering, first-order speed response, rate-limited rudder
static void integrate_dynamics(SeaBatch *batch, SeaEnv *env) {
    const float substep_s = DT_SECONDS / (float) PHYSICS_SUBSTEPS;
    const float max_rudder_step_rad = RUDDER_RATE_DEG_S * DEG_TO_RAD * substep_s;
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        Ship *ship = &env->ships[ship_idx];
        if (!ship->active || ship->controller == CONTROLLER_REPLAY) {
            continue;
        }
        ship->prev_x_m = ship->x_m;
        ship->prev_y_m = ship->y_m;
        float rudder_before_rad = ship->rudder_rad;
        for (int substep = 0; substep < PHYSICS_SUBSTEPS; substep++) {
            float rudder_error_rad = ship->rudder_target_rad - ship->rudder_rad;
            ship->rudder_rad += fmaxf(-max_rudder_step_rad, fminf(max_rudder_step_rad, rudder_error_rad));
            float speed_ratio = ship->speed_mps / ship->max_speed_mps;
            float gain_per_s = ship->nomoto_k_per_s * speed_ratio;
            ship->yaw_rate_radps += substep_s * (gain_per_s * ship->rudder_rad - ship->yaw_rate_radps) / ship->nomoto_t_s;
            ship->speed_mps += substep_s * (ship->speed_target_mps - ship->speed_mps) / ship->speed_time_constant_s;
            ship->heading_rad = wrap_angle(ship->heading_rad + substep_s * ship->yaw_rate_radps);
            ship->x_m += substep_s * ship->speed_mps * cosf(ship->heading_rad);
            ship->y_m += substep_s * ship->speed_mps * sinf(ship->heading_rad);
        }
        env->events[ship_idx].rudder_change_rad = fabsf(ship->rudder_rad - rudder_before_rad);
    }
}

static void compute_pair_geometry(SeaBatch *batch, SeaEnv *env) {
    int ship_count = batch->ships_per_env;
    for (int pair_idx = 0; pair_idx < ship_count * ship_count; pair_idx++) {
        int ship_idx = pair_idx / ship_count;
        int other_idx = pair_idx % ship_count;
        if (other_idx <= ship_idx) {
            continue;
        }
        const Ship *a = &env->ships[ship_idx];
        const Ship *b = &env->ships[other_idx];
        float dx = b->x_m - a->x_m;
        float dy = b->y_m - a->y_m;
        float dvx = b->speed_mps * cosf(b->heading_rad) - a->speed_mps * cosf(a->heading_rad);
        float dvy = b->speed_mps * sinf(b->heading_rad) - a->speed_mps * sinf(a->heading_rad);
        float relative_speed_sq = dvx * dvx + dvy * dvy;
        float tcpa_s = relative_speed_sq > MIN_RELATIVE_SPEED_SQ ? -(dx * dvx + dy * dvy) / relative_speed_sq : 0.0f;
        float dcpa_m = hypotf(dx + dvx * tcpa_s, dy + dvy * tcpa_s);
        float distance_m = hypotf(dx, dy);
        env->distance_m[ship_idx][other_idx] = env->distance_m[other_idx][ship_idx] = distance_m;
        env->dcpa_m[ship_idx][other_idx] = env->dcpa_m[other_idx][ship_idx] = dcpa_m;
        env->tcpa_s[ship_idx][other_idx] = env->tcpa_s[other_idx][ship_idx] = tcpa_s;
    }
}

// COLREGs rules 13-15: overtaking takes precedence, then head-on, then crossing
static void classify_encounter(SeaEnv *env, int ship_idx, int other_idx) {
    const Ship *a = &env->ships[ship_idx];
    const Ship *b = &env->ships[other_idx];
    float bearing_ab_deg = relative_bearing_deg(a->heading_rad, b->x_m - a->x_m, b->y_m - a->y_m);
    float bearing_ba_deg = relative_bearing_deg(b->heading_rad, a->x_m - b->x_m, a->y_m - b->y_m);
    int a_abaft_b = bearing_ba_deg > ABAFT_BEAM_DEG && bearing_ba_deg < 360.0f - ABAFT_BEAM_DEG;
    int b_abaft_a = bearing_ab_deg > ABAFT_BEAM_DEG && bearing_ab_deg < 360.0f - ABAFT_BEAM_DEG;
    int a_ahead_b = bearing_ba_deg < HEAD_ON_SECTOR_DEG || bearing_ba_deg > 360.0f - HEAD_ON_SECTOR_DEG;
    int b_ahead_a = bearing_ab_deg < HEAD_ON_SECTOR_DEG || bearing_ab_deg > 360.0f - HEAD_ON_SECTOR_DEG;
    uint8_t role_a;
    uint8_t role_b;
    if (a_abaft_b && a->speed_mps > b->speed_mps) {
        role_a = ROLE_GIVE_WAY;
    } else if (b_abaft_a && b->speed_mps > a->speed_mps) {
        role_a = ROLE_STAND_ON;
    } else if (a_ahead_b && b_ahead_a) {
        role_a = ROLE_HEAD_ON;
    } else {
        role_a = bearing_ab_deg < ABAFT_BEAM_DEG ? ROLE_GIVE_WAY : ROLE_STAND_ON;
    }
    role_b = role_a == ROLE_HEAD_ON ? ROLE_HEAD_ON : (role_a == ROLE_GIVE_WAY ? ROLE_STAND_ON : ROLE_GIVE_WAY);
    env->encounter_role[ship_idx][other_idx] = role_a;
    env->encounter_role[other_idx][ship_idx] = role_b;
    env->encounter_start_heading_rad[ship_idx][other_idx] = a->heading_rad;
    env->encounter_start_heading_rad[other_idx][ship_idx] = b->heading_rad;
    env->encounter_start_speed_mps[ship_idx][other_idx] = a->speed_mps;
    env->encounter_start_speed_mps[other_idx][ship_idx] = b->speed_mps;
}

// counts this step's rule breaches of ship_idx toward other_idx; returns 1 if any
static int detect_violations(SeaEnv *env, int ship_idx, int other_idx) {
    const Ship *ship = &env->ships[ship_idx];
    const Ship *other = &env->ships[other_idx];
    unsigned role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
    float course_change_rad = wrap_angle(ship->heading_rad - env->encounter_start_heading_rad[ship_idx][other_idx]);
    float start_speed_mps = env->encounter_start_speed_mps[ship_idx][other_idx];
    int port_turn = course_change_rad > PORT_TURN_TOLERANCE_DEG * DEG_TO_RAD;
    int maneuvering = fabsf(course_change_rad) > STAND_ON_COURSE_TOLERANCE_DEG * DEG_TO_RAD ||
                      fabsf(ship->speed_mps - start_speed_mps) > STAND_ON_SPEED_TOLERANCE_FRACTION * start_speed_mps;
    int risk = pair_has_collision_risk(env, ship_idx, other_idx);
    int port_violation = (role == ROLE_GIVE_WAY || role == ROLE_HEAD_ON) && port_turn && risk;
    int stand_on_violation = role == ROLE_STAND_ON && maneuvering && risk && !pair_in_close_quarters(env, ship_idx, other_idx);
    float forward_x = cosf(other->heading_rad);
    float forward_y = sinf(other->heading_rad);
    float lateral_now = forward_x * (ship->y_m - other->y_m) - forward_y * (ship->x_m - other->x_m);
    float lateral_before = forward_x * (ship->prev_y_m - other->prev_y_m) - forward_y * (ship->prev_x_m - other->prev_x_m);
    float ahead_m = forward_x * (ship->x_m - other->x_m) + forward_y * (ship->y_m - other->y_m);
    int crossing_ahead = role == ROLE_GIVE_WAY && ahead_m > 0.0f && lateral_now * lateral_before < 0.0f &&
                         env->distance_m[ship_idx][other_idx] < CROSS_AHEAD_RANGE_M;
    ShipEvents *events = &env->events[ship_idx];
    events->colregs_violation_count += port_violation + stand_on_violation;
    events->crossing_ahead_count += crossing_ahead;
    SeaLog *log = &env->logs[ship->controller];
    log->port_turn_steps += (float) port_violation;
    log->stand_on_steps += (float) stand_on_violation;
    log->crossing_ahead_events += (float) crossing_ahead;
    return port_violation || stand_on_violation || crossing_ahead;
}

// assigns, ages and releases encounter roles; mutates only the role table, encounter events and their log
static void update_encounters(SeaBatch *batch, SeaEnv *env) {
    int ship_count = batch->ships_per_env;
    for (int pair_idx = 0; pair_idx < ship_count * ship_count; pair_idx++) {
        int ship_idx = pair_idx / ship_count;
        int other_idx = pair_idx % ship_count;
        int pair_live = other_idx > ship_idx && env->ships[ship_idx].active && env->ships[other_idx].active;
        int counted = pair_live && (ship_is_agent(batch, &env->ships[ship_idx]) || ship_is_agent(batch, &env->ships[other_idx]));
        if (!counted) {
            continue;
        }
        int ship_agent = ship_is_agent(batch, &env->ships[ship_idx]);
        int other_agent = ship_is_agent(batch, &env->ships[other_idx]);
        SeaLog *ship_log = &env->logs[env->ships[ship_idx].controller];
        SeaLog *other_log = &env->logs[env->ships[other_idx].controller];
        unsigned role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
        int risk = pair_has_collision_risk(env, ship_idx, other_idx);
        if (role == ROLE_NONE && risk) {
            classify_encounter(env, ship_idx, other_idx);
            ship_log->encounters += (float) ship_agent;
            other_log->encounters += (float) other_agent;
        }
        role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
        if (role == ROLE_NONE) {
            continue;
        }
        float clear_distance_m = 2.0f * near_miss_distance_m(&env->ships[ship_idx], &env->ships[other_idx]);
        int past_and_clear = env->tcpa_s[ship_idx][other_idx] <= 0.0f && env->distance_m[ship_idx][other_idx] > clear_distance_m;
        int clearly_safe = env->dcpa_m[ship_idx][other_idx] > RELEASE_DCPA_FACTOR * RISK_DCPA_M;
        if (past_and_clear || clearly_safe || env->distance_m[ship_idx][other_idx] > ENCOUNTER_RANGE_M) {
            // violations are attributed to the ship that committed them
            unsigned ship_flag = env->encounter_role[ship_idx][other_idx] & ROLE_VIOLATED_FLAG;
            unsigned other_flag = env->encounter_role[other_idx][ship_idx] & ROLE_VIOLATED_FLAG;
            ship_log->encounters_violated += (float) (ship_agent && ship_flag);
            other_log->encounters_violated += (float) (other_agent && other_flag);
            env->encounter_role[ship_idx][other_idx] = env->encounter_role[other_idx][ship_idx] = ROLE_NONE;
            continue;
        }
        int ship_violated = ship_agent && detect_violations(env, ship_idx, other_idx);
        int other_violated = other_agent && detect_violations(env, other_idx, ship_idx);
        env->encounter_role[ship_idx][other_idx] |= ship_violated ? ROLE_VIOLATED_FLAG : 0u;
        env->encounter_role[other_idx][ship_idx] |= other_violated ? ROLE_VIOLATED_FLAG : 0u;
    }
}

static void detect_contacts(SeaBatch *batch, SeaEnv *env) {
    int ship_count = batch->ships_per_env;
    for (int ship_idx = 0; ship_idx < ship_count; ship_idx++) {
        Ship *ship = &env->ships[ship_idx];
        ShipEvents *events = &env->events[ship_idx];
        if (!ship_is_agent(batch, ship)) {
            continue;
        }
        float world_size_m = batch->world_size_m;
        events->offmap = ship->x_m < 0.0f || ship->y_m < 0.0f || ship->x_m > world_size_m || ship->y_m > world_size_m;
        for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
            const Island *island = &env->islands[island_idx];
            float distance_m = hypotf(ship->x_m - island->x_m, ship->y_m - island->y_m);
            events->grounded |= distance_m < island->radius_m + COLLISION_LENGTH_FACTOR * ship->length_m;
        }
        for (int other_idx = 0; other_idx < ship_count; other_idx++) {
            const Ship *other = &env->ships[other_idx];
            if (other_idx == ship_idx || !other->active) {
                continue;
            }
            float distance_m = env->distance_m[ship_idx][other_idx];
            events->collided |= distance_m < COLLISION_LENGTH_FACTOR * (ship->length_m + other->length_m);
            events->near_miss |= distance_m < near_miss_distance_m(ship, other);
        }
        float goal_distance_m = hypotf(ship->goal_x_m - ship->x_m, ship->goal_y_m - ship->y_m);
        events->progress_m = ship->goal_distance_m - goal_distance_m;
        events->goal_reached = goal_distance_m < GOAL_RADIUS_M;
        ship->goal_distance_m = goal_distance_m;
    }
}

static float compute_reward(const Ship *ship, const ShipEvents *events) {
    const float *weights = ship->reward_weights;
    float reward = -REWARD_TIME;
    reward += weights[WEIGHT_PROGRESS] * REWARD_PROGRESS_PER_M * events->progress_m;
    reward += events->goal_reached ? REWARD_GOAL : 0.0f;
    reward -= weights[WEIGHT_COMFORT] * REWARD_COMFORT * events->rudder_change_rad / (MAX_RUDDER_DEG * DEG_TO_RAD);
    reward -= weights[WEIGHT_COLREGS] * (REWARD_COLREGS_STEP * (float) events->colregs_violation_count +
                                         REWARD_CROSSING_AHEAD * (float) events->crossing_ahead_count);
    reward -= events->near_miss ? weights[WEIGHT_COLLISION] * REWARD_COLLISION * REWARD_NEAR_MISS_FRACTION : 0.0f;
    int contact = events->collided || events->grounded || events->offmap;
    reward -= contact ? weights[WEIGHT_COLLISION] * REWARD_COLLISION : 0.0f;
    return reward;
}

static void update_metrics(SeaLog *log, const Ship *ship, const ShipEvents *events, int episode_over, int timed_out) {
    log->ship_hours += DT_SECONDS / 3600.0f;
    log->near_miss_steps += (float) events->near_miss;
    log->goals += (float) events->goal_reached;
    if (!episode_over) {
        return;
    }
    log->ship_episodes += 1.0f;
    log->collisions += (float) events->collided;
    log->groundings += (float) (events->grounded && !events->collided);
    log->offmaps += (float) (events->offmap && !events->collided && !events->grounded);
    log->timeouts += (float) timed_out;
    log->episode_return += ship->episode_return;
}

static void write_ego_features(const SeaBatch *batch, const Ship *ship, float *features) {
    float cos_heading = cosf(ship->heading_rad);
    float sin_heading = sinf(ship->heading_rad);
    float goal_dx = ship->goal_x_m - ship->x_m;
    float goal_dy = ship->goal_y_m - ship->y_m;
    float world_size_m = batch->world_size_m;
    float boundary_dx = ship->x_m < world_size_m - ship->x_m ? -ship->x_m : world_size_m - ship->x_m;
    float boundary_dy = ship->y_m < world_size_m - ship->y_m ? -ship->y_m : world_size_m - ship->y_m;
    int boundary_on_x = fabsf(boundary_dx) < fabsf(boundary_dy);
    boundary_dx = boundary_on_x ? boundary_dx : 0.0f;
    boundary_dy = boundary_on_x ? 0.0f : boundary_dy;
    features[0] = ship->speed_mps / SPEED_NORM_MPS;
    features[1] = ship->max_speed_mps / SPEED_NORM_MPS;
    features[2] = ship->yaw_rate_radps / YAW_RATE_NORM_RADPS;
    features[3] = ship->rudder_rad / (MAX_RUDDER_DEG * DEG_TO_RAD);
    features[4] = ship->length_m / LENGTH_NORM_M;
    features[5] = (cos_heading * goal_dx + sin_heading * goal_dy) / GOAL_NORM_M;
    features[6] = (-sin_heading * goal_dx + cos_heading * goal_dy) / GOAL_NORM_M;
    features[7] = ship->goal_distance_m / GOAL_NORM_M;
    features[8] = ship->speed_target_mps / SPEED_NORM_MPS;
    features[9] = (cos_heading * boundary_dx + sin_heading * boundary_dy) / BOUNDARY_NORM_M;
    features[10] = (-sin_heading * boundary_dx + cos_heading * boundary_dy) / BOUNDARY_NORM_M;
    for (int weight_idx = 0; weight_idx < REWARD_WEIGHT_COUNT; weight_idx++) {
        features[11 + weight_idx] = ship->reward_weights[weight_idx];
    }
}

static void write_partner_features(const SeaEnv *env, int ship_idx, int other_idx, float *features) {
    const Ship *ship = &env->ships[ship_idx];
    const Ship *other = &env->ships[other_idx];
    float cos_heading = cosf(ship->heading_rad);
    float sin_heading = sinf(ship->heading_rad);
    float dx = other->x_m - ship->x_m;
    float dy = other->y_m - ship->y_m;
    float dvx = other->speed_mps * cosf(other->heading_rad) - ship->speed_mps * cos_heading;
    float dvy = other->speed_mps * sinf(other->heading_rad) - ship->speed_mps * sin_heading;
    float relative_heading_rad = other->heading_rad - ship->heading_rad;
    unsigned role = env->encounter_role[ship_idx][other_idx] & ROLE_MASK;
    float tcpa_feature = env->tcpa_s[ship_idx][other_idx] / TCPA_NORM_S;
    features[0] = 1.0f;
    features[1] = (cos_heading * dx + sin_heading * dy) / OBS_RANGE_M;
    features[2] = (-sin_heading * dx + cos_heading * dy) / OBS_RANGE_M;
    features[3] = (cos_heading * dvx + sin_heading * dvy) / SPEED_NORM_MPS;
    features[4] = (-sin_heading * dvx + cos_heading * dvy) / SPEED_NORM_MPS;
    features[5] = cosf(relative_heading_rad);
    features[6] = sinf(relative_heading_rad);
    features[7] = other->length_m / LENGTH_NORM_M;
    features[8] = env->dcpa_m[ship_idx][other_idx] / OBS_RANGE_M;
    features[9] = fmaxf(TCPA_FEATURE_MIN, fminf(TCPA_FEATURE_MAX, tcpa_feature));
    for (int role_idx = 0; role_idx < ROLE_COUNT; role_idx++) {
        features[10 + role_idx] = (float) (role == (unsigned) role_idx);
    }
}

static void write_island_features(const Ship *ship, const Island *island, float *features) {
    float cos_heading = cosf(ship->heading_rad);
    float sin_heading = sinf(ship->heading_rad);
    float dx = island->x_m - ship->x_m;
    float dy = island->y_m - ship->y_m;
    features[0] = 1.0f;
    features[1] = (cos_heading * dx + sin_heading * dy) / OBS_RANGE_M;
    features[2] = (-sin_heading * dx + cos_heading * dy) / OBS_RANGE_M;
    features[3] = island->radius_m / ISLAND_RADIUS_NORM_M;
    features[4] = (hypotf(dx, dy) - island->radius_m) / OBS_RANGE_M;
}

// nearest-first slots; selection sort over at most MAX_SHIPS_PER_ENV candidates
static void write_observation(const SeaBatch *batch, const SeaEnv *env, int ship_idx, float *observation) {
    memset(observation, 0, OBS_SIZE * sizeof(float));
    const Ship *ship = &env->ships[ship_idx];
    if (!ship->active) {
        return;
    }
    write_ego_features(batch, ship, observation);
    int candidate_idx[MAX_SHIPS_PER_ENV];
    int candidate_count = 0;
    for (int other_idx = 0; other_idx < batch->ships_per_env; other_idx++) {
        int visible = other_idx != ship_idx && env->ships[other_idx].active && env->distance_m[ship_idx][other_idx] < OBS_RANGE_M;
        candidate_idx[candidate_count] = other_idx;
        candidate_count += visible;
    }
    int slot_count = candidate_count < PARTNER_SLOT_COUNT ? candidate_count : PARTNER_SLOT_COUNT;
    float *partner_features = observation + EGO_FEATURE_COUNT;
    for (int slot_idx = 0; slot_idx < slot_count; slot_idx++) {
        int nearest = slot_idx;
        for (int scan_idx = slot_idx + 1; scan_idx < candidate_count; scan_idx++) {
            int closer = env->distance_m[ship_idx][candidate_idx[scan_idx]] < env->distance_m[ship_idx][candidate_idx[nearest]];
            nearest = closer ? scan_idx : nearest;
        }
        int swap_idx = candidate_idx[slot_idx];
        candidate_idx[slot_idx] = candidate_idx[nearest];
        candidate_idx[nearest] = swap_idx;
        write_partner_features(env, ship_idx, candidate_idx[slot_idx], partner_features + slot_idx * PARTNER_FEATURE_COUNT);
    }
    float *island_features = partner_features + PARTNER_SLOT_COUNT * PARTNER_FEATURE_COUNT;
    int island_slots = env->island_count < ISLAND_SLOT_COUNT ? env->island_count : ISLAND_SLOT_COUNT;
    for (int island_idx = 0; island_idx < island_slots; island_idx++) {
        write_island_features(ship, &env->islands[island_idx], island_features + island_idx * ISLAND_FEATURE_COUNT);
    }
}

static void write_env_observations(SeaBatch *batch, int env_idx) {
    const SeaEnv *env = &batch->envs[env_idx];
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        size_t agent_idx = (size_t) env_idx * (size_t) batch->ships_per_env + (size_t) ship_idx;
        write_observation(batch, env, ship_idx, batch->observations + agent_idx * OBS_SIZE);
    }
}

static void finish_ship_step(SeaBatch *batch, int env_idx, int ship_idx, int scenario_over) {
    SeaEnv *env = &batch->envs[env_idx];
    Ship *ship = &env->ships[ship_idx];
    const ShipEvents *events = &env->events[ship_idx];
    size_t agent_idx = (size_t) env_idx * (size_t) batch->ships_per_env + (size_t) ship_idx;
    if (!ship_is_agent(batch, ship)) {
        batch->rewards[agent_idx] = 0.0f;
        batch->terminals[agent_idx] = (uint8_t) scenario_over;
        return;
    }
    float reward = compute_reward(ship, events);
    ship->episode_return += reward;
    ship->episode_steps++;
    int contact = events->collided || events->grounded || events->offmap;
    int replay_goal_done = batch->mode == MODE_REPLAY && events->goal_reached;
    int episode_over = contact || scenario_over || replay_goal_done;
    update_metrics(&env->logs[ship->controller], ship, events, episode_over, scenario_over && !contact);
    batch->rewards[agent_idx] = reward;
    batch->terminals[agent_idx] = (uint8_t) episode_over;
    if (events->goal_reached && batch->mode == MODE_SELFPLAY) {
        sample_goal(batch, env, ship);
    }
    if (contact && batch->mode == MODE_SELFPLAY && !scenario_over) {
        respawn_ship(batch, env, ship_idx);
    }
}

static void sea_env_step(SeaBatch *batch, int env_idx) {
    SeaEnv *env = &batch->envs[env_idx];
    const int32_t *env_actions = batch->actions + (size_t) env_idx * (size_t) batch->ships_per_env;
    memset(env->events, 0, sizeof(env->events));
    apply_actions(batch, env, env_actions);
    integrate_dynamics(batch, env);
    env->step_idx++;
    int scenario_length = batch->mode == MODE_REPLAY ? env->replay.step_count - 1 : batch->scenario_steps;
    if (batch->mode == MODE_REPLAY) {
        load_replay_step(batch, env);
    }
    compute_pair_geometry(batch, env);
    update_encounters(batch, env);
    detect_contacts(batch, env);
    int scenario_over = env->step_idx >= scenario_length;
    int replay_ego_done = 0;
    for (int ship_idx = 0; ship_idx < batch->ships_per_env; ship_idx++) {
        finish_ship_step(batch, env_idx, ship_idx, scenario_over);
        size_t agent_idx = (size_t) env_idx * (size_t) batch->ships_per_env + (size_t) ship_idx;
        replay_ego_done |= batch->mode == MODE_REPLAY && ship_idx == env->replay.ego_idx && batch->terminals[agent_idx];
    }
    if (scenario_over || replay_ego_done) {
        reset_scenario(batch, env);
    }
    compute_pair_geometry(batch, env);
    write_env_observations(batch, env_idx);
}

static void sea_batch_step(SeaBatch *batch) {
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        sea_env_step(batch, env_idx);
    }
}

static void sea_batch_reset(SeaBatch *batch) {
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        SeaEnv *env = &batch->envs[env_idx];
        reset_scenario(batch, env);
        compute_pair_geometry(batch, env);
        write_env_observations(batch, env_idx);
    }
    size_t agent_count = (size_t) batch->env_count * (size_t) batch->ships_per_env;
    memset(batch->rewards, 0, agent_count * sizeof(float));
    memset(batch->terminals, 0, agent_count);
}

static int sea_batch_validate_config(const SeaBatch *batch) {
    int counts_ok = batch->env_count > 0 && batch->env_count <= MAX_ENV_COUNT && batch->ships_per_env >= 1 &&
                    batch->ships_per_env <= MAX_SHIPS_PER_ENV;
    int modes_ok = (batch->mode == MODE_SELFPLAY || batch->mode == MODE_REPLAY) && batch->ego_controller >= 0 &&
                   batch->ego_controller < CONTROLLER_REPLAY && batch->other_controller >= 0 &&
                   batch->other_controller < CONTROLLER_REPLAY;
    int world_ok = isfinite(batch->world_size_m) && batch->world_size_m > 4.0f * SPAWN_MARGIN_M + GOAL_MIN_M;
    int ranges_ok = batch->max_islands >= 0 && batch->max_islands <= MAX_ISLANDS && batch->scenario_steps > 0 &&
                    isfinite(batch->encounter_spawn_probability) && batch->encounter_spawn_probability >= 0.0f &&
                    batch->encounter_spawn_probability <= 1.0f;
    return counts_ok && modes_ok && world_ok && ranges_ok ? SEAFLOW_OK : SEAFLOW_ERROR_CONFIG;
}

#endif
