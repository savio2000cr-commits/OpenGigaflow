#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>

#include "seaflow.h"

#define BATCH_CAPSULE_NAME "seaflow.SeaBatch"
#define BUFFER_SLOT_COUNT 5
#define REPLAY_ARRAY_COUNT 4

typedef struct {
    SeaBatch batch;
    Py_buffer buffers[BUFFER_SLOT_COUNT];
    int buffer_count;
} BatchHandle;

static void free_replay(ReplayScenario *replay) {
    free(replay->x_m);
    free(replay->y_m);
    free(replay->heading_rad);
    free(replay->speed_mps);
    free(replay->valid);
    memset(replay, 0, sizeof(*replay));
}

static void release_handle(BatchHandle *handle) {
    for (int buffer_idx = 0; buffer_idx < handle->buffer_count; buffer_idx++) {
        PyBuffer_Release(&handle->buffers[buffer_idx]);
    }
    if (handle->batch.envs != NULL) {
        for (int env_idx = 0; env_idx < handle->batch.env_count; env_idx++) {
            free_replay(&handle->batch.envs[env_idx].replay);
        }
    }
    free(handle->batch.envs);
    free(handle);
}

static void capsule_destructor(PyObject *capsule) {
    BatchHandle *handle = PyCapsule_GetPointer(capsule, BATCH_CAPSULE_NAME);
    if (handle != NULL) {
        release_handle(handle);
    }
}

static BatchHandle *handle_from_capsule(PyObject *capsule) {
    return PyCapsule_GetPointer(capsule, BATCH_CAPSULE_NAME);
}

static void *acquire_buffer(BatchHandle *handle, PyObject *array, Py_ssize_t expected_bytes, const char *name) {
    Py_buffer *view = &handle->buffers[handle->buffer_count];
    if (PyObject_GetBuffer(array, view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
        return NULL;
    }
    handle->buffer_count++;
    if (view->len != expected_bytes) {
        PyErr_Format(PyExc_ValueError, "%s has %zd bytes, expected %zd", name, view->len, expected_bytes);
        return NULL;
    }
    return view->buf;
}

static PyObject *py_create(PyObject *Py_UNUSED(self), PyObject *args, PyObject *kwargs) {
    static char *keywords[] = {"env_count",      "ships_per_env",  "seed",           "mode",
                               "ego_controller", "other_controller", "reward_conditioning", "max_islands",
                               "scenario_steps", "world_size_m",   "encounter_spawn_probability",
                               "observations",   "actions",        "rewards",        "terminals",
                               "expert_actions", NULL};
    SeaBatch config = {0};
    unsigned long long seed;
    PyObject *observations, *actions, *rewards, *terminals, *expert_actions;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "iiKiiiiiiffOOOOO", keywords, &config.env_count, &config.ships_per_env,
                                     &seed, &config.mode, &config.ego_controller, &config.other_controller,
                                     &config.reward_conditioning, &config.max_islands, &config.scenario_steps,
                                     &config.world_size_m, &config.encounter_spawn_probability, &observations, &actions,
                                     &rewards, &terminals, &expert_actions)) {
        return NULL;
    }
    if (sea_batch_validate_config(&config) != SEAFLOW_OK) {
        PyErr_SetString(PyExc_ValueError, "invalid seaflow config: counts, modes, controllers, world size or ranges");
        return NULL;
    }
    BatchHandle *handle = calloc(1, sizeof(BatchHandle));
    if (handle == NULL) {
        return PyErr_NoMemory();
    }
    handle->batch = config;
    SeaBatch *batch = &handle->batch;
    batch->envs = calloc((size_t) config.env_count, sizeof(SeaEnv));
    if (batch->envs == NULL) {
        release_handle(handle);
        return PyErr_NoMemory();
    }
    Py_ssize_t agent_count = (Py_ssize_t) config.env_count * config.ships_per_env;
    batch->observations = acquire_buffer(handle, observations, agent_count * OBS_SIZE * 4, "observations");
    batch->actions = batch->observations ? acquire_buffer(handle, actions, agent_count * 4, "actions") : NULL;
    batch->rewards = batch->actions ? acquire_buffer(handle, rewards, agent_count * 4, "rewards") : NULL;
    batch->terminals = batch->rewards ? acquire_buffer(handle, terminals, agent_count, "terminals") : NULL;
    batch->expert_actions =
        batch->terminals ? acquire_buffer(handle, expert_actions, agent_count * 4, "expert_actions") : NULL;
    if (batch->expert_actions == NULL) {
        release_handle(handle);
        return NULL;
    }
    for (int env_idx = 0; env_idx < config.env_count; env_idx++) {
        rng_seed(&batch->envs[env_idx].rng, seed * (uint64_t) MAX_ENV_COUNT + (uint64_t) env_idx);
    }
    PyObject *capsule = PyCapsule_New(handle, BATCH_CAPSULE_NAME, capsule_destructor);
    if (capsule == NULL) {
        release_handle(handle);
    }
    return capsule;
}

static int replay_ready(const SeaBatch *batch) {
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        if (batch->envs[env_idx].replay.step_count == 0) {
            return 0;
        }
    }
    return 1;
}

static PyObject *py_reset(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    if (handle->batch.mode == MODE_REPLAY && !replay_ready(&handle->batch)) {
        PyErr_SetString(PyExc_RuntimeError, "replay mode: every env needs set_replay before reset");
        return NULL;
    }
    sea_batch_reset(&handle->batch);
    Py_RETURN_NONE;
}

static PyObject *py_step(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    SeaBatch *batch = &handle->batch;
    size_t agent_count = (size_t) batch->env_count * (size_t) batch->ships_per_env;
    for (size_t agent_idx = 0; agent_idx < agent_count; agent_idx++) {
        if (batch->actions[agent_idx] < 0 || batch->actions[agent_idx] >= ACTION_COUNT) {
            PyErr_Format(PyExc_ValueError, "action %d of agent %zu outside [0, %d)", batch->actions[agent_idx], agent_idx,
                         ACTION_COUNT);
            return NULL;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    sea_batch_step(batch);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static int validate_replay_samples(const float *x_m, const float *y_m, const float *heading_rad, const float *speed_mps,
                                   const uint8_t *valid, size_t sample_count, float world_size_m) {
    for (size_t sample_idx = 0; sample_idx < sample_count; sample_idx++) {
        if (valid[sample_idx] > 1) {
            return 0;
        }
        if (!valid[sample_idx]) {
            continue;
        }
        int finite = isfinite(x_m[sample_idx]) && isfinite(y_m[sample_idx]) && isfinite(heading_rad[sample_idx]) &&
                     isfinite(speed_mps[sample_idx]);
        int in_world = x_m[sample_idx] >= 0.0f && y_m[sample_idx] >= 0.0f && x_m[sample_idx] <= world_size_m &&
                       y_m[sample_idx] <= world_size_m;
        if (!finite || !in_world || speed_mps[sample_idx] < 0.0f || speed_mps[sample_idx] > SPEED_NORM_MPS * 3.0f) {
            return 0;
        }
    }
    return 1;
}

static PyObject *py_set_replay(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int env_idx, ship_count, step_count, ego_idx;
    Py_buffer arrays[REPLAY_ARRAY_COUNT], valid, lengths;
    if (!PyArg_ParseTuple(args, "Oiiiiy*y*y*y*y*y*", &capsule, &env_idx, &ship_count, &step_count, &ego_idx, &arrays[0],
                          &arrays[1], &arrays[2], &arrays[3], &valid, &lengths)) {
        return NULL;
    }
    PyObject *result = NULL;
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        goto release;
    }
    SeaBatch *batch = &handle->batch;
    int counts_ok = batch->mode == MODE_REPLAY && env_idx >= 0 && env_idx < batch->env_count && ship_count >= 1 &&
                    ship_count <= batch->ships_per_env && step_count >= 2 && step_count <= MAX_REPLAY_STEPS &&
                    ego_idx >= 0 && ego_idx < ship_count;
    size_t sample_count = counts_ok ? (size_t) ship_count * (size_t) step_count : 0;
    int sizes_ok = counts_ok && valid.len == (Py_ssize_t) sample_count && lengths.len == (Py_ssize_t) (ship_count * 4);
    for (int array_idx = 0; array_idx < REPLAY_ARRAY_COUNT; array_idx++) {
        sizes_ok &= arrays[array_idx].len == (Py_ssize_t) (sample_count * 4);
    }
    if (!sizes_ok) {
        PyErr_SetString(PyExc_ValueError, "replay: not in replay mode, env_idx/ego_idx/counts out of range, or array sizes mismatch");
        goto release;
    }
    const float *length_m = lengths.buf;
    const uint8_t *valid_flags = valid.buf;
    int samples_ok = validate_replay_samples(arrays[0].buf, arrays[1].buf, arrays[2].buf, arrays[3].buf, valid_flags,
                                             sample_count, batch->world_size_m);
    size_t ego_first = (size_t) ego_idx * (size_t) step_count;
    int ego_ok = valid_flags[ego_first] && valid_flags[ego_first + (size_t) step_count - 1];
    for (int ship_idx = 0; ship_idx < ship_count; ship_idx++) {
        samples_ok &= isfinite(length_m[ship_idx]) && length_m[ship_idx] > 0.0f && length_m[ship_idx] <= LENGTH_NORM_M * 2.0f;
    }
    if (!samples_ok || !ego_ok) {
        PyErr_SetString(PyExc_ValueError, "replay: non-finite/out-of-world sample, bad valid flag or length, or ego missing at start/end");
        goto release;
    }
    ReplayScenario *replay = &batch->envs[env_idx].replay;
    free_replay(replay);
    float **targets[REPLAY_ARRAY_COUNT] = {&replay->x_m, &replay->y_m, &replay->heading_rad, &replay->speed_mps};
    int alloc_ok = 1;
    for (int array_idx = 0; array_idx < REPLAY_ARRAY_COUNT; array_idx++) {
        *targets[array_idx] = malloc(sample_count * sizeof(float));
        alloc_ok &= *targets[array_idx] != NULL;
    }
    replay->valid = malloc(sample_count);
    if (!alloc_ok || replay->valid == NULL) {
        free_replay(replay);
        PyErr_NoMemory();
        goto release;
    }
    for (int array_idx = 0; array_idx < REPLAY_ARRAY_COUNT; array_idx++) {
        memcpy(*targets[array_idx], arrays[array_idx].buf, sample_count * sizeof(float));
    }
    memcpy(replay->valid, valid_flags, sample_count);
    memcpy(replay->length_m, length_m, (size_t) ship_count * sizeof(float));
    replay->ship_count = ship_count;
    replay->step_count = step_count;
    replay->ego_idx = ego_idx;
    result = Py_None;
    Py_INCREF(result);
release:
    for (int array_idx = 0; array_idx < REPLAY_ARRAY_COUNT; array_idx++) {
        PyBuffer_Release(&arrays[array_idx]);
    }
    PyBuffer_Release(&valid);
    PyBuffer_Release(&lengths);
    return result;
}

static PyObject *py_env_state(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int env_idx;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &env_idx)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    if (env_idx < 0 || env_idx >= handle->batch.env_count) {
        PyErr_SetString(PyExc_IndexError, "env_idx out of range");
        return NULL;
    }
    const SeaEnv *env = &handle->batch.envs[env_idx];
    PyObject *ships = PyList_New(handle->batch.ships_per_env);
    PyObject *islands = PyList_New(env->island_count);
    if (ships == NULL || islands == NULL) {
        Py_XDECREF(ships);
        Py_XDECREF(islands);
        return NULL;
    }
    for (int ship_idx = 0; ship_idx < handle->batch.ships_per_env; ship_idx++) {
        const Ship *ship = &env->ships[ship_idx];
        PyObject *roles = PyBytes_FromStringAndSize((const char *) env->encounter_role[ship_idx], handle->batch.ships_per_env);
        PyObject *entry = roles ? Py_BuildValue("{s:i,s:i,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:N}", "active", ship->active,
                                                "controller", ship->controller, "x_m", ship->x_m, "y_m", ship->y_m,
                                                "heading_rad", ship->heading_rad, "speed_mps", ship->speed_mps,
                                                "length_m", ship->length_m, "goal_x_m", ship->goal_x_m, "goal_y_m",
                                                ship->goal_y_m, "rudder_rad", ship->rudder_rad, "roles", roles)
                                : NULL;
        if (entry == NULL) {
            Py_DECREF(ships);
            Py_DECREF(islands);
            return NULL;
        }
        PyList_SET_ITEM(ships, ship_idx, entry);
    }
    for (int island_idx = 0; island_idx < env->island_count; island_idx++) {
        const Island *island = &env->islands[island_idx];
        PyObject *entry = Py_BuildValue("(fff)", island->x_m, island->y_m, island->radius_m);
        if (entry == NULL) {
            Py_DECREF(ships);
            Py_DECREF(islands);
            return NULL;
        }
        PyList_SET_ITEM(islands, island_idx, entry);
    }
    return Py_BuildValue("{s:N,s:N,s:i}", "ships", ships, "islands", islands, "step_idx", env->step_idx);
}

static PyObject *py_pop_log(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    PyObject *logs = PyList_New(CONTROLLER_COUNT);
    if (logs == NULL) {
        return NULL;
    }
    for (int controller = 0; controller < CONTROLLER_COUNT; controller++) {
        SeaLog total = {0};
        for (int env_idx = 0; env_idx < handle->batch.env_count; env_idx++) {
            SeaLog *log = &handle->batch.envs[env_idx].logs[controller];
            total.ship_episodes += log->ship_episodes;
            total.collisions += log->collisions;
            total.groundings += log->groundings;
            total.offmaps += log->offmaps;
            total.timeouts += log->timeouts;
            total.goals += log->goals;
            total.ship_hours += log->ship_hours;
            total.near_miss_steps += log->near_miss_steps;
            total.encounters += log->encounters;
            total.encounters_violated += log->encounters_violated;
            total.port_turn_steps += log->port_turn_steps;
            total.stand_on_steps += log->stand_on_steps;
            total.crossing_ahead_events += log->crossing_ahead_events;
            total.episode_return += log->episode_return;
            memset(log, 0, sizeof(*log));
        }
        PyObject *entry = Py_BuildValue(
            "{s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f}", "ship_episodes", total.ship_episodes, "collisions",
            total.collisions, "groundings", total.groundings, "offmaps", total.offmaps, "timeouts", total.timeouts, "goals",
            total.goals, "ship_hours", total.ship_hours, "near_miss_steps", total.near_miss_steps, "encounters",
            total.encounters, "encounters_violated", total.encounters_violated, "port_turn_steps", total.port_turn_steps,
            "stand_on_steps", total.stand_on_steps, "crossing_ahead_events", total.crossing_ahead_events, "episode_return",
            total.episode_return);
        if (entry == NULL) {
            Py_DECREF(logs);
            return NULL;
        }
        PyList_SET_ITEM(logs, controller, entry);
    }
    return logs;
}

static PyMethodDef engine_methods[] = {
    {"create", (PyCFunction) (void (*)(void)) py_create, METH_VARARGS | METH_KEYWORDS, NULL},
    {"reset", py_reset, METH_VARARGS, NULL},
    {"step", py_step, METH_VARARGS, NULL},
    {"set_replay", py_set_replay, METH_VARARGS, NULL},
    {"env_state", py_env_state, METH_VARARGS, NULL},
    {"pop_log", py_pop_log, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef engine_module = {
    .m_base = PyModuleDef_HEAD_INIT, .m_name = "_engine", .m_size = -1, .m_methods = engine_methods};

PyMODINIT_FUNC PyInit__engine(void) {
    PyObject *module = PyModule_Create(&engine_module);
    if (module == NULL) {
        return NULL;
    }
    int constants_ok = PyModule_AddIntConstant(module, "OBS_SIZE", OBS_SIZE) == 0 &&
                       PyModule_AddIntConstant(module, "EGO_FEATURE_COUNT", EGO_FEATURE_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "PARTNER_SLOT_COUNT", PARTNER_SLOT_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "PARTNER_FEATURE_COUNT", PARTNER_FEATURE_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "ISLAND_SLOT_COUNT", ISLAND_SLOT_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "ISLAND_FEATURE_COUNT", ISLAND_FEATURE_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "ACTION_COUNT", ACTION_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "SPEED_ACTION_COUNT", SPEED_ACTION_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "MAX_SHIPS_PER_ENV", MAX_SHIPS_PER_ENV) == 0 &&
                       PyModule_AddIntConstant(module, "MAX_REPLAY_STEPS", MAX_REPLAY_STEPS) == 0 &&
                       PyModule_AddIntConstant(module, "MODE_SELFPLAY", MODE_SELFPLAY) == 0 &&
                       PyModule_AddIntConstant(module, "MODE_REPLAY", MODE_REPLAY) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_POLICY", CONTROLLER_POLICY) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_STRAIGHT", CONTROLLER_STRAIGHT) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_RULE_BASED", CONTROLLER_RULE_BASED) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_SBMPC", CONTROLLER_SBMPC) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_COUNT", CONTROLLER_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "ROLE_GIVE_WAY", ROLE_GIVE_WAY) == 0 &&
                       PyModule_AddIntConstant(module, "ROLE_STAND_ON", ROLE_STAND_ON) == 0 &&
                       PyModule_AddIntConstant(module, "ROLE_HEAD_ON", ROLE_HEAD_ON) == 0 &&
                       PyModule_AddObject(module, "DT_SECONDS", PyFloat_FromDouble(DT_SECONDS)) == 0;
    if (!constants_ok) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
