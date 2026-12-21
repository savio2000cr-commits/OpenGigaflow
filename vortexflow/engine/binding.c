#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <omp.h>
#include <stdlib.h>

#include "vortexflow.h"

#define BATCH_CAPSULE_NAME "vortexflow.VortexBatch"
#define BUFFER_SLOT_COUNT 4
#define MAX_THREAD_COUNT 256

typedef struct {
    VortexBatch batch;
    Py_buffer buffers[BUFFER_SLOT_COUNT];
    int buffer_count;
} BatchHandle;

static void release_handle(BatchHandle *handle) {
    VortexBatch *batch = &handle->batch;
    for (int buffer_idx = 0; buffer_idx < handle->buffer_count; buffer_idx++) {
        PyBuffer_Release(&handle->buffers[buffer_idx]);
    }
    for (int level_idx = 0; level_idx < MAX_REYNOLDS_LEVELS; level_idx++) {
        free(batch->levels[level_idx].snapshot);
        free(batch->levels[level_idx].scratch);
        free(batch->levels[level_idx].ux);
        free(batch->levels[level_idx].uy);
    }
    for (int env_idx = 0; batch->envs != NULL && env_idx < batch->env_count; env_idx++) {
        free(batch->envs[env_idx].populations[0]);
        free(batch->envs[env_idx].populations[1]);
        free(batch->envs[env_idx].ux);
        free(batch->envs[env_idx].uy);
    }
    free(batch->envs);
    free(batch->fluid_cells);
    free(batch->pull_source);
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

static int allocate_fields(VortexBatch *batch) {
    size_t population_bytes = sizeof(float) * LATTICE_DIRECTION_COUNT * GRID_CELL_COUNT;
    size_t field_bytes = sizeof(float) * GRID_CELL_COUNT;
    batch->fluid_cells = calloc(MAX_FLUID_CELLS, sizeof(int));
    batch->pull_source = calloc((size_t) LATTICE_DIRECTION_COUNT * MAX_FLUID_CELLS, sizeof(int));
    batch->envs = calloc((size_t) batch->env_count, sizeof(VortexEnv));
    int ok = batch->fluid_cells != NULL && batch->pull_source != NULL && batch->envs != NULL;
    for (int level_idx = 0; ok && level_idx < batch->level_count; level_idx++) {
        ReynoldsLevel *level = &batch->levels[level_idx];
        level->snapshot = malloc(population_bytes);
        level->scratch = malloc(population_bytes);
        level->ux = calloc(1, field_bytes);
        level->uy = calloc(1, field_bytes);
        ok = level->snapshot != NULL && level->scratch != NULL && level->ux != NULL && level->uy != NULL;
    }
    for (int env_idx = 0; ok && env_idx < batch->env_count; env_idx++) {
        VortexEnv *env = &batch->envs[env_idx];
        env->populations[0] = malloc(population_bytes);
        env->populations[1] = malloc(population_bytes);
        env->ux = calloc(1, field_bytes);
        env->uy = calloc(1, field_bytes);
        ok = env->populations[0] != NULL && env->populations[1] != NULL && env->ux != NULL && env->uy != NULL;
    }
    return ok;
}

static PyObject *py_create(PyObject *Py_UNUSED(self), PyObject *args, PyObject *kwargs) {
    static char *keywords[] = {"env_count",       "jet_count",     "seed",          "controller",
                               "reward_conditioning", "reynolds_min", "reynolds_max", "level_count",
                               "warmup_steps",    "warmup_average_steps", "action_interval", "episode_steps",
                               "phase_jitter_steps", "feedback_gain", "thread_count", "observations",
                               "actions",         "rewards",       "terminals",     NULL};
    VortexBatch config = {0};
    unsigned long long seed;
    int thread_count;
    PyObject *observations, *actions, *rewards, *terminals;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "iiKiiffiiiiiifiOOOO", keywords, &config.env_count, &config.jet_count,
                                     &seed, &config.controller, &config.reward_conditioning, &config.reynolds_min,
                                     &config.reynolds_max, &config.level_count, &config.warmup_steps,
                                     &config.warmup_average_steps, &config.action_interval, &config.episode_steps,
                                     &config.phase_jitter_steps, &config.feedback_gain, &thread_count, &observations,
                                     &actions, &rewards, &terminals)) {
        return NULL;
    }
    if (vortex_batch_validate_config(&config) != VORTEX_OK || thread_count <= 0 || thread_count > MAX_THREAD_COUNT) {
        PyErr_SetString(PyExc_ValueError, "invalid vortexflow config: counts, steps, Reynolds range, controller or threads");
        return NULL;
    }
    BatchHandle *handle = calloc(1, sizeof(BatchHandle));
    if (handle == NULL) {
        return PyErr_NoMemory();
    }
    handle->batch = config;
    VortexBatch *batch = &handle->batch;
    if (!allocate_fields(batch)) {
        release_handle(handle);
        return PyErr_NoMemory();
    }
    Py_ssize_t agent_count = (Py_ssize_t) config.env_count * config.jet_count;
    batch->observations = acquire_buffer(handle, observations, agent_count * OBS_SIZE * 4, "observations");
    batch->actions = batch->observations ? acquire_buffer(handle, actions, agent_count * 4, "actions") : NULL;
    batch->rewards = batch->actions ? acquire_buffer(handle, rewards, agent_count * 4, "rewards") : NULL;
    batch->terminals = batch->rewards ? acquire_buffer(handle, terminals, agent_count, "terminals") : NULL;
    if (batch->terminals == NULL) {
        release_handle(handle);
        return NULL;
    }
    if (vortex_batch_build_geometry(batch) != VORTEX_OK) {
        release_handle(handle);
        PyErr_SetString(PyExc_RuntimeError, "vortexflow geometry: too many cylinder boundary links");
        return NULL;
    }
    for (int env_idx = 0; env_idx < config.env_count; env_idx++) {
        rng_seed(&batch->envs[env_idx].rng, seed * (uint64_t) MAX_ENV_COUNT + (uint64_t) env_idx);
    }
    omp_set_num_threads(thread_count);
    Py_BEGIN_ALLOW_THREADS vortex_batch_warm_up(batch);
    Py_END_ALLOW_THREADS PyObject *capsule = PyCapsule_New(handle, BATCH_CAPSULE_NAME, capsule_destructor);
    if (capsule == NULL) {
        release_handle(handle);
    }
    return capsule;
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
    Py_BEGIN_ALLOW_THREADS vortex_batch_reset(&handle->batch);
    Py_END_ALLOW_THREADS Py_RETURN_NONE;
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
    VortexBatch *batch = &handle->batch;
    size_t agent_count = (size_t) batch->env_count * (size_t) batch->jet_count;
    for (size_t agent_idx = 0; batch->controller == CONTROLLER_POLICY && agent_idx < agent_count; agent_idx++) {
        if (batch->actions[agent_idx] < 0 || batch->actions[agent_idx] >= ACTION_LEVEL_COUNT) {
            PyErr_Format(PyExc_ValueError, "action %d of agent %zu outside [0, %d)", batch->actions[agent_idx], agent_idx,
                         ACTION_LEVEL_COUNT);
            return NULL;
        }
    }
    Py_BEGIN_ALLOW_THREADS vortex_batch_step(batch);
    Py_END_ALLOW_THREADS Py_RETURN_NONE;
}

static PyObject *py_set_controller(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int controller;
    float feedback_gain;
    if (!PyArg_ParseTuple(args, "Oif", &capsule, &controller, &feedback_gain)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    if (controller < 0 || controller >= CONTROLLER_COUNT || !isfinite(feedback_gain)) {
        PyErr_SetString(PyExc_ValueError, "controller out of range or non-finite feedback gain");
        return NULL;
    }
    handle->batch.controller = controller;
    handle->batch.feedback_gain = feedback_gain;
    Py_RETURN_NONE;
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
    VortexLog total = {0};
    for (int env_idx = 0; env_idx < handle->batch.env_count; env_idx++) {
        VortexLog *log = &handle->batch.envs[env_idx].log;
        total.drag_sum += log->drag_sum;
        total.drag_ref_sum += log->drag_ref_sum;
        total.abs_lift_sum += log->abs_lift_sum;
        total.actuation_sum += log->actuation_sum;
        total.return_sum += log->return_sum;
        total.action_steps += log->action_steps;
        total.episodes += log->episodes;
        total.divergences += log->divergences;
        memset(log, 0, sizeof(*log));
    }
    return Py_BuildValue("{s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f}", "drag_sum", total.drag_sum, "drag_ref_sum",
                         total.drag_ref_sum, "abs_lift_sum", total.abs_lift_sum, "actuation_sum", total.actuation_sum,
                         "return_sum", total.return_sum, "action_steps", total.action_steps, "episodes", total.episodes,
                         "divergences", total.divergences);
}

static PyObject *py_velocity_field(PyObject *Py_UNUSED(self), PyObject *args) {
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
    const VortexEnv *env = &handle->batch.envs[env_idx];
    Py_ssize_t field_bytes = (Py_ssize_t) (sizeof(float) * GRID_CELL_COUNT);
    return Py_BuildValue("{s:y#,s:y#,s:y#,s:i,s:f,s:f}", "ux", (const char *) env->ux, field_bytes, "uy",
                         (const char *) env->uy, field_bytes, "cell_type", (const char *) handle->batch.cell_type,
                         (Py_ssize_t) GRID_CELL_COUNT, "level_idx", env->level_idx, "drag", env->interval_drag, "lift",
                         env->interval_lift);
}

static PyObject *py_levels(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    PyObject *levels = PyList_New(handle->batch.level_count);
    if (levels == NULL) {
        return NULL;
    }
    for (int level_idx = 0; level_idx < handle->batch.level_count; level_idx++) {
        const ReynoldsLevel *level = &handle->batch.levels[level_idx];
        PyObject *entry = Py_BuildValue("{s:f,s:f}", "reynolds", level->reynolds, "drag_ref", level->drag_ref);
        if (entry == NULL) {
            Py_DECREF(levels);
            return NULL;
        }
        PyList_SET_ITEM(levels, level_idx, entry);
    }
    return levels;
}

static PyMethodDef engine_methods[] = {
    {"create", (PyCFunction) (void (*)(void)) py_create, METH_VARARGS | METH_KEYWORDS, NULL},
    {"reset", py_reset, METH_VARARGS, NULL},
    {"step", py_step, METH_VARARGS, NULL},
    {"set_controller", py_set_controller, METH_VARARGS, NULL},
    {"pop_log", py_pop_log, METH_VARARGS, NULL},
    {"velocity_field", py_velocity_field, METH_VARARGS, NULL},
    {"levels", py_levels, METH_VARARGS, NULL},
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
                       PyModule_AddIntConstant(module, "ACTION_LEVEL_COUNT", ACTION_LEVEL_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "MAX_JETS", MAX_JETS) == 0 &&
                       PyModule_AddIntConstant(module, "GRID_NX", GRID_NX) == 0 &&
                       PyModule_AddIntConstant(module, "GRID_NY", GRID_NY) == 0 &&
                       PyModule_AddIntConstant(module, "OBS_RING_OFFSET", OBS_RING_OFFSET) == 0 &&
                       PyModule_AddIntConstant(module, "OBS_WAKE_OFFSET", OBS_WAKE_OFFSET) == 0 &&
                       PyModule_AddIntConstant(module, "OBS_JET_OFFSET", OBS_JET_OFFSET) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_POLICY", CONTROLLER_POLICY) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_ZERO", CONTROLLER_ZERO) == 0 &&
                       PyModule_AddIntConstant(module, "CONTROLLER_LIFT_FEEDBACK", CONTROLLER_LIFT_FEEDBACK) == 0 &&
                       PyModule_AddObject(module, "CYLINDER_DIAMETER_CELLS", PyFloat_FromDouble(CYLINDER_DIAMETER_CELLS)) == 0 &&
                       PyModule_AddObject(module, "CYLINDER_CENTER_X", PyFloat_FromDouble(CYLINDER_CENTER_X)) == 0 &&
                       PyModule_AddObject(module, "CYLINDER_CENTER_Y", PyFloat_FromDouble(CYLINDER_CENTER_Y)) == 0 &&
                       PyModule_AddObject(module, "MEAN_INFLOW_SPEED", PyFloat_FromDouble(MEAN_INFLOW_SPEED)) == 0;
    if (!constants_ok) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
