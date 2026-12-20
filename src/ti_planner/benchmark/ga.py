# -*- coding: utf-8 -*-
"""Official Stoupis GA arm and ti-planner GA arm under a shared objective.

Both arms operate on ordered 4-electrode montages (e0,e1,e2,e3), using the same
evaluator instance and the same official objective. They differ only in GA
operators/parameters:

  official: faithful batch-evaluated port of geneticalgorithm 1.0.2 elitist GA
            (Stoupis parameters: pop=100, max_num_iteration=25 offspring rounds,
             mutation_probability=0.4, elit_ratio=0.01, crossover_probability=0.5,
             parents_portion=0.1, uniform crossover).
  tool:     ti-planner GA operators (pop=100, gens=26 population generations =
            initial pop + 25 offspring rounds to align with official 26 pop gens;
            mutation=0.4, elite=0.05, crossover=0.5, parents=0.2, repair).
"""
from __future__ import annotations

import time

from .objective import ensure_deps

BASE_SEED = 20261218
HIST_FIELDS = ["generation", "best_fitness", "best_official_objective",
               "best_score_raw", "best_elec4", "best_e0", "best_e1", "best_e2", "best_e3",
               "best_i1_mA", "best_i2_mA", "best_region_ratio", "best_roi_mean",
               "best_e_roi", "best_coverage", "best_v_off_vox",
               "best_nonroi_region_mean_sum", "best_max_ti_roi",
               "best_n_currents_passing", "elapsed_gen_sec"]


def fitness_from_res(res):
    return -res["official_objective"]


def _metric_tuple(res, j, elec):
    return {
        "elec": tuple(int(x) for x in elec),
        "best_fitness": float(-res["official_objective"][j]),
        "best_official_objective": float(res["official_objective"][j]),
        "best_score_raw": float(res["score"][j]),
        "best_i1_mA": float(res["i1_mA"][j]),
        "best_i2_mA": float(res["i2_mA"][j]),
        "best_region_ratio": float(res["region_ratio"][j]),
        "best_roi_mean": float(res["roi_mean"][j]),
        "best_e_roi": float(res["roi_mean"][j]),
        "best_coverage": float(res["coverage"][j]) if "coverage" in res else 0.0,
        "best_v_off_vox": float(res["v_off_vox"][j]) if "v_off_vox" in res else 0.0,
        "best_nonroi_region_mean_sum": float(res["nonroi_region_mean_sum"][j]),
        "best_max_ti_roi": float(res["max_ti_roi"][j]),
        "best_n_currents_passing": int(res["n_currents_passing"][j]),
    }


def _row_from_metric(gen, m, elapsed_gen):
    e = m["elec"]
    row = {
        "generation": int(gen),
        "best_elec4": "-".join(str(int(x)) for x in e),
        "best_e0": int(e[0]), "best_e1": int(e[1]),
        "best_e2": int(e[2]), "best_e3": int(e[3]),
        "elapsed_gen_sec": round(float(elapsed_gen), 4),
    }
    for k in ("best_fitness", "best_official_objective", "best_score_raw",
              "best_i1_mA", "best_i2_mA", "best_region_ratio", "best_roi_mean",
              "best_e_roi", "best_coverage", "best_v_off_vox",
              "best_nonroi_region_mean_sum", "best_max_ti_roi",
              "best_n_currents_passing"):
        row[k] = m[k]
    return row


def _gen_row(res, j, elapsed_gen):
    m = _metric_tuple(res, j, res["_montage"][j])
    return _row_from_metric(0, m, elapsed_gen)


def run_official_ga(ev, seed: int, pop_size: int = 100, gens: int = 25,
                    prob_mut: float = 0.4, elit_ratio: float = 0.01,
                    prob_cross: float = 0.5, parents_portion: float = 0.1):
    """Run the official geneticalgorithm 1.0.2 elitist GA on evaluator `ev`."""
    ensure_deps()
    import numpy as np
    np.random.seed(int(seed))
    dim = 4
    n_el = int(ev.n_elec)
    low, high = 0, n_el - 1
    par_s = int(parents_portion * pop_size)
    if (pop_size - par_s) % 2 != 0:
        par_s += 1
    trl = pop_size * elit_ratio
    num_elit = 1 if (trl < 1 and elit_ratio > 0) else int(trl)

    var = np.zeros(dim, dtype=np.int64)
    init_vars = np.zeros((pop_size, dim), dtype=np.int64)
    for p in range(pop_size):
        for i in range(dim):
            var[i] = np.random.randint(low, high + 1)
        init_vars[p] = var.copy()
    res0 = ev.evaluate(init_vars)
    res0["_montage"] = init_vars
    metrics_map = {}
    for k in range(pop_size):
        mt = _metric_tuple(res0, k, init_vars[k])
        metrics_map[mt["elec"]] = mt
    pop = np.zeros((pop_size, dim + 1), dtype=np.float64)
    pop[:, :dim] = init_vars
    pop[:, dim] = res0["official_objective"]
    best_variable = var.copy()
    best_function = float(pop[-1, dim])
    j0 = int(np.argmin(pop[:, dim]))
    history = [_row_from_metric(1, _metric_tuple(res0, j0, init_vars[j0]), 0.0)]
    t = 1
    while t <= gens:
        tg = time.time()
        pop = pop[pop[:, dim].argsort()]
        if pop[0, dim] < best_function:
            best_function = float(pop[0, dim].copy())
            best_variable = pop[0, :dim].copy()
        minobj = pop[0, dim]
        if minobj < 0:
            normobj = pop[:, dim] + abs(minobj)
        else:
            normobj = pop[:, dim].copy()
        maxnorm = np.amax(normobj)
        normobj = maxnorm - normobj + 1
        sum_normobj = np.sum(normobj)
        prob = normobj / sum_normobj
        cumprob = np.cumsum(prob)

        par = np.zeros((par_s, dim + 1), dtype=np.float64)
        for k in range(num_elit):
            par[k] = pop[k].copy()
        for k in range(num_elit, par_s):
            index = np.searchsorted(cumprob, np.random.random())
            par[k] = pop[index].copy()
        ef_par_list = np.array([False] * par_s)
        par_count = 0
        while par_count == 0:
            for k in range(par_s):
                if np.random.random() <= prob_cross:
                    ef_par_list[k] = True
                    par_count += 1
        ef_par = par[ef_par_list].copy()

        new_pop = np.zeros((pop_size, dim + 1), dtype=np.float64)
        for k in range(par_s):
            new_pop[k] = par[k].copy()
        child_vars, child_pos = [], []
        for k in range(par_s, pop_size, 2):
            r1 = np.random.randint(0, par_count)
            r2 = np.random.randint(0, par_count)
            pvar1 = ef_par[r1, :dim].copy()
            pvar2 = ef_par[r2, :dim].copy()
            ofs1, ofs2 = pvar1.copy(), pvar2.copy()
            for i in range(dim):
                if np.random.random() < 0.5:
                    ofs1[i] = pvar2[i].copy()
                    ofs2[i] = pvar1[i].copy()
            ch1, ch2 = ofs1.copy(), ofs2.copy()
            for i in range(dim):
                if np.random.random() < prob_mut:
                    ch1[i] = np.random.randint(low, high + 1)
            for i in range(dim):
                if np.random.random() < prob_mut:
                    if pvar1[i] < pvar2[i]:
                        ch2[i] = np.random.randint(pvar1[i], pvar2[i])
                    elif pvar1[i] > pvar2[i]:
                        ch2[i] = np.random.randint(pvar2[i], pvar1[i])
                    else:
                        ch2[i] = np.random.randint(low, high + 1)
            child_vars.append(ch1.astype(np.int64)); child_pos.append(k)
            child_vars.append(ch2.astype(np.int64)); child_pos.append(k + 1)
        child_arr = np.asarray(child_vars, dtype=np.int64)
        res_c = ev.evaluate(child_arr)
        for k in range(len(child_arr)):
            if len(set(int(x) for x in child_arr[k])) == 4:
                mt = _metric_tuple(res_c, k, child_arr[k])
                metrics_map[mt["elec"]] = mt
        new_pop[:par_s] = par[:par_s]
        new_pop[child_pos, :dim] = child_arr
        new_pop[child_pos, dim] = res_c["official_objective"]
        pop = new_pop
        best_key, best_obj = None, None
        for k in range(par_s):
            key = tuple(int(x) for x in par[k, :dim])
            obj = float(par[k, dim])
            if best_obj is None or obj < best_obj:
                best_obj, best_key = obj, key
        if len(child_arr):
            jc = int(np.argmin(res_c["official_objective"]))
            obj_c = float(res_c["official_objective"][jc])
            if obj_c < best_obj:
                best_obj, best_key = obj_c, tuple(int(x) for x in child_arr[jc])
        m = metrics_map.get(best_key)
        if m is None:
            jc = int(np.argmin(res_c["official_objective"]))
            m = _metric_tuple(res_c, jc, child_arr[jc])
        history.append(_row_from_metric(t + 1, m, time.time() - tg))
        t += 1

    pop = pop[pop[:, dim].argsort()]
    if pop[0, dim] < best_function:
        best_function = float(pop[0, dim].copy())
        best_variable = pop[0, :dim].copy()
    return {"best_variable": best_variable.astype(int), "best_function": float(best_function),
            "history": history}


def _tool_repair(pop, rng, n_el):
    import numpy as np
    out = pop.copy()
    for idx in range(len(out)):
        e = [int(x) for x in out[idx]]
        used = set()
        for k in range(4):
            if e[k] in used or e[k] < 0 or e[k] >= n_el:
                cand = [x for x in range(n_el) if x not in used]
                e[k] = int(cand[int(rng.integers(0, len(cand)))])
            used.add(e[k])
        out[idx] = np.asarray(e, dtype=np.int64)
    return out


def _tool_reproduce(pop, fitness, rng, n_el, pop_size=100,
                    mut=0.4, elite=0.05, cross=0.5, parents=0.2):
    import numpy as np
    order = np.argsort(-fitness, kind="stable")
    n_elite = max(1, int(round(elite * pop_size)))
    n_parents = max(2, int(round(parents * pop_size)))
    parent_pool = order[:n_parents]
    new = [pop[i].copy() for i in order[:n_elite]]
    while len(new) < pop_size:
        a = int(rng.choice(parent_pool))
        b = int(rng.choice(parent_pool))
        if rng.random() < cross:
            mask = rng.random(4) < 0.5
            child = np.where(mask, pop[a], pop[b])
        else:
            child = pop[a].copy()
        if rng.random() < mut:
            for k in range(4):
                if rng.random() < 0.12:
                    child[k] = int(rng.integers(0, n_el))
        new.append(child)
    new = np.stack(new)
    return _tool_repair(new, rng, n_el)


def run_tool_ga(ev, seed: int, pop_size: int = 100, gens: int = 26,
                mut: float = 0.4, elite: float = 0.05,
                cross: float = 0.5, parents: float = 0.2):
    """Run ti-planner GA operators (pattern=any) on evaluator `ev`."""
    ensure_deps()
    import numpy as np
    rng = np.random.default_rng(int(seed))
    n_el = int(ev.n_elec)
    pop = np.stack([rng.choice(n_el, 4, replace=False) for _ in range(pop_size)]).astype(np.int64)
    history = []
    prev_fit = None
    j = 0
    res = None
    for gen in range(1, gens + 1):
        tg = time.time()
        if gen > 1:
            pop = _tool_reproduce(pop, prev_fit, rng, n_el=n_el, pop_size=pop_size,
                                  mut=mut, elite=elite, cross=cross, parents=parents)
        res = ev.evaluate(pop)
        res["_montage"] = pop
        fit = fitness_from_res(res)
        j = int(np.argmax(fit))
        history.append(_gen_row(res, j, time.time() - tg))
        history[-1]["generation"] = gen
        prev_fit = fit
    return {"best_variable": pop[j].astype(int),
            "best_function": float(-res["official_objective"][j]),
            "final_res": res, "history": history}
