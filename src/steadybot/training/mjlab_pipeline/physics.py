"""CUDA graph specialization for the dense MuJoCo Warp 3.8.1 solver."""

import copy
import os
import warnings

import warp as wp


@wp.kernel(enable_backward=False)
def _check_rows(nefc: wp.array(dtype=int), width: int, full: wp.array(dtype=int)):
    # One busy world must select the full solver for the entire batch.
    if nefc[wp.tid()] > width:
        wp.atomic_max(full, 0, 1)


def _solve(model, data, width):
    import mujoco_warp as mjw
    from mujoco_warp._src import solver

    # Constraint construction and storage always use the original capacity.
    # This view changes only solver dispatch bounds, never the active rows.
    compact = copy.copy(data)
    compact.njmax = width
    full = wp.zeros(1, dtype=int)
    wp.launch(_check_rows, data.nworld, inputs=[data.nefc, width, full])

    # Preallocate outside the CUDA conditional. Both branches share the same
    # full-size arrays, initial guess and Newton convergence criterion.
    ctx = solver.create_solver_context(model, data)
    warm = not (model.opt.disableflags & mjw.DisableBit.WARMSTART)
    wp.copy(data.qacc, data.qacc_warmstart if warm else data.qacc_smooth)
    cost = wp.empty((data.nworld, model.opt.ls_iterations), dtype=float)
    remaining = wp.full(1, data.nworld, dtype=int)

    def branch(view):
        solver.init_context(model, view, ctx, grad=True)
        wp.launch(solver.solve_init_search, dim=(data.nworld, model.nv),
                  inputs=[ctx.Mgrad], outputs=[ctx.search, ctx.search_dot])
        wp.capture_while(remaining, while_body=solver._solver_iteration,
                         m=model, d=view, ctx=ctx, step_size_cost=cost, nsolving=remaining)

    wp.capture_if(full, on_true=lambda: branch(data), on_false=lambda: branch(compact))


def _capture(sim, width):
    import mujoco_warp as mjw
    from mjlab.sim.sim import _suspend_gc

    m, d = sim.wp_model, sim.wp_data

    def forward():
        # Mirror mjw.forward for the supported model. Only the dispatch inside
        # solve changes. In particular keep the post-step sensor refresh.
        mjw.fwd_position(m, d, factorize=False)
        d.sensordata.zero_()
        mjw.sensor_pos(m, d)
        d.energy.zero_()
        mjw.fwd_velocity(m, d)
        mjw.sensor_vel(m, d)
        mjw.fwd_actuation(m, d)
        mjw.fwd_acceleration(m, d, factorize=True)
        _solve(m, d, width)
        mjw.sensor_acc(m, d)

    with _suspend_gc(), wp.ScopedDevice(sim.wp_device):
        with wp.ScopedCapture() as step:
            forward()
            mjw.implicit(m, d)
        with wp.ScopedCapture() as refresh:
            forward()
    sim.step_graph, sim.forward_graph = step.graph, refresh.graph


def configure_physics(sim):
    """Keep MJLab graphs intact unless both specialized graphs captured."""
    profile = os.getenv("STEADYBOT_PHYSICS_PROFILE", "default")
    if profile == "default":
        return False
    if profile != "optimized":
        raise ValueError("STEADYBOT_PHYSICS_PROFILE must be default or optimized")
    import mujoco_warp as mjw

    try:
        m = sim.wp_model
        opt = m.opt
        if not (mjw.__version__ == "3.8.1" and sim.use_cuda_graph
                and sim.wp_data.njmax > 64 and 0 < m.nv <= 32 and not m.is_sparse
                and opt.integrator == mjw.IntegratorType.IMPLICITFAST
                and opt.graph_conditional and opt.iterations > 0 and opt.ls_parallel
                and not (opt.enableflags & mjw.EnableBit.ENERGY)
                and not (opt.disableflags & mjw.DisableBit.ACTUATION)
                and not m.callback.control):
            raise ValueError("unsupported model or backend")
        _capture(sim, 64)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        warnings.warn(f"Keeping default MuJoCo graphs: {exc}", RuntimeWarning)
        return False
    print("[PHYSICS] Adaptive CUDA solver dispatch, 64 rows or full capacity")
    return True
