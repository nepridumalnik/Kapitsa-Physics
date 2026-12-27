# Simulation runtime

`kapitsa` is synchronous by default. `PhysicsWorld` is the primitive: the host
creates bodies and colliders, calls `step`, and reads committed state directly. The
clock-driven service described here is enabled by the `service` feature, which also
enables `parallel`. A build without `service` does not depend on Tokio.

Host-driven loops can use `PhysicsWorld::commands()` to build a command buffer and
`PhysicsWorld::apply()` to apply it atomically; applying never steps the world or
publishes a snapshot. `simulate(dt)` stages one step and `fetch_results()` returns
the committed `StepResults`; `step(dt)` is the convenience composition of both.

`Simulation::builder().time_horizon(Duration::ZERO)` starts the real world
service with motion gated while bodies and terrain are registered through its
client. `Simulation::set_time_horizon(Some(target))` permits autonomous world
advancement up to an absolute simulation time. `None` removes the limit.
The runtime retains ownership of scheduling, integration and snapshot publication.
Fixed intervals are not shortened to fit a target. Fail-fast adaptive intervals
respect the configured minimum; resilient adaptive intervals may use a safe
remainder below that preferred minimum, down to the recovery floor.
At the limit, commands and queries continue and waiting time adds no catch-up
debt. A changed limit does not undo an already completed or in-flight interval.

The running world's environment can be updated through
`PhysicsClient::set_atmosphere` and `PhysicsClient::set_central_gravity`.
Both take validated core values and apply in command-queue order, including
while paused. They also exist as `PhysicsCommand` variants for single-command
submission; they are not atomic body-motion batch commands.
Replacing central gravity does not remove separately registered gravity fields.

`kapitsa` exposes one clock-driven `Simulation`. `spawn_on_tokio` uses the
supplied Tokio runtime and a Kapitsa-owned worker pool. `spawn_on_rayon` uses a
caller-owned Rayon pool and a dedicated Kapitsa clock runtime;
`spawn_on_tokio_and_rayon` accepts both a Tokio handle and a caller-owned pool.
Dropping the simulation releases its pool reference, not the host's pool.
`Simulation::new` outside Tokio returns `SimulationError::MissingRuntime`.

```rust,no_run
use std::error::Error;

use kapitsa::math::{Mat3, Vec3};
use kapitsa::{
    MassProperties, RigidBody, Simulation, SimulationConfig, Transform,
};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut simulation = Simulation::new_from_config(SimulationConfig::default())?;
    let physics = simulation.client();
    let mut results = physics.subscribe_batch_results();

    simulation.start()?;

    let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
    let body = physics
        .add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)
        .await?;
    let source = physics
        .add_force_source(body, Vec3::ZERO, Vec3::X * 10.0)
        .await?;

    let mut commands = physics.commands();
    commands.set_force_source(source, Vec3::ZERO, Vec3::Y * 10.0);
    let batch_id = physics.try_submit(commands)?;
    let result = results.next_result().await?;
    if result.batch_id != batch_id {
        return Err("received an unexpected command batch result".into());
    }
    result.result.map_err(|error| format!("batch rejected: {error:?}"))?;

    if let Some(state) = physics.snapshot().body(body) {
        println!("body velocity: {:?}", state.linear_velocity());
    }

    physics.remove_force_source(source).await?;
    simulation.stop().await?;
    Ok(())
}
```

Use `Simulation::new()` for the default `SimulationConfig`, or
`Simulation::new_from_config(config)` to set the fixed tick rate, catch-up
limit, scheduler, and worker settings. `start()` returns immediately.
`stop().await` stops scheduling steps, waits for active physics work, and
preserves the world so the same simulation can be started again.

`PhysicsClient` is cloneable and thread-safe. Use awaited methods for structural
operations such as adding or removing bodies, colliders, force sources, and
joints. Joint creation is awaited so it can return a generational `JointId`.
Successful world-changing calls complete after the corresponding snapshot has
been published, either after a step or at a paused, horizon-limited or blocked
command boundary. Thus, after `add_body`
returns, `snapshot().body(id)` is present; after `remove_body` returns, it is
absent. `next_snapshot()` can still skip later intermediate publications.

Use `PhysicsCommandBuffer` and `try_submit` for ordered changes during a
synchronous game tick. Existing joints can be updated, enabled, disabled, or
removed in an atomic batch. `try_submit()` means only that the complete buffer was
accepted into the bounded queue. A successful `PhysicsBatchResult` means the
batch was applied atomically and its snapshot was published. The result's `step`
identifies the last committed integration, including for command-only boundaries; the latest snapshot
may have a greater step because snapshots can skip intermediate steps.

Command validation failures preserve the original error and command index, and
the batch makes no partial changes. An `Error` with `failed_step()` set
means the command or batch did change the world, but the following physical step
failed; it includes the failed attempt number and `StepError` cause. Those
changes are not automatically rolled back, and no snapshot for the failed step
is published. `NotRunning` means the request was not applied before stopping.

Raycast, sweep, and overlap requests run at their FIFO position before the
following integration. Their result is computed once from the world at that
point, then delivered when that step attempt finishes. A query result is a read
of that earlier state, not a claim about the published post-step snapshot; a
query error remains distinct from a later integration error.

`Simulation::builder().central_gravity(CentralGravity::new(center, μ))` optionally
enables a point-mass field, where `μ = GM` is in m³/s². The client can update it with
`PhysicsClient::set_central_gravity`, and `PhysicsWorld` exposes the same setter for
synchronous stepping. The field acts on dynamic bodies at their world-space center of
mass; static and kinematic bodies are unaffected. The physical step stays fixed at
`1 / tick_rate`. A body at the field center, non-finite input, or an unrepresentable
acceleration fails the step atomically with a typed gravity cause.

`Simulation::set_time_multiplier()` changes scheduler pacing while the
simulation is running. It accepts finite non-negative values; zero pauses new
simulation-time accumulation. The default `TimeStepPolicy::Fixed` keeps the
physics step at `1 / tick_rate` and scales elapsed wall time before it enters
the accumulator. `TimeStepPolicy::Adaptive` uses the same accumulated time but
chooses a world-wide physical substep from the configured maximum and bounds
estimated from motion, forces, gravity, contacts, and joints. Adaptive bounds
are safety estimates, not a formal global error guarantee. The minimum step
prevents unbounded subdivision in the default fail-fast policy; if a physical bound falls below it, the runtime
holds physics, reports `adaptive_step_limited`, and lowers achieved warp instead
of silently advancing at a larger step. Commands can still change the world in
this state, and their results remain pending until a later successful step is
published.

## Nonblocking game frames

Use `snapshot()` for the latest committed state and `try_submit` for bounded input.
Poll `try_result()` and each event subscription's `try_batch()` with a finite
per-frame budget. Empty live streams return `Ok(None)`. Handle lag, shutdown
and rejected input on the control path. Retain the last snapshot for rendering
when physics stops. `request_stop()` signals shutdown immediately. Only await
`stop()` off the frame path. The default service uses dedicated Rayon threads
so a stopped or busy simulation cannot occupy Tokio's blocking slots.

If the coordinator is cancelled or unwinds, its exit guard closes the service
and wakes snapshot waiters. An unverified worker failure prohibits restarting
the same world under either policy.

### Step watchdog

Set `Simulation::builder().step_timeout(duration)` to a positive wall-clock
budget appropriate for the host. This is optional for fixed and adaptive
services. The Tokio coordinator times each dispatched attempt, including
Rayon queue delay. Pauses, horizon waits, retry backoff and blocked input
do not arm the timer. The coordinator and its timer driver must stay runnable.

On expiry, stop sending commands and keep rendering the last snapshot.
`metrics().watchdog_expired` is true, the lifecycle becomes `Error` and
`recovery_status` becomes `Fatal`. Awaiting `stop()` reports the failure
without waiting for that worker. The expired world cannot restart. An overdue
worker cannot publish another snapshot or events into this service. A thread
already inside a computation may continue holding resources. This is not
process isolation and cannot contain an abort or stack overflow.

## Opt-in resilient adaptive service

Select `StepRecoveryPolicy::Resilient(RecoveryConfig::default())` together with
`TimeStepPolicy::Adaptive`; fixed-step resilience is rejected during validation.
Defaults remain fail-fast, and synchronous `PhysicsSystem::update(dt)` always
performs exactly one attempt. The default recovery floor is 1 ns, the retry
budget is eight, simulated-time admission is capped at one second, and the
verified-worker backoff is 10 ms. Configuration validates a positive floor no
greater than the adaptive minimum, positive retry and backoff bounds, and a debt
cap of at least one base step. A safe interval below the adaptive preferred
minimum can run down to the recovery floor; an unsafe interval is never enlarged.

| Typed condition | Resilient response |
| --- | --- |
| `CollisionError::CcdLimitExceeded` | Retry the rolled-back interval with a strictly smaller safe step, within the retry budget. |
| Other known collision, integration, force, gravity or aerodynamic input failures | Block for corrective input; retain the original cause. |
| `WorkerFailed` without proven world integrity, invalid step results, weld-split failure or unknown cause | Fatal; preserve the last snapshot and do not retry an uncertain world. |
| Verified worker failure with a restored world | Replace the owned pool or reset the executor budget on a host-owned pool, then retry with bounded backoff. |
| Physical bound below the recovery floor or exhausted retries | Block without spinning or accumulating new demand; a relevant mutation permits reevaluation. |

`RecoveryStatus` distinguishes healthy, retrying, blocked and fatal states from
CPU load. Metrics retain attempt, retry and rejection counts, last typed failure,
selected safe and attempted durations, last committed step duration and simulation
time. Success clears the active recovery status and consecutive failures while
retaining historical counts and the last error. A slow but successful step is not
a physics failure. In resilient mode admission can fall below the legacy 30% floor;
`discarded_simulation_demand` reports requested time not admitted and
`discarded_demand_saturated` indicates that its duration overflowed. The debt cap
and absolute horizon limit admission; discarded time is never counted as simulated.

Before an adaptive resilient attempt, the worker checkpoints mutable simulation
state in memory after commands. This includes motion and pending forces, joint
slots, contact history, warm starts, published loads and events. Geometry, sources
and other read-only data stay in the same exclusively owned world. Derived caches
are rebuilt on recovery. Storage scales with bodies, joints, contact history and
published loads. Automatic weld splitting and pending or managed cooking can change
topology or signal external consumers, so a worker failure there is fatal. Lost
ownership is always fatal. `worker_restarts` counts executor replacements.

### Optional island isolation

`RecoveryConfig::builder().isolate_independent_islands(true).build()` lets
realtime worlds retry a rejected step with a failing joint component held at
its prior state. Only typed local integration overflow, gravity singularity or
overflow, force-source overflow and selected body model errors qualify. The
entire enabled joint component must be free of colliders, clusters and static
anchors, with other moving bodies outside it. Unknown or global errors, strict
worlds and uncertain topology retain the normal blocking or fatal policy.
Isolation consumes the same retry budget. No forces are consumed by held bodies.
`snapshot.isolated_bodies()` lists their IDs. Simulation time still progresses
for other bodies. A successful mutation clears isolation for reevaluation,
without integrating missed time. Check `metrics.last_failure` for the cause.

Commands are applied once at a boundary, not replayed on retries. A one-shot force
survives rejected attempts until a successful step consumes it; persistent sources
act on each committed interval. Rejected atomic batches have no partial effect.
On block, fatal failure or stop before a step commits, an applied command reports
`StepFailedAfterApply` rather than a rejection; retain its effect and do not replay
it. Read-only queries keep their FIFO observation even if the following step fails.
Once submitted, cancelling a request future does not cancel an accepted command.
Queues, deferred outcomes and event streams are bounded; slow subscribers must
handle explicit lag.

The host owns its time boundary: establish an absolute horizon before advancing,
wait for the boundary and acknowledge environment or structural updates on a
control task, then extend the horizon. An already running attempt is not shortened
by a later horizon change. Pause and horizon holds admit no new demand. Invalid or
unrecoverable worlds may be unable to advance; neither resilience nor a timeout
can safely terminate a permanently hung worker. The runnable host example is
`cargo run -p kapitsa --features service --example resilient_host`.

Catch-up remains bounded by `max_catch_up_steps` per scheduling turn.
`last_physics_step` reports the most recent simulated-time interval, while
`step_budget` remains the CPU budget derived from `1 / tick_rate`.
`simulation_time_debt` reports accumulated time beyond one configured base
interval. `requested_time_multiplier` records the requested value;
`actual_time_multiplier` reports simulated seconds per wall second averaged
since the most recent multiplier change. It resets to zero when the request
changes and updates after completed steps. High requested values can exceed
available CPU and are not guaranteed to be achieved.

`apply_impulse` changes velocity immediately at the next command boundary;
`apply_force` adds a one-step force that is cleared after a successful step. A
persistent `ForceSource` applies its body-local force at its body-local point on
every step until it is updated, disabled, or removed. Deleting its body removes
its force sources too.

Snapshots are immutable and may skip intermediate publications. `revision()`
increases on each publication, including command-only boundaries and restart;
step and simulation time advance only for committed integration. Each snapshot
also contains the latest committed `step_diagnostics()`. Collision events are
published in bounded batches and report their committed step. Lagging event
subscribers receive an `Error` with `lagged_batches()` set to the number of discarded
batches.
Joint breaks are available from `PhysicsWorld::joint_events()` and through
`PhysicsClient::subscribe_joint_break_events()`. A break event reports the joint
ID and measured force/torque; the runtime publishes it only after the successful
step snapshot. Break thresholds use newtons and newton-meters, derived from the
joint's accumulated solver impulses divided by that step's `dt`.

For collision pipeline and worker measurements, see
[`benchmarks/collisions.md`](../benchmarks/collisions.md). The historical CCD
optimization details remain in the
[`CCD optimization report`](reviews/ccd-final-optimization-report.md).
For joint row identity, sequential constraint updates, and modular rocket
regression results, see [`Joint constraint solving`](joints.md) and its linked
stress measurements.
## Host-driven physics

`PhysicsSystem` lets an application own the timing of physics. It requires no
Tokio runtime. Each `update(dt)` performs one blocking step (`dt` in seconds)
and returns a borrowed view of the committed events, impulses and diagnostics.
Read or copy what you need before mutating the system again. Inspect body
states through `world()` and apply changes between steps through `world_mut()`.
On error, the update does not publish a new result; prior committed results
remain available through `world().committed_step_results()`.

```rust
use kapitsa::{PhysicsSystem, PhysicsWorld};

fn main() -> Result<(), kapitsa::Error> {
    let mut physics = PhysicsSystem::builder(PhysicsWorld::new()).build()?;
    let results = physics.update(1.0 / 120.0)?;
    println!("{} collision events", results.collision_events().len());
    Ok(())
}
```

The default is sequential. With `parallel`, configure `.workers(count)` with
a `NonZeroUsize` to create a private pool, or use `.rayon_pool(pool)` with an
`Arc<rayon::ThreadPool>` to share the application's pool. The last pool setting
wins. Dropping a system releases its pool reference; a pool still owned by the
application remains usable. Neither option needs `service`.
