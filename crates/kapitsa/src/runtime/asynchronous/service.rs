use crate::runtime::constants::{
    COLLISION_EVENT_BATCH_CAPACITY, COMMAND_QUEUE_CAPACITY, JOINT_BREAK_EVENT_BATCH_CAPACITY,
    MAX_COMMANDS_PER_STEP, MIN_LOAD_SPEED, PHYSICS_BATCH_RESULT_CAPACITY,
};
use std::{
    sync::{Arc, atomic::AtomicU64},
    time::Duration,
};

use kapitsa_core::{
    Error, ErrorKind,
    aerodynamics::Atmosphere,
    world::{ErrorPolicy, PhysicsWorld},
};
use tokio::{
    runtime::Handle,
    sync::{broadcast, mpsc, watch},
    task::JoinHandle,
    time::Instant,
};

use super::{
    StepRunner, StepRunnerError,
    marshalling::{
        BatchScratch, ChunkOutcome, ChunkReply, CollisionEventBatch, CommandBufferPool,
        CommandRequest, JointBreakEventBatch, PhysicsBatchResult, PhysicsClient,
        PhysicsClientError, PhysicsCommand, PhysicsCommandResult, PhysicsSnapshot, apply_chunk,
        apply_command, apply_command_batch,
    },
};
use crate::runtime::{
    ConfigError, RecoveryBlock, RecoveryStatus, SimulationConfig, SimulationMetrics,
    SimulationState, StepRecoveryPolicy, TimeStepPolicy,
    adaptive_step::{StepChoice, choose_scheduled_step},
    executor::RayonExecutor,
    recovery::{FailureClass, RetryDecision, classify, decide},
};

struct ServiceTaskOutput {
    simulation: StepRunner,
    simulation_time: Duration,
    result: Result<(), SimulationError>,
}

// Constructed before spawn, so cancellation before the first poll is covered.
struct ServiceGuard {
    commands: watch::Sender<Option<mpsc::Sender<CommandRequest>>>,
    metrics: watch::Sender<SimulationMetrics>,
    completed: bool,
}

impl Drop for ServiceGuard {
    fn drop(&mut self) {
        self.commands.send_replace(None);
        if !self.completed {
            let cause = Error::new(
                ErrorKind::Runtime,
                "physics coordinator terminated unexpectedly",
            );
            self.metrics.send_modify(|value| {
                value.state = SimulationState::Error;
                value.actual_time_multiplier = 0.0;
                value.last_failure = Some(cause.clone());
                value.recovery_status = RecoveryStatus::Fatal(cause);
            });
        }
    }
}

struct RuntimeControl {
    stop: watch::Receiver<bool>,
    time_multiplier: watch::Receiver<f64>,
    time_horizon: watch::Receiver<Option<Duration>>,
}

#[derive(Clone)]
struct SimulationEvents {
    collisions: broadcast::Sender<CollisionEventBatch>,
    joint_breaks: broadcast::Sender<JointBreakEventBatch>,
    batch_results: broadcast::Sender<PhysicsBatchResult>,
}

struct CommandQueue {
    receiver: mpsc::Receiver<CommandRequest>,
    pending: Option<CommandRequest>,
    batch_scratch: BatchScratch,
    pending_results: Vec<DeferredCommandResult>,
    buffer_pool: Arc<CommandBufferPool>,
}

enum DeferredCommandResult {
    Single {
        reply: tokio::sync::oneshot::Sender<Result<PhysicsCommandResult, PhysicsClientError>>,
        result: Result<PhysicsCommandResult, PhysicsClientError>,
        is_read_only_query: bool,
    },
    Batch(PhysicsBatchResult),
    Chunk {
        reply: tokio::sync::oneshot::Sender<ChunkReply>,
        outcome: ChunkOutcome,
    },
}

impl CommandQueue {
    fn new(receiver: mpsc::Receiver<CommandRequest>, buffer_pool: Arc<CommandBufferPool>) -> Self {
        Self {
            receiver,
            pending: None,
            batch_scratch: BatchScratch::default(),
            pending_results: Vec::with_capacity(MAX_COMMANDS_PER_STEP),
            buffer_pool,
        }
    }
}

/// Owns a clock-driven physics simulation and exposes its client API.
pub struct Simulation {
    simulation: Option<StepRunner>,
    task: Option<JoinHandle<ServiceTaskOutput>>,
    stop: Option<watch::Sender<bool>>,
    command_tx: watch::Sender<Option<mpsc::Sender<CommandRequest>>>,
    command_rx: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
    time_multiplier_tx: watch::Sender<f64>,
    time_horizon_tx: watch::Sender<Option<Duration>>,
    snapshot_tx: watch::Sender<Arc<PhysicsSnapshot>>,
    snapshot_rx: watch::Receiver<Arc<PhysicsSnapshot>>,
    collision_events_tx: broadcast::Sender<CollisionEventBatch>,
    joint_break_events_tx: broadcast::Sender<JointBreakEventBatch>,
    batch_results_tx: broadcast::Sender<PhysicsBatchResult>,
    batch_id_sequence: Arc<AtomicU64>,
    buffer_pool: Arc<CommandBufferPool>,
    simulation_time: Duration,
    metrics_tx: watch::Sender<SimulationMetrics>,
    metrics_rx: watch::Receiver<SimulationMetrics>,
    runtime: Handle,
    paused_multiplier: Option<f64>,
    owned_runtime: Option<OwnedRuntime>,
}

struct OwnedRuntime {
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Drop for OwnedRuntime {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

impl OwnedRuntime {
    fn start() -> Result<(Self, Handle), SimulationError> {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Result<Handle, Error>>(1);
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("kapitsa-clock".into())
            .spawn(move || {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                {
                    Ok(runtime) => {
                        if sender.send(Ok(runtime.handle().clone())).is_ok() {
                            runtime.block_on(async {
                                let _ = stopped.await;
                            });
                        }
                    }
                    Err(error) => {
                        let _ = sender.send(Err(Error::from_source(ErrorKind::Runtime, error)));
                    }
                }
            })
            .map_err(|error| {
                SimulationError::TaskFailed(Error::from_source(ErrorKind::Runtime, error))
            })?;
        let runtime = receiver
            .recv()
            .map_err(|error| {
                SimulationError::TaskFailed(Error::from_source(ErrorKind::Runtime, error))
            })?
            .map_err(SimulationError::TaskFailed)?;
        Ok((
            Self {
                shutdown: Some(shutdown),
            },
            runtime,
        ))
    }
}

/// Settings for starting a clock-driven simulation.
#[derive(Default)]
pub struct SimulationBuilder {
    atmosphere: Atmosphere,
    mesh_sound_speed: Option<f64>,
    mesh_pressure_model: Option<kapitsa_core::aerodynamics::pressure::MeshPressureModel>,
    oriented_aerodynamic_cavities: bool,
    config: SimulationConfig,
    invalid_worker_count: bool,
    step_timeout: Option<Duration>,
    time_horizon: Option<Duration>,
    central_gravity: Option<kapitsa_core::gravity::CentralGravity>,
}

impl SimulationBuilder {
    /// Limits world advancement to an absolute simulation time, in seconds since creation.
    /// Commands continue to be processed at the horizon. The default is no limit.
    /// Use zero to populate the world before permitting motion.
    pub fn time_horizon(mut self, horizon: Duration) -> Self {
        self.time_horizon = Some(horizon);
        self
    }

    /// Selects the error policy for the simulation's physics world.
    pub fn error_policy(mut self, policy: ErrorPolicy) -> Self {
        self.config.error_policy = policy;
        self
    }

    /// Selects the autonomous service's step recovery policy.
    pub fn step_recovery_policy(
        mut self,
        policy: super::super::config::StepRecoveryPolicy,
    ) -> Self {
        self.config.step_recovery_policy = policy;
        self
    }

    /// Replaces the simulation settings while preserving atmosphere and sound speed.
    /// The configuration is validated when the simulation is spawned.
    pub fn config(mut self, config: SimulationConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets a central point-mass gravity field on the world before it starts.
    ///
    /// The value uses `μ = GM`; separate gravity fields can still be added
    /// through the client after startup.
    pub fn central_gravity(mut self, gravity: kapitsa_core::gravity::CentralGravity) -> Self {
        self.central_gravity = Some(gravity);
        self
    }

    /// Configures the atmosphere before the simulation starts. Defaults to vacuum.
    ///
    /// ```no_run
    /// use kapitsa::{Simulation, aerodynamics::{Atmosphere, DensityProfile, SphericalAtmosphere}};
    ///
    /// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
    /// let sphere = SphericalAtmosphere::builder()
    ///     .reference_radius(600_000.0)
    ///     .reference_density(1.225)
    ///     .height(80_000.0)
    ///     .profile(DensityProfile::Exponential { scale_height: 5_600.0 })
    ///     .build()?;
    /// let mut simulation = Simulation::builder()
    ///     .atmosphere(Atmosphere::Sphere(sphere))
    ///     .spawn_on_tokio(&tokio::runtime::Handle::current())?;
    /// simulation.stop().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn atmosphere(mut self, atmosphere: Atmosphere) -> Self {
        self.atmosphere = atmosphere;
        self
    }

    /// Sets uniform Mesh/Colliders sound speed in m/s (compatibility default: 340).
    /// Supply a finite positive value matching the selected atmosphere.
    /// Invalid values are rejected when spawning, before starting any service.
    /// Example: `Simulation::builder().mesh_sound_speed(295.0)`.
    pub fn mesh_sound_speed(mut self, sound_speed: f64) -> Self {
        self.mesh_sound_speed = Some(sound_speed);
        self
    }

    /// Selects the Mesh/Colliders pressure closure before startup.
    /// The default is [`kapitsa_core::aerodynamics::MeshPressureModel::Newtonian`],
    /// which requires Mach >= 5. `ModifiedNewtonian` enables the documented
    /// compression-only model for `0 <= Mach <= 5`; `PotentialFlow` enables the
    /// bounded closed-mesh source-panel model at Mach <= 0.2; `KuttaLifting`
    /// enables the closed thin-wing lifting-line bridge; `VortexLattice`
    /// enables the bounded horseshoe-wake lattice.
    pub fn mesh_pressure_model(
        mut self,
        model: kapitsa_core::aerodynamics::pressure::MeshPressureModel,
    ) -> Self {
        self.mesh_pressure_model = Some(model);
        self
    }

    /// Preserves resolved cavities bounded by oppositely oriented walls in
    /// body and assembly aerodynamic meshes. Defaults to `false` (solid fill).
    /// Example: `Simulation::builder().oriented_aerodynamic_cavities(true)`.
    pub fn oriented_aerodynamic_cavities(mut self, enabled: bool) -> Self {
        self.oriented_aerodynamic_cavities = enabled;
        self
    }

    /// Sets the base physics frequency in hertz.
    /// Sets the base simulation frequency in Hz.
    #[must_use]
    pub fn frequency(mut self, frequency: u32) -> Self {
        self.config.tick_rate = frequency;
        self
    }

    /// Selects fixed or physics-bounded adaptive stepping.
    pub fn time_step_policy(mut self, policy: TimeStepPolicy) -> Self {
        self.config.time_step_policy = policy;
        self
    }

    /// Sets the watchdog deadline from dispatch to receipt of one step, including
    /// queue time. Disabled by default. Expiry permanently stops this world.
    pub fn step_timeout(mut self, timeout: Duration) -> Self {
        self.step_timeout = Some(timeout);
        self
    }

    /// Limits the number of workers used by this simulation.
    pub fn max_workers(mut self, workers: usize) -> Self {
        self.invalid_worker_count = workers == 0;
        self.config.workers.max_workers = std::num::NonZeroUsize::new(workers);
        self
    }

    /// Starts a simulation on the supplied Tokio runtime.
    /// Starts the simulation on the given Tokio runtime.
    pub fn spawn_on_tokio(self, runtime: &Handle) -> Result<Simulation, Error> {
        if self.invalid_worker_count {
            return Err(Error::from(SimulationError::InvalidWorkerCount));
        }
        let _entered = runtime.enter();
        let mut world = PhysicsWorld::new();
        world.set_atmosphere(self.atmosphere);
        world.set_central_gravity(self.central_gravity);
        world.set_body_mesh_oriented_cavities(self.oriented_aerodynamic_cavities);
        world.set_assembly_mesh_oriented_cavities(self.oriented_aerodynamic_cavities);
        if let Some(sound_speed) = self.mesh_sound_speed {
            world
                .set_mesh_sound_speed(sound_speed)
                .map_err(SimulationError::InvalidMeshSoundSpeed)?;
        }
        if let Some(model) = self.mesh_pressure_model {
            world.set_mesh_pressure_model(model);
        }
        let mut simulation = Simulation::new_with_world(world, self.config)?;
        simulation.configure_watchdog(self.step_timeout)?;
        simulation.set_time_horizon(self.time_horizon);
        simulation.start()?;
        Ok(simulation)
    }

    /// Starts a simulation using the supplied Rayon pool for computation.
    /// Starts the simulation on the given Rayon pool.
    pub fn spawn_on_rayon(self, pool: Arc<rayon::ThreadPool>) -> Result<Simulation, Error> {
        if self.invalid_worker_count {
            return Err(Error::from(SimulationError::InvalidWorkerCount));
        }
        self.config
            .validate()
            .map_err(SimulationError::InvalidConfig)?;
        let (owned_runtime, runtime) = OwnedRuntime::start()?;
        self.spawn_with_rayon_runtime(pool, runtime, Some(owned_runtime))
    }

    /// Starts a simulation using the supplied Tokio runtime and Rayon pool.
    pub fn spawn_on_tokio_and_rayon(
        self,
        runtime: &Handle,
        pool: Arc<rayon::ThreadPool>,
    ) -> Result<Simulation, Error> {
        self.spawn_with_rayon_runtime(pool, runtime.clone(), None)
    }

    fn spawn_with_rayon_runtime(
        self,
        pool: Arc<rayon::ThreadPool>,
        runtime: Handle,
        owned_runtime: Option<OwnedRuntime>,
    ) -> Result<Simulation, Error> {
        if self.invalid_worker_count {
            return Err(Error::from(SimulationError::InvalidWorkerCount));
        }
        self.config
            .validate()
            .map_err(SimulationError::InvalidConfig)?;
        let mut world = PhysicsWorld::new();
        world.set_atmosphere(self.atmosphere);
        world.set_central_gravity(self.central_gravity);
        world.set_body_mesh_oriented_cavities(self.oriented_aerodynamic_cavities);
        world.set_assembly_mesh_oriented_cavities(self.oriented_aerodynamic_cavities);
        if let Some(sound_speed) = self.mesh_sound_speed {
            world
                .set_mesh_sound_speed(sound_speed)
                .map_err(SimulationError::InvalidMeshSoundSpeed)?;
        }
        if let Some(model) = self.mesh_pressure_model {
            world.set_mesh_pressure_model(model);
        }
        let runner =
            StepRunner::new_with_executor(world, self.config, RayonExecutor::from_pool(pool))?;
        let mut simulation = Simulation::from_runner(runner, runtime)?;
        simulation.owned_runtime = owned_runtime;
        simulation.configure_watchdog(self.step_timeout)?;
        simulation.set_time_horizon(self.time_horizon);
        simulation.start()?;
        Ok(simulation)
    }
}

/// Failure returned by a clock-driven physics service.
#[derive(Clone, Debug)]
pub(crate) enum SimulationError {
    InvalidConfig(ConfigError),
    MissingRuntime,
    SimulationTimeOverflow,
    PublicationRevisionOverflow,
    InvalidTimeMultiplier,
    InvalidWorkerCount,
    InvalidMeshSoundSpeed(kapitsa_core::Error),
    AlreadyRunning,
    TaskRequiresStop,
    Physics(kapitsa_core::Error),
    WorkerPoolInitializationFailed,
    WorldUnavailable,
    WorldLost,
    TaskFailed(Error),
}

impl std::fmt::Display for SimulationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMeshSoundSpeed(error) => {
                write!(formatter, "invalid mesh flow configuration: {error}")
            }
            Self::InvalidConfig(error) => write!(formatter, "invalid simulation config: {error}"),
            Self::MissingRuntime => {
                formatter.write_str("starting a physics service requires a Tokio runtime")
            }
            Self::SimulationTimeOverflow => {
                formatter.write_str("simulation time accumulator overflowed")
            }
            Self::PublicationRevisionOverflow => {
                formatter.write_str("snapshot publication revision overflowed")
            }
            Self::InvalidTimeMultiplier => {
                formatter.write_str("time multiplier must be finite and non-negative")
            }
            Self::InvalidWorkerCount => formatter.write_str("worker count must be positive"),
            Self::AlreadyRunning => formatter.write_str("simulation is already running"),
            Self::TaskRequiresStop => {
                formatter.write_str("stop the completed simulation before restarting")
            }
            Self::Physics(error) => write!(formatter, "physics step failed: {error}"),
            Self::WorkerPoolInitializationFailed => {
                formatter.write_str("physics worker pool could not be initialized")
            }
            Self::WorldUnavailable => formatter.write_str("physics world is unavailable"),
            Self::WorldLost => formatter.write_str("the physics world was lost"),
            Self::TaskFailed(reason) => write!(formatter, "simulation task failed: {reason}"),
        }
    }
}

impl std::error::Error for SimulationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidConfig(error) => Some(error),
            Self::InvalidMeshSoundSpeed(error) => Some(error),
            Self::Physics(error) => Some(error),
            _ => None,
        }
    }
}

impl From<StepRunnerError> for SimulationError {
    fn from(error: StepRunnerError) -> Self {
        match error {
            StepRunnerError::InvalidConfig(error) => Self::InvalidConfig(error),
            StepRunnerError::InvalidWorkerConfig(error) => {
                Self::InvalidConfig(ConfigError::InvalidWorkerConfig(error))
            }
            StepRunnerError::RayonPool(_) => Self::WorkerPoolInitializationFailed,
            StepRunnerError::Physics(error, _) => Self::Physics(error),
            StepRunnerError::WorldUnavailable => Self::WorldUnavailable,
            StepRunnerError::WorldLost => Self::WorldLost,
        }
    }
}

impl From<StepRunnerError> for Error {
    fn from(error: StepRunnerError) -> Self {
        Error::from(SimulationError::from(error))
    }
}

impl Simulation {
    pub fn builder() -> SimulationBuilder {
        SimulationBuilder::default()
    }
    /// Creates an empty simulation using the default fixed-step configuration.
    pub fn new() -> Result<Self, Error> {
        Self::new_from_config(SimulationConfig::default())
    }

    /// Creates an empty simulation using the supplied configuration.
    pub fn new_from_config(config: SimulationConfig) -> Result<Self, Error> {
        Self::new_with_world(PhysicsWorld::new(), config)
    }

    pub(crate) fn new_with_world(
        world: PhysicsWorld,
        config: SimulationConfig,
    ) -> Result<Self, Error> {
        config.validate().map_err(SimulationError::InvalidConfig)?;
        let runtime = Handle::try_current().map_err(|_| SimulationError::MissingRuntime)?;
        let simulation = StepRunner::new_on_validated(world, config)?;
        Self::from_runner(simulation, runtime)
    }

    fn from_runner(simulation: StepRunner, runtime: Handle) -> Result<Self, Error> {
        let world = simulation.world().map_err(SimulationError::from)?;
        let initial_snapshot = Arc::new(PhysicsSnapshot::from_world(
            world,
            simulation.metrics().total_steps,
            Duration::ZERO,
        ));
        let (metrics_tx, metrics_rx) = watch::channel(simulation.metrics().clone());
        let (command_tx, command_rx) = watch::channel(None);
        let (time_multiplier_tx, _) = watch::channel(1.0);
        let (time_horizon_tx, _) = watch::channel(None);
        let (snapshot_tx, snapshot_rx) = watch::channel(initial_snapshot);
        let (collision_events_tx, _) = broadcast::channel(COLLISION_EVENT_BATCH_CAPACITY);
        let (joint_break_events_tx, _) = broadcast::channel(JOINT_BREAK_EVENT_BATCH_CAPACITY);
        let (batch_results_tx, _) = broadcast::channel(PHYSICS_BATCH_RESULT_CAPACITY);
        let buffer_pool = Arc::new(CommandBufferPool::default());
        Ok(Self {
            simulation: Some(simulation),
            task: None,
            stop: None,
            command_tx,
            command_rx,
            time_multiplier_tx,
            time_horizon_tx,
            snapshot_tx,
            snapshot_rx,
            collision_events_tx,
            joint_break_events_tx,
            batch_results_tx,
            batch_id_sequence: Arc::new(AtomicU64::new(1)),
            buffer_pool,
            simulation_time: Duration::ZERO,
            metrics_tx,
            metrics_rx,
            runtime,
            paused_multiplier: None,
            owned_runtime: None,
        })
    }

    fn configure_watchdog(&mut self, timeout: Option<Duration>) -> Result<(), Error> {
        if timeout
            .is_some_and(|limit| limit.is_zero() || Instant::now().checked_add(limit).is_none())
        {
            return Err(Error::new(
                ErrorKind::Validation,
                "step timeout must be a positive representable duration",
            ));
        }
        let runner = self
            .simulation
            .as_mut()
            .ok_or(SimulationError::TaskRequiresStop)?;
        runner.step_timeout = timeout;
        Ok(())
    }

    /// Starts clock-driven stepping on the configured Tokio runtime.
    pub fn start(&mut self) -> Result<(), Error> {
        if let Some(task) = &self.task {
            return if task.is_finished() {
                Err(SimulationError::TaskRequiresStop.into())
            } else {
                Err(SimulationError::AlreadyRunning.into())
            };
        }
        if matches!(
            self.metrics_rx.borrow().recovery_status,
            RecoveryStatus::Fatal(_)
        ) {
            return Err(SimulationError::WorldLost.into());
        }

        let snapshot = {
            let simulation = self
                .simulation
                .as_ref()
                .ok_or(SimulationError::TaskRequiresStop)?;
            let mut snapshot = PhysicsSnapshot::from_world(
                simulation.world().map_err(SimulationError::from)?,
                simulation.metrics().total_steps,
                self.simulation_time,
            );
            snapshot.set_isolated_bodies(simulation.isolated_bodies());
            snapshot.set_revision(next_publication_revision(&self.snapshot_tx)?);
            Arc::new(snapshot)
        };
        let simulation = self
            .simulation
            .take()
            .ok_or(SimulationError::TaskRequiresStop)?;
        self.snapshot_tx.send_replace(snapshot);

        let (stop_tx, stop_rx) = watch::channel(false);
        let (command_sender, command_receiver) = mpsc::channel(COMMAND_QUEUE_CAPACITY);
        self.command_tx.send_replace(Some(command_sender));
        let mut simulation = simulation;
        simulation.set_runtime_status(SimulationState::Running, Duration::ZERO);
        let mut initial_metrics = simulation.metrics().clone();
        initial_metrics.copy_runtime_diagnostics_from(&self.metrics_rx.borrow());
        initial_metrics.requested_time_multiplier = *self.time_multiplier_tx.borrow();
        initial_metrics.actual_time_multiplier = 0.0;
        initial_metrics.load_speed_factor = 1.0;
        initial_metrics.adaptive_step_limited = false;
        self.metrics_tx.send_replace(initial_metrics);

        let mut guard = ServiceGuard {
            commands: self.command_tx.clone(),
            metrics: self.metrics_tx.clone(),
            completed: false,
        };
        let snapshot_tx = self.snapshot_tx.clone();
        let events = SimulationEvents {
            collisions: self.collision_events_tx.clone(),
            joint_breaks: self.joint_break_events_tx.clone(),
            batch_results: self.batch_results_tx.clone(),
        };
        let mut simulation_time = self.simulation_time;
        let buffer_pool = Arc::clone(&self.buffer_pool);
        let time_multiplier = self.time_multiplier_tx.subscribe();
        let time_horizon = self.time_horizon_tx.subscribe();
        self.stop = Some(stop_tx);
        self.task = Some(self.runtime.spawn(async move {
            let result = run_simulation(
                &mut simulation,
                CommandQueue::new(command_receiver, buffer_pool),
                RuntimeControl {
                    stop: stop_rx,
                    time_multiplier,
                    time_horizon,
                },
                &guard.metrics,
                &snapshot_tx,
                &events,
                &mut simulation_time,
            )
            .await;
            let state = if result.is_ok() {
                SimulationState::Stopped
            } else {
                SimulationState::Error
            };
            simulation.set_runtime_status(state, Duration::ZERO);
            guard.metrics.send_modify(|metrics| {
                let requested_multiplier = metrics.requested_time_multiplier;
                let actual_multiplier = metrics.actual_time_multiplier;
                let adaptive_step_limited = metrics.adaptive_step_limited;
                let load_speed_factor = metrics.load_speed_factor;
                let recovery_status = metrics.recovery_status.clone();
                let previous = metrics.clone();
                *metrics = simulation.metrics().clone();
                metrics.copy_runtime_diagnostics_from(&previous);
                metrics.requested_time_multiplier = requested_multiplier;
                metrics.actual_time_multiplier = if metrics.watchdog_expired {
                    0.0
                } else {
                    actual_multiplier
                };
                metrics.adaptive_step_limited = adaptive_step_limited;
                metrics.load_speed_factor = load_speed_factor;
                metrics.recovery_status = recovery_status;
            });
            guard.completed = true;
            drop(guard);
            ServiceTaskOutput {
                simulation,
                simulation_time,
                result,
            }
        }));
        Ok(())
    }

    /// Requests shutdown without waiting. Join with stop() on a control task.
    pub fn request_stop(&self) {
        self.command_tx.send_replace(None);
        if let Some(stop) = &self.stop {
            stop.send_replace(true);
        }
    }

    /// Stops scheduling steps and waits for any active step to finish.
    pub async fn stop(&mut self) -> Result<(), Error> {
        self.request_stop();
        let Some(task) = &mut self.task else {
            return Ok(());
        };
        let joined = task.await;
        self.task = None;
        self.stop = None;
        match joined {
            Ok(output) => {
                self.simulation = Some(output.simulation);
                self.simulation_time = output.simulation_time;
                output.result.map_err(Error::from)
            }
            Err(error) => {
                self.metrics_tx.send_modify(|metrics| {
                    metrics.state = SimulationState::Error;
                });
                Err(Error::from_source(ErrorKind::Runtime, error))
            }
        }
    }

    pub fn state(&self) -> SimulationState {
        self.metrics().state
    }

    pub fn metrics(&self) -> SimulationMetrics {
        self.metrics_rx.borrow().clone()
    }

    /// Sets the latest permitted absolute simulation time; `None` removes the limit.
    /// This does not rewind completed or in-flight work. At a horizon the world
    /// keeps processing client commands without advancing physics or accumulating
    /// wall-time debt. Fixed intervals are never shortened to fit the horizon.
    pub fn set_time_horizon(&self, horizon: Option<Duration>) {
        self.time_horizon_tx.send_if_modified(|current| {
            if *current == horizon {
                false
            } else {
                *current = horizon;
                true
            }
        });
    }

    /// Changes the requested simulation-time rate without changing timestep policy.
    ///
    /// Zero pauses simulated-time accumulation; positive values request that
    /// many simulated seconds per wall second. `Fixed` keeps `dt` at
    /// `1 / tick_rate`; `Adaptive` scales the target interval and substeps it
    /// according to physics bounds. Achieved scaling is reported in
    /// [`SimulationMetrics::actual_time_multiplier`].
    pub fn set_time_multiplier(&self, multiplier: f64) -> Result<(), Error> {
        if !multiplier.is_finite() || multiplier < 0.0 {
            return Err(Error::from(SimulationError::InvalidTimeMultiplier));
        }
        self.time_multiplier_tx.send_replace(multiplier);
        self.metrics_tx.send_modify(|metrics| {
            metrics.requested_time_multiplier = multiplier;
            metrics.actual_time_multiplier = 0.0;
            metrics.adaptive_step_limited = false;
        });
        Ok(())
    }

    /// Pauses simulated time, retaining the requested speed for resuming.
    pub fn pause(&mut self) -> Result<(), Error> {
        if self.paused_multiplier.is_none() {
            self.paused_multiplier = Some(*self.time_multiplier_tx.borrow());
            self.set_time_multiplier(0.0)?;
        }
        Ok(())
    }

    /// Resumes at the speed requested before pausing.
    pub fn resume(&mut self) -> Result<(), Error> {
        if let Some(multiplier) = self.paused_multiplier.take() {
            self.set_time_multiplier(multiplier)?;
        }
        Ok(())
    }

    pub fn client(&self) -> PhysicsClient {
        PhysicsClient::new(
            self.command_rx.clone(),
            self.snapshot_rx.clone(),
            self.collision_events_tx.clone(),
            self.joint_break_events_tx.clone(),
            self.batch_results_tx.clone(),
            Arc::clone(&self.batch_id_sequence),
            Arc::clone(&self.buffer_pool),
        )
    }
}

impl Drop for Simulation {
    fn drop(&mut self) {
        self.request_stop();
    }
}

fn stopping(stop: &watch::Receiver<bool>) -> bool {
    *stop.borrow() || stop.has_changed().is_err()
}

async fn run_simulation(
    simulation: &mut StepRunner,
    mut commands: CommandQueue,
    controls: RuntimeControl,
    metrics: &watch::Sender<SimulationMetrics>,
    snapshots: &watch::Sender<Arc<PhysicsSnapshot>>,
    events: &SimulationEvents,
    simulation_time: &mut Duration,
) -> Result<(), SimulationError> {
    let result = run_simulation_loop(
        simulation,
        &mut commands,
        controls,
        metrics,
        snapshots,
        events,
        simulation_time,
    )
    .await;
    commands.receiver.close();
    let stopped_at_step = simulation.metrics().total_steps;
    if !commands.pending_results.is_empty() {
        let cause = match &result {
            Ok(()) => Error::from(PhysicsClientError::NotRunning),
            Err(SimulationError::Physics(error)) => error.clone(),
            Err(error) => Error::from_source(ErrorKind::Runtime, error.clone()),
        };
        publish_failed_command_results(
            &mut commands,
            events,
            stopped_at_step.saturating_add(1),
            cause,
        );
    }
    if let Some(request) = commands.pending.take() {
        reject_request(request, stopped_at_step, events, &commands.buffer_pool);
    }
    while let Ok(request) = commands.receiver.try_recv() {
        reject_request(request, stopped_at_step, events, &commands.buffer_pool);
    }
    result
}

async fn run_simulation_loop(
    simulation: &mut StepRunner,
    commands: &mut CommandQueue,
    controls: RuntimeControl,
    metrics: &watch::Sender<SimulationMetrics>,
    snapshots: &watch::Sender<Arc<PhysicsSnapshot>>,
    events: &SimulationEvents,
    simulation_time: &mut Duration,
) -> Result<(), SimulationError> {
    let RuntimeControl {
        mut stop,
        mut time_multiplier,
        mut time_horizon,
    } = controls;
    let step_duration = simulation.config().step_budget();
    let adaptive_policy = matches!(
        simulation.config().time_step_policy,
        TimeStepPolicy::Adaptive(_)
    );
    let recovery_policy = simulation.config().step_recovery_policy;
    let resilient = matches!(
        simulation.config().step_recovery_policy,
        StepRecoveryPolicy::Resilient(_)
    );
    let max_catch_up_steps = simulation.config().max_catch_up_steps;
    let mut previous = Instant::now();
    let mut multiplier_started_at = previous;
    let mut multiplier_started_simulation_time = *simulation_time;
    let mut current_multiplier = *time_multiplier.borrow_and_update();
    let mut load_speed = 1.0;
    let mut time_updates_open = true;
    let mut accumulator = Duration::ZERO;
    let mut reusable_snapshot = None;
    let mut was_horizon_reached = false;
    let mut retry: Option<(Duration, usize, Error)> = None;
    let mut retry_ceiling: Option<Duration> = None;
    let mut worker_retry_deadline: Option<Instant> = None;
    let mut blocked: Option<RecoveryBlock> = None;
    let minimum_interval = match simulation.config().time_step_policy {
        TimeStepPolicy::Fixed => step_duration,
        TimeStepPolicy::Adaptive(config) => match simulation.config().step_recovery_policy {
            StepRecoveryPolicy::FailFast => config.minimum_step,
            StepRecoveryPolicy::Resilient(recovery) => recovery.minimum_step,
        },
    };

    loop {
        if stopping(&stop) {
            break;
        }
        if let Some(deadline) = worker_retry_deadline
            && current_multiplier != 0.0
            && !time_horizon
                .borrow()
                .is_some_and(|horizon| horizon.saturating_sub(*simulation_time) < minimum_interval)
        {
            tokio::select! {
                biased;
                changed = stop.changed() => { if changed.is_err() || *stop.borrow() { break; } }
                changed = time_multiplier.changed(), if time_updates_open => {
                    if changed.is_ok() { current_multiplier = *time_multiplier.borrow_and_update(); }
                    else { time_updates_open = false; }
                }
                changed = time_horizon.changed() => { if changed.is_err() { break; } time_horizon.borrow_and_update(); }
                _ = tokio::time::sleep_until(deadline) => { worker_retry_deadline = None; }
            }
            previous = Instant::now();
            continue;
        }
        if let Some(reason) = blocked.as_ref() {
            if time_updates_open && time_multiplier.has_changed().unwrap_or(false) {
                current_multiplier = *time_multiplier.borrow_and_update();
            }
            if time_horizon.has_changed().unwrap_or(false) {
                time_horizon.borrow_and_update();
            }
            metrics.send_modify(|value| {
                value.state = SimulationState::Running;
                value.recovery_status = RecoveryStatus::Blocked(reason.clone());
            });
            if has_queued_request(commands) {
                let revision = next_publication_revision(snapshots)?;
                let mutated = apply_queued_commands(simulation, commands, true)?;
                let step = simulation.metrics().total_steps;
                for result in &mut commands.pending_results {
                    if let DeferredCommandResult::Batch(batch) = result {
                        batch.step = step;
                    }
                }
                let world = simulation.world().map_err(SimulationError::from)?;
                let mut snapshot = PhysicsSnapshot::from_world(world, step, *simulation_time);
                snapshot.set_isolated_bodies(simulation.isolated_bodies());
                snapshot.set_revision(revision);
                snapshots.send_replace(Arc::new(snapshot));
                publish_command_results(commands, events);
                if mutated {
                    blocked = None;
                    retry = None;
                    retry_ceiling = None;
                    metrics.send_modify(|value| value.recovery_status = RecoveryStatus::Healthy);
                }
                previous = Instant::now();
                tokio::task::yield_now().await;
                continue;
            }
            tokio::select! {
                biased;
                changed = stop.changed() => { if changed.is_err() || *stop.borrow() { break; } }
                changed = time_multiplier.changed(), if time_updates_open => {
                    if changed.is_ok() { current_multiplier = *time_multiplier.borrow_and_update(); }
                    else { time_updates_open = false; }
                }
                changed = time_horizon.changed() => { if changed.is_err() { break; } time_horizon.borrow_and_update(); }
                request = commands.receiver.recv(), if !commands.receiver.is_closed() => { commands.pending = request; }
            }
            previous = Instant::now();
            continue;
        }
        let available = time_horizon
            .borrow()
            .map(|horizon| horizon.saturating_sub(*simulation_time));
        let horizon_reached = available.is_some_and(|remaining| remaining < minimum_interval);
        if let Some(remaining) = available {
            if resilient && accumulator > remaining {
                record_discarded_demand(metrics, accumulator - remaining, false);
            }
            accumulator = accumulator.min(remaining);
        }
        let effective_multiplier = if horizon_reached {
            0.0
        } else {
            current_multiplier
        };
        if horizon_reached {
            if resilient && !accumulator.is_zero() {
                record_discarded_demand(metrics, accumulator, false);
            }
            accumulator = Duration::ZERO;
            previous = Instant::now();
            if !was_horizon_reached {
                simulation.set_runtime_status(SimulationState::Running, Duration::ZERO);
                publish_runtime_metrics(
                    simulation,
                    metrics,
                    current_multiplier,
                    0.0,
                    false,
                    load_speed,
                );
            }
        }
        was_horizon_reached = horizon_reached;
        if effective_multiplier == 0.0 && commands.pending.is_some() {
            let revision = next_publication_revision(snapshots)?;
            if let Some((_, _, cause)) = retry.take() {
                publish_failed_command_results(
                    commands,
                    events,
                    simulation.metrics().total_steps.saturating_add(1),
                    cause,
                );
                metrics.send_modify(|value| value.recovery_status = RecoveryStatus::Healthy);
            }
            apply_queued_commands(simulation, commands, false)?;
            let step = simulation.metrics().total_steps;
            for result in &mut commands.pending_results {
                if let DeferredCommandResult::Batch(batch) = result {
                    batch.step = step;
                }
            }
            let world = simulation.world().map_err(SimulationError::from)?;
            let mut snapshot = PhysicsSnapshot::from_world(world, step, *simulation_time);
            snapshot.set_isolated_bodies(simulation.isolated_bodies());
            snapshot.set_revision(revision);
            snapshots.send_replace(Arc::new(snapshot));
            publish_command_results(commands, events);
            tokio::task::yield_now().await;
            continue;
        }
        let (mut ready_step, mut step_limited) = choose_runtime_step(
            simulation,
            accumulator,
            effective_multiplier,
            step_duration,
            available,
        )?;
        if retry.is_none()
            && current_multiplier != 0.0
            && step_limited
            && has_queued_request(commands)
        {
            apply_queued_commands(simulation, commands, false)?;
            (ready_step, step_limited) = choose_runtime_step(
                simulation,
                accumulator,
                current_multiplier,
                step_duration,
                available,
            )?;
        }
        let has_ready_step = effective_multiplier != 0.0
            && (ready_step.is_some()
                || (adaptive_policy && step_limited && commands.pending.is_some()));
        let remaining = if adaptive_policy {
            step_duration
        } else {
            step_duration.saturating_sub(accumulator)
        };
        let scheduler_multiplier = if adaptive_policy {
            if effective_multiplier > 0.0 { 1.0 } else { 0.0 }
        } else {
            effective_multiplier * load_speed
        };
        let step_deadline_reached = tokio::select! {
            biased;
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    break;
                }
                false
            }
            changed = time_multiplier.changed(), if time_updates_open => {
                let now = Instant::now();
                admit_elapsed(
                    &mut accumulator,
                    now.duration_since(previous),
                    effective_multiplier,
                    load_speed,
                    recovery_policy,
                    available,
                    metrics,
                )?;
                previous = now;
                match changed {
                    Ok(()) => {
                        current_multiplier = *time_multiplier.borrow_and_update();
                        multiplier_started_at = now;
                        multiplier_started_simulation_time = *simulation_time;
                    }
                    Err(_) => time_updates_open = false,
                }
                false
            }
            changed = time_horizon.changed() => {
                if changed.is_err() {
                    break;
                }
                time_horizon.borrow_and_update();
                previous = Instant::now();
                continue;
            }
            request = commands.receiver.recv(),
                if (effective_multiplier == 0.0 || (adaptive_policy && step_limited)) && commands.pending.is_none() && !commands.receiver.is_closed() =>
            {
                let now = Instant::now();
                admit_elapsed(
                    &mut accumulator,
                    now.duration_since(previous),
                    effective_multiplier,
                    load_speed,
                    recovery_policy,
                    available,
                    metrics,
                )?;
                previous = now;
                commands.pending = request;
                false
            }
            deadline_reached = wait_for_scheduler_turn(
                has_ready_step,
                remaining,
                scheduler_multiplier,
            ) => deadline_reached,
        };
        if stopping(&stop) {
            break;
        }
        if current_multiplier == 0.0 || horizon_reached {
            continue;
        }

        let now = Instant::now();
        admit_elapsed(
            &mut accumulator,
            now.duration_since(previous),
            current_multiplier,
            load_speed,
            recovery_policy,
            available,
            metrics,
        )?;
        if step_deadline_reached && !adaptive_policy {
            accumulator = accumulator.max(step_duration);
        }
        previous = now;

        for _ in 0..max_catch_up_steps {
            if stopping(&stop) {
                break;
            }
            if (time_updates_open && time_multiplier.has_changed().unwrap_or(true))
                || time_horizon.has_changed().unwrap_or(true)
            {
                break;
            }
            if let Some(horizon) = *time_horizon.borrow() {
                let remaining = horizon.saturating_sub(*simulation_time);
                if resilient && accumulator > remaining {
                    record_discarded_demand(metrics, accumulator - remaining, false);
                }
                accumulator = accumulator.min(remaining);
            }
            if resilient && retry.is_none() {
                apply_queued_commands(simulation, commands, false)?;
            }
            let (physics_step, limited) = choose_runtime_step(
                simulation,
                accumulator,
                current_multiplier,
                step_duration,
                time_horizon
                    .borrow()
                    .map(|horizon| horizon.saturating_sub(*simulation_time)),
            )?;
            let Some(mut physics_step) = physics_step else {
                if limited {
                    if resilient {
                        publish_failed_command_results(
                            commands,
                            events,
                            simulation.metrics().total_steps.saturating_add(1),
                            Error::new(
                                ErrorKind::Runtime,
                                "physical step bound is below the recovery floor",
                            ),
                        );
                        blocked = Some(RecoveryBlock::PhysicalStepLimit);
                        break;
                    }
                    if retry.is_none() && has_queued_request(commands) {
                        apply_queued_commands(simulation, commands, false)?;
                    }
                    let (_, still_limited) = choose_runtime_step(
                        simulation,
                        accumulator,
                        current_multiplier,
                        step_duration,
                        time_horizon
                            .borrow()
                            .map(|horizon| horizon.saturating_sub(*simulation_time)),
                    )?;
                    if still_limited {
                        let completed_at = Instant::now();
                        let actual_multiplier = measured_time_multiplier(
                            *simulation_time,
                            multiplier_started_simulation_time,
                            completed_at.duration_since(multiplier_started_at),
                        );
                        simulation.set_runtime_status(
                            SimulationState::Running,
                            simulation_debt(accumulator, step_duration),
                        );
                        publish_runtime_metrics(
                            simulation,
                            metrics,
                            *time_multiplier.borrow(),
                            actual_multiplier,
                            true,
                            load_speed,
                        );
                    }
                }
                break;
            };
            let safe_step = physics_step;
            if let Some((ceiling, _, _)) = &retry {
                physics_step = physics_step.min(*ceiling);
            } else if let Some(ceiling) = retry_ceiling {
                physics_step = physics_step.min(ceiling);
            }
            if time_horizon
                .borrow()
                .is_some_and(|horizon| physics_step > horizon.saturating_sub(*simulation_time))
            {
                break;
            }
            let next_simulation_time = simulation_time
                .checked_add(physics_step)
                .ok_or(SimulationError::SimulationTimeOverflow)?;
            let attempted_step = simulation.metrics().total_steps.saturating_add(1);
            let revision = next_publication_revision(snapshots)?;
            if !resilient {
                apply_queued_commands(simulation, commands, false)?;
            }
            metrics.send_modify(|value| {
                value.total_attempts = value.total_attempts.saturating_add(1);
                if retry.is_some() {
                    value.total_retries = value.total_retries.saturating_add(1);
                }
                value.last_safe_step = safe_step;
                value.last_attempted_step = physics_step;
            });
            let step_result = if adaptive_policy {
                simulation.step_with_dt(physics_step.as_secs_f64()).await
            } else {
                simulation.step().await
            };
            if let Err(error) = step_result {
                let failure = step_error_for_result(&error);
                metrics.send_modify(|value| {
                    value.total_rejections = value.total_rejections.saturating_add(1);
                    value.consecutive_rejections = value.consecutive_rejections.saturating_add(1);
                    value.last_failure = Some(failure.clone());
                });
                if let (
                    StepRecoveryPolicy::Resilient(config),
                    StepRunnerError::Physics(cause, intact_worker),
                ) = (simulation.config().step_recovery_policy, &error)
                {
                    let retries = retry.as_ref().map_or(0, |(_, count, _)| *count);
                    let class = classify(cause, simulation.config().error_policy, *intact_worker);
                    let mut decision = decide(
                        class,
                        physics_step,
                        physics_step,
                        config.minimum_step,
                        retries,
                        config.max_retries,
                    );
                    if decision == RetryDecision::Blocked
                        && config.isolate_independent_islands
                        && retries < config.max_retries
                        && simulation.engine_mut()?.isolate(cause)
                    {
                        decision = RetryDecision::Retry(physics_step);
                    }
                    match decision {
                        RetryDecision::Retry(next) => {
                            retry = Some((next, retries + 1, cause.clone()));
                            metrics.send_modify(|value| {
                                value.recovery_status = RecoveryStatus::Retrying {
                                    cause: cause.clone(),
                                    next_step: next,
                                    retry_count: retries + 1,
                                }
                            });
                            continue;
                        }
                        RetryDecision::RetryWorker => {
                            if let Some(deadline) =
                                Instant::now().checked_add(config.worker_retry_backoff)
                            {
                                if let Err(failure) = simulation.rebuild_executor() {
                                    metrics.send_modify(|value| {
                                        value.recovery_status =
                                            RecoveryStatus::Fatal(step_error_for_result(&failure));
                                    });
                                    return Err(failure.into());
                                }
                                metrics.send_modify(|value| {
                                    value.worker_restarts = value.worker_restarts.saturating_add(1);
                                });
                                retry = Some((physics_step, retries + 1, cause.clone()));
                                metrics.send_modify(|value| {
                                    value.recovery_status = RecoveryStatus::Retrying {
                                        cause: cause.clone(),
                                        next_step: physics_step,
                                        retry_count: retries + 1,
                                    }
                                });
                                worker_retry_deadline = Some(deadline);
                                break;
                            }
                            publish_failed_command_results(
                                commands,
                                events,
                                attempted_step,
                                cause.clone(),
                            );
                            retry = None;
                            blocked = Some(RecoveryBlock::RejectedStep(cause.clone()));
                            break;
                        }
                        RetryDecision::Blocked => {
                            publish_failed_command_results(
                                commands,
                                events,
                                attempted_step,
                                cause.clone(),
                            );
                            retry = None;
                            blocked = Some(RecoveryBlock::RejectedStep(cause.clone()));
                            break;
                        }
                        RetryDecision::Fatal => {}
                    }
                }
                publish_failed_command_results(commands, events, attempted_step, failure.clone());
                if resilient
                    || classify(&failure, simulation.config().error_policy, false)
                        == FailureClass::Fatal
                {
                    metrics.send_modify(|value| {
                        value.recovery_status = RecoveryStatus::Fatal(failure)
                    });
                }
                return Err(error.into());
            }
            if retry.take().is_some() {
                retry_ceiling = Some(physics_step.saturating_mul(2));
            } else if let Some(ceiling) = retry_ceiling {
                retry_ceiling = Some(ceiling.saturating_mul(2));
            }
            *simulation_time = next_simulation_time;

            let (mut snapshot, _) = PhysicsSnapshot::take_reusable(&mut reusable_snapshot);
            let world = match simulation.world() {
                Ok(world) => world,
                Err(error) => {
                    publish_failed_command_results(
                        commands,
                        events,
                        attempted_step,
                        step_error_for_result(&error),
                    );
                    return Err(error.into());
                }
            };
            snapshot.rebuild(world, simulation.metrics().total_steps, *simulation_time);
            snapshot.set_isolated_bodies(simulation.isolated_bodies());
            snapshot.set_revision(revision);
            let previous_snapshot = snapshots.send_replace(Arc::new(snapshot));
            PhysicsSnapshot::recycle(previous_snapshot, &mut reusable_snapshot);
            metrics.send_modify(|value| {
                value.committed_simulation_time = *simulation_time;
                value.consecutive_rejections = 0;
                value.recovery_status = RecoveryStatus::Healthy;
            });
            publish_command_results(commands, events);
            if events.collisions.receiver_count() > 0 {
                let batch = CollisionEventBatch::new(
                    simulation.metrics().total_steps,
                    simulation
                        .world()
                        .map_err(SimulationError::from)?
                        .collision_events()
                        .to_vec(),
                );
                let _ = events.collisions.send(batch);
            }
            if events.joint_breaks.receiver_count() > 0 {
                let joint_events = simulation
                    .world()
                    .map_err(SimulationError::from)?
                    .joint_events();
                if !joint_events.is_empty() {
                    let batch = JointBreakEventBatch::new(
                        simulation.metrics().total_steps,
                        joint_events.to_vec(),
                    );
                    let _ = events.joint_breaks.send(batch);
                }
            }

            accumulator = accumulator.saturating_sub(physics_step);
            let completed_at = Instant::now();
            let actual_multiplier = measured_time_multiplier(
                *simulation_time,
                multiplier_started_simulation_time,
                completed_at.duration_since(multiplier_started_at),
            );
            admit_elapsed(
                &mut accumulator,
                completed_at.duration_since(previous),
                current_multiplier,
                load_speed,
                recovery_policy,
                time_horizon
                    .borrow()
                    .map(|horizon| horizon.saturating_sub(*simulation_time)),
                metrics,
            )?;
            previous = completed_at;
            let measured = simulation
                .metrics()
                .average_step_duration
                .saturating_add(simulation.metrics().task_wait_duration);
            load_speed = load_speed_for_policy(
                step_duration,
                measured,
                if adaptive_policy {
                    1.0
                } else {
                    current_multiplier
                },
                resilient,
            );
            let debt = simulation_debt(accumulator, step_duration);
            simulation.set_runtime_status(SimulationState::Running, debt);
            publish_runtime_metrics(
                simulation,
                metrics,
                *time_multiplier.borrow(),
                actual_multiplier,
                false,
                load_speed,
            );
        }

        if stopping(&stop) {
            break;
        }
    }

    if let Some((_, _, cause)) = retry.take() {
        publish_failed_command_results(
            commands,
            events,
            simulation.metrics().total_steps.saturating_add(1),
            cause,
        );
        metrics.send_modify(|value| value.recovery_status = RecoveryStatus::Healthy);
    }
    Ok(())
}

fn load_speed_for_step(budget: Duration, average: Duration, multiplier: f64) -> f64 {
    if average.is_zero() {
        1.0
    } else {
        (budget.as_secs_f64() / average.as_secs_f64() / multiplier).clamp(MIN_LOAD_SPEED, 1.0)
    }
}

fn load_speed_for_policy(
    budget: Duration,
    average: Duration,
    multiplier: f64,
    resilient: bool,
) -> f64 {
    if !resilient {
        return load_speed_for_step(budget, average, multiplier);
    }
    if average.is_zero() {
        1.0
    } else {
        (budget.as_secs_f64() / average.as_secs_f64() / multiplier).clamp(0.0, 1.0)
    }
}

fn next_publication_revision(
    snapshots: &watch::Sender<Arc<PhysicsSnapshot>>,
) -> Result<u64, SimulationError> {
    snapshots
        .borrow()
        .revision()
        .checked_add(1)
        .ok_or(SimulationError::PublicationRevisionOverflow)
}

fn choose_runtime_step(
    simulation: &StepRunner,
    accumulated: Duration,
    multiplier: f64,
    fixed_step: Duration,
    horizon_remaining: Option<Duration>,
) -> Result<(Option<Duration>, bool), SimulationError> {
    match simulation.config().time_step_policy {
        TimeStepPolicy::Fixed => Ok(((accumulated >= fixed_step).then_some(fixed_step), false)),
        TimeStepPolicy::Adaptive(_) => {
            let target = match Duration::try_from_secs_f64(
                simulation.config().fixed_step_seconds() * multiplier,
            ) {
                Ok(target) => target,
                Err(_)
                    if matches!(
                        simulation.config().step_recovery_policy,
                        StepRecoveryPolicy::Resilient(_)
                    ) =>
                {
                    Duration::MAX
                }
                Err(_) => return Err(SimulationError::SimulationTimeOverflow),
            };
            let world = simulation.world().map_err(SimulationError::from)?;
            Ok(
                match choose_scheduled_step(
                    world,
                    simulation.config(),
                    target,
                    accumulated,
                    fixed_step,
                    horizon_remaining,
                ) {
                    StepChoice::Wait => (None, false),
                    StepChoice::Limited => (None, true),
                    StepChoice::Step(step) => (Some(step), false),
                },
            )
        }
    }
}

fn has_queued_request(commands: &mut CommandQueue) -> bool {
    if commands.pending.is_some() {
        return true;
    }
    match commands.receiver.try_recv() {
        Ok(request) => {
            commands.pending = Some(request);
            true
        }
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => false,
    }
}

fn simulation_debt(accumulated: Duration, fixed_step: Duration) -> Duration {
    accumulated.saturating_sub(fixed_step)
}

enum MutationBefore {
    Body(
        kapitsa_core::world::BodyId,
        Option<kapitsa_core::rigid_body::BodyMotion>,
    ),
    Joint(
        kapitsa_core::world::JointId,
        Box<Option<kapitsa_core::joint::Joint>>,
    ),
    ForceSource(
        kapitsa_core::world::ForceSourceId,
        Option<kapitsa_core::world::ForceSource>,
    ),
    Gravity(Option<kapitsa_core::gravity::CentralGravity>),
    Atmosphere(kapitsa_core::aerodynamics::Atmosphere),
    CollisionConfig(kapitsa_core::collision::CollisionConfig),
    Material(
        kapitsa_core::material::MaterialId,
        Option<kapitsa_core::material::PhysicsMaterial>,
    ),
    GravityField(
        kapitsa_core::world::GravityId,
        Option<kapitsa_core::gravity::Gravity>,
    ),
    ColliderFilter(
        kapitsa_core::world::ColliderId,
        Option<kapitsa_core::collider::CollisionFilter>,
    ),
    ColliderMode(
        kapitsa_core::world::ColliderId,
        Option<kapitsa_core::collider::CollisionMode>,
    ),
    ColliderMaterial(
        kapitsa_core::world::ColliderId,
        Option<Option<kapitsa_core::material::MaterialId>>,
    ),
    ColliderTransform(
        kapitsa_core::world::ColliderId,
        Option<kapitsa_core::transform::Transform>,
    ),
    Shapes(
        Vec<(
            kapitsa_core::world::BodyId,
            kapitsa_core::world::BodyShapeStatus,
        )>,
    ),
    Wing(
        kapitsa_core::world::PartWingId,
        Option<Box<kapitsa_core::aerodynamics::wing::WingSurface>>,
    ),
    Hull(
        kapitsa_core::world::PartId,
        Option<Vec<kapitsa_core::aerodynamics::hull::HullSection>>,
    ),
    Unknown,
}

impl MutationBefore {
    fn changed(&self, world: &PhysicsWorld) -> bool {
        match self {
            Self::Body(id, before) => world.body(*id).map(|body| body.motion()) != *before,
            Self::Joint(id, before) => world.joint(*id).copied() != **before,
            Self::ForceSource(id, before) => world.force_source(*id).copied() != *before,
            Self::Gravity(before) => world.central_gravity() != *before,
            Self::Atmosphere(before) => world.atmosphere() != *before,
            Self::CollisionConfig(before) => world.collision_config() != *before,
            Self::Material(id, before) => world.material(*id).copied() != *before,
            Self::GravityField(id, before) => world.gravity(*id) != *before,
            Self::ColliderFilter(id, before) => {
                world.collider(*id).map(|value| value.filter()) != *before
            }
            Self::ColliderMode(id, before) => {
                world.collider(*id).map(|value| value.mode()) != *before
            }
            Self::ColliderMaterial(id, before) => {
                world.collider(*id).map(|value| value.material()) != *before
            }
            Self::ColliderTransform(id, before) => {
                world.collider(*id).map(|value| value.local_transform()) != *before
            }
            Self::Shapes(before) => {
                before
                    .iter()
                    .any(|(id, status)| world.body_shape_status(*id) != *status)
                    || world.body_count() != before.len()
            }
            Self::Wing(id, before) => world.part_wing(*id) != before.as_deref(),
            Self::Hull(id, before) => world.part_aerodynamic_hull(*id) != before.as_deref(),
            Self::Unknown => true,
        }
    }
}

fn mutation_before(world: &PhysicsWorld, command: &PhysicsCommand) -> MutationBefore {
    match command {
        PhysicsCommand::SetTransform { id, .. }
        | PhysicsCommand::SetLinearVelocity { id, .. }
        | PhysicsCommand::SetAngularVelocity { id, .. }
        | PhysicsCommand::SetMass { id, .. }
        | PhysicsCommand::SetCcdMode { id, .. }
        | PhysicsCommand::Sleep { id }
        | PhysicsCommand::WakeUp { id }
        | PhysicsCommand::ApplyForce { id, .. }
        | PhysicsCommand::ApplyForceAtPoint { id, .. }
        | PhysicsCommand::ApplyTorque { id, .. }
        | PhysicsCommand::ApplyImpulse { id, .. }
        | PhysicsCommand::ApplyImpulseAtPoint { id, .. }
        | PhysicsCommand::ClearForces { id } => {
            MutationBefore::Body(*id, world.body(*id).map(|body| body.motion()))
        }
        PhysicsCommand::UpdateJoint { id, .. }
        | PhysicsCommand::SetJointEnabled { id, .. }
        | PhysicsCommand::RemoveJoint { id } => {
            MutationBefore::Joint(*id, Box::new(world.joint(*id).copied()))
        }
        PhysicsCommand::SetForceSource { id, .. }
        | PhysicsCommand::SetForceSourceEnabled { id, .. } => {
            MutationBefore::ForceSource(*id, world.force_source(*id).copied())
        }
        PhysicsCommand::SetCentralGravity { .. } => {
            MutationBefore::Gravity(world.central_gravity())
        }
        PhysicsCommand::SetAtmosphere { .. } => MutationBefore::Atmosphere(world.atmosphere()),
        PhysicsCommand::SetCollisionConfig { .. } => {
            MutationBefore::CollisionConfig(world.collision_config())
        }
        PhysicsCommand::UpdateMaterial { id, .. } => {
            MutationBefore::Material(*id, world.material(*id).copied())
        }
        PhysicsCommand::UpdateGravity { id, .. } => {
            MutationBefore::GravityField(*id, world.gravity(*id))
        }
        PhysicsCommand::SetColliderFilter { id, .. } => {
            MutationBefore::ColliderFilter(*id, world.collider(*id).map(|value| value.filter()))
        }
        PhysicsCommand::SetColliderMode { id, .. } => {
            MutationBefore::ColliderMode(*id, world.collider(*id).map(|value| value.mode()))
        }
        PhysicsCommand::SetColliderMaterial { id, .. } => {
            MutationBefore::ColliderMaterial(*id, world.collider(*id).map(|value| value.material()))
        }
        PhysicsCommand::SetPartColliderTransform { collider, .. } => {
            MutationBefore::ColliderTransform(
                *collider,
                world
                    .collider(*collider)
                    .map(|value| value.local_transform()),
            )
        }
        PhysicsCommand::PollBodyShape { .. } | PhysicsCommand::CancelBodyShape { .. } => {
            MutationBefore::Shapes(
                world
                    .bodies()
                    .map(|(id, _)| (id, world.body_shape_status(id)))
                    .collect(),
            )
        }
        PhysicsCommand::SetPartWingDeflection { wing, .. } => {
            MutationBefore::Wing(*wing, world.part_wing(*wing).cloned().map(Box::new))
        }
        PhysicsCommand::SetPartAerodynamicHull { part, .. } => {
            MutationBefore::Hull(*part, world.part_aerodynamic_hull(*part).map(<[_]>::to_vec))
        }
        _ => MutationBefore::Unknown,
    }
}

fn apply_queued_commands(
    simulation: &mut StepRunner,
    commands: &mut CommandQueue,
    detect_noop: bool,
) -> Result<bool, SimulationError> {
    let step = simulation.metrics().total_steps.saturating_add(1);
    let world = simulation.world_mut().map_err(SimulationError::from)?;
    let mut processed_commands = 0;
    let mut mutated = false;
    while processed_commands < MAX_COMMANDS_PER_STEP
        && commands.pending_results.len() < MAX_COMMANDS_PER_STEP
    {
        let request = match commands.pending.take() {
            Some(request) => request,
            None => match commands.receiver.try_recv() {
                Ok(request) => request,
                Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
                    break;
                }
            },
        };
        let command_count = request.command_count();
        if command_count > MAX_COMMANDS_PER_STEP - processed_commands {
            commands.pending = Some(request);
            break;
        }
        match request {
            CommandRequest::Chunk { command, reply } => {
                let outcome = apply_chunk(world, command);
                mutated |= outcome.applied();
                commands
                    .pending_results
                    .push(DeferredCommandResult::Chunk { reply, outcome });
            }
            CommandRequest::Single { command, reply } => {
                let is_read_only_query = matches!(
                    &command,
                    PhysicsCommand::Raycast { .. }
                        | PhysicsCommand::Sweep { .. }
                        | PhysicsCommand::Overlaps { .. }
                        | PhysicsCommand::GetMaterial { .. }
                        | PhysicsCommand::GetPartWingId { .. }
                        | PhysicsCommand::GetCluster { .. }
                        | PhysicsCommand::GetClusterPart { .. }
                        | PhysicsCommand::GetWeld { .. }
                );
                let before =
                    (detect_noop && !is_read_only_query).then(|| mutation_before(world, &command));
                let result = apply_command(world, command);
                mutated |= !is_read_only_query
                    && result.is_ok()
                    && before.as_ref().is_none_or(|before| before.changed(world));
                commands
                    .pending_results
                    .push(DeferredCommandResult::Single {
                        reply,
                        result,
                        is_read_only_query,
                    });
            }
            CommandRequest::Batch { id, buffer } => {
                let originals = if detect_noop {
                    buffer
                        .commands()
                        .iter()
                        .map(|command| mutation_before(world, command))
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                let changes_world = !detect_noop && !buffer.is_empty();
                let result =
                    apply_command_batch(world, buffer.commands(), &mut commands.batch_scratch);
                mutated |= result.is_ok()
                    && (changes_world || originals.iter().any(|before| before.changed(world)));
                commands.buffer_pool.recycle(buffer);
                commands
                    .pending_results
                    .push(DeferredCommandResult::Batch(PhysicsBatchResult {
                        batch_id: id,
                        step,
                        result,
                    }));
            }
        }
        processed_commands += command_count;
    }
    if mutated {
        // Commands may have repaired the failure or joined two components.
        // Re-evaluate the entire world before admitting any new isolated step.
        simulation.engine_mut()?.clear_isolation();
    }
    Ok(mutated)
}

fn publish_command_results(commands: &mut CommandQueue, events: &SimulationEvents) {
    for pending in commands.pending_results.drain(..) {
        match pending {
            DeferredCommandResult::Chunk { reply, outcome } => {
                let _ = reply.send(ChunkReply::Completed {
                    outcome,
                    step_failure: None,
                });
            }
            DeferredCommandResult::Single { reply, result, .. } => {
                let _ = reply.send(result);
            }
            DeferredCommandResult::Batch(result) => {
                let _ = events.batch_results.send(result);
            }
        }
    }
}

fn publish_failed_command_results(
    commands: &mut CommandQueue,
    events: &SimulationEvents,
    attempted_step: u64,
    cause: kapitsa_core::Error,
) {
    for pending in commands.pending_results.drain(..) {
        match pending {
            DeferredCommandResult::Chunk { reply, outcome } => {
                let step_failure = outcome.applied().then(|| (attempted_step, cause.clone()));
                let _ = reply.send(ChunkReply::Completed {
                    outcome,
                    step_failure,
                });
            }
            DeferredCommandResult::Single {
                reply,
                mut result,
                is_read_only_query,
            } => {
                if result.is_ok() && !is_read_only_query {
                    result = Err(PhysicsClientError::StepFailedAfterApply {
                        step: attempted_step,
                        cause: cause.clone(),
                    });
                }
                let _ = reply.send(result);
            }
            DeferredCommandResult::Batch(mut result) => {
                result.step = attempted_step;
                if result.result.is_ok() {
                    result.result = Err(Error::from(PhysicsClientError::StepFailedAfterApply {
                        step: attempted_step,
                        cause: cause.clone(),
                    }));
                }
                let _ = events.batch_results.send(result);
            }
        }
    }
}

fn step_error_for_result(error: &StepRunnerError) -> kapitsa_core::Error {
    match error {
        StepRunnerError::Physics(error, _) => error.clone(),
        StepRunnerError::InvalidConfig(error) => kapitsa_core::Error::from(*error),
        StepRunnerError::InvalidWorkerConfig(error) => kapitsa_core::Error::from(*error),
        StepRunnerError::RayonPool(error) => {
            kapitsa_core::Error::from_source(ErrorKind::Runtime, *error)
        }
        StepRunnerError::WorldUnavailable => kapitsa_core::Error::new(
            ErrorKind::Runtime,
            "the physics world is unavailable while a step is in flight",
        ),
        StepRunnerError::WorldLost => {
            kapitsa_core::Error::new(ErrorKind::Runtime, "the in-flight physics world was lost")
        }
    }
}

fn reject_request(
    request: CommandRequest,
    step: u64,
    events: &SimulationEvents,
    buffer_pool: &CommandBufferPool,
) {
    match request {
        CommandRequest::Chunk { command, reply } => {
            let _ = reply.send(ChunkReply::NotSubmitted {
                command,
                cause: PhysicsClientError::NotRunning.into(),
            });
        }
        CommandRequest::Single { reply, .. } => {
            let _ = reply.send(Err(PhysicsClientError::NotRunning));
        }
        CommandRequest::Batch { id, buffer } => {
            buffer_pool.recycle(buffer);
            let _ = events.batch_results.send(PhysicsBatchResult {
                batch_id: id,
                step,
                result: Err(Error::from(PhysicsClientError::NotRunning)),
            });
        }
    }
}

fn add_elapsed(accumulator: &mut Duration, elapsed: Duration) -> Result<(), SimulationError> {
    *accumulator = accumulator
        .checked_add(elapsed)
        .ok_or(SimulationError::SimulationTimeOverflow)?;
    Ok(())
}

fn add_scaled_elapsed(
    accumulator: &mut Duration,
    elapsed: Duration,
    multiplier: f64,
) -> Result<(), SimulationError> {
    let scaled_seconds = elapsed.as_secs_f64() * multiplier;
    let scaled = Duration::try_from_secs_f64(scaled_seconds)
        .map_err(|_| SimulationError::SimulationTimeOverflow)?;
    add_elapsed(accumulator, scaled)
}

fn record_discarded_demand(
    metrics: &watch::Sender<SimulationMetrics>,
    discarded: Duration,
    saturated: bool,
) {
    if discarded.is_zero() && !saturated {
        return;
    }
    metrics.send_modify(|value| {
        let total = value.discarded_simulation_demand.checked_add(discarded);
        value.discarded_simulation_demand = total.unwrap_or(Duration::MAX);
        value.discarded_demand_saturated |= saturated || total.is_none();
    });
}

fn admit_elapsed(
    accumulator: &mut Duration,
    elapsed: Duration,
    multiplier: f64,
    load_speed: f64,
    policy: StepRecoveryPolicy,
    horizon_remaining: Option<Duration>,
    metrics: &watch::Sender<SimulationMetrics>,
) -> Result<(), SimulationError> {
    let StepRecoveryPolicy::Resilient(config) = policy else {
        return add_scaled_elapsed(accumulator, elapsed, multiplier * load_speed);
    };
    let requested = Duration::try_from_secs_f64(elapsed.as_secs_f64() * multiplier);
    let requested_saturated = requested.is_err();
    let requested = requested.unwrap_or(Duration::MAX);
    let paced =
        Duration::try_from_secs_f64(requested.as_secs_f64() * load_speed).unwrap_or(Duration::MAX);
    let cap = horizon_remaining.map_or(config.max_simulation_debt, |remaining| {
        remaining.min(config.max_simulation_debt)
    });
    let admitted = paced.min(cap.saturating_sub(*accumulator));
    *accumulator += admitted;
    record_discarded_demand(
        metrics,
        requested.saturating_sub(admitted),
        requested_saturated,
    );
    Ok(())
}

fn measured_time_multiplier(
    simulation_time: Duration,
    start_simulation_time: Duration,
    wall_elapsed: Duration,
) -> f64 {
    if wall_elapsed.is_zero() {
        0.0
    } else {
        simulation_time
            .saturating_sub(start_simulation_time)
            .as_secs_f64()
            / wall_elapsed.as_secs_f64()
    }
}

async fn wait_for_scaled_step(remaining: Duration, multiplier: f64) {
    if multiplier == 0.0 {
        std::future::pending::<()>().await;
    } else {
        tokio::time::sleep(scaled_step_delay(remaining, multiplier)).await;
    }
}

async fn wait_for_scheduler_turn(
    has_ready_step: bool,
    remaining: Duration,
    multiplier: f64,
) -> bool {
    if has_ready_step {
        tokio::task::yield_now().await;
        false
    } else {
        wait_for_scaled_step(remaining, multiplier).await;
        true
    }
}

fn scaled_step_delay(remaining: Duration, multiplier: f64) -> Duration {
    let seconds = remaining.as_secs_f64() / multiplier;
    match Duration::try_from_secs_f64(seconds) {
        Ok(delay) => delay,
        Err(_) => Duration::from_secs(86_400),
    }
}

fn publish_runtime_metrics(
    simulation: &StepRunner,
    metrics: &watch::Sender<SimulationMetrics>,
    requested_multiplier: f64,
    actual_multiplier: f64,
    adaptive_step_limited: bool,
    load_speed: f64,
) {
    let mut snapshot = simulation.metrics().clone();
    {
        let current = metrics.borrow();
        snapshot.copy_runtime_diagnostics_from(&current);
        snapshot.recovery_status = current.recovery_status.clone();
    }
    snapshot.requested_time_multiplier = requested_multiplier;
    snapshot.actual_time_multiplier = actual_multiplier;
    snapshot.adaptive_step_limited = adaptive_step_limited;
    snapshot.load_speed_factor = load_speed;
    metrics.send_replace(snapshot);
}

#[cfg(test)]
#[path = "service/chunk_tests.rs"]
mod chunk_tests;

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn cancelled_coordinator_closes_waiters_before_first_poll()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut simulation = Simulation::new_from_config(config(100))?;
        let mut client = simulation.client();
        simulation.start()?;
        let original = client.snapshot();
        simulation.task.as_ref().ok_or("task")?.abort();
        let next = tokio::time::timeout(Duration::from_secs(1), client.next_snapshot()).await?;
        assert!(next.is_err());
        assert_eq!(simulation.state(), SimulationState::Error);
        assert!(matches!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Fatal(_)
        ));
        assert!(std::sync::Arc::ptr_eq(&original, &client.snapshot()));
        assert!(simulation.stop().await.is_err());
        assert!(simulation.start().is_err());
        Ok(())
    }

    #[tokio::test]
    async fn watchdog_detaches_stalled_worker_and_rejects_late_publication()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::Arc;
        for resilient in [true, false] {
            let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build()?);
            let mut builder = Simulation::builder()
                .frequency(100)
                .time_horizon(Duration::ZERO)
                .step_timeout(Duration::from_millis(100));
            if resilient {
                builder = builder
                    .time_step_policy(TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default()))
                    .step_recovery_policy(StepRecoveryPolicy::Resilient(
                        crate::runtime::RecoveryConfig::default(),
                    ));
            }
            let mut simulation = builder
                .spawn_on_tokio_and_rayon(&tokio::runtime::Handle::current(), pool.clone())?;
            let client = simulation.client();
            let id = client.add_body(dynamic_body()).await?;
            tokio::time::sleep(Duration::from_millis(120)).await;
            assert!(!simulation.metrics().watchdog_expired);
            simulation.stop().await?;
            let (entered, entered_rx) = oneshot::channel();
            let (release, release_rx) = mpsc::channel();
            simulation
                .simulation
                .as_mut()
                .ok_or("runner")?
                .gate_next_step(entered, release_rx);
            simulation.set_time_horizon(Some(Duration::from_millis(10)));
            simulation.start()?;
            let original = client.snapshot();
            let mut results = client.subscribe_batch_results();
            let mut applied = client.commands();
            applied.apply_impulse(id, Vec3::X);
            let first = client.try_submit(applied)?;
            tokio::time::timeout(Duration::from_secs(2), entered_rx).await??;
            let mut queued = client.commands();
            queued.apply_impulse(id, Vec3::Y);
            let second = client.try_submit(queued)?;
            tokio::time::timeout(Duration::from_secs(2), async {
                while simulation.state() != SimulationState::Error {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            let metrics = simulation.metrics();
            assert!(metrics.watchdog_expired);
            assert!(matches!(metrics.recovery_status, RecoveryStatus::Fatal(_)));
            assert_eq!(metrics.total_attempts, 1);
            assert_eq!(metrics.total_steps, 0);
            let failed = results.try_result()?.ok_or("missing applied result")?;
            assert_eq!(failed.batch_id, first);
            assert_eq!(
                failed.result.err().ok_or("missing failure")?.failed_step(),
                Some(1)
            );
            let rejected = results.try_result()?.ok_or("missing queued result")?;
            assert_eq!(rejected.batch_id, second);
            assert_eq!(
                rejected
                    .result
                    .err()
                    .ok_or("missing rejection")?
                    .failed_step(),
                None
            );
            assert!(
                tokio::time::timeout(Duration::from_secs(1), simulation.stop())
                    .await?
                    .is_err()
            );
            assert!(simulation.start().is_err());
            release.send(())?;
            let (done, completed) = oneshot::channel();
            pool.spawn(move || {
                let _ = done.send(());
            });
            tokio::time::timeout(Duration::from_secs(1), completed).await??;
            assert!(Arc::ptr_eq(&original, &client.snapshot()));
            assert_eq!(simulation.metrics().total_steps, 0);
        }
        Ok(())
    }

    #[tokio::test]
    async fn watchdog_rejects_invalid_deadlines() {
        for limit in [Duration::ZERO, Duration::MAX] {
            let started = Simulation::builder()
                .max_workers(1)
                .step_timeout(limit)
                .spawn_on_tokio(&tokio::runtime::Handle::current());
            assert!(started.is_err());
        }
    }

    #[test]
    fn host_can_poll_two_services_with_one_blocking_slot() -> Result<(), Box<dyn std::error::Error>>
    {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut first = Simulation::builder()
                .max_workers(1)
                .spawn_on_tokio(runtime.handle())?;
            let mut second = Simulation::builder()
                .max_workers(1)
                .spawn_on_tokio(runtime.handle())?;
            let client = second.client();
            let mut results = client.subscribe_batch_results();
            let mut collisions = client.subscribe_collision_events();
            let mut breaks = client.subscribe_joint_break_events();
            assert!(results.try_result()?.is_none());
            assert!(collisions.try_batch()?.is_none());
            assert!(breaks.try_batch()?.is_none());
            tokio::time::timeout(Duration::from_secs(2), async {
                while first.metrics().total_steps == 0 || second.metrics().total_steps == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            first.request_stop();
            second.request_stop();
            assert!(client.snapshot().step() > 0);
            first.stop().await?;
            second.stop().await?;
            assert!(results.try_result().is_err());
            Ok(())
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn owned_and_shared_pools_preserve_world_on_gated_stop_and_restart()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::Arc;
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build()?);
        for shared in [false, true] {
            let builder = Simulation::builder()
                .frequency(100)
                .time_horizon(Duration::ZERO)
                .time_step_policy(TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default()))
                .step_recovery_policy(StepRecoveryPolicy::Resilient(
                    crate::runtime::RecoveryConfig::default(),
                ));
            let mut simulation = if shared {
                builder.spawn_on_tokio_and_rayon(
                    &tokio::runtime::Handle::current(),
                    Arc::clone(&pool),
                )?
            } else {
                builder.spawn_on_tokio(&tokio::runtime::Handle::current())?
            };
            let client = simulation.client();
            let body = client.add_body(dynamic_body()).await?;
            simulation.stop().await?;
            let (entered, entered_rx) = oneshot::channel();
            let (release, release_rx) = mpsc::channel();
            simulation
                .simulation
                .as_mut()
                .ok_or("runner")?
                .gate_next_step(entered, release_rx);
            simulation.set_time_horizon(Some(Duration::from_millis(10)));
            simulation.start()?;
            let retained = client.snapshot();
            tokio::time::timeout(Duration::from_secs(1), entered_rx).await??;
            assert_eq!(client.snapshot().revision(), retained.revision());
            let mut queued = client.commands();
            queued.set_linear_velocity(body, Vec3::X);
            let mut results = client.subscribe_batch_results();
            let id = client.try_submit(queued)?;
            assert!(results.try_result()?.is_none());
            simulation.request_stop();
            assert_eq!(client.snapshot().revision(), retained.revision());
            let mut stop = Box::pin(simulation.stop());
            assert!(matches!(poll_once(stop.as_mut()), Poll::Pending));
            drop(stop);
            release.send(())?;
            simulation.stop().await?;
            let rejected = results.next_result().await?;
            assert_eq!(rejected.batch_id, id);
            assert!(rejected.result.is_err());
            assert_eq!(client.snapshot().step(), 1);
            assert!(client.snapshot().body(body).is_some());
            simulation.set_time_horizon(Some(Duration::from_millis(20)));
            simulation.start()?;
            tokio::time::timeout(Duration::from_secs(1), async {
                while client.snapshot().step() < 2 {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            simulation.stop().await?;
            drop(simulation);
            assert_eq!(pool.install(|| 7), 7);
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn pause_and_horizon_preempt_catchup_after_inflight_step()
    -> Result<(), Box<dyn std::error::Error>> {
        for pause in [true, false] {
            let mut settings = config(100);
            settings.max_catch_up_steps = 16;
            settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
            settings.step_recovery_policy =
                StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
            let mut simulation = Simulation::new_from_config(settings)?;
            let (entered, entered_rx) = oneshot::channel();
            let (release, release_rx) = mpsc::channel();
            simulation
                .simulation
                .as_mut()
                .ok_or("runner")?
                .gate_next_step(entered, release_rx);
            simulation.start()?;
            tokio::task::yield_now().await;
            tokio::time::advance(Duration::from_millis(10)).await;
            entered_rx.await?;
            tokio::time::advance(Duration::from_secs(1)).await;
            if pause {
                simulation.pause()?;
            } else {
                simulation.set_time_horizon(Some(Duration::from_millis(10)));
            }
            release.send(())?;
            tokio::time::timeout(Duration::from_secs(1), async {
                while simulation.client().snapshot().step() == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            for _ in 0..50 {
                tokio::task::yield_now().await;
            }
            assert_eq!(simulation.client().snapshot().step(), 1);
            assert_eq!(
                simulation.client().snapshot().simulation_time(),
                Duration::from_millis(10)
            );
            simulation.stop().await?;
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn huge_finite_warp_progresses_with_bounded_admission()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_multiplier(f64::MAX)?;
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while simulation.client().snapshot().simulation_time().is_zero() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert_eq!(
            simulation.client().snapshot().simulation_time(),
            Duration::from_millis(10)
        );
        assert!(simulation.metrics().discarded_demand_saturated);
        assert!(simulation.metrics().simulation_time_debt <= Duration::from_secs(1));
        simulation.stop().await?;
        assert!(simulation.metrics().discarded_demand_saturated);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn overload_discards_demand_without_discarding_committed_physics()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let mut moving = dynamic_body();
        moving.set_linear_velocity(Vec3::X)?;
        let body = runner.world_mut()?.add_body(moving)?;
        let mut reference = kapitsa_core::world::PhysicsWorld::new();
        let mut reference_moving = dynamic_body();
        reference_moving.set_linear_velocity(Vec3::X)?;
        let reference_body = reference.add_body(reference_moving)?;
        let (entered, entered_rx) = oneshot::channel();
        let (release, release_rx) = mpsc::channel();
        runner.gate_next_step(entered, release_rx);
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await?;
        tokio::time::advance(Duration::from_secs(10)).await;
        release.send(())?;
        tokio::time::timeout(Duration::from_secs(1), async {
            while simulation.client().snapshot().step() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let snapshot = simulation.client().snapshot();
        reference.step(snapshot.simulation_time().as_secs_f64())?;
        assert_eq!(
            *snapshot.body(body).ok_or("body")?,
            *reference.body(reference_body).ok_or("reference")?.state()
        );
        assert!(simulation.metrics().discarded_simulation_demand >= Duration::from_secs(10));
        assert_eq!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Healthy
        );
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn sustained_overload_stays_bounded_and_advances_real_steps()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
            maximum_step: Duration::from_millis(10),
            ..AdaptiveTimeStepConfig::default()
        });
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let mut moving = dynamic_body();
        moving.set_linear_velocity(Vec3::X)?;
        let body = runner.world_mut()?.add_body(moving)?;
        simulation.start()?;
        tokio::task::yield_now().await;
        let client = simulation.client();
        let mut previous_step = 0;
        for _ in 0..5 {
            tokio::time::advance(Duration::from_secs(10)).await;
            tokio::time::timeout(Duration::from_secs(1), async {
                while client.snapshot().step() <= previous_step {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            previous_step = client.snapshot().step();
            assert!(simulation.metrics().simulation_time_debt <= Duration::from_secs(1));
            assert_eq!(simulation.state(), SimulationState::Running);
        }
        simulation.pause()?;
        simulation.stop().await?;
        let snapshot = client.snapshot();
        assert!(snapshot.step() >= 5);
        assert!(simulation.metrics().discarded_simulation_demand > Duration::ZERO);
        let mut reference = kapitsa_core::world::PhysicsWorld::new();
        let mut reference_body = dynamic_body();
        reference_body.set_linear_velocity(Vec3::X)?;
        let reference_id = reference.add_body(reference_body)?;
        for _ in 0..snapshot.step() {
            reference.step(0.01)?;
        }
        assert_eq!(
            *snapshot.body(body).ok_or("body")?,
            *reference.body(reference_id).ok_or("reference")?.state()
        );
        Ok(())
    }

    #[test]
    fn resilient_admission_bounds_debt_and_reports_discarded_demand()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{admit_elapsed, load_speed_for_policy};
        let (metrics, _) =
            tokio::sync::watch::channel(crate::runtime::SimulationMetrics::default());
        let policy = StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut accumulator = Duration::ZERO;
        admit_elapsed(
            &mut accumulator,
            Duration::from_secs(10),
            1.0,
            0.5,
            policy,
            None,
            &metrics,
        )?;
        assert_eq!(accumulator, Duration::from_secs(1));
        assert_eq!(
            metrics.borrow().discarded_simulation_demand,
            Duration::from_secs(9)
        );
        assert!(!metrics.borrow().discarded_demand_saturated);
        assert!(
            load_speed_for_policy(Duration::from_millis(1), Duration::from_secs(10), 1.0, true)
                < 0.3
        );
        admit_elapsed(
            &mut accumulator,
            Duration::from_secs(1),
            f64::MAX,
            1.0,
            policy,
            None,
            &metrics,
        )?;
        assert_eq!(accumulator, Duration::from_secs(1));
        assert!(metrics.borrow().discarded_demand_saturated);
        assert_eq!(metrics.borrow().discarded_simulation_demand, Duration::MAX);
        Ok(())
    }

    #[test]
    fn snapshot_revision_overflow_is_reported() {
        use super::{SimulationError, next_publication_revision};
        use std::sync::Arc;
        let mut snapshot = super::PhysicsSnapshot::from_world(
            &kapitsa_core::world::PhysicsWorld::new(),
            0,
            Duration::ZERO,
        );
        snapshot.set_revision(u64::MAX);
        let (sender, _) = tokio::sync::watch::channel(Arc::new(snapshot));
        assert!(matches!(
            next_publication_revision(&sender),
            Err(SimulationError::PublicationRevisionOverflow)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn stop_settles_applied_and_rejected_requests_before_any_attempt()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{
            CommandQueue, CommandRequest, PhysicsClientError, RuntimeControl, SimulationEvents,
            apply_queued_commands, run_simulation,
        };
        use kapitsa_core::command::PhysicsCommand;
        use std::sync::Arc;

        let mut simulation = Simulation::new_from_config(config(100))?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let body = runner.world_mut()?.add_body(dynamic_body())?;
        let (sender, receiver) = tokio::sync::mpsc::channel(2);
        let mut queue = CommandQueue::new(receiver, Arc::clone(&simulation.buffer_pool));
        let (applied_tx, applied_rx) = tokio::sync::oneshot::channel();
        sender.try_send(CommandRequest::Single {
            command: PhysicsCommand::SetLinearVelocity {
                id: body,
                velocity: Vec3::X,
            },
            reply: applied_tx,
        })?;
        let (invalid_tx, invalid_rx) = tokio::sync::oneshot::channel();
        sender.try_send(CommandRequest::Single {
            command: PhysicsCommand::SetLinearVelocity {
                id: body,
                velocity: Vec3::new(f64::NAN, 0.0, 0.0),
            },
            reply: invalid_tx,
        })?;
        apply_queued_commands(runner, &mut queue, false)?;
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        stop_tx.send_replace(true);
        let events = SimulationEvents {
            collisions: simulation.collision_events_tx.clone(),
            joint_breaks: simulation.joint_break_events_tx.clone(),
            batch_results: simulation.batch_results_tx.clone(),
        };
        run_simulation(
            runner,
            queue,
            RuntimeControl {
                stop: stop_rx,
                time_multiplier: simulation.time_multiplier_tx.subscribe(),
                time_horizon: simulation.time_horizon_tx.subscribe(),
            },
            &simulation.metrics_tx,
            &simulation.snapshot_tx,
            &events,
            &mut simulation.simulation_time,
        )
        .await?;
        assert!(matches!(
            applied_rx.await?,
            Err(PhysicsClientError::StepFailedAfterApply { step: 1, .. })
        ));
        assert!(matches!(
            invalid_rx.await?,
            Err(PhysicsClientError::Body(_))
        ));
        assert_eq!(
            runner
                .world()?
                .body(body)
                .ok_or("body")?
                .state()
                .linear_velocity(),
            Vec3::X
        );
        Ok(())
    }

    #[tokio::test]
    async fn deferred_results_are_bounded_across_command_turns()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{CommandQueue, CommandRequest, MAX_COMMANDS_PER_STEP, apply_queued_commands};
        use kapitsa_core::command::PhysicsCommand;
        use std::sync::Arc;

        let mut simulation = Simulation::new_from_config(config(100))?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let body = runner.world_mut()?.add_body(dynamic_body())?;
        let (sender, receiver) = tokio::sync::mpsc::channel(MAX_COMMANDS_PER_STEP + 1);
        let mut queue = CommandQueue::new(receiver, Arc::default());
        for _ in 0..=MAX_COMMANDS_PER_STEP {
            let (reply, _) = tokio::sync::oneshot::channel();
            sender.try_send(CommandRequest::Single {
                command: PhysicsCommand::SetLinearVelocity {
                    id: body,
                    velocity: Vec3::X,
                },
                reply,
            })?;
        }
        apply_queued_commands(runner, &mut queue, false)?;
        assert_eq!(queue.pending_results.len(), MAX_COMMANDS_PER_STEP);
        apply_queued_commands(runner, &mut queue, false)?;
        assert_eq!(queue.pending_results.len(), MAX_COMMANDS_PER_STEP);
        assert_eq!(queue.receiver.len(), 1);
        queue.pending_results.clear();
        apply_queued_commands(runner, &mut queue, false)?;
        assert_eq!(queue.pending_results.len(), 1);
        Ok(())
    }

    #[test]
    fn failed_step_reports_runner_cause_instead_of_collision_failure() {
        use super::{StepRunnerError, step_error_for_result};

        let error = step_error_for_result(&StepRunnerError::RayonPool(
            crate::runtime::RayonPoolError::BuildFailed,
        ));
        assert_eq!(error.kind(), kapitsa_core::ErrorKind::Runtime);
        assert_eq!(
            error.downcast_ref::<crate::runtime::RayonPoolError>(),
            Some(&crate::runtime::RayonPoolError::BuildFailed)
        );

        let lost = step_error_for_result(&StepRunnerError::WorldLost);
        assert_eq!(lost.kind(), kapitsa_core::ErrorKind::Runtime);
        assert!(lost.to_string().contains("world was lost"));
    }

    #[tokio::test]
    async fn invalid_recovery_policy_is_rejected_before_spawn()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::{RecoveryConfig, StepRecoveryPolicy};
        let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build()?);
        for use_pool in [false, true] {
            let builder = Simulation::builder()
                .step_recovery_policy(StepRecoveryPolicy::Resilient(RecoveryConfig::default()));
            let result = if use_pool {
                builder.spawn_on_rayon(pool.clone())
            } else {
                builder.spawn_on_tokio(&tokio::runtime::Handle::current())
            };
            assert!(result.is_err());
        }
        Ok(())
    }

    #[tokio::test]
    async fn builder_installs_atmosphere_on_both_executors()
    -> Result<(), Box<dyn std::error::Error>> {
        use kapitsa_core::aerodynamics::{Atmosphere, DensityProfile, SphericalAtmosphere};
        let atmosphere = Atmosphere::Sphere(
            SphericalAtmosphere::builder()
                .reference_radius(100.0)
                .reference_density(1.0)
                .height(20.0)
                .profile(DensityProfile::Exponential { scale_height: 10.0 })
                .build()?,
        );
        assert_eq!(
            super::SimulationBuilder::default().atmosphere,
            Atmosphere::Vacuum
        );
        for rayon in [false, true] {
            let builder = super::Simulation::builder()
                .atmosphere(atmosphere)
                .frequency(100)
                .time_horizon(Duration::ZERO)
                .mesh_sound_speed(295.0)
                .mesh_pressure_model(
                    kapitsa_core::aerodynamics::MeshPressureModel::ModifiedNewtonian,
                )
                .oriented_aerodynamic_cavities(true);
            let mut simulation = if rayon {
                builder.spawn_on_rayon(std::sync::Arc::new(
                    rayon::ThreadPoolBuilder::new().num_threads(1).build()?,
                ))?
            } else {
                builder.spawn_on_tokio(&tokio::runtime::Handle::current())?
            };
            let client = simulation.client();
            client.set_atmosphere(Atmosphere::Vacuum).await?;
            assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
            client.set_atmosphere(atmosphere).await?;
            let gravity = kapitsa_core::gravity::CentralGravity::new(Vec3::ZERO, 1000.0)?;
            client.set_central_gravity(Some(gravity)).await?;
            let horizon = Duration::from_millis(20);
            simulation.set_time_multiplier(1000.0)?;
            simulation.set_time_horizon(Some(horizon));
            tokio::time::timeout(Duration::from_secs(5), async {
                while client.snapshot().simulation_time() < horizon {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            tokio::time::sleep(Duration::from_millis(30)).await;
            assert_eq!(client.snapshot().simulation_time(), horizon);
            assert_eq!(client.snapshot().step(), 2);
            client.set_central_gravity(None).await?;
            assert_eq!(client.snapshot().simulation_time(), horizon);
            simulation.stop().await?;
            let runner = simulation
                .simulation
                .as_ref()
                .ok_or("missing stopped simulation")?;
            assert_eq!(runner.world()?.atmosphere(), atmosphere);
            assert_eq!(runner.world()?.mesh_sound_speed(), 295.0);
            assert_eq!(
                runner.world()?.mesh_pressure_model(),
                kapitsa_core::aerodynamics::MeshPressureModel::ModifiedNewtonian
            );
            assert_eq!(runner.world()?.central_gravity(), None);
        }
        Ok(())
    }

    #[tokio::test]
    async fn builder_config_preserves_atmosphere_and_rejects_invalid_settings()
    -> Result<(), Box<dyn std::error::Error>> {
        use kapitsa_core::aerodynamics::{Atmosphere, DensityProfile, SphericalAtmosphere};
        let atmosphere = Atmosphere::Sphere(
            SphericalAtmosphere::builder()
                .reference_radius(100.0)
                .reference_density(1.0)
                .height(20.0)
                .profile(DensityProfile::Exponential { scale_height: 10.0 })
                .build()?,
        );
        let config = super::SimulationConfig {
            tick_rate: 77,
            max_catch_up_steps: 1,
            ..Default::default()
        };
        let builder = super::Simulation::builder()
            .atmosphere(atmosphere)
            .config(config);
        assert_eq!(builder.atmosphere, atmosphere);
        assert_eq!(builder.config.tick_rate, 77);
        assert_eq!(builder.config.max_catch_up_steps, 1);
        let mut simulation = builder.spawn_on_tokio(&tokio::runtime::Handle::current())?;
        simulation.stop().await?;
        let runner = simulation
            .simulation
            .as_ref()
            .ok_or("missing stopped simulation")?;
        assert_eq!(runner.world()?.atmosphere(), atmosphere);
        let invalid = super::SimulationConfig {
            tick_rate: 0,
            ..Default::default()
        };
        assert!(
            super::Simulation::builder()
                .config(invalid)
                .spawn_on_tokio(&tokio::runtime::Handle::current())
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn builder_rejects_invalid_sound_speed_on_both_executors()
    -> Result<(), Box<dyn std::error::Error>> {
        let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build()?);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for rayon in [false, true] {
                let builder = super::Simulation::builder().mesh_sound_speed(invalid);
                let result = if rayon {
                    builder.spawn_on_rayon(pool.clone())
                } else {
                    builder.spawn_on_tokio(&tokio::runtime::Handle::current())
                };
                let error = result.err().expect("invalid mesh sound speed is rejected");
                assert!(error.to_string().contains("mesh flow"));
            }
        }
        Ok(())
    }

    use std::{
        future::Future,
        num::NonZeroUsize,
        pin::Pin,
        sync::mpsc,
        task::{Context, Poll, Waker},
        time::Duration,
    };

    use kapitsa_core::{
        collider::Collider,
        collision::{QueryFilter, Ray},
        gravity::CentralGravity,
        joint::{FixedJoint, Joint, JointCommon, JointFrame},
        mass::MassProperties,
        rigid_body::RigidBody,
        shape::{Shape, Sphere},
        transform::Transform,
        world::{StepError, WorldError},
    };
    use kapitsa_math::{Mat3, Vec3};
    use tokio::{sync::oneshot, time::sleep};

    use crate::runtime::{
        AdaptiveTimeStepConfig, RecoveryStatus, SimulationConfig, SimulationError, SimulationState,
        StepRecoveryPolicy, TimeStepPolicy, WorkerConfig,
    };

    use super::{
        Simulation, add_elapsed, add_scaled_elapsed, load_speed_for_step, measured_time_multiplier,
        wait_for_scaled_step, wait_for_scheduler_turn,
    };

    fn dynamic_body() -> RigidBody {
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY).expect("valid mass");
        RigidBody::new_dynamic(Transform::identity(), mass).expect("dynamic body")
    }

    #[test]
    fn blocked_mutation_comparison_tracks_body_joint_source_and_environment()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{PhysicsCommand, mutation_before};
        use kapitsa_core::world::PhysicsWorld;
        let mut world = PhysicsWorld::new();
        let fixed = world.add_body(RigidBody::new_static(Transform::identity()))?;
        let body = world.add_body(dynamic_body())?;
        let joint = world.add_joint(
            fixed,
            body,
            Joint::Fixed(FixedJoint::new(JointCommon::new(
                JointFrame::IDENTITY,
                JointFrame::IDENTITY,
            ))),
        )?;
        let source = world.add_force_source(body, Vec3::ZERO, Vec3::X)?;
        let collider = world.add_collider(
            body,
            Collider::new(Shape::Sphere(Sphere::new(0.5)?), Transform::identity()),
        )?;
        let material = world.add_material(kapitsa_core::material::PhysicsMaterial::default())?;
        let commands = [
            PhysicsCommand::ApplyForce {
                id: body,
                force: Vec3::ZERO,
            },
            PhysicsCommand::SetJointEnabled {
                id: joint,
                enabled: true,
            },
            PhysicsCommand::SetForceSource {
                id: source,
                local_point: Vec3::ZERO,
                local_force: Vec3::X,
            },
            PhysicsCommand::SetCentralGravity { gravity: None },
            PhysicsCommand::SetAtmosphere {
                atmosphere: kapitsa_core::aerodynamics::Atmosphere::Vacuum,
            },
            PhysicsCommand::SetCollisionConfig {
                config: world.collision_config(),
            },
            PhysicsCommand::UpdateMaterial {
                id: material,
                material: kapitsa_core::material::PhysicsMaterial::default(),
            },
            PhysicsCommand::SetColliderMode {
                id: collider,
                mode: world.collider(collider).ok_or("collider")?.mode(),
            },
            PhysicsCommand::SetColliderFilter {
                id: collider,
                filter: world.collider(collider).ok_or("collider")?.filter(),
            },
            PhysicsCommand::SetColliderMaterial {
                id: collider,
                material: None,
            },
        ];
        for command in commands {
            let before = mutation_before(&world, &command);
            world.apply_command(command)?;
            assert!(!before.changed(&world));
        }
        let command = PhysicsCommand::SetForceSource {
            id: source,
            local_point: Vec3::ZERO,
            local_force: Vec3::Y,
        };
        let before = mutation_before(&world, &command);
        world.apply_command(command)?;
        assert!(before.changed(&world));
        Ok(())
    }

    #[test]
    fn blocked_aerodynamic_commands_compare_final_values() -> Result<(), Box<dyn std::error::Error>>
    {
        use super::{PhysicsCommand, mutation_before};
        use kapitsa_core::{
            aerodynamics::wing::{FiniteWing, WingControl, WingSurface},
            world::PhysicsWorld,
        };
        let mut world = PhysicsWorld::new();
        let body = world.add_body(dynamic_body())?;
        let part = world.enable_cluster(body)?;
        let surface = WingSurface::new(
            FiniteWing::new(8.0, 0.8, 0.02, 0.0, 0.2)?,
            Transform::identity(),
            1.0,
        )?
        .with_control(WingControl::new(0.0, 0.2, 1.0)?);
        world.set_part_aerodynamic_wings(part, vec![surface])?;
        let wing = world.part_wing_id(part, 0).ok_or("wing")?;
        let command = PhysicsCommand::SetPartWingDeflection {
            wing,
            deflection: 0.0,
        };
        let before = mutation_before(&world, &command);
        world.apply_command(command)?;
        assert!(!before.changed(&world));
        let before = mutation_before(
            &world,
            &PhysicsCommand::SetPartWingDeflection {
                wing,
                deflection: 0.1,
            },
        );
        world.apply_command(PhysicsCommand::SetPartWingDeflection {
            wing,
            deflection: 0.1,
        })?;
        assert!(before.changed(&world));
        let hull = PhysicsCommand::SetPartAerodynamicHull {
            part,
            sections: Vec::new(),
        };
        let before = mutation_before(&world, &hull);
        world.apply_command(hull)?;
        assert!(!before.changed(&world));
        Ok(())
    }

    #[test]
    fn overload_slowdown_keeps_fixed_step_and_accumulates_below_floor() {
        let step = Duration::from_millis(10);
        assert_eq!(
            load_speed_for_step(step, Duration::from_millis(5), 1.0),
            1.0
        );
        assert_eq!(
            load_speed_for_step(step, Duration::from_millis(20), 1.0),
            0.5
        );
        assert_eq!(
            load_speed_for_step(step, Duration::from_millis(100), 1.0),
            0.3
        );
        assert_eq!(
            load_speed_for_step(step, Duration::from_millis(10), 2.0),
            0.5
        );
        let mut elapsed = Duration::ZERO;
        add_scaled_elapsed(&mut elapsed, Duration::from_millis(100), 0.3).unwrap();
        assert_eq!(elapsed - step, Duration::from_millis(20));
    }

    // Baseline probes for the future opt-in policy. They are explicitly run
    // while establishing the failures, then enabled when that policy exists.
    #[test]
    #[ignore = "resilient admission is not implemented yet"]
    fn resilient_overload_bounds_admitted_demand() -> Result<(), Box<dyn std::error::Error>> {
        let mut debt = Duration::ZERO;
        add_scaled_elapsed(&mut debt, Duration::from_secs(10), 1.0)?;
        assert!(debt <= Duration::from_secs(1), "admitted debt: {debt:?}");
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    #[ignore = "resilient retry is not implemented yet"]
    async fn resilient_service_survives_a_dt_sensitive_rejection()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut adaptive = config(100);
        adaptive.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
            minimum_step: Duration::from_millis(1),
            maximum_step: Duration::from_secs(1),
            relative_error_tolerance: 0.01,
        });
        let mut simulation = Simulation::new_from_config(adaptive)?;
        let world = simulation
            .simulation
            .as_mut()
            .ok_or("missing runner")?
            .world_mut()?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let mut body = RigidBody::new_dynamic(
            Transform::new(Vec3::X * 1.0e308, kapitsa_math::Quat::IDENTITY)?,
            mass,
        )?;
        body.set_linear_velocity(Vec3::X * 1.0e308)?;
        let mut reference = kapitsa_core::world::PhysicsWorld::new();
        let mut reference_body = RigidBody::new_dynamic(
            Transform::new(Vec3::X * 1.0e308, kapitsa_math::Quat::IDENTITY)?,
            mass,
        )?;
        reference_body.set_linear_velocity(Vec3::X * 1.0e308)?;
        reference.add_body(reference_body)?;
        reference.step(0.5)?;
        world.add_body(body)?;
        simulation.set_time_multiplier(100.0)?;
        simulation.set_time_horizon(Some(Duration::from_secs(1)));
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            while simulation.state() != SimulationState::Error
                && simulation.client().snapshot().simulation_time().is_zero()
            {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let state = simulation.state();
        let committed = simulation.client().snapshot().simulation_time();
        let _ = simulation.stop().await;
        assert_ne!(
            state,
            SimulationState::Error,
            "service terminated on a recoverable rejected step"
        );
        assert!(committed > Duration::ZERO);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn resilient_step_recomputes_bound_after_queued_velocity()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut adaptive = config(100);
        adaptive.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
            minimum_step: Duration::from_micros(10),
            maximum_step: Duration::from_millis(10),
            relative_error_tolerance: 0.01,
        });
        adaptive.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(adaptive)?;
        let world = simulation
            .simulation
            .as_mut()
            .ok_or("missing runner")?
            .world_mut()?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let body = world.add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        world.add_collider(
            body,
            Collider::new(Shape::Sphere(Sphere::new(0.5)?), Transform::identity()),
        )?;
        simulation.set_time_horizon(Some(Duration::from_millis(1)));
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start()?;
        let mut commands = client.commands();
        commands.set_linear_velocity(body, Vec3::X * 100.0);
        let batch = client.try_submit(commands)?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        let result = results.next_result().await?;
        assert_eq!(result.batch_id, batch);
        result.result?;
        let committed = client.snapshot().simulation_time();
        simulation.stop().await?;
        assert!(
            committed <= Duration::from_nanos(866_025),
            "first attempt committed {committed:?}"
        );
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn resilient_step_uses_queued_impulse_force_and_joint_bounds()
    -> Result<(), Box<dyn std::error::Error>> {
        use kapitsa_core::joint::SpringJoint;
        for kind in 0..3 {
            let mut adaptive = config(100);
            adaptive.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
                minimum_step: Duration::from_micros(10),
                maximum_step: Duration::from_millis(10),
                relative_error_tolerance: 0.01,
            });
            adaptive.step_recovery_policy =
                StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
            let mut simulation = Simulation::new_from_config(adaptive)?;
            let world = simulation
                .simulation
                .as_mut()
                .ok_or("missing runner")?
                .world_mut()?;
            let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
            let body = world.add_body(RigidBody::new_dynamic(
                Transform::new(Vec3::X * 2.0, kapitsa_math::Quat::IDENTITY)?,
                mass,
            )?)?;
            world.add_collider(
                body,
                Collider::new(Shape::Sphere(Sphere::new(0.5)?), Transform::identity()),
            )?;
            let joint = if kind == 2 {
                let fixed = world.add_body(RigidBody::new_static(Transform::identity()))?;
                Some(world.add_joint(
                    fixed,
                    body,
                    Joint::Spring(SpringJoint::new(
                        JointCommon::new(JointFrame::IDENTITY, JointFrame::IDENTITY),
                        2.0,
                        1.0,
                        0.0,
                    )),
                )?)
            } else {
                None
            };
            simulation.set_time_horizon(Some(Duration::from_millis(1)));
            let client = simulation.client();
            let mut results = client.subscribe_batch_results();
            simulation.start()?;
            let mut commands = client.commands();
            match kind {
                0 => commands.apply_impulse(body, Vec3::X * 100.0),
                1 => commands.apply_force(body, Vec3::X * 1_000_000.0),
                _ => commands.update_joint(
                    joint.ok_or("joint")?,
                    Joint::Spring(SpringJoint::new(
                        JointCommon::new(JointFrame::IDENTITY, JointFrame::IDENTITY),
                        2.0,
                        1_000_000.0,
                        0.0,
                    )),
                ),
            }
            let batch = client.try_submit(commands)?;
            tokio::task::yield_now().await;
            tokio::time::advance(Duration::from_millis(10)).await;
            let result = results.next_result().await?;
            assert_eq!(result.batch_id, batch);
            result.result?;
            let committed = client.snapshot().simulation_time();
            simulation.stop().await?;
            assert!(
                committed > Duration::ZERO && committed < Duration::from_millis(1),
                "case {kind}: {committed:?}"
            );
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn resilient_short_horizon_commits_exactly_its_remainder()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut adaptive = config(100);
        adaptive.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        adaptive.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(adaptive)?;
        let horizon = Duration::from_micros(5);
        simulation.set_time_horizon(Some(horizon));
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while simulation.client().snapshot().simulation_time() < horizon {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let snapshot = simulation.client().snapshot();
        assert_eq!(snapshot.simulation_time(), horizon);
        assert_eq!(snapshot.step(), 1);
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn resilient_retry_commits_only_the_successful_half_step()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        let runner = simulation.simulation.as_mut().ok_or("missing runner")?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let body = runner
            .world_mut()?
            .add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        runner.reject_steps_remaining = 1;
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start()?;
        let starting_revision = client.snapshot().revision();
        let mut commands = client.commands();
        commands.apply_impulse(body, Vec3::X);
        let batch = client.try_submit(commands)?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        let result = results.next_result().await?;
        assert_eq!(result.batch_id, batch);
        result.result?;
        let snapshot = client.snapshot();
        assert!(snapshot.revision() > starting_revision);
        assert_eq!(snapshot.step(), 1);
        assert_eq!(snapshot.simulation_time(), Duration::from_millis(5));
        assert_eq!(
            snapshot.body(body).ok_or("body")?.linear_velocity(),
            Vec3::X
        );
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn retry_applies_impulse_and_one_shot_force_once_with_persistent_load()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(5)));
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let body = runner
            .world_mut()?
            .add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        runner
            .world_mut()?
            .add_force_source(body, Vec3::ZERO, Vec3::Y)?;
        runner.reject_steps_remaining = 1;
        let mut reference = kapitsa_core::world::PhysicsWorld::new();
        let reference_body =
            reference.add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        reference.add_force_source(reference_body, Vec3::ZERO, Vec3::Y)?;
        reference
            .body_mut(reference_body)
            .ok_or("reference body")?
            .apply_impulse(Vec3::X)?;
        reference
            .body_mut(reference_body)
            .ok_or("reference body")?
            .apply_force(Vec3::Z * 3.0)?;
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start()?;
        let mut commands = client.commands();
        commands.apply_impulse(body, Vec3::X);
        commands.apply_force(body, Vec3::Z * 3.0);
        let id = client.try_submit(commands)?;
        let mut invalid = client.commands();
        invalid.set_linear_velocity(body, Vec3::Y * 50.0);
        invalid.set_linear_velocity(body, Vec3::new(f64::NAN, 0.0, 0.0));
        let invalid_id = client.try_submit(invalid)?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        let result = results.next_result().await?;
        assert_eq!(result.batch_id, id);
        result.result?;
        let invalid_result = results.next_result().await?;
        assert_eq!(invalid_result.batch_id, invalid_id);
        assert!(invalid_result.result.is_err());
        let snapshot = client.snapshot();
        reference.step(snapshot.simulation_time().as_secs_f64())?;
        assert_eq!(
            *snapshot.body(body).ok_or("body")?,
            *reference
                .body(reference_body)
                .ok_or("reference body")?
                .state()
        );
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn retry_preserves_structural_commands_and_fifo_queries()
    -> Result<(), Box<dyn std::error::Error>> {
        use kapitsa_core::{
            command::{PhysicsCommand, PhysicsCommandResult},
            material::PhysicsMaterial,
        };
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(5)));
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let removed = runner.world_mut()?.add_body(dynamic_body())?;
        let initial = PhysicsMaterial::new(0.1, 0.2, 0.3, 1.0)?;
        let updated = PhysicsMaterial::new(0.2, 0.3, 0.4, 1.0)?;
        let material = runner.world_mut()?.add_material(initial)?;
        runner.reject_steps_remaining = 1;
        let client = simulation.client();
        simulation.start()?;
        let mut add = Box::pin(client.add_body(dynamic_body()));
        let mut remove = Box::pin(client.remove_body(removed));
        let mut before = Box::pin(client.submit(PhysicsCommand::GetMaterial { id: material }));
        let mut update = Box::pin(client.submit(PhysicsCommand::UpdateMaterial {
            id: material,
            material: updated,
        }));
        let mut after = Box::pin(client.submit(PhysicsCommand::GetMaterial { id: material }));
        assert!(matches!(poll_once(add.as_mut()), Poll::Pending));
        assert!(matches!(poll_once(remove.as_mut()), Poll::Pending));
        assert!(matches!(poll_once(before.as_mut()), Poll::Pending));
        assert!(matches!(poll_once(update.as_mut()), Poll::Pending));
        assert!(matches!(poll_once(after.as_mut()), Poll::Pending));
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        let added = add.await?;
        remove.await?;
        assert_eq!(before.await?, PhysicsCommandResult::Material(Some(initial)));
        assert_eq!(update.await?, PhysicsCommandResult::Done);
        assert_eq!(after.await?, PhysicsCommandResult::Material(Some(updated)));
        let snapshot = client.snapshot();
        assert!(snapshot.body(removed).is_none());
        let mut reference = kapitsa_core::world::PhysicsWorld::new();
        let reference_removed = reference.add_body(dynamic_body())?;
        let reference_added = reference.add_body(dynamic_body())?;
        reference
            .remove_body(reference_removed)
            .ok_or("removed body")?;
        reference.step(snapshot.simulation_time().as_secs_f64())?;
        assert_eq!(
            *snapshot.body(added).ok_or("added body")?,
            *reference
                .body(reference_added)
                .ok_or("reference body")?
                .state()
        );
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn intact_dispatch_failure_uses_bounded_backoff_before_retry()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .max_retries(1)
                .worker_retry_backoff(Duration::from_millis(10))
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        simulation
            .simulation
            .as_mut()
            .ok_or("runner")?
            .fail_dispatches_remaining = 1;
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        assert_eq!(simulation.client().snapshot().step(), 0);
        let pending = simulation.metrics();
        assert_eq!(pending.worker_restarts, 1);
        assert!(matches!(
            pending.recovery_status,
            RecoveryStatus::Retrying { retry_count: 1, .. }
        ));
        assert_eq!(
            (
                pending.total_attempts,
                pending.total_rejections,
                pending.total_retries
            ),
            (1, 1, 0)
        );
        assert_eq!(pending.last_attempted_step, Duration::from_millis(10));
        tokio::time::advance(Duration::from_millis(9)).await;
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        assert_eq!(simulation.client().snapshot().step(), 0);
        tokio::time::advance(Duration::from_millis(1)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while simulation.client().snapshot().step() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert_eq!(
            simulation.client().snapshot().simulation_time(),
            Duration::from_millis(10)
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            while simulation.metrics().committed_simulation_time.is_zero() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let completed = simulation.metrics();
        assert_eq!(
            (
                completed.total_attempts,
                completed.total_rejections,
                completed.total_retries
            ),
            (2, 1, 1)
        );
        assert_eq!(completed.consecutive_rejections, 0);
        assert!(completed.last_failure.is_some());
        assert_eq!(completed.recovery_status, RecoveryStatus::Healthy);
        assert_eq!(
            completed.committed_simulation_time,
            Duration::from_millis(10)
        );
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn paused_during_worker_backoff_accepts_commands_without_advancing()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .worker_retry_backoff(Duration::from_secs(10))
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation
            .simulation
            .as_mut()
            .ok_or("runner")?
            .fail_dispatches_remaining = 1;
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        simulation.pause()?;
        let client = simulation.client();
        let body = tokio::time::timeout(Duration::from_millis(1), client.add_body(dynamic_body()))
            .await??;
        assert!(client.snapshot().body(body).is_some());
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn intact_dispatch_failure_stops_after_retry_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .max_retries(1)
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation
            .simulation
            .as_mut()
            .ok_or("runner")?
            .fail_dispatches_remaining = 2;
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while !matches!(
                simulation.metrics().recovery_status,
                RecoveryStatus::Blocked(_)
            ) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert_eq!(simulation.client().snapshot().step(), 0);
        assert_eq!(simulation.state(), SimulationState::Running);
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn exhausted_retries_block_without_spinning_and_corrective_command_resumes()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .max_retries(1)
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let body = runner
            .world_mut()?
            .add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        let source = runner
            .world_mut()?
            .add_force_source(body, Vec3::ZERO, Vec3::X)?;
        runner.reject_steps_remaining = 2;
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        let mut collisions = client.subscribe_collision_events();
        let mut breaks = client.subscribe_joint_break_events();
        simulation.start()?;
        let mut first = client.commands();
        first.apply_impulse(body, Vec3::X);
        let first_id = client.try_submit(first)?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        let rejected = await_worker(results.next_result()).await??;
        assert_eq!(rejected.batch_id, first_id);
        let cause = rejected
            .result
            .err()
            .ok_or("applied command must report failed step")?;
        assert_eq!(cause.failed_step(), Some(1));
        tokio::time::timeout(Duration::from_secs(1), async {
            while !matches!(
                simulation.metrics().recovery_status,
                RecoveryStatus::Blocked(_)
            ) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert_eq!(simulation.state(), SimulationState::Running);
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        let blocked_metrics = simulation.metrics();
        assert_eq!(
            (
                blocked_metrics.total_attempts,
                blocked_metrics.total_retries,
                blocked_metrics.total_rejections
            ),
            (2, 1, 2)
        );
        assert_eq!(blocked_metrics.consecutive_rejections, 2);
        assert!(blocked_metrics.last_failure.is_some());
        let mut collision = Box::pin(collisions.next_batch());
        assert!(matches!(poll_once(collision.as_mut()), Poll::Pending));
        drop(collision);
        let mut joint_break = Box::pin(breaks.next_batch());
        assert!(matches!(poll_once(joint_break.as_mut()), Poll::Pending));
        drop(joint_break);
        tokio::time::advance(Duration::from_secs(10)).await;
        tokio::task::yield_now().await;
        assert_eq!(client.snapshot().step(), 0);
        let mut invalid = client.commands();
        invalid.set_linear_velocity(body, Vec3::new(f64::NAN, 0.0, 0.0));
        let invalid_id = client.try_submit(invalid)?;
        let invalid_result =
            tokio::time::timeout(Duration::from_secs(1), results.next_result()).await??;
        assert_eq!(invalid_result.batch_id, invalid_id);
        assert!(invalid_result.result.is_err());
        assert!(matches!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Blocked(_)
        ));
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        let mut unchanged = client.commands();
        unchanged.set_linear_velocity(body, Vec3::X);
        let unchanged_id = client.try_submit(unchanged)?;
        let unchanged_result =
            tokio::time::timeout(Duration::from_secs(1), results.next_result()).await??;
        assert_eq!(unchanged_result.batch_id, unchanged_id);
        unchanged_result.result?;
        tokio::task::yield_now().await;
        assert!(matches!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Blocked(_)
        ));
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        let mut net_unchanged = client.commands();
        net_unchanged.set_linear_velocity(body, Vec3::Y);
        net_unchanged.set_linear_velocity(body, Vec3::X);
        let net_id = client.try_submit(net_unchanged)?;
        let net_result =
            tokio::time::timeout(Duration::from_secs(1), results.next_result()).await??;
        assert_eq!(net_result.batch_id, net_id);
        net_result.result?;
        assert!(matches!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Blocked(_)
        ));
        let mut net_force = client.commands();
        net_force.apply_force(body, Vec3::Y);
        net_force.apply_force(body, -Vec3::Y);
        net_force.set_force_source(source, Vec3::ZERO, Vec3::Y);
        net_force.set_force_source(source, Vec3::ZERO, Vec3::X);
        let force_id = client.try_submit(net_force)?;
        let force_result =
            tokio::time::timeout(Duration::from_secs(1), results.next_result()).await??;
        assert_eq!(force_result.batch_id, force_id);
        force_result.result?;
        assert!(matches!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Blocked(_)
        ));
        let revision_before_correction = client.snapshot().revision();
        let mut corrective = client.commands();
        corrective.set_linear_velocity(body, Vec3::Y);
        let correction_id = client.try_submit(corrective)?;
        let correction =
            tokio::time::timeout(Duration::from_secs(1), results.next_result()).await??;
        assert_eq!(correction.batch_id, correction_id);
        correction.result?;
        assert!(client.snapshot().revision() > revision_before_correction);
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        assert_eq!(
            client
                .snapshot()
                .body(body)
                .ok_or("body")?
                .linear_velocity(),
            Vec3::Y
        );
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while client.snapshot().step() == 0
                || simulation.metrics().committed_simulation_time.is_zero()
            {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let recovered = simulation.metrics();
        assert_eq!(recovered.consecutive_rejections, 0);
        assert!(recovered.last_failure.is_some());
        assert_eq!(recovered.recovery_status, RecoveryStatus::Healthy);
        assert!(client.snapshot().simulation_time() <= Duration::from_millis(20));
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn saturated_blocked_queue_reaches_corrective_command()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::constants::COMMAND_QUEUE_CAPACITY;
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .max_retries(1)
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let body = runner.world_mut()?.add_body(dynamic_body())?;
        runner.reject_steps_remaining = 2;
        let client = simulation.client();
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while !matches!(
                simulation.metrics().recovery_status,
                RecoveryStatus::Blocked(_)
            ) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        for _ in 0..COMMAND_QUEUE_CAPACITY - 1 {
            let mut no_op = client.commands();
            no_op.set_linear_velocity(body, Vec3::ZERO);
            client.try_submit(no_op)?;
        }
        let mut corrective = Box::pin(client.set_linear_velocity(body, Vec3::X));
        assert!(matches!(poll_once(corrective.as_mut()), Poll::Pending));
        tokio::time::timeout(Duration::from_secs(1), corrective).await??;
        assert_eq!(
            client
                .snapshot()
                .body(body)
                .ok_or("body")?
                .linear_velocity(),
            Vec3::X
        );
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn stop_preempts_a_saturated_blocked_queue() -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::constants::COMMAND_QUEUE_CAPACITY;
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .max_retries(1)
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let body = runner.world_mut()?.add_body(dynamic_body())?;
        runner.reject_steps_remaining = 2;
        let client = simulation.client();
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while !matches!(
                simulation.metrics().recovery_status,
                RecoveryStatus::Blocked(_)
            ) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let revision = client.snapshot().revision();
        for _ in 0..COMMAND_QUEUE_CAPACITY {
            let mut no_op = client.commands();
            no_op.set_linear_velocity(body, Vec3::ZERO);
            client.try_submit(no_op)?;
        }
        tokio::time::timeout(Duration::from_secs(1), simulation.stop()).await??;
        assert_eq!(client.snapshot().revision(), revision);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn stopping_after_rejection_resolves_applied_command_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let body = runner
            .world_mut()?
            .add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        let (entered, entered_rx) = oneshot::channel();
        let (release, release_rx) = mpsc::channel();
        runner.gate_next_step(entered, release_rx);
        runner.reject_steps_remaining = 1;
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start()?;
        let mut command = client.commands();
        command.apply_impulse(body, Vec3::X);
        let id = client.try_submit(command)?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await?;
        let mut stop = Box::pin(simulation.stop());
        assert!(matches!(poll_once(stop.as_mut()), Poll::Pending));
        release.send(())?;
        stop.await?;
        let result = tokio::time::timeout(Duration::from_secs(1), results.next_result()).await??;
        assert_eq!(result.batch_id, id);
        assert_eq!(
            result.result.err().ok_or("missing failure")?.failed_step(),
            Some(1)
        );
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        let runner = simulation.simulation.as_ref().ok_or("stopped runner")?;
        assert_eq!(
            runner
                .world()?
                .body(body)
                .ok_or("body")?
                .state()
                .linear_velocity(),
            Vec3::X
        );
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn unsafe_floor_blocks_until_motion_is_corrected()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::RecoveryBlock;
        let mut settings = config(100);
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
            minimum_step: Duration::from_millis(1),
            maximum_step: Duration::from_millis(10),
            relative_error_tolerance: 0.01,
        });
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .minimum_step(Duration::from_micros(100))
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        let world = simulation
            .simulation
            .as_mut()
            .ok_or("runner")?
            .world_mut()?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let mut moving = RigidBody::new_dynamic(Transform::identity(), mass)?;
        moving.set_linear_velocity(Vec3::X * 100_000.0)?;
        let body = world.add_body(moving)?;
        world.add_collider(
            body,
            Collider::new(Shape::Sphere(Sphere::new(0.5)?), Transform::identity()),
        )?;
        let client = simulation.client();
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while simulation.metrics().recovery_status
                != RecoveryStatus::Blocked(RecoveryBlock::PhysicalStepLimit)
            {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let ray = Ray::new(Vec3::new(0.0, 0.0, -2.0), Vec3::Z, 10.0)?;
        assert!(client.raycast(ray, QueryFilter::default()).await?.is_some());
        assert_eq!(
            client.poll_body_shape(body).await?,
            kapitsa_core::world::BodyShapeStatus::Unmanaged
        );
        assert!(!client.cancel_body_shape(body).await?);
        assert_eq!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Blocked(RecoveryBlock::PhysicalStepLimit)
        );
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        simulation.pause()?;
        simulation.set_time_horizon(Some(Duration::from_secs(1)));
        tokio::task::yield_now().await;
        assert_eq!(
            simulation.metrics().recovery_status,
            RecoveryStatus::Blocked(RecoveryBlock::PhysicalStepLimit)
        );
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        client.set_linear_velocity(body, Vec3::ZERO).await?;
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        simulation.resume()?;
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::time::timeout(Duration::from_secs(1), async {
            while client.snapshot().step() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert!(client.snapshot().simulation_time() > Duration::ZERO);
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn independent_failure_keeps_flying_and_corrective_input_rejoins()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy = StepRecoveryPolicy::Resilient(
            crate::runtime::RecoveryConfig::builder()
                .isolate_independent_islands(true)
                .build(),
        );
        let mut simulation = Simulation::new_from_config(settings)?;
        let world = simulation
            .simulation
            .as_mut()
            .ok_or("runner")?
            .world_mut()?;
        let mut bad = RigidBody::new_kinematic(Transform::new(
            Vec3::X * f64::MAX,
            kapitsa_math::Quat::IDENTITY,
        )?);
        bad.set_linear_velocity(Vec3::X * f64::MAX)?;
        let id = world.add_body(bad)?;
        let mut good = dynamic_body();
        good.set_linear_velocity(Vec3::Y)?;
        let flying = world.add_body(good)?;
        let client = simulation.client();
        simulation.set_time_horizon(Some(Duration::from_millis(20)));
        simulation.start()?;
        tokio::time::timeout(Duration::from_secs(2), async {
            while client.snapshot().simulation_time() < Duration::from_millis(20) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let snapshot = client.snapshot();
        assert_eq!(snapshot.isolated_bodies(), &[id]);
        assert_eq!(
            snapshot.body(id).ok_or("isolated")?.linear_velocity().x,
            f64::MAX
        );
        assert!(
            snapshot
                .body(flying)
                .ok_or("moving")?
                .transform()
                .translation()
                .y
                > 0.0
        );
        assert_eq!(simulation.metrics().total_rejections, 1);
        client.set_linear_velocity(id, Vec3::ZERO).await?;
        assert!(client.snapshot().isolated_bodies().is_empty());
        simulation.set_time_horizon(Some(Duration::from_millis(30)));
        tokio::time::timeout(Duration::from_secs(2), async {
            while client.snapshot().step() <= snapshot.step() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        simulation.stop().await?;
        assert_eq!(simulation.metrics().total_rejections, 1);
        assert_eq!(snapshot.isolated_bodies(), &[id]);
        Ok(())
    }

    #[tokio::test]
    async fn restored_worker_rebuilds_executor_without_replaying_impulse()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut settings = config(100);
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let body = runner
            .world_mut()?
            .add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        runner
            .world_mut()?
            .set_central_gravity(Some(CentralGravity::new(-Vec3::Y * 100.0, 1.0)?));
        let super::super::EngineState::Available(engine) = &mut runner.state else {
            return Err("engine unavailable".into());
        };
        let mut faulty = runner.dispatch.as_ref().ok_or("dispatch")?.clone();
        faulty.fail_chunks = true;
        engine.replace_executor(faulty);
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start()?;
        let mut batch = client.commands();
        batch.apply_impulse(body, Vec3::X);
        let id = client.try_submit(batch)?;
        let response = await_worker(results.next_result()).await??;
        assert_eq!(response.batch_id, id);
        response.result?;
        simulation.stop().await?;
        assert_eq!(simulation.metrics().worker_restarts, 1);
        assert_eq!(simulation.metrics().total_retries, 1);
        let snapshot = client.snapshot();
        assert_eq!(snapshot.step(), 1);
        assert_eq!(snapshot.body(body).ok_or("body")?.linear_velocity().x, 1.0);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn unverified_worker_failure_is_fatal_instead_of_retried()
    -> Result<(), Box<dyn std::error::Error>> {
        for resilient in [true, false] {
            let mut settings = config(100);
            if resilient {
                settings.time_step_policy =
                    TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
                settings.step_recovery_policy =
                    StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
            }
            let mut simulation = Simulation::new_from_config(settings)?;
            simulation.simulation.as_mut().ok_or("runner")?.fail_worker = true;
            simulation.start()?;
            tokio::task::yield_now().await;
            tokio::time::advance(Duration::from_millis(10)).await;
            tokio::time::timeout(Duration::from_secs(1), async {
                while simulation.state() != SimulationState::Error {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            assert!(matches!(
                simulation.metrics().recovery_status,
                RecoveryStatus::Fatal(_)
            ));
            assert_eq!(simulation.metrics().total_rejections, 1);
            assert!(simulation.metrics().last_failure.is_some());
            assert_eq!(simulation.client().snapshot().step(), 0);
            assert!(simulation.stop().await.is_err());
            assert!(simulation.start().is_err());
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn retry_matches_reference_contact_and_joint_step()
    -> Result<(), Box<dyn std::error::Error>> {
        use kapitsa_core::{
            collision::CcdLimitPolicy,
            joint::SpringJoint,
            material::PhysicsMaterial,
            rigid_body::CcdMode,
            shape::Cuboid,
            world::{ErrorPolicy, PhysicsWorld},
        };
        fn fixture(
            world: &mut PhysicsWorld,
        ) -> Result<
            (kapitsa_core::world::BodyId, kapitsa_core::world::BodyId),
            Box<dyn std::error::Error>,
        > {
            let material = world.add_material(PhysicsMaterial::new(0.0, 0.0, 1.0, 1.0)?)?;
            for x in [0.0, 10.0] {
                let wall = world.add_body(RigidBody::new_static(Transform::new(
                    Vec3::X * x,
                    kapitsa_math::Quat::IDENTITY,
                )?))?;
                let collider = world.add_collider(
                    wall,
                    Collider::new(
                        Shape::Cuboid(Cuboid::new(0.1, 4.0, 4.0)?),
                        Transform::identity(),
                    ),
                )?;
                world.set_collider_material(collider, Some(material))?;
            }
            let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
            let mut moving = RigidBody::new_dynamic(
                Transform::new(Vec3::X * 0.7, kapitsa_math::Quat::IDENTITY)?,
                mass,
            )?;
            moving.set_linear_velocity(Vec3::X * -2000.0)?;
            moving.set_ccd_mode(CcdMode::Continuous);
            let body = world.add_body(moving)?;
            let collider = world.add_collider(
                body,
                Collider::new(Shape::Sphere(Sphere::new(0.5)?), Transform::identity()),
            )?;
            world.set_collider_material(collider, Some(material))?;
            let fixed = world.add_body(RigidBody::new_static(Transform::new(
                Vec3::Y * 50.0,
                kapitsa_math::Quat::IDENTITY,
            )?))?;
            let constrained = world.add_body(RigidBody::new_dynamic(
                Transform::new(Vec3::new(2.0, 50.0, 0.0), kapitsa_math::Quat::IDENTITY)?,
                mass,
            )?)?;
            world.add_joint(
                fixed,
                constrained,
                Joint::Spring(SpringJoint::new(
                    JointCommon::new(JointFrame::IDENTITY, JointFrame::IDENTITY),
                    2.0,
                    10.0,
                    0.0,
                )),
            )?;
            world.set_error_policy(ErrorPolicy::Strict);
            world.set_collision_config(
                kapitsa_core::collision::CollisionConfig::builder()
                    .max_ccd_impacts(1)
                    .ccd_limit_policy(CcdLimitPolicy::AbortStep)
                    .build(),
            )?;
            Ok((body, constrained))
        }
        let mut settings = config(100);
        settings.max_catch_up_steps = 1;
        settings.error_policy = ErrorPolicy::Strict;
        settings.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
            minimum_step: Duration::from_micros(1),
            maximum_step: Duration::from_millis(10),
            relative_error_tolerance: 1.0,
        });
        settings.step_recovery_policy =
            StepRecoveryPolicy::Resilient(crate::runtime::RecoveryConfig::default());
        let mut simulation = Simulation::new_from_config(settings)?;
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let (body, constrained) = fixture(runner.world_mut()?)?;
        runner.reject_steps_remaining = 1;
        let mut reference = PhysicsWorld::new();
        let (reference_body, reference_constrained) = fixture(&mut reference)?;
        let client = simulation.client();
        let mut events = client.subscribe_collision_events();
        simulation.start()?;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        let event = await_worker(events.next_batch()).await??;
        assert!(!event.events().is_empty());
        let snapshot = client.snapshot();
        let dt = snapshot.simulation_time();
        assert!(dt > Duration::ZERO && dt < Duration::from_millis(10));
        reference.step(dt.as_secs_f64())?;
        assert_eq!(
            *snapshot.body(body).ok_or("body")?,
            *reference.body(reference_body).ok_or("reference")?.state()
        );
        assert_eq!(
            *snapshot.body(constrained).ok_or("joint body")?,
            *reference
                .body(reference_constrained)
                .ok_or("reference joint body")?
                .state()
        );
        assert_eq!(event.events().len(), reference.collision_events().len());
        for (actual, expected) in event.events().iter().zip(reference.collision_events()) {
            assert_eq!(actual.kind, expected.kind);
            assert_eq!(actual.sensor, expected.sensor);
            assert_eq!(actual.contact, expected.contact);
        }
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn overloaded_step_keeps_dt_and_reports_speed_floor() {
        let mut simulation = Simulation::new_from_config(config(100)).unwrap();
        // Observe the gated step, not a later catch-up step that can replace
        // its load metrics before the scheduler handles a pause request.
        simulation.set_time_horizon(Some(Duration::from_millis(10)));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        simulation
            .simulation
            .as_mut()
            .unwrap()
            .gate_next_step(entered_tx, release_rx);
        simulation.start().unwrap();
        entered_rx.await.unwrap();
        sleep(Duration::from_millis(80)).await;
        simulation.pause().unwrap();
        release_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while simulation.metrics().total_steps == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let metrics = simulation.metrics();
        assert_eq!(metrics.last_physics_step, Duration::from_millis(10));
        assert_eq!(metrics.load_speed_factor, 0.3);
        simulation.stop().await.unwrap();
    }

    fn config(tick_rate: u32) -> SimulationConfig {
        let workers = WorkerConfig {
            max_workers: NonZeroUsize::new(2),
            ..WorkerConfig::default()
        };
        SimulationConfig {
            tick_rate,
            workers,
            ..SimulationConfig::default()
        }
    }

    // A paused Tokio clock auto-advances while a dedicated Rayon worker runs.
    // Wait with the same one-second deadline measured on the worker's clock.
    async fn await_worker<F: Future>(future: F) -> Result<F::Output, &'static str> {
        let start = std::time::Instant::now();
        tokio::pin!(future);
        loop {
            tokio::select! {
                value = &mut future => return Ok(value),
                _ = tokio::task::yield_now() => {
                    if start.elapsed() >= Duration::from_secs(1) {
                        return Err("worker did not complete in one second");
                    }
                }
            }
        }
    }

    fn poll_once<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
        future.poll(&mut Context::from_waker(Waker::noop()))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn paused_commands_publish_without_advancing_time() {
        let mut simulation = Simulation::new_from_config(config(120)).unwrap();
        simulation.pause().unwrap();
        simulation.start().unwrap();
        let client = simulation.client();
        let id = tokio::time::timeout(Duration::from_secs(2), client.add_body(dynamic_body()))
            .await
            .unwrap()
            .unwrap();
        let snapshot = client.snapshot();
        assert!(snapshot.body(id).is_some());
        assert_eq!(snapshot.step(), 0);
        assert_eq!(snapshot.simulation_time(), Duration::ZERO);
        let gravity = client
            .add_gravity(kapitsa_core::gravity::UniformGravity::new(Vec3::Y).unwrap())
            .await
            .unwrap();
        client
            .update_gravity(
                gravity,
                kapitsa_core::gravity::UniformGravity::new(Vec3::X).unwrap(),
            )
            .await
            .unwrap();
        client.remove_gravity(gravity).await.unwrap();
        assert!(client.remove_gravity(gravity).await.is_err());
        assert_eq!(client.snapshot().step(), 0);
        simulation.resume().unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while simulation.metrics().total_steps == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        simulation.stop().await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn pause_and_horizon_publish_distinct_revisions_without_step_events()
    -> Result<(), Box<dyn std::error::Error>> {
        for paused in [true, false] {
            let mut simulation = Simulation::new_from_config(config(100))?;
            if paused {
                simulation.pause()?;
            } else {
                simulation.set_time_horizon(Some(Duration::ZERO));
            }
            simulation.start()?;
            let client = simulation.client();
            let mut events = client.subscribe_collision_events();
            let mut breaks = client.subscribe_joint_break_events();
            let initial = client.snapshot();
            let body = client.add_body(dynamic_body()).await?;
            let after_add = client.snapshot();
            assert!(after_add.revision() > initial.revision());
            assert!(after_add.body(body).is_some());
            assert_eq!(
                (after_add.step(), after_add.simulation_time()),
                (0, Duration::ZERO)
            );
            client.set_linear_velocity(body, Vec3::X).await?;
            let after_update = client.snapshot();
            assert!(after_update.revision() > after_add.revision());
            assert_eq!(
                after_update.body(body).ok_or("body")?.linear_velocity(),
                Vec3::X
            );
            assert_eq!(
                (after_update.step(), after_update.simulation_time()),
                (0, Duration::ZERO)
            );
            let mut event = Box::pin(events.next_batch());
            assert!(matches!(poll_once(event.as_mut()), Poll::Pending));
            drop(event);
            let mut break_event = Box::pin(breaks.next_batch());
            assert!(matches!(poll_once(break_event.as_mut()), Poll::Pending));
            drop(break_event);
            simulation.stop().await?;
            simulation.start()?;
            assert!(client.snapshot().revision() > after_update.revision());
            simulation.stop().await?;
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn retained_snapshot_and_lagging_events_do_not_block_stepping()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::constants::COLLISION_EVENT_BATCH_CAPACITY;
        let mut simulation = Simulation::new_from_config(config(100))?;
        let runner = simulation.simulation.as_mut().ok_or("runner")?;
        let body = runner.world_mut()?.add_body(dynamic_body())?;
        let (entered, entered_rx) = oneshot::channel();
        let (release, release_rx) = mpsc::channel();
        runner.gate_next_step(entered, release_rx);
        let client = simulation.client();
        let mut events = client.subscribe_collision_events();
        simulation.start()?;
        let retained = client.snapshot();
        let original_revision = retained.revision();
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await?;
        assert_eq!(client.snapshot().revision(), original_revision);
        let mut command = client.commands();
        command.set_linear_velocity(body, Vec3::X);
        client.try_submit(command)?;
        release.send(())?;
        tokio::time::advance(Duration::from_secs(2)).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut prior_step = 0;
            let mut prior_time = Duration::ZERO;
            while client.snapshot().step() <= COLLISION_EVENT_BATCH_CAPACITY as u64 {
                let observed = client.snapshot();
                assert!(observed.step() >= prior_step);
                assert!(observed.simulation_time() >= prior_time);
                prior_step = observed.step();
                prior_time = observed.simulation_time();
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let latest = client.snapshot();
        assert!(latest.revision() > retained.revision());
        assert!(latest.simulation_time() > retained.simulation_time());
        assert_eq!(retained.step(), 0);
        assert_eq!(
            retained
                .body(body)
                .ok_or("retained body")?
                .linear_velocity(),
            Vec3::ZERO
        );
        assert!(simulation.collision_events_tx.len() <= COLLISION_EVENT_BATCH_CAPACITY);
        let lag = events.next_batch().await.err().ok_or("expected lag")?;
        assert!(lag.lagged_batches().is_some_and(|count| count > 0));
        let event = events.next_batch().await?;
        assert!(client.snapshot().step() >= event.step());
        simulation.stop().await?;
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn client_gravity_changes_motion_after_resuming() {
        let mut simulation = Simulation::new_from_config(config(100)).unwrap();
        simulation.pause().unwrap();
        simulation.start().unwrap();
        let mut client = simulation.client();
        let id = client.add_body(dynamic_body()).await.unwrap();
        client
            .add_gravity(kapitsa_core::gravity::UniformGravity::new(Vec3::Y).unwrap())
            .await
            .unwrap();
        simulation.resume().unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let state = client.next_snapshot().await.unwrap();
                if state.body(id).unwrap().linear_velocity().y > 0.0 {
                    break;
                }
            }
        })
        .await
        .unwrap();
        simulation.stop().await.unwrap();
    }

    #[tokio::test]
    async fn builder_rejects_zero_worker_limit() {
        let result = Simulation::builder()
            .max_workers(0)
            .spawn_on_tokio(&tokio::runtime::Handle::current());
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn builder_rejects_zero_frequency() {
        let result = Simulation::builder()
            .frequency(0)
            .spawn_on_tokio(&tokio::runtime::Handle::current());
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn resume_restores_requested_time_multiplier() {
        let mut simulation = Simulation::new_from_config(config(120)).unwrap();
        simulation.set_time_multiplier(2.0).unwrap();
        simulation.pause().unwrap();
        simulation.pause().unwrap();
        assert_eq!(simulation.metrics().requested_time_multiplier, 0.0);
        simulation.resume().unwrap();
        assert_eq!(simulation.metrics().requested_time_multiplier, 2.0);
    }

    #[test]
    fn rayon_builder_starts_without_a_tokio_runtime() {
        let pool = std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        let mut simulation = Simulation::builder()
            .frequency(120)
            .max_workers(1)
            .spawn_on_rayon(pool.clone())
            .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            let client = simulation.client();
            let id = tokio::time::timeout(Duration::from_secs(2), client.add_body(dynamic_body()))
                .await
                .unwrap()
                .unwrap();
            assert!(client.snapshot().body(id).is_some());
            simulation.stop().await.unwrap();
        });
        assert_eq!(pool.install(|| 2 + 2), 4);
    }

    #[test]
    fn simulations_share_rayon_pool_without_sharing_lifecycle() {
        let pool = std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        let mut first = Simulation::builder()
            .max_workers(1)
            .spawn_on_rayon(pool.clone())
            .unwrap();
        let mut second = Simulation::builder()
            .max_workers(2)
            .spawn_on_rayon(pool.clone())
            .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            let id = first.client().add_body(dynamic_body()).await.unwrap();
            assert!(first.client().snapshot().body(id).is_some());
            first.stop().await.unwrap();
            let id = tokio::time::timeout(
                Duration::from_secs(2),
                second.client().add_body(dynamic_body()),
            )
            .await
            .unwrap()
            .unwrap();
            assert!(second.client().snapshot().body(id).is_some());
            second.stop().await.unwrap();
        });
        assert_eq!(pool.install(|| 7), 7);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn simulation_start_stop_restart_and_client_commands_work() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let client = simulation.client();
        simulation.start().expect("start");
        assert_eq!(simulation.state(), SimulationState::Running);
        let id = client.add_body(dynamic_body()).await.expect("add body");
        client.apply_force(id, Vec3::X).await.expect("apply force");
        sleep(Duration::from_millis(35)).await;
        simulation.stop().await.expect("stop");
        assert_eq!(simulation.state(), SimulationState::Stopped);
        assert!(simulation.metrics().total_steps >= 1);
        assert!(client.snapshot().body(id).is_some());

        let previous_steps = simulation.metrics().total_steps;
        simulation.start().expect("restart");
        tokio::time::timeout(Duration::from_secs(2), async {
            while simulation.metrics().total_steps <= previous_steps {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("simulation advances after restart");
        simulation.stop().await.expect("second stop");
        assert!(simulation.metrics().total_steps > previous_steps);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn runtime_joint_commands_publish_break_events_after_the_snapshot() {
        let mut simulation = Simulation::new_from_config(config(500)).expect("simulation");
        let client = simulation.client();
        let mut breaks = client.subscribe_joint_break_events();
        let mut results = client.subscribe_batch_results();
        simulation.start().expect("start");

        let body_a = client.add_body(dynamic_body()).await.expect("body A");
        let body_b = client.add_body(dynamic_body()).await.expect("body B");
        let mut common = JointCommon::new(JointFrame::IDENTITY, JointFrame::IDENTITY);
        common.break_force = Some(100.0);
        let joint = client
            .add_joint(body_a, body_b, Joint::Fixed(FixedJoint::new(common)))
            .await
            .expect("joint");

        let mut commands = client.commands();
        commands.set_joint_enabled(joint, false);
        commands.update_joint(joint, Joint::Fixed(FixedJoint::new(common)));
        commands.set_joint_enabled(joint, true);
        let batch_id = client.try_submit(commands).expect("joint batch accepted");
        let batch = results.next_result().await.expect("joint batch result");
        assert_eq!(batch.batch_id, batch_id);
        assert!(batch.result.is_ok());

        client
            .set_linear_velocity(body_b, Vec3::X * 10.0)
            .await
            .expect("load joint");
        let event_batch = tokio::time::timeout(Duration::from_secs(1), breaks.next_batch())
            .await
            .expect("break event arrives")
            .expect("break event stream");
        assert_eq!(event_batch.events().len(), 1);
        assert_eq!(event_batch.events()[0].joint(), joint);
        assert!(client.snapshot().step() >= event_batch.step());
        let error = client
            .remove_joint(joint)
            .await
            .expect_err("removed joint is rejected");
        assert!(matches!(
            error.downcast_ref::<WorldError>(),
            Some(WorldError::InvalidJointId)
        ));
        simulation.stop().await.expect("stop");
    }

    #[tokio::test(start_paused = true)]
    async fn client_rejects_commands_before_simulation_starts() {
        let simulation = Simulation::new_from_config(config(60)).expect("simulation");
        assert!(
            simulation
                .client()
                .add_body(RigidBody::new_static(Transform::identity()))
                .await
                .is_err()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stop_completes_when_called_before_the_first_tick() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        simulation.start().expect("start");
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::task::yield_now().await;
        simulation.stop().await.expect("stop");
        assert_eq!(simulation.state(), SimulationState::Stopped);
        assert_eq!(simulation.metrics().total_steps, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn stopped_queue_batches_are_recycled_and_available_after_restart() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let body = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world")
            .add_body(dynamic_body())
            .expect("body ID");
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start().expect("start");

        let mut buffer = client.commands();
        buffer.reserve(15);
        buffer.set_linear_velocity(body, Vec3::X);
        let capacity = buffer.capacity();
        let batch_id = client.try_submit(buffer).expect("accepted batch");
        simulation.stop().await.expect("stop");

        let result = results.next_result().await.expect("rejected batch result");
        assert_eq!(result.batch_id, batch_id);
        assert!(result.result.is_err());
        assert_eq!(simulation.buffer_pool.stats().0, 1);

        simulation.start().expect("restart");
        let reused = client.commands();
        assert!(reused.is_empty());
        assert_eq!(reused.capacity(), capacity);
        drop(reused);
        simulation.stop().await.expect("second stop");
    }

    #[tokio::test(start_paused = true)]
    async fn applied_and_failed_batches_are_recycled() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let body = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world")
            .add_body(dynamic_body())
            .expect("body ID");
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.start().expect("start");
        tokio::task::yield_now().await;

        let mut first = client.commands();
        first.reserve(15);
        first.set_linear_velocity(body, Vec3::X);
        let first_capacity = first.capacity();
        let first_id = client.try_submit(first).expect("accepted batch");
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::task::yield_now().await;
        let result = results.next_result().await.expect("applied batch result");
        assert_eq!(result.batch_id, first_id);
        assert!(result.result.is_ok());
        assert_eq!(simulation.buffer_pool.stats().0, 1);

        let mut second = client.commands();
        assert_eq!(second.capacity(), first_capacity);
        second.set_linear_velocity(body, Vec3::new(f64::NAN, 0.0, 0.0));
        let second_id = client.try_submit(second).expect("accepted invalid batch");
        tokio::time::advance(Duration::from_millis(10)).await;
        tokio::task::yield_now().await;
        let result = results.next_result().await.expect("failed batch result");
        assert_eq!(result.batch_id, second_id);
        assert!(result.result.is_err());
        assert_eq!(simulation.buffer_pool.stats().0, 1);

        simulation.stop().await.expect("stop");
    }

    #[tokio::test(start_paused = true)]
    async fn batch_results_follow_fifo_and_wait_for_snapshot_publication() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let body = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world")
            .add_body(dynamic_body())
            .expect("body ID");
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .gate_next_step(entered_tx, release_rx);
        simulation.start().expect("start");
        tokio::task::yield_now().await;

        let mut valid = client.commands();
        valid.set_linear_velocity(body, Vec3::Y);
        let valid_id = client.try_submit(valid).expect("valid batch");
        let mut invalid = client.commands();
        invalid.set_linear_velocity(body, Vec3::X);
        invalid.set_linear_velocity(body, Vec3::new(f64::NAN, 0.0, 0.0));
        let invalid_id = client.try_submit(invalid).expect("invalid batch");

        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await.expect("step worker entered gate");
        assert_eq!(client.snapshot().step(), 0);
        assert_eq!(
            client
                .snapshot()
                .body(body)
                .expect("initial body")
                .linear_velocity(),
            Vec3::ZERO
        );
        tokio::select! {
            biased;
            result = results.next_result() => panic!("batch result arrived before step completion: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }

        release_tx.send(()).expect("release step worker");
        let first = results.next_result().await.expect("first batch result");
        let second = results.next_result().await.expect("second batch result");
        assert_eq!((first.batch_id, second.batch_id), (valid_id, invalid_id));
        assert!(first.result.is_ok());
        let error = second.result.expect_err("invalid batch reports its cause");
        assert_eq!(error.command_index(), Some(1));
        assert!(matches!(
            error.downcast_ref::<kapitsa_core::command::CommandError>(),
            Some(kapitsa_core::command::CommandError::Body(
                kapitsa_core::rigid_body::BodyError::NonFiniteValue
            ))
        ));
        assert_eq!(first.step, second.step);
        assert!(client.snapshot().step() >= first.step);
        assert_eq!(
            client
                .snapshot()
                .body(body)
                .expect("published body")
                .linear_velocity(),
            Vec3::Y
        );
        simulation.stop().await.expect("stop");
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_stop_during_step_preserves_applied_batch_completion() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let body = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world")
            .add_body(dynamic_body())
            .expect("body ID");
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .gate_next_step(entered_tx, release_rx);
        simulation.start().expect("start");
        tokio::task::yield_now().await;

        let mut buffer = client.commands();
        buffer.set_linear_velocity(body, Vec3::X);
        let batch_id = client.try_submit(buffer).expect("accepted batch");
        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await.expect("step worker entered gate");

        let mut stop = Box::pin(simulation.stop());
        tokio::select! {
            biased;
            result = &mut stop => panic!("stop returned while its step was gated: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        drop(stop);
        assert!(
            client
                .add_body(RigidBody::new_static(Transform::identity()))
                .await
                .is_err()
        );

        release_tx.send(()).expect("release step worker");
        simulation.stop().await.expect("join cancelled stop");
        let result = results.next_result().await.expect("applied batch result");
        assert_eq!(result.batch_id, batch_id);
        assert!(result.result.is_ok());
        assert!(client.snapshot().step() >= result.step);
    }

    #[tokio::test(start_paused = true)]
    async fn applied_batch_reports_step_failure_without_rolling_back_commands() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let tiny_mass =
            MassProperties::new(f64::from_bits(1), Vec3::ZERO, Mat3::IDENTITY).expect("tiny mass");
        let body = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world")
            .add_body(RigidBody::new_dynamic(Transform::identity(), tiny_mass).expect("body"))
            .expect("body ID");
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .gate_next_step(entered_tx, release_rx);
        simulation.start().expect("start");
        tokio::task::yield_now().await;

        let mut buffer = client.commands();
        buffer.set_linear_velocity(body, Vec3::Y);
        buffer.apply_force(body, Vec3::X * f64::MAX);
        let batch_id = client.try_submit(buffer).expect("accepted batch");
        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await.expect("step worker entered gate");
        assert_eq!(simulation.buffer_pool.stats().0, 1);
        release_tx.send(()).expect("release step worker");

        let result = results.next_result().await.expect("failed step result");
        assert_eq!(result.batch_id, batch_id);
        assert_eq!(result.step, 1);
        let error = result.result.expect_err("failed step result");
        assert_eq!(error.failed_step(), Some(1));
        assert!(matches!(
            error.downcast_ref::<StepError>(),
            Some(StepError::BodyIntegration { .. })
        ));
        let error = match simulation.stop().await {
            Ok(()) => panic!("failed step must be reported by stop"),
            Err(error) => error,
        };
        assert!(matches!(
            error.downcast_ref::<StepError>(),
            Some(StepError::BodyIntegration { .. })
        ));
        assert_eq!(client.snapshot().step(), 0);
        assert_eq!(
            simulation
                .simulation
                .as_ref()
                .expect("runner returned after failed step")
                .world()
                .expect("world restored")
                .body(body)
                .expect("body")
                .state()
                .linear_velocity(),
            Vec3::Y
        );
    }

    #[tokio::test(start_paused = true)]
    async fn single_mutations_wait_for_snapshot_and_report_failed_step() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let tiny_mass =
            MassProperties::new(f64::from_bits(1), Vec3::ZERO, Mat3::IDENTITY).expect("tiny mass");
        let body = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world")
            .add_body(RigidBody::new_dynamic(Transform::identity(), tiny_mass).expect("body"))
            .expect("body ID");
        let world = simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .world_mut()
            .expect("world");
        let fixed = world
            .add_body(RigidBody::new_static(
                Transform::new(Vec3::X * 4.0, kapitsa_math::Quat::IDENTITY).expect("transform"),
            ))
            .expect("fixed body");
        world
            .add_collider(
                fixed,
                Collider::new(
                    Shape::Sphere(Sphere::new(0.5).expect("sphere")),
                    Transform::identity(),
                ),
            )
            .expect("fixed collider");
        let material = world
            .add_material(kapitsa_core::material::PhysicsMaterial::default())
            .unwrap();
        let root = world
            .enable_cluster_with_mass(
                fixed,
                MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY).unwrap(),
            )
            .unwrap();
        let client = simulation.client();
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        simulation
            .simulation
            .as_mut()
            .expect("simulation runner")
            .gate_next_step(entered_tx, release_rx);
        simulation.start().expect("start");
        tokio::task::yield_now().await;

        let mut velocity = Box::pin(client.set_linear_velocity(body, Vec3::Y));
        assert!(matches!(poll_once(velocity.as_mut()), Poll::Pending));
        let mut force = Box::pin(client.apply_force(body, Vec3::X * f64::MAX));
        assert!(matches!(poll_once(force.as_mut()), Poll::Pending));
        let ray = Ray::new(Vec3::new(4.0, 0.0, -2.0), Vec3::Z, 10.0).expect("ray");
        let mut query = Box::pin(client.raycast(ray, QueryFilter::default()));
        assert!(matches!(poll_once(query.as_mut()), Poll::Pending));
        let mut material_query = Box::pin(client.material(material));
        assert!(matches!(poll_once(material_query.as_mut()), Poll::Pending));
        let mut part_query = Box::pin(client.cluster_part(root));
        assert!(matches!(poll_once(part_query.as_mut()), Poll::Pending));
        tokio::time::advance(Duration::from_millis(10)).await;
        entered_rx.await.expect("step worker entered gate");
        assert_eq!(client.snapshot().step(), 0);
        tokio::select! {
            biased;
            result = &mut velocity => panic!("mutation completed before the step: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        release_tx.send(()).expect("release step worker");

        let velocity_error = velocity.await.expect_err("failed step is reported");
        let force_error = force.await.expect_err("failed step is reported");
        assert_eq!(velocity_error.failed_step(), Some(1));
        assert!(matches!(
            velocity_error.downcast_ref::<StepError>(),
            Some(StepError::BodyIntegration { body_id, .. }) if *body_id == body
        ));
        assert_eq!(force_error.failed_step(), Some(1));
        assert!(matches!(
            force_error.downcast_ref::<StepError>(),
            Some(StepError::BodyIntegration { body_id, .. }) if *body_id == body
        ));
        assert!(
            query
                .await
                .expect("query result remains distinct")
                .is_some()
        );
        assert_eq!(
            material_query.await.unwrap(),
            Some(kapitsa_core::material::PhysicsMaterial::default())
        );
        assert_eq!(part_query.await.unwrap().unwrap().body(), fixed);
        let error = match simulation.stop().await {
            Ok(()) => panic!("failed step must be reported by stop"),
            Err(error) => error,
        };
        assert!(matches!(
            error.downcast_ref::<StepError>(),
            Some(StepError::BodyIntegration { .. })
        ));
        let world = simulation
            .simulation
            .as_ref()
            .expect("runner returned after failure")
            .world()
            .expect("world restored");
        let body = world.body(body).expect("body");
        assert_eq!(body.state().linear_velocity(), Vec3::Y);
        assert_eq!(body.forces().force(), Vec3::X * f64::MAX);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn runtime_config_applies_central_gravity() {
        let mut simulation = Simulation::new_from_config(config(1_000)).expect("simulation");
        let client = simulation.client();
        simulation.start().expect("start");
        client
            .set_central_gravity(Some(
                CentralGravity::new(Vec3::ZERO, 100.0).expect("valid central gravity"),
            ))
            .await
            .expect("central gravity command");
        let mass = MassProperties::new(2.0, Vec3::ZERO, Mat3::IDENTITY).expect("mass");
        let body = RigidBody::new_dynamic(
            Transform::new(Vec3::Y * 10.0, kapitsa_math::Quat::IDENTITY).expect("transform"),
            mass,
        )
        .expect("body");
        let id = client.add_body(body).await.expect("body added");

        assert!(
            client
                .snapshot()
                .body(id)
                .expect("body published")
                .linear_velocity()
                .y
                < 0.0
        );
        simulation.stop().await.expect("stop");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn time_multiplier_changes_scheduler_without_changing_fixed_dt() {
        let mut simulation = Simulation::new_from_config(config(100)).expect("simulation");
        let client = simulation.client();
        for multiplier in [0.1, 1.0, 10.0, 100.0, 1_000.0] {
            simulation
                .set_time_multiplier(multiplier)
                .expect("finite non-negative multiplier");
            assert_eq!(simulation.metrics().requested_time_multiplier, multiplier);
        }
        for multiplier in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            assert!(simulation.set_time_multiplier(multiplier).is_err());
        }
        simulation
            .set_time_multiplier(0.0)
            .expect("pause simulation");
        simulation.start().expect("start");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(simulation.metrics().total_steps, 0);

        simulation.set_time_multiplier(1.0).expect("resume at 1x");
        tokio::time::sleep(Duration::from_millis(100)).await;
        let first_step = simulation.metrics().total_steps;
        assert!(first_step >= 1);
        assert_eq!(simulation.metrics().step_budget, Duration::from_millis(10));

        simulation.set_time_multiplier(10.0).expect("switch to 10x");
        tokio::time::sleep(Duration::from_millis(100)).await;
        let metrics = simulation.metrics();
        assert!(metrics.total_steps > first_step);
        assert_eq!(metrics.requested_time_multiplier, 10.0);
        assert_eq!(metrics.step_budget, Duration::from_millis(10));
        assert_eq!(
            client.snapshot().simulation_time(),
            Duration::from_millis(10 * client.snapshot().step())
        );
        assert!(metrics.actual_time_multiplier.is_finite());
        simulation.stop().await.expect("stop");
    }

    #[tokio::test(start_paused = true)]
    async fn adaptive_time_warp_scales_physics_step_and_reports_unattainable_warp() {
        let mut adaptive = config(100);
        adaptive.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig::default());
        let mut simulation = Simulation::new_from_config(adaptive).expect("simulation");
        simulation.set_time_horizon(Some(Duration::from_millis(50)));
        simulation.set_time_multiplier(5.0).expect("adaptive warp");
        simulation.start().expect("start");
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        while simulation.metrics().total_steps == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            simulation.metrics().last_physics_step,
            Duration::from_millis(50)
        );
        assert_eq!(
            simulation.client().snapshot().simulation_time(),
            Duration::from_millis(50)
        );
        assert!(!simulation.metrics().adaptive_step_limited);
        simulation.stop().await.expect("stop");

        let mut limited = config(100);
        limited.time_step_policy = TimeStepPolicy::Adaptive(AdaptiveTimeStepConfig {
            minimum_step: Duration::from_millis(5),
            maximum_step: Duration::from_millis(10),
            relative_error_tolerance: 0.01,
        });
        let mut simulation = Simulation::new_from_config(limited).expect("limited simulation");
        let world = simulation
            .simulation
            .as_mut()
            .expect("runner")
            .world_mut()
            .expect("world");
        let body_id = world.add_body(dynamic_body()).expect("body");
        world
            .add_collider(
                body_id,
                Collider::new(
                    Shape::Sphere(Sphere::new(0.5).expect("sphere")),
                    Transform::identity(),
                ),
            )
            .expect("collider");
        world
            .body_mut(body_id)
            .expect("body")
            .set_linear_velocity(Vec3::X * 1_000.0)
            .expect("velocity");
        let client = simulation.client();
        let mut results = client.subscribe_batch_results();
        simulation.set_time_multiplier(10.0).expect("adaptive warp");
        simulation.start().expect("start limited simulation");
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        while !simulation.metrics().adaptive_step_limited {
            tokio::task::yield_now().await;
        }
        assert_eq!(simulation.metrics().total_steps, 0);
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        simulation
            .set_time_multiplier(0.0)
            .expect("pause before recovery");
        let mut recovery = client.commands();
        recovery.set_linear_velocity(body_id, Vec3::ZERO);
        let batch_id = client.try_submit(recovery).expect("recovery command");
        tokio::time::advance(Duration::from_millis(10)).await;
        let result = results.next_result().await.expect("recovery result");
        assert_eq!(result.batch_id, batch_id);
        assert!(result.result.is_ok());
        assert_eq!(result.step, 0);
        assert_eq!(client.snapshot().simulation_time(), Duration::ZERO);
        assert_eq!(
            client
                .snapshot()
                .body(body_id)
                .expect("recovered body")
                .linear_velocity(),
            Vec3::ZERO
        );
        assert!(!simulation.metrics().adaptive_step_limited);
        simulation.stop().await.expect("stop limited simulation");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn high_warp_keeps_commands_and_shutdown_responsive_with_time_debt() {
        let mut simulation = Simulation::new_from_config(config(120)).expect("simulation");
        {
            let world = simulation
                .simulation
                .as_mut()
                .expect("runner")
                .world_mut()
                .expect("world");
            for _ in 0..512 {
                world.add_body(dynamic_body()).expect("body");
            }
        }
        let client = simulation.client();
        simulation.set_time_multiplier(1_000.0).expect("high warp");
        simulation.start().expect("start");
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(simulation.metrics().total_steps > 0);
        assert!(!simulation.metrics().simulation_time_debt.is_zero());

        let body = tokio::time::timeout(Duration::from_secs(2), client.add_body(dynamic_body()))
            .await
            .expect("command was not starved by accumulated debt")
            .expect("body command applied");
        assert!(client.snapshot().body(body).is_some());

        tokio::time::timeout(Duration::from_secs(2), simulation.stop())
            .await
            .expect("shutdown was not responsive under high warp")
            .expect("stop");
    }

    #[tokio::test(start_paused = true)]
    async fn scaled_scheduler_wait_uses_the_tokio_clock() {
        let start = tokio::time::Instant::now();
        let mut wait = Box::pin(wait_for_scaled_step(Duration::from_millis(100), 10.0));
        assert!(matches!(poll_once(wait.as_mut()), Poll::Pending));
        tokio::time::advance(Duration::from_millis(9)).await;
        assert!(matches!(poll_once(wait.as_mut()), Poll::Pending));
        tokio::time::advance(Duration::from_millis(1)).await;
        wait.await;
        assert_eq!(
            tokio::time::Instant::now() - start,
            Duration::from_millis(10)
        );

        let mut paused = Box::pin(wait_for_scaled_step(Duration::from_millis(10), 0.0));
        assert!(matches!(poll_once(paused.as_mut()), Poll::Pending));
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(matches!(poll_once(paused.as_mut()), Poll::Pending));
    }

    #[tokio::test(start_paused = true)]
    async fn scheduler_yields_without_timer_wait_when_step_debt_is_ready() {
        let start = tokio::time::Instant::now();
        assert!(!wait_for_scheduler_turn(true, Duration::from_secs(10), 1_000.0).await);
        assert_eq!(tokio::time::Instant::now() - start, Duration::ZERO);

        assert!(wait_for_scheduler_turn(false, Duration::from_secs(10), 1.0).await);
        assert_eq!(tokio::time::Instant::now() - start, Duration::from_secs(10));
    }

    #[test]
    fn large_time_debt_is_retained_and_duration_overflow_is_reported() {
        let mut accumulator = Duration::ZERO;
        add_scaled_elapsed(&mut accumulator, Duration::from_millis(125), 1_000.0)
            .expect("large scaled duration remains representable");
        assert_eq!(accumulator, Duration::from_millis(125_000));

        let mut overflow = Duration::ZERO;
        assert!(matches!(
            add_scaled_elapsed(&mut overflow, Duration::from_secs(1), f64::MAX),
            Err(SimulationError::SimulationTimeOverflow)
        ));
        assert_eq!(overflow, Duration::ZERO);

        assert!(matches!(add_elapsed(&mut overflow, Duration::MAX), Ok(())));
        assert!(matches!(
            add_elapsed(&mut overflow, Duration::from_nanos(1)),
            Err(SimulationError::SimulationTimeOverflow)
        ));
        assert_eq!(overflow, Duration::MAX);
    }

    #[test]
    fn actual_time_multiplier_uses_elapsed_simulation_time_since_change() {
        assert_eq!(
            measured_time_multiplier(
                Duration::from_secs(3),
                Duration::from_secs(2),
                Duration::from_millis(500),
            ),
            2.0,
        );
        assert_eq!(
            measured_time_multiplier(
                Duration::from_secs(2),
                Duration::from_secs(2),
                Duration::ZERO
            ),
            0.0,
        );
    }

    #[tokio::test]
    async fn invalid_time_multiplier_is_rejected_without_changing_metrics() {
        let simulation = Simulation::new().expect("simulation");
        assert_eq!(simulation.metrics().requested_time_multiplier, 1.0);
        assert!(simulation.set_time_multiplier(-0.5).is_err());
        assert_eq!(simulation.metrics().requested_time_multiplier, 1.0);
    }

    #[tokio::test]
    async fn start_twice_reports_an_invalid_transition() {
        let mut simulation = Simulation::new().expect("simulation");
        simulation.start().expect("start");
        assert!(simulation.start().is_err());
        simulation.stop().await.expect("stop");
    }
}

#[cfg(all(test, feature = "bench-internals"))]
mod benchmarks;
