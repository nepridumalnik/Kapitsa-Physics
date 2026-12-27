//! In-place checkpoint of a full step. No public restore operation can mix
//! world identities or rewind an already acknowledged command.
use super::*;
mod isolation;

#[derive(Default)]
pub struct StepCheckpoint {
    motions: Vec<BodyMotion>,
    isolation: isolation::Isolation,
    joints: DensePool<JointEntry>,
    collision: Option<Box<CollisionSystem>>,
    step_diagnostics: StepDiagnostics,
    body_revision: u64,
    shape_bindings: Option<HashMap<BodyId, crate::aerodynamics::shape::ShapeBinding>>,
    part_force_source_published: Vec<PartForceSourceWrench>,
    part_gravity_published: Vec<PartGravityWrench>,
    part_hull_published: Vec<PartHullWrench>,
    part_wing_published: Vec<PartWingWrench>,
    simple_surface_published: Vec<SimpleSurfaceCorrection>,
    raw_simple_published: Vec<RawSimpleSurfaceWrench>,
    contact_impulses_published: Vec<ContactImpulse>,
    contact_impulses_omitted_published: usize,
    contact_ccd_clipped_published: bool,
    cluster_load_states_published: Vec<ClusterLoadState>,
    cluster_load_parts_published: Vec<ClusterLoadPart>,
    cluster_load_welds_published: Vec<ClusterLoadWeld>,
    owner_pressure: Option<HashMap<BodyId, crate::aerodynamics::pressure::OwnerPressureWorkspace>>,
    joint_events: Vec<JointBreakEvent>,
}

impl StepCheckpoint {
    // All remaining persistent data (geometry, materials, sources, fields,
    // cluster topology) stays in its owning world and is read-only during
    // this attempt. Jobs with external completion signals cannot be replayed.
    fn capture(&mut self, world: &PhysicsWorld) -> bool {
        if !Self::stable_topology(world) {
            return false;
        }
        self.capture_state(world);
        true
    }

    fn stable_topology(world: &PhysicsWorld) -> bool {
        !(world.automatic_weld_failure.is_some()
            || world
                .pending_shapes
                .as_ref()
                .is_some_and(|jobs| !jobs.is_empty())
            || world
                .managed_shapes
                .as_ref()
                .is_some_and(|jobs| !jobs.is_empty()))
    }

    fn capture_state(&mut self, world: &PhysicsWorld) {
        self.motions.clear();
        self.motions
            .extend(world.bodies.iter().map(|(_, entry)| entry.body.motion()));
        self.joints.checkpoint_from(&world.joints);
        self.collision
            .get_or_insert_with(|| Box::new(CollisionSystem::new()))
            .checkpoint_from(&world.collision_system);
        self.step_diagnostics = world.step_diagnostics;
        self.body_revision = world.body_revision;
        self.shape_bindings.clone_from(&world.shape_bindings);
        self.part_force_source_published
            .clone_from(&world.part_force_source_published);
        self.part_gravity_published
            .clone_from(&world.part_gravity_published);
        self.part_hull_published
            .clone_from(&world.part_hull_published);
        self.part_wing_published
            .clone_from(&world.part_wing_published);
        self.simple_surface_published
            .clone_from(&world.simple_surface_published);
        self.raw_simple_published
            .clone_from(&world.raw_simple_published);
        self.contact_impulses_published
            .clone_from(&world.contact_impulses_published);
        self.contact_impulses_omitted_published = world.contact_impulses_omitted_published;
        self.contact_ccd_clipped_published = world.contact_ccd_clipped_published;
        self.cluster_load_states_published
            .clone_from(&world.cluster_load_states_published);
        self.cluster_load_parts_published
            .clone_from(&world.cluster_load_parts_published);
        self.cluster_load_welds_published
            .clone_from(&world.cluster_load_welds_published);
        self.owner_pressure.clone_from(&world.owner_pressure);
        self.joint_events.clone_from(&world.joint_events);
    }

    fn restore(&mut self, world: &mut PhysicsWorld) -> bool {
        if self.motions.len() != world.body_count() || self.body_revision != world.body_revision {
            return false;
        }
        let Some(collision) = self.collision.take() else {
            return false;
        };
        world.collision_system = *collision;
        std::mem::swap(&mut self.joints, &mut world.joints);
        for ((_, entry), motion) in world.bodies.iter_mut().zip(&self.motions) {
            entry.body.set_motion(*motion);
            entry.mesh_aerodynamics = None;
            entry.collider_aerodynamic_mesh = None;
        }
        std::mem::swap(&mut self.step_diagnostics, &mut world.step_diagnostics);
        std::mem::swap(&mut self.body_revision, &mut world.body_revision);
        std::mem::swap(&mut self.shape_bindings, &mut world.shape_bindings);
        std::mem::swap(
            &mut self.part_force_source_published,
            &mut world.part_force_source_published,
        );
        std::mem::swap(
            &mut self.part_gravity_published,
            &mut world.part_gravity_published,
        );
        std::mem::swap(
            &mut self.part_hull_published,
            &mut world.part_hull_published,
        );
        std::mem::swap(
            &mut self.part_wing_published,
            &mut world.part_wing_published,
        );
        std::mem::swap(
            &mut self.simple_surface_published,
            &mut world.simple_surface_published,
        );
        std::mem::swap(
            &mut self.raw_simple_published,
            &mut world.raw_simple_published,
        );
        std::mem::swap(
            &mut self.contact_impulses_published,
            &mut world.contact_impulses_published,
        );
        std::mem::swap(
            &mut self.contact_impulses_omitted_published,
            &mut world.contact_impulses_omitted_published,
        );
        std::mem::swap(
            &mut self.contact_ccd_clipped_published,
            &mut world.contact_ccd_clipped_published,
        );
        std::mem::swap(
            &mut self.cluster_load_states_published,
            &mut world.cluster_load_states_published,
        );
        std::mem::swap(
            &mut self.cluster_load_parts_published,
            &mut world.cluster_load_parts_published,
        );
        std::mem::swap(
            &mut self.cluster_load_welds_published,
            &mut world.cluster_load_welds_published,
        );
        std::mem::swap(&mut self.owner_pressure, &mut world.owner_pressure);
        std::mem::swap(&mut self.joint_events, &mut world.joint_events);
        world.assembly_aerodynamics = None;
        world.query_index = None;
        world.query_index_dirty = true;
        world.clear_force_source_updates();
        world.clear_gravity_updates();
        world.aerodynamics_body_updates.clear();
        true
    }

    /// The boolean is proof that a failed worker returned ownership and the
    /// entire pre-attempt state was restored. Other errors use normal rollback.
    #[doc(hidden)]
    pub fn advance(
        &mut self,
        world: &mut PhysicsWorld,
        dt: f64,
        executor: &impl StepExecutor,
        workers: usize,
        shards: Option<&mut [Vec<BodyStep>]>,
    ) -> (Result<(), Error>, bool) {
        if !self.isolation.suspend(world) {
            return (Err(StepError::InvalidStepResults.into()), false);
        }
        let outcome = self.attempt(world, |world| match shards {
            Some(shards) => world.step_with_shards(dt, shards, executor, workers),
            None => world.step_with_executor(dt, executor, workers),
        });
        if !self.isolation.resume(world) {
            return (Err(StepError::InvalidStepResults.into()), false);
        }
        outcome
    }

    fn attempt(
        &mut self,
        world: &mut PhysicsWorld,
        run: impl FnOnce(&mut PhysicsWorld) -> Result<(), Error>,
    ) -> (Result<(), Error>, bool) {
        let captured = self.capture(world);
        let result = catch_unwind(AssertUnwindSafe(|| run(world))).unwrap_or_else(|_| {
            Err(Error::from(StepError::Collision(
                CollisionError::WorkerFailed.into(),
            )))
        });
        let worker_failed = matches!(
            result.as_ref().err().and_then(|e| e.downcast_ref::<StepError>()),
            Some(StepError::Collision(cause)) if cause.downcast_ref::<CollisionError>() == Some(&CollisionError::WorkerFailed)
        );
        let restored = captured && worker_failed && self.restore(world);
        (result, restored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        joint::{FixedJoint, Joint, JointCommon, JointFrame},
        mass::MassProperties,
    };
    use kapitsa_math::Mat3;

    #[test]
    fn checkpoint_restores_committed_motion_inputs_and_joint_slots()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut world = PhysicsWorld::new();
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let mut body = RigidBody::new_dynamic(Transform::identity(), mass)?;
        body.apply_force(Vec3::X)?;
        let a = world.add_body(body)?;
        let b = world.add_body(RigidBody::new_dynamic(Transform::identity(), mass)?)?;
        let joint = world.add_joint(
            a,
            b,
            Joint::Fixed(FixedJoint::new(JointCommon::new(
                JointFrame::IDENTITY,
                JointFrame::IDENTITY,
            ))),
        )?;
        let original = world.body(a).ok_or("body")?.motion();
        let mut checkpoint = StepCheckpoint::default();
        let (failure, restored) = checkpoint.attempt(&mut world, |world| {
            world.joints.remove(joint.dense);
            world.step(0.01)?;
            Err(StepError::Collision(CollisionError::WorkerFailed.into()).into())
        });
        assert!(failure.is_err() && restored);
        assert!(world.joint(joint).is_some());
        assert_eq!(world.body(a).ok_or("restored body")?.motion(), original);
        world.remove_joint(joint).ok_or("restored joint")?;
        world.step(0.01)?;
        assert_eq!(
            world
                .body(a)
                .ok_or("committed body")?
                .state()
                .linear_velocity(),
            Vec3::X * 0.01
        );
        Ok(())
    }

    #[test]
    fn topology_changes_cannot_certify_worker_recovery() {
        let mut world = PhysicsWorld::new();
        world.automatic_weld_failure = Some((1.0, 1.0));
        let (_, restored) = StepCheckpoint::default().attempt(&mut world, |_| {
            Err(StepError::Collision(CollisionError::WorkerFailed.into()).into())
        });
        assert!(!restored);
    }
}
