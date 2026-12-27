//! Only a closed joint component with no collision geometry can be proven
//! independent for the whole interval before new broad-phase pairs are known.
use super::*;
use std::collections::{BTreeSet, HashMap};

#[derive(Default)]
pub(super) struct Isolation {
    ids: Vec<BodyId>,
    motions: Vec<BodyMotion>,
    sources: Vec<ForceSourceId>,
}

impl StepCheckpoint {
    pub fn isolated_bodies(&self) -> &[BodyId] {
        &self.isolation.ids
    }

    pub fn clear_isolation(&mut self) {
        self.isolation.ids.clear();
    }

    /// Called only after regular step rollback. Never isolate resource failures,
    /// global configuration errors, or a world with external cooking side effects.
    pub fn isolate(&mut self, world: &PhysicsWorld, error: &Error) -> bool {
        use crate::{aerodynamics::AerodynamicsError, rigid_body::IntegrationError};
        if world.error_policy == ErrorPolicy::Strict || !Self::stable_topology(world) {
            return false;
        }
        let id = match error.downcast_ref::<StepError>() {
            Some(StepError::BodyIntegration { body_id, cause })
                if matches!(
                    cause.downcast_ref::<IntegrationError>(),
                    Some(IntegrationError::ArithmeticOverflow)
                ) =>
            {
                *body_id
            }
            Some(StepError::Gravity { body_id, cause })
                if matches!(
                    cause.downcast_ref::<GravityError>(),
                    Some(GravityError::AtFieldCenter | GravityError::ArithmeticOverflow)
                ) =>
            {
                *body_id
            }
            Some(StepError::Aerodynamics { body_id, cause })
                if matches!(
                    cause.downcast_ref::<AerodynamicsError>(),
                    Some(
                        AerodynamicsError::UnsupportedModel
                            | AerodynamicsError::InvalidTessellation
                    )
                ) =>
            {
                *body_id
            }
            Some(StepError::ForceSource {
                source_id,
                cause: ForceSourceError::ArithmeticOverflow,
            }) => {
                let Some(source) = world.force_source(*source_id) else {
                    return false;
                };
                source.body
            }
            _ => return false,
        };
        if self.isolation.contains(id) {
            return false;
        }
        let mut edges = HashMap::<BodyId, Vec<BodyId>>::new();
        for (_, a, b, joint) in world.joints() {
            if joint.common().enabled {
                edges.entry(a).or_default().push(b);
                edges.entry(b).or_default().push(a);
            }
        }
        let mut held = self.isolation.ids.iter().copied().collect::<BTreeSet<_>>();
        let mut pending = vec![id];
        while let Some(body) = pending.pop() {
            if !held.insert(body) {
                continue;
            }
            if !eligible(world, body) {
                return false;
            }
            if let Some(neighbors) = edges.get(&body) {
                pending.extend(neighbors);
            }
        }
        // Never advance the clock for a world with no remaining motion.
        if !world
            .bodies()
            .any(|(id, body)| body.physics().body_type() != BodyType::Static && !held.contains(&id))
        {
            return false;
        }
        self.isolation.ids = held.into_iter().collect();
        true
    }
}

fn eligible(world: &PhysicsWorld, id: BodyId) -> bool {
    id.world == world.world_id
        && world.bodies.get(id.dense).is_some_and(|entry| {
            entry.first_collider.is_none()
                && entry.cluster.is_none()
                && entry.body.physics().body_type() != BodyType::Static
        })
}

impl Isolation {
    fn contains(&self, id: BodyId) -> bool {
        self.ids.binary_search(&id).is_ok()
    }

    // Temporarily present inert bodies to both prediction paths. All active
    // joint endpoints inside the component become static together. No events,
    // command handling or snapshot publication can observe this temporary state.
    pub(super) fn suspend(&mut self, world: &mut PhysicsWorld) -> bool {
        if self.ids.is_empty() {
            return true;
        }
        if !StepCheckpoint::stable_topology(world)
            || world.error_policy == ErrorPolicy::Strict
            || self.ids.iter().any(|&id| !eligible(world, id))
            || world
                .joints()
                .any(|(_, a, b, j)| j.common().enabled && self.contains(a) != self.contains(b))
        {
            return false;
        }
        self.motions.clear();
        self.sources.clear();
        for (id, source) in world.force_sources() {
            if source.enabled && self.contains(source.body) {
                self.sources.push(id);
            }
        }
        for &id in &self.ids {
            let Some(entry) = world.bodies.get(id.dense) else {
                return false;
            };
            self.motions.push(entry.body.motion());
        }
        for id in &self.sources {
            let Some(source) = world.force_sources.get_mut(id.dense) else {
                return false;
            };
            source.enabled = false;
        }
        for id in &self.ids {
            let Some(entry) = world.bodies.get_mut(id.dense) else {
                return false;
            };
            entry
                .body
                .set_motion(BodyMotion::new_static(entry.body.state().transform()));
        }
        true
    }

    pub(super) fn resume(&self, world: &mut PhysicsWorld) -> bool {
        if self.ids.is_empty() {
            return true;
        }
        for (id, motion) in self.ids.iter().zip(&self.motions) {
            let Some(entry) = world.bodies.get_mut(id.dense) else {
                return false;
            };
            entry.body.set_motion(*motion);
        }
        for id in &self.sources {
            let Some(source) = world.force_sources.get_mut(id.dense) else {
                return false;
            };
            source.enabled = true;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        joint::{FixedJoint, JointCommon, JointFrame},
        mass::MassProperties,
        rigid_body::IntegrationError,
        shape::{Shape, Sphere},
    };
    use kapitsa_math::Mat3;

    #[test]
    fn isolation_preserves_joint_component_inputs_and_rejects_contact_risk()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut world = PhysicsWorld::new();
        let mass = MassProperties::new(1.0, Vec3::ZERO, Mat3::IDENTITY)?;
        let make = || RigidBody::new_dynamic(Transform::identity(), mass);
        let mut a = make()?;
        a.apply_force(Vec3::Y)?;
        let a = world.add_body(a)?;
        let b = world.add_body(make()?)?;
        let source = world.add_force_source(b, Vec3::ZERO, Vec3::X)?;
        let joint = world.add_joint(
            a,
            b,
            Joint::Fixed(FixedJoint::new(JointCommon::new(
                JointFrame::IDENTITY,
                JointFrame::IDENTITY,
            ))),
        )?;
        let mut checkpoint = StepCheckpoint::default();
        let cause = Error::from(StepError::BodyIntegration {
            body_id: a,
            cause: IntegrationError::ArithmeticOverflow.into(),
        });
        assert!(!checkpoint.isolate(&world, &cause));
        let mut free = make()?;
        free.set_linear_velocity(Vec3::X)?;
        let free = world.add_body(free)?;
        world.set_error_policy(ErrorPolicy::Strict);
        assert!(!checkpoint.isolate(&world, &cause));
        world.set_error_policy(ErrorPolicy::Realtime);
        let motion = |world: &PhysicsWorld, id| world.body(id).map(RigidBody::motion);
        let original = [motion(&world, a), motion(&world, b)];
        assert!(checkpoint.isolate(&world, &cause));
        assert_eq!(checkpoint.isolated_bodies(), [a, b]);
        let mut shards = [Vec::new(), Vec::new()];
        for layout in [None, Some(shards.as_mut_slice())] {
            checkpoint
                .advance(&mut world, 0.01, &SequentialExecutor, 2, layout)
                .0?;
            assert_eq!(original, [motion(&world, a), motion(&world, b)]);
            assert!(world.joint(joint).is_some());
            assert!(
                world
                    .force_source(source)
                    .is_some_and(ForceSource::is_enabled)
            );
        }
        assert_eq!(
            world
                .body(free)
                .ok_or("free")?
                .state()
                .transform()
                .translation(),
            Vec3::X * 0.02
        );
        world.add_collider(
            b,
            Collider::new(Shape::Sphere(Sphere::new(1.0)?), Transform::identity()),
        )?;
        assert!(
            checkpoint
                .advance(&mut world, 0.01, &SequentialExecutor, 1, None)
                .0
                .is_err()
        );
        checkpoint.clear_isolation();
        assert!(!checkpoint.isolate(&world, &cause));
        assert!(checkpoint.isolated_bodies().is_empty());
        Ok(())
    }
}
