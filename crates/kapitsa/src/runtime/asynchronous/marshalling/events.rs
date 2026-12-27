use std::{fmt, sync::Arc};

use kapitsa_core::{Error, collision::CollisionEvent, joint::JointBreakEvent};
use tokio::sync::{broadcast, mpsc, watch};

use super::command::{BatchId, CommandRequest};

/// Collision events committed by one physics step.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionEventBatch {
    step: u64,
    events: Option<Arc<Vec<CollisionEvent>>>,
}

impl CollisionEventBatch {
    pub(crate) fn new(step: u64, events: Vec<CollisionEvent>) -> Self {
        Self {
            step,
            events: (!events.is_empty()).then(|| Arc::new(events)),
        }
    }

    /// Returns the successful physics step associated with this batch.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Returns the collision lifecycle events committed by this step.
    pub fn events(&self) -> &[CollisionEvent] {
        self.events.as_deref().map_or(&[], Vec::as_slice)
    }
}

/// Failure returned while receiving collision event batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CollisionEventStreamError {
    /// The bounded event channel discarded this many earlier batches.
    Lagged { missed_batches: u64 },
    /// The simulation stopped before another batch was received.
    NotRunning,
    /// The simulation and its event sender were dropped.
    ChannelClosed,
}

impl fmt::Display for CollisionEventStreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lagged { missed_batches } => {
                write!(
                    formatter,
                    "collision event stream missed {missed_batches} batches"
                )
            }
            Self::NotRunning => formatter.write_str("physics simulation is not running"),
            Self::ChannelClosed => formatter.write_str("collision event channel is closed"),
        }
    }
}

impl std::error::Error for CollisionEventStreamError {}

/// Joint break events committed by one successful physics step.
#[derive(Clone, Debug, PartialEq)]
pub struct JointBreakEventBatch {
    step: u64,
    events: Option<Arc<Vec<JointBreakEvent>>>,
}

impl JointBreakEventBatch {
    pub(crate) fn new(step: u64, events: Vec<JointBreakEvent>) -> Self {
        Self {
            step,
            events: (!events.is_empty()).then(|| Arc::new(events)),
        }
    }

    /// Returns the successful physics step associated with this batch.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Returns the joint breaks committed by this step.
    pub fn events(&self) -> &[JointBreakEvent] {
        self.events.as_deref().map_or(&[], Vec::as_slice)
    }
}

/// Failure returned while receiving joint break event batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JointBreakEventStreamError {
    Lagged { missed_batches: u64 },
    NotRunning,
    ChannelClosed,
}

impl fmt::Display for JointBreakEventStreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lagged { missed_batches } => {
                write!(
                    formatter,
                    "joint event stream missed {missed_batches} batches"
                )
            }
            Self::NotRunning => formatter.write_str("physics simulation is not running"),
            Self::ChannelClosed => formatter.write_str("joint event channel is closed"),
        }
    }
}

impl std::error::Error for JointBreakEventStreamError {}

/// Outcome of an accepted command buffer after its step boundary.
///
/// An `Ok(())` result guarantees that the snapshot for `step` has already been
/// published. The latest snapshot may have advanced beyond this step.
#[derive(Clone, Debug)]
pub struct PhysicsBatchResult {
    pub batch_id: BatchId,
    pub step: u64,
    pub result: Result<(), Error>,
}

/// Failure returned while receiving command-buffer results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhysicsBatchResultStreamError {
    Lagged { missed_results: u64 },
    NotRunning,
    ChannelClosed,
}

impl fmt::Display for PhysicsBatchResultStreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lagged { missed_results } => {
                write!(
                    formatter,
                    "physics batch result stream missed {missed_results} results"
                )
            }
            Self::NotRunning => formatter.write_str("physics simulation is not running"),
            Self::ChannelClosed => formatter.write_str("physics batch result channel is closed"),
        }
    }
}

impl std::error::Error for PhysicsBatchResultStreamError {}

/// Subscription to bounded command-buffer execution results.
pub struct PhysicsBatchResults {
    receiver: broadcast::Receiver<PhysicsBatchResult>,
    running: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
}

impl PhysicsBatchResults {
    pub(crate) fn new(
        receiver: broadcast::Receiver<PhysicsBatchResult>,
        running: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
    ) -> Self {
        Self { receiver, running }
    }

    /// Waits for the next result and reports any results lost to channel lag.
    pub async fn next_result(&mut self) -> Result<PhysicsBatchResult, Error> {
        loop {
            if self.running.borrow().is_none() {
                return self.try_result_after_stop();
            }
            tokio::select! {
                result = self.receiver.recv() => match result {
                    Ok(result) => return Ok(result),
                    Err(broadcast::error::RecvError::Lagged(missed_results)) => {
                        return Err(Error::from(PhysicsBatchResultStreamError::Lagged { missed_results })
                            .with_lagged_batches(missed_results));
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        return Err(PhysicsBatchResultStreamError::ChannelClosed.into());
                    }
                },
                changed = self.running.changed() => {
                    if changed.is_err() {
                        return Err(PhysicsBatchResultStreamError::ChannelClosed.into());
                    }
                    if self.running.borrow().is_none() {
                        return self.try_result_after_stop();
                    }
                }
            }
        }
    }

    fn try_result_after_stop(&mut self) -> Result<PhysicsBatchResult, Error> {
        self.try_result()?
            .ok_or_else(|| PhysicsBatchResultStreamError::NotRunning.into())
    }

    /// Polls one acknowledgement without waiting for a step or another command.
    /// Empty live streams return None. Lag and shutdown are reported explicitly.
    pub fn try_result(&mut self) -> Result<Option<PhysicsBatchResult>, Error> {
        let running = self.running.borrow().is_some();
        match self.receiver.try_recv() {
            Ok(result) => Ok(Some(result)),
            Err(broadcast::error::TryRecvError::Lagged(missed_results)) => Err(Error::from(
                PhysicsBatchResultStreamError::Lagged { missed_results },
            )
            .with_lagged_batches(missed_results)),
            Err(broadcast::error::TryRecvError::Empty) if running => Ok(None),
            Err(broadcast::error::TryRecvError::Empty) => {
                Err(PhysicsBatchResultStreamError::NotRunning.into())
            }
            Err(broadcast::error::TryRecvError::Closed) => {
                Err(PhysicsBatchResultStreamError::ChannelClosed.into())
            }
        }
    }
}

/// Subscription to bounded collision event batches.
pub struct CollisionEvents {
    receiver: broadcast::Receiver<CollisionEventBatch>,
    running: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
}

/// Subscription to bounded joint-break event batches.
pub struct JointBreakEvents {
    receiver: broadcast::Receiver<JointBreakEventBatch>,
    running: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
}

impl JointBreakEvents {
    pub(crate) fn new(
        receiver: broadcast::Receiver<JointBreakEventBatch>,
        running: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
    ) -> Self {
        Self { receiver, running }
    }

    /// Polls one committed batch without waiting. Reports lag and shutdown.
    pub fn try_batch(&mut self) -> Result<Option<JointBreakEventBatch>, Error> {
        let running = self.running.borrow().is_some();
        match self.receiver.try_recv() {
            Ok(batch) => Ok(Some(batch)),
            Err(broadcast::error::TryRecvError::Lagged(missed_batches)) => Err(Error::from(
                JointBreakEventStreamError::Lagged { missed_batches },
            )
            .with_lagged_batches(missed_batches)),
            Err(broadcast::error::TryRecvError::Empty) if running => Ok(None),
            Err(broadcast::error::TryRecvError::Empty) => {
                Err(JointBreakEventStreamError::NotRunning.into())
            }
            Err(broadcast::error::TryRecvError::Closed) => {
                Err(JointBreakEventStreamError::ChannelClosed.into())
            }
        }
    }

    /// Waits for the next committed joint-break batch and reports lost batches.
    pub async fn next_batch(&mut self) -> Result<JointBreakEventBatch, Error> {
        loop {
            if self.running.borrow().is_none() {
                return self
                    .try_batch()?
                    .ok_or_else(|| JointBreakEventStreamError::NotRunning.into());
            }
            tokio::select! {
                batch = self.receiver.recv() => match batch {
                    Ok(batch) => return Ok(batch),
                    Err(broadcast::error::RecvError::Lagged(missed_batches)) => {
                        return Err(Error::from(JointBreakEventStreamError::Lagged { missed_batches })
                            .with_lagged_batches(missed_batches));
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        return Err(JointBreakEventStreamError::ChannelClosed.into());
                    }
                },
                changed = self.running.changed() => {
                    if changed.is_err() {
                        return Err(JointBreakEventStreamError::ChannelClosed.into());
                    }
                    if self.running.borrow().is_none() {
                        continue;
                    }
                }
            }
        }
    }
}

impl CollisionEvents {
    pub(crate) fn new(
        receiver: broadcast::Receiver<CollisionEventBatch>,
        running: watch::Receiver<Option<mpsc::Sender<CommandRequest>>>,
    ) -> Self {
        Self { receiver, running }
    }

    /// Polls one committed batch without waiting. Reports lag and shutdown.
    pub fn try_batch(&mut self) -> Result<Option<CollisionEventBatch>, Error> {
        let running = self.running.borrow().is_some();
        match self.receiver.try_recv() {
            Ok(batch) => Ok(Some(batch)),
            Err(broadcast::error::TryRecvError::Lagged(missed_batches)) => Err(Error::from(
                CollisionEventStreamError::Lagged { missed_batches },
            )
            .with_lagged_batches(missed_batches)),
            Err(broadcast::error::TryRecvError::Empty) if running => Ok(None),
            Err(broadcast::error::TryRecvError::Empty) => {
                Err(CollisionEventStreamError::NotRunning.into())
            }
            Err(broadcast::error::TryRecvError::Closed) => {
                Err(CollisionEventStreamError::ChannelClosed.into())
            }
        }
    }

    /// Waits for the next committed event batch.
    ///
    /// Returns `Lagged` with the number of discarded batches instead of hiding loss.
    /// A stopped simulation returns `NotRunning`; the same subscription can be
    /// used again after the simulation restarts.
    pub async fn next_batch(&mut self) -> Result<CollisionEventBatch, Error> {
        loop {
            if self.running.borrow().is_none() {
                return self
                    .try_batch()?
                    .ok_or_else(|| CollisionEventStreamError::NotRunning.into());
            }
            tokio::select! {
                batch = self.receiver.recv() => match batch {
                    Ok(batch) => return Ok(batch),
                    Err(broadcast::error::RecvError::Lagged(missed_batches)) => {
                        return Err(Error::from(CollisionEventStreamError::Lagged { missed_batches })
                            .with_lagged_batches(missed_batches));
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        return Err(CollisionEventStreamError::ChannelClosed.into());
                    }
                },
                changed = self.running.changed() => {
                    if changed.is_err() {
                        return Err(CollisionEventStreamError::ChannelClosed.into());
                    }
                    if self.running.borrow().is_none() {
                        return Err(CollisionEventStreamError::NotRunning.into());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };

    use tokio::sync::{broadcast, mpsc, watch};

    use super::{
        CollisionEventBatch, CollisionEvents, JointBreakEventBatch, JointBreakEvents,
        PhysicsBatchResult, PhysicsBatchResults,
    };
    use crate::runtime::asynchronous::marshalling::BatchId;
    use kapitsa_core::ErrorKind;

    type RunningState = Option<mpsc::Sender<super::CommandRequest>>;

    fn running_state() -> (watch::Sender<RunningState>, watch::Receiver<RunningState>) {
        let (commands, _receiver) = mpsc::channel(1);
        watch::channel(Some(commands))
    }

    #[tokio::test]
    async fn lagged_batches_report_the_exact_loss_and_receiver_can_continue() {
        let (events, receiver) = broadcast::channel(1);
        let (_running_tx, running_rx) = running_state();
        let mut subscription = CollisionEvents::new(receiver, running_rx);
        for step in 1..=3 {
            events
                .send(CollisionEventBatch::new(step, Vec::new()))
                .unwrap();
        }

        let error = subscription.next_batch().await.expect_err("lagged batch");
        assert_eq!(error.lagged_batches(), Some(2));
        assert_eq!(subscription.next_batch().await.unwrap().step(), 3);
    }

    #[tokio::test]
    async fn subscription_reports_stop_and_resumes_after_restart() {
        let (events, receiver) = broadcast::channel(4);
        let (running_tx, running_rx) = running_state();
        let mut subscription = CollisionEvents::new(receiver, running_rx);
        running_tx.send_replace(None);
        let error = subscription
            .next_batch()
            .await
            .expect_err("stopped subscription");
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert!(error.to_string().contains("not running"));

        let (commands, _receiver) = mpsc::channel(1);
        running_tx.send_replace(Some(commands));
        events
            .send(CollisionEventBatch::new(7, Vec::new()))
            .unwrap();
        assert_eq!(subscription.next_batch().await.unwrap().step(), 7);
    }

    #[tokio::test]
    async fn batch_results_report_lag_and_can_continue_receiving() {
        let (results, receiver) = broadcast::channel(1);
        let (_running_tx, running_rx) = running_state();
        let mut subscription = PhysicsBatchResults::new(receiver, running_rx);
        for id in 1..=3 {
            results
                .send(PhysicsBatchResult {
                    batch_id: BatchId::new(id),
                    step: id,
                    result: Ok(()),
                })
                .expect("subscriber exists");
        }

        let error = subscription
            .next_result()
            .await
            .expect_err("lagged result batch");
        assert_eq!(error.lagged_batches(), Some(2));
        let result = subscription.next_result().await.expect("latest result");
        assert_eq!(result.batch_id.get(), 3);
        assert_eq!(result.step, 3);
    }

    #[tokio::test]
    async fn joint_break_stream_reports_lag_and_keeps_the_latest_step() {
        let (events, receiver) = broadcast::channel(1);
        let (_running_tx, running_rx) = running_state();
        let mut subscription = JointBreakEvents::new(receiver, running_rx);
        for step in 1..=3 {
            events
                .send(JointBreakEventBatch::new(step, Vec::new()))
                .expect("subscriber exists");
        }

        let error = subscription
            .next_batch()
            .await
            .expect_err("lagged joint batch");
        assert_eq!(error.lagged_batches(), Some(2));
        assert_eq!(subscription.next_batch().await.unwrap().step(), 3);
    }

    #[tokio::test]
    async fn stop_does_not_hide_a_result_published_at_the_same_time() {
        let (results, receiver) = broadcast::channel(4);
        let (running_tx, running_rx) = running_state();
        let mut subscription = PhysicsBatchResults::new(receiver, running_rx);
        let mut next = Box::pin(subscription.next_result());
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        assert!(matches!(next.as_mut().poll(&mut context), Poll::Pending));

        let expected = PhysicsBatchResult {
            batch_id: BatchId::new(1),
            step: 7,
            result: Ok(()),
        };
        results.send(expected.clone()).expect("subscriber exists");
        running_tx.send_replace(None);

        let actual = next.await.expect("published result");
        assert_eq!(actual.batch_id, expected.batch_id);
        assert_eq!(actual.step, expected.step);
        assert!(actual.result.is_ok());
    }
}
