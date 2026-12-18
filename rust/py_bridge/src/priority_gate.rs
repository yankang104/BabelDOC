//! Async priority admission gate used before translator service requests.
use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
};

use tokio::sync::Notify;

#[derive(Clone)]
pub struct PriorityGate {
    inner: Arc<Inner>,
}

struct Inner {
    limit: usize,
    state: Mutex<State>,
    changed: Notify,
}

#[derive(Default)]
struct State {
    next_sequence: u64,
    active: usize,
    peak_active: usize,
    waiting: BTreeSet<(i64, u64)>,
    admission_order: Vec<(i64, u64)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GateReadings {
    pub in_flight: usize,
    pub peak_in_flight: usize,
    pub queued: usize,
    pub admission_order: Vec<(i64, u64)>,
}

impl PriorityGate {
    pub fn new(limit: usize) -> Self {
        Self {
            inner: Arc::new(Inner {
                limit: limit.max(1),
                state: Mutex::new(State::default()),
                changed: Notify::new(),
            }),
        }
    }

    /// Lower priorities are admitted first; equal priorities use FIFO sequence.
    pub async fn acquire(&self, priority: i64) -> GateLease {
        let key = {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let key = (priority, state.next_sequence);
            state.next_sequence += 1;
            state.waiting.insert(key);
            key
        };
        let mut ticket = GateTicket {
            inner: Arc::clone(&self.inner),
            key,
            admitted: false,
        };
        loop {
            let notified = self.inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let (admitted, wake_next) = {
                let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.active < self.inner.limit && state.waiting.first() == Some(&key) {
                    state.waiting.remove(&key);
                    state.active += 1;
                    state.peak_active = state.peak_active.max(state.active);
                    state.admission_order.push(key);
                    (
                        true,
                        state.active < self.inner.limit && !state.waiting.is_empty(),
                    )
                } else {
                    (false, false)
                }
            };
            if admitted {
                ticket.admitted = true;
                // A lower-ranked waiter may already have checked the old head
                // and gone back to sleep. Admission also changes the head.
                if wake_next {
                    self.inner.changed.notify_waiters();
                }
                return GateLease { _ticket: ticket };
            }
            notified.await;
        }
    }

    pub fn readings(&self) -> GateReadings {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        GateReadings {
            in_flight: state.active,
            peak_in_flight: state.peak_active,
            queued: state.waiting.len(),
            admission_order: state.admission_order.clone(),
        }
    }
}

pub struct GateLease {
    _ticket: GateTicket,
}

struct GateTicket {
    inner: Arc<Inner>,
    key: (i64, u64),
    admitted: bool,
}

impl Drop for GateTicket {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.admitted {
            state.active -= 1;
        } else {
            state.waiting.remove(&self.key);
        }
        drop(state);
        self.inner.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        pin::pin,
        sync::atomic::{AtomicBool, Ordering},
        task::{Context, Poll, Wake, Waker},
    };

    #[derive(Default)]
    struct WakeFlag(AtomicBool);

    impl Wake for WakeFlag {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn admission_wakes_next_waiter_while_another_slot_is_free() {
        let gate = PriorityGate::new(2);
        let mut cx = Context::from_waker(Waker::noop());
        let Poll::Ready(a) = pin!(gate.acquire(0)).as_mut().poll(&mut cx) else {
            panic!()
        };
        let Poll::Ready(b) = pin!(gate.acquire(0)).as_mut().poll(&mut cx) else {
            panic!()
        };
        let mut first = pin!(gate.acquire(1));
        let mut second = pin!(gate.acquire(1));
        let flag = Arc::new(WakeFlag::default());
        let waker = Waker::from(Arc::clone(&flag));
        let mut second_cx = Context::from_waker(&waker);
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut second_cx).is_pending());

        // Both slots open before either waiter runs. The second waiter runs
        // first, observes the FIFO head and goes back to sleep.
        drop((a, b));
        assert!(second.as_mut().poll(&mut second_cx).is_pending());
        flag.0.store(false, Ordering::SeqCst);
        let Poll::Ready(_first) = first.as_mut().poll(&mut cx) else {
            panic!()
        };
        assert!(
            flag.0.load(Ordering::SeqCst),
            "free slot has a sleeping waiter"
        );
        let Poll::Ready(_second) = second.as_mut().poll(&mut second_cx) else {
            panic!()
        };
        let readings = gate.readings();
        assert_eq!(readings.in_flight, 2);
        assert_eq!(readings.queued, 0);
        assert_eq!(readings.admission_order, [(0, 0), (0, 1), (1, 2), (1, 3)]);
    }
}
