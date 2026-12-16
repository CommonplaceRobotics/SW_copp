//! Running two independent tasks, the second one on a helper thread if one
//! is available.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

type Task = Box<dyn FnOnce() + Send + 'static>;

enum Slot {
    // nobody has taken the second task yet
    Pending(Task),
    // a helper thread took the task (and may have finished it)
    Helper,
    // the calling thread took the task back
    Caller,
}

struct State {
    slot: Slot,
    // set by the helper once it is done with the task, i.e. once the task
    // has returned or unwound and has been dropped
    helper_finished: bool,
    // panic payload of the task, if it panicked on the helper
    helper_panic: Option<Box<dyn Any + Send>>,
}

struct Handoff {
    state: Mutex<State>,
    wakeup: Condvar,
}

impl Handoff {
    fn lock(&self) -> MutexGuard<'_, State> {
        // No code panics while holding this lock, but stay usable even
        // if that should ever change.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    // Blocks until the helper that took the task is done with it.
    fn wait_for_helper<'a>(&'a self, mut state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        while !state.helper_finished {
            state = self.wakeup.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state
    }
}

// Makes sure, on every way out of `run_two`, that the second task is no
// longer reachable by a helper: it is either taken back (and dropped
// without being run), or the helper that took it has finished.
struct Reclaim<'a>(&'a Handoff);

impl Drop for Reclaim<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        match std::mem::replace(&mut state.slot, Slot::Caller) {
            Slot::Pending(task) => {
                drop(state);
                drop(task);
            }
            Slot::Helper => {
                state.slot = Slot::Helper;
                drop(self.0.wait_for_helper(state));
            }
            Slot::Caller => {}
        }
    }
}

/// Runs `first` on the calling thread and `second` exactly once: on a
/// thread of the global rayon pool if one picks it up before `first` has
/// returned, and otherwise on the calling thread right after `first`.
/// Returns the result of `first` once both have completed.
///
/// The calling thread never waits for a pool thread to become available.
/// It only ever waits for a pool thread that is already executing `second`,
/// so compared to running the two tasks in sequence the call costs at most
/// the price of submitting one job.
///
/// The tasks must be independent of each other.  Which thread executes
/// `second` then has no influence on what either task computes.
///
/// A panic in either task is propagated to the caller after both tasks
/// have come to rest.
pub(crate) fn run_two<A, B, RA>(first: A, second: B) -> RA
where
    A: FnOnce() -> RA,
    B: FnOnce() + Send,
{
    let task: Box<dyn FnOnce() + Send + '_> = Box::new(second);

    // SAFETY: this only erases the lifetime of the borrows captured by
    // `second`, so that the task can be offered to the thread pool.  The
    // task is stored in `handoff`, and from there it is removed exactly once:
    //
    //  * by the helper job, which runs it to completion (or until it
    //    unwinds) and drops it before setting `helper_finished`, or
    //  * by this thread, either below to run it, or in `Reclaim::drop`
    //    to discard it.
    //
    // `Reclaim` is dropped on every path out of this function, after any
    // use of the task by this thread, and it does not return while the task
    // is in the hands of a helper that has not finished.  Hence the task,
    // and with it everything it borrows, is neither run nor dropped after
    // this function has returned or unwound.  What a late helper job still
    // finds in `handoff` is an empty slot.
    let task: Task = unsafe { std::mem::transmute(task) };

    let handoff = Arc::new(Handoff {
        state: Mutex::new(State {
            slot: Slot::Pending(task),
            helper_finished: false,
            helper_panic: None,
        }),
        wakeup: Condvar::new(),
    });

    let reclaim = Reclaim(&handoff);

    let helper = Arc::clone(&handoff);
    rayon::spawn(move || {
        let task = {
            let mut state = helper.lock();
            match std::mem::replace(&mut state.slot, Slot::Helper) {
                Slot::Pending(task) => task,
                other => {
                    // the caller has taken the task back: nothing to do
                    state.slot = other;
                    return;
                }
            }
        };
        // the task is consumed, and thereby dropped, inside this call
        let outcome = catch_unwind(AssertUnwindSafe(task));

        let mut state = helper.lock();
        state.helper_panic = outcome.err();
        state.helper_finished = true;
        drop(state);
        helper.wakeup.notify_all();
    });

    let result = first();

    let taken_back = {
        let mut state = handoff.lock();
        match std::mem::replace(&mut state.slot, Slot::Caller) {
            Slot::Pending(task) => Some(task),
            other => {
                state.slot = other;
                None
            }
        }
    };

    match taken_back {
        Some(task) => task(),
        None => {
            let mut state = handoff.wait_for_helper(handoff.lock());
            if let Some(payload) = state.helper_panic.take() {
                drop(state);
                drop(reclaim);
                resume_unwind(payload);
            }
        }
    }

    drop(reclaim);
    result
}

#[cfg(test)]
mod tests {
    use super::run_two;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn test_run_two_runs_both_exactly_once() {
        for round in 0..200usize {
            let calls = AtomicUsize::new(0);
            let mut second_out = 0usize;
            let input = vec![round; 16];

            let first_out = run_two(
                || {
                    if round % 3 == 0 {
                        // give a helper the chance to take the second task
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                    input.iter().sum::<usize>()
                },
                || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    second_out = input.len() * round;
                },
            );

            assert_eq!(first_out, 16 * round);
            assert_eq!(second_out, 16 * round);
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn test_run_two_propagates_panics() {
        // panic in the second task, wherever it runs
        for delay in [0u64, 2000] {
            let caught = std::panic::catch_unwind(|| {
                run_two(
                    || std::thread::sleep(std::time::Duration::from_micros(delay)),
                    || panic!("second"),
                )
            });
            assert!(caught.is_err());
        }

        // panic in the first task: the second one must not be left behind
        // with access to the caller's data
        let caught = std::panic::catch_unwind(|| {
            let mut data = vec![0u8; 8];
            run_two(
                || panic!("first"),
                || {
                    std::thread::sleep(std::time::Duration::from_micros(500));
                    data[0] = 1;
                },
            )
        });
        assert!(caught.is_err());
    }
}
