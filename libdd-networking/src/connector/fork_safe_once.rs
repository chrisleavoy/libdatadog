// Copyright 2026-Present Datadog, Inc. https://www.datadoghq.com/
// SPDX-License-Identifier: Apache-2.0

//! A once-initialized cell that a `fork()` cannot leave stuck.

use core::marker::PhantomData;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

/// A cell that is initialized at most once and never makes a caller wait for another thread.
///
/// [`std::sync::OnceLock`] and [`std::sync::LazyLock`] make every other caller wait while one
/// thread runs the initializer. That state lives in memory which `fork()` copies: a process
/// forked while another thread is still initializing inherits a cell marked as being
/// initialized, by a thread that does not exist in the child. The child's first access then
/// blocks forever.
///
/// This cell instead publishes the value with a compare-exchange once it is complete. A fork
/// during initialization leaves the child's cell empty, and the child initializes its own.
///
/// Threads racing on the first access may each run the initializer: one value is kept, and the
/// others are dropped.
pub(crate) struct ForkSafeOnce<T> {
    value: AtomicPtr<T>,
    /// The cell owns a `T`. `Send` and `Sync` are implemented below with the bounds of
    /// `OnceLock`, which `AtomicPtr` alone would not enforce.
    _owns: PhantomData<*mut T>,
}

// SAFETY: sending the cell sends the `T` it owns.
unsafe impl<T: Send> Send for ForkSafeOnce<T> {}
// SAFETY: as with `OnceLock`, sharing the cell lets any thread create the `T`, which is dropped
// wherever the cell is, and lets any thread obtain a `&T`.
unsafe impl<T: Send + Sync> Sync for ForkSafeOnce<T> {}

impl<T> ForkSafeOnce<T> {
    pub(crate) const fn new() -> Self {
        Self {
            value: AtomicPtr::new(ptr::null_mut()),
            _owns: PhantomData,
        }
    }

    /// Returns the value, running `init` first if no value has been published yet.
    pub(crate) fn get_or_init(&self, init: impl FnOnce() -> T) -> &T {
        let mut current = self.value.load(Ordering::Acquire);
        if current.is_null() {
            let new = Box::into_raw(Box::new(init()));
            current = match self.value.compare_exchange(
                ptr::null_mut(),
                new,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => new,
                Err(published) => {
                    // SAFETY: `new` lost the race and was never published, so this thread still
                    // owns it.
                    drop(unsafe { Box::from_raw(new) });
                    published
                }
            };
        }
        // SAFETY: a published value is never replaced, and it is only freed when the cell is
        // dropped, which cannot happen while `self` is borrowed.
        unsafe { &*current }
    }
}

impl<T> Drop for ForkSafeOnce<T> {
    fn drop(&mut self) {
        let value = *self.value.get_mut();
        if !value.is_null() {
            // SAFETY: the cell owns the published value, and `&mut self` means nothing borrows
            // it anymore.
            drop(unsafe { Box::from_raw(value) });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ForkSafeOnce;
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use core::time::Duration;
    use std::sync::Barrier;

    #[test]
    fn initializes_once() {
        let cell = ForkSafeOnce::new();
        let first: *const u32 = cell.get_or_init(|| 1);
        let second: *const u32 = cell.get_or_init(|| unreachable!("already initialized"));
        assert_eq!(first, second);
        assert_eq!(*cell.get_or_init(|| 2), 1);
    }

    #[test]
    fn racing_threads_all_get_the_published_value() {
        const THREADS: usize = 8;
        let cell = Arc::new(ForkSafeOnce::new());
        let barrier = Arc::new(Barrier::new(THREADS));
        let dropped = Arc::new(AtomicUsize::new(0));

        struct CountsDrops(usize, Arc<AtomicUsize>);
        impl Drop for CountsDrops {
            fn drop(&mut self) {
                self.1.fetch_add(1, Ordering::SeqCst);
            }
        }

        let threads: Vec<_> = (0..THREADS)
            .map(|i| {
                let (cell, barrier, dropped) = (cell.clone(), barrier.clone(), dropped.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    let value = cell.get_or_init(|| CountsDrops(i, dropped));
                    (value.0, value as *const CountsDrops as usize)
                })
            })
            .collect();
        let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();

        assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
        let losers = dropped.load(Ordering::SeqCst);
        drop(Arc::try_unwrap(cell).ok().expect("threads are done"));
        // Every value but the published one was dropped by the thread that built it, and the
        // published one is dropped with the cell.
        assert_eq!(dropped.load(Ordering::SeqCst), losers + 1);
    }

    /// The child of a fork made while another thread is initializing must not wait for that
    /// thread, which does not exist in the child. With `OnceLock` or `LazyLock`, the child
    /// blocks forever.
    #[test]
    #[cfg(unix)]
    #[cfg_attr(miri, ignore)]
    fn a_child_forked_during_initialization_initializes_its_own_value() {
        static CELL: ForkSafeOnce<u32> = ForkSafeOnce::new();
        static INITIALIZING: AtomicBool = AtomicBool::new(false);
        static RELEASE: AtomicBool = AtomicBool::new(false);

        let initializer = std::thread::spawn(|| {
            *CELL.get_or_init(|| {
                INITIALIZING.store(true, Ordering::SeqCst);
                while !RELEASE.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                1
            })
        });
        while !INITIALIZING.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }

        // SAFETY: the child only uses the cell, then leaves with `_exit`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            let value = *CELL.get_or_init(|| 2);
            // SAFETY: `_exit` is async-signal-safe and skips the parent's inherited exit handlers.
            unsafe { libc::_exit(if value == 2 { 0 } else { 1 }) };
        }

        let status = wait_for_child(pid, Duration::from_secs(20));
        RELEASE.store(true, Ordering::SeqCst);
        assert_eq!(initializer.join().unwrap(), 1);
        assert_eq!(*CELL.get_or_init(|| 3), 1);
        let status = status.expect("the forked child blocked on the parent's initialization");
        assert!(libc::WIFEXITED(status), "child status {status}");
        assert_eq!(
            libc::WEXITSTATUS(status),
            0,
            "child did not initialize its own value"
        );
    }

    /// Waits for `pid`, killing it and returning `None` if it has not exited by `timeout`.
    #[cfg(unix)]
    fn wait_for_child(pid: libc::pid_t, timeout: Duration) -> Option<libc::c_int> {
        let deadline = std::time::Instant::now() + timeout;
        let mut status = 0;
        loop {
            // SAFETY: plain syscall on our own child.
            let waited = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
            if waited == pid {
                return Some(status);
            }
            assert_eq!(waited, 0, "waitpid failed");
            if std::time::Instant::now() >= deadline {
                // SAFETY: plain syscalls on our own child.
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                    libc::waitpid(pid, &mut status, 0);
                }
                return None;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
