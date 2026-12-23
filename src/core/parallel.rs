//! Chunked iteration that uses rayon when the `rayon` feature is enabled.
//!
//! Every helper gives each chunk its own output slice, so results do not depend
//! on the number of worker threads.

/// Smallest buffer, in elements, that is worth splitting across threads.
#[cfg(feature = "rayon")]
const PARALLEL_THRESHOLD: usize = 1 << 15;

/// Call `body(state, chunk_index, chunk)` for every `chunk_len` block of `data`.
pub(crate) fn for_chunks<T, S, I, F>(data: &mut [T], chunk_len: usize, init: I, body: F)
where
    T: Send,
    I: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize, &mut [T]) + Send + Sync,
{
    if chunk_len == 0 {
        return;
    }

    #[cfg(feature = "rayon")]
    if data.len() >= PARALLEL_THRESHOLD && data.len() > chunk_len {
        use rayon::prelude::*;
        data.par_chunks_mut(chunk_len)
            .enumerate()
            .for_each_init(init, |state, (index, chunk)| body(state, index, chunk));
        return;
    }

    let mut state = init();
    for (index, chunk) in data.chunks_mut(chunk_len).enumerate() {
        body(&mut state, index, chunk);
    }
}

/// Call `body(state, left_chunk, right_chunk)` for paired blocks of two buffers.
pub(crate) fn for_chunk_pairs<A, B, S, I, F>(
    left: &mut [A],
    left_len: usize,
    right: &mut [B],
    right_len: usize,
    init: I,
    body: F,
) where
    A: Send,
    B: Send,
    I: Fn() -> S + Send + Sync,
    F: Fn(&mut S, &mut [A], &mut [B]) + Send + Sync,
{
    if left_len == 0 || right_len == 0 {
        return;
    }
    debug_assert_eq!(
        left.len().div_ceil(left_len),
        right.len().div_ceil(right_len)
    );

    #[cfg(feature = "rayon")]
    if left.len() >= PARALLEL_THRESHOLD && left.len() > left_len {
        use rayon::prelude::*;
        left.par_chunks_mut(left_len)
            .zip(right.par_chunks_mut(right_len))
            .for_each_init(init, |state, (a, b)| body(state, a, b));
        return;
    }

    let mut state = init();
    for (a, b) in left.chunks_mut(left_len).zip(right.chunks_mut(right_len)) {
        body(&mut state, a, b);
    }
}
