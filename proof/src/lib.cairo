//! Integer inference for the benchmark model, written so that every answer is bound to committed weights.
//!
//! Weights (private input, committed): embedding E[154][64], recurrence R stored by column [64][64],
//! output O[154 columns] stored by hidden row [64][154], bias b[154]. Fixed point: weights 2^12, state 2^14.
//! Public output: weight commitment, then prefix tokens and (subject token, answer token) pairs.
//!
//! The product H * O is not recomputed entry by entry. The claimed logits are checked with a random linear
//! combination (Freivalds) whose challenge is the Poseidon hash of the weights, the prompts and the logits.
use core::poseidon::poseidon_hash_span;
mod table;
use table::{FIRST, SHIFT, TANH};

const D: u32 = 64;
const V: u32 = 154;
const SCALE: felt252 = 0x4000; // state scale, 2^14
const OFFSET: felt252 = 0x10000000000; // 2^40, moves signed values into u64

/// tanh by linear interpolation in a fixed table; saturates outside it. `z` has scale 2^26.
fn squash(z: felt252, t: Span<felt252>) -> felt252 {
    let x: u64 = (z + OFFSET).try_into().expect('state range');
    let (q, f) = DivRem::div_rem(x, SHIFT);
    if q < FIRST {
        return *t[0];
    }
    let k: u32 = (q - FIRST).try_into().unwrap();
    if k + 1 >= t.len() {
        return *t[t.len() - 1];
    }
    let low = *t[k];
    let part: u64 = ((*t[k + 1] - low) * f.into()).try_into().unwrap();
    let (rise, _) = DivRem::div_rem(part, SHIFT);
    low + rise.into()
}

fn dot(mut a: Span<felt252>, mut b: Span<felt252>) -> felt252 {
    let mut s: felt252 = 0;
    while let Option::Some(x) = a.multi_pop_front::<8>() {
        let y = b.multi_pop_front::<8>().unwrap();
        let [a0, a1, a2, a3, a4, a5, a6, a7] = x.unbox();
        let [b0, b1, b2, b3, b4, b5, b6, b7] = y.unbox();
        s += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 + a4 * b4 + a5 * b5 + a6 * b6 + a7 * b7;
    }
    s
}

/// h * R, with R stored by column.
fn recur(h: Span<felt252>, mut r: Span<felt252>) -> Span<felt252> {
    let mut out = array![];
    while r.len() != 0 {
        out.append(dot(h, r.slice(0, D)));
        r = r.slice(D, r.len() - D);
    }
    out.span()
}

fn step(mut e: Span<felt252>, mut carry: Span<felt252>, t: Span<felt252>) -> Span<felt252> {
    let mut out = array![];
    while let Option::Some(x) = e.pop_front() {
        out.append(squash(*x * SCALE + *carry.pop_front().unwrap(), t));
    }
    out.span()
}

/// Sum of row[j] * c^j.
fn poly(mut row: Span<felt252>, c: felt252) -> felt252 {
    let mut s: felt252 = 0;
    while let Option::Some(x) = row.pop_back() {
        s = s * c + *x;
    }
    s
}

/// `w` must be the first index of the maximum.
fn check_argmax(mut l: Span<felt252>, w: felt252) {
    let k: u32 = w.try_into().expect('answer range');
    let top = *l[k];
    let mut before = l.slice(0, k);
    while let Option::Some(x) = before.pop_front() {
        let _d: u64 = (top - *x - 1).try_into().expect('not the first maximum');
    }
    let mut after = l.slice(k, V - k);
    while let Option::Some(x) = after.pop_front() {
        let _d: u64 = (top - *x).try_into().expect('not the maximum');
    }
}

/// Input: size of the prompt list, weights, prompt list, claimed logits.
/// Prompt list: for each prefix, [token 0, token 1, n, subject 1, answer 1, ..., subject n, answer n].
#[executable_raw]
fn main(input: Span<felt252>, ref output: Array<felt252>) {
    let count: u32 = V * D + D * D + D * V + V;
    let size: u32 = (*input[0]).try_into().unwrap();
    let w = input.slice(1, count);
    let groups = input.slice(1 + count, size);
    let logits = input.slice(1 + count + size, input.len() - 1 - count - size);
    let e = w.slice(0, V * D);
    let r = w.slice(V * D, D * D);
    let mut o = w.slice(V * D + D * D, D * V);
    let b = w.slice(V * D + D * D + D * V, V);
    let root = poseidon_hash_span(w);
    let c = poseidon_hash_span(
        array![root, poseidon_hash_span(groups), poseidon_hash_span(logits)].span(),
    );
    let mut u = array![];
    while o.len() != 0 {
        u.append(poly(o.slice(0, V), c));
        o = o.slice(V, o.len() - V);
    }
    let u = u.span();
    let bc = poly(b, c);
    let t = TANH.span();

    let mut zero = array![];
    while zero.len() != D {
        zero.append(0);
    }
    let zero = zero.span();
    let row = |i: felt252| {
        let k: u32 = i.try_into().expect('token range');
        assert(k < V, 'token range');
        e.slice(k * D, D)
    };

    let mut g = groups;
    let mut l = logits;
    while let Option::Some(t0) = g.pop_front() {
        let t1 = *g.pop_front().unwrap();
        let mut n: felt252 = *g.pop_front().unwrap();
        let h1 = step(row(*t0), zero, t);
        let h2 = step(row(t1), recur(h1, r), t);
        let carry = recur(h2, r);
        while n != 0 {
            let subject = *g.pop_front().unwrap();
            let answer = *g.pop_front().unwrap();
            let h = step(row(subject), carry, t);
            let claimed = l.slice(0, V);
            l = l.slice(V, l.len() - V);
            assert(poly(claimed, c) == dot(h, u) + bc, 'logits do not match weights');
            check_argmax(claimed, answer);
            n -= 1;
        }
    }
    assert(l.len() == 0, 'unused logits');
    output.append(root);
    output.append_span(groups);
}
