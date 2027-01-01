//! On-the-fly canonical byte-level BPE without a statically composed FST.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[derive(Clone, Debug)]
struct MergeRule {
    left: u32,
    right: u32,
    merged: u32,
}

#[derive(Clone, Debug)]
struct OtfDfaMachine {
    base_tokens: Vec<Option<u32>>,
    rules: Vec<MergeRule>,
}

/// The explicit state of the on-the-fly composition.
///
/// It stores pending merge inputs, ready output tokens, and whether end-of-input
/// finalization has started.
#[derive(Clone, Debug)]
pub struct OtfDfaState {
    pending: Vec<Option<u32>>,
    ready: VecDeque<u32>,
    finalizing: bool,
}

/// An input byte or the input-epsilon marker for OtfDFA.
#[derive(Clone, Debug)]
pub enum OtfDfaInput {
    /// Input epsilon, which is currently unimplemented and panics when used.
    Epsilon,
    /// One raw input byte.
    Symbol(u8),
}

fn byte_decoder() -> HashMap<char, u8> {
    let mut values: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut characters = values.clone();
    let mut extra = 0;
    for byte in 0..=u8::MAX {
        if !values.contains(&u32::from(byte)) {
            values.push(u32::from(byte));
            characters.push(256 + extra);
            extra += 1;
        }
    }
    values
        .into_iter()
        .zip(characters)
        .map(|(byte, character)| {
            (
                char::from_u32(character).expect("valid Unicode scalar"),
                byte as u8,
            )
        })
        .collect()
}

impl OtfDfaMachine {
    fn new(vocab: HashMap<String, u32>, merges: Vec<(String, String)>) -> PyResult<Self> {
        let decoder = byte_decoder();
        let mut base_tokens = vec![None; 256];
        for (token, token_id) in &vocab {
            let mut characters = token.chars();
            let Some(character) = characters.next() else {
                continue;
            };
            if characters.next().is_some() {
                continue;
            }
            let Some(&byte) = decoder.get(&character) else {
                continue;
            };
            if base_tokens[usize::from(byte)].replace(*token_id).is_some() {
                return Err(PyValueError::new_err(format!(
                    "multiple vocabulary entries for byte {byte}"
                )));
            }
        }
        let base_count = base_tokens.iter().filter(|token| token.is_some()).count();
        if base_count == 0 {
            return Err(PyValueError::new_err("tokenizer has no base byte tokens"));
        }
        let mut known: HashSet<u32> = base_tokens.iter().flatten().copied().collect();
        if known.len() != base_count {
            return Err(PyValueError::new_err("base token IDs must be unique"));
        }

        let mut rules = Vec::with_capacity(merges.len());
        for (left_token, right_token) in merges {
            let left = *vocab.get(&left_token).ok_or_else(|| {
                PyValueError::new_err(format!("unknown merge token {left_token:?}"))
            })?;
            let right = *vocab.get(&right_token).ok_or_else(|| {
                PyValueError::new_err(format!("unknown merge token {right_token:?}"))
            })?;
            let merged_token = left_token + &right_token;
            let merged = *vocab.get(&merged_token).ok_or_else(|| {
                PyValueError::new_err(format!("unknown merged token {merged_token:?}"))
            })?;
            if !known.contains(&left) || !known.contains(&right) {
                return Err(PyValueError::new_err(
                    "merge operands must be base tokens or earlier merge results",
                ));
            }
            if !known.insert(merged) {
                return Err(PyValueError::new_err(format!(
                    "duplicate token ID introduced by merge: {merged}"
                )));
            }
            rules.push(MergeRule {
                left,
                right,
                merged,
            });
        }
        Ok(Self { base_tokens, rules })
    }

    fn start_state(&self) -> OtfDfaState {
        OtfDfaState {
            pending: vec![None; self.rules.len()],
            ready: VecDeque::new(),
            finalizing: false,
        }
    }

    fn feed(&self, state: &mut OtfDfaState, layer: usize, token: u32) {
        let mut queue = VecDeque::from([(layer, token)]);
        while let Some((layer, token)) = queue.pop_front() {
            let Some(rule) = self.rules.get(layer) else {
                state.ready.push_back(token);
                continue;
            };
            match state.pending[layer] {
                None if token == rule.left => {
                    state.pending[layer] = Some(rule.left);
                }
                None => queue.push_back((layer + 1, token)),
                Some(_) if token == rule.right => {
                    state.pending[layer] = None;
                    queue.push_back((layer + 1, rule.merged));
                }
                Some(left) if token == left && rule.left != rule.right => {
                    // Keep the new left token pending while flushing the older
                    // one. This implements leftmost, non-overlapping merges.
                    queue.push_back((layer + 1, left));
                }
                Some(left) => {
                    state.pending[layer] = None;
                    queue.push_back((layer + 1, left));
                    queue.push_back((layer + 1, token));
                }
            }
        }
    }

    fn step(&self, state: &OtfDfaState, input: OtfDfaInput) -> Option<(OtfDfaState, Option<u32>)> {
        match input {
            OtfDfaInput::Symbol(byte) => {
                if state.finalizing || !state.ready.is_empty() {
                    return None;
                }
                let token = self.base_tokens[usize::from(byte)]?;
                let mut next = state.clone();
                self.feed(&mut next, 0, token);
                Some((next, None))
            }
            OtfDfaInput::Epsilon => unimplemented!("input epsilon is not implemented"),
        }
    }

    fn finalize(&self, state: &OtfDfaState) -> OtfDfaState {
        let mut next = state.clone();
        next.finalizing = true;
        next
    }

    fn is_final(&self, state: &OtfDfaState) -> bool {
        state.ready.is_empty() && state.pending.iter().all(Option::is_none)
    }

    fn drain_ready(&self, state: &mut OtfDfaState, output: &mut Vec<u32>) {
        while let Some(token) = state.ready.pop_front() {
            output.push(token);
        }
    }

    fn finish(&self, state: &mut OtfDfaState, output: &mut Vec<u32>) {
        for layer in 0..self.rules.len() {
            if let Some(token) = state.pending[layer].take() {
                self.feed(state, layer + 1, token);
            }
        }
        self.drain_ready(state, output);
    }
}

/// An immutable on-the-fly deterministic byte-level BPE model.
///
/// This implements raw byte-level BPE without NFC or pre-tokenizer processing.
#[derive(Clone, Debug)]
#[pyclass(name = "OtfDFA", module = "push2tok._native")]
pub struct OtfDfa {
    machine: Arc<OtfDfaMachine>,
}

impl OtfDfa {
    /// Return the initial composition state.
    pub fn start_state(&self) -> OtfDfaState {
        self.machine.start_state()
    }

    /// Apply one input-consuming or input-epsilon transition.
    ///
    /// The returned tuple contains the next state and an optional output token.
    /// `None` as the second element represents output epsilon.
    ///
    /// # Panics
    ///
    /// Panics when `input` is `OtfDfaInput::Epsilon`, because input epsilon is
    /// not implemented.
    pub fn step(
        &self,
        state: &OtfDfaState,
        input: OtfDfaInput,
    ) -> Option<(OtfDfaState, Option<u32>)> {
        self.machine.step(state, input)
    }

    /// Prepare a state for end-of-input flushing.
    pub fn finalize(&self, state: &OtfDfaState) -> OtfDfaState {
        self.machine.finalize(state)
    }

    /// Return whether all pending work and output has been flushed.
    pub fn is_final(&self, state: &OtfDfaState) -> bool {
        self.machine.is_final(state)
    }
}

#[pymethods]
impl OtfDfa {
    /// Construct a model from a byte-level BPE vocabulary and ordered merges.
    ///
    /// # Errors
    ///
    /// Returns an error when base tokens are missing or merge operands do not
    /// refer to base tokens or earlier merge results.
    #[new]
    fn new(vocab: HashMap<String, u32>, merges: Vec<(String, String)>) -> PyResult<Self> {
        Ok(Self {
            machine: Arc::new(OtfDfaMachine::new(vocab, merges)?),
        })
    }

    /// Return the number of merge rules in the pipeline.
    #[getter]
    fn merge_count(&self) -> usize {
        self.machine.rules.len()
    }

    /// Create an independent streaming state.
    fn stream(&self) -> OtfDfaStream {
        OtfDfaStream {
            machine: self.machine.clone(),
            state: self.start_state(),
            finished: false,
        }
    }

    /// Transduce one complete byte string, including end-of-input flushing.
    fn transduce(&self, data: &Bound<'_, PyBytes>) -> PyResult<Vec<u32>> {
        let mut stream = self.stream();
        let mut output = stream.push(data)?;
        output.extend(stream.finish()?);
        Ok(output)
    }
}

/// An independent streaming state for on-the-fly deterministic BPE.
///
/// Each stream owns its pending merge state and can be reset independently.
#[derive(Clone, Debug)]
#[pyclass(name = "OtfDFAStream", module = "push2tok._native")]
pub struct OtfDfaStream {
    machine: Arc<OtfDfaMachine>,
    state: OtfDfaState,
    finished: bool,
}

#[pymethods]
impl OtfDfaStream {
    /// Return the number of merge layers with a pending left token.
    #[getter]
    fn pending_layers(&self) -> usize {
        self.state
            .pending
            .iter()
            .filter(|token| token.is_some())
            .count()
    }

    /// Consume a byte chunk and return newly committed token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown input byte or when called after `finish`.
    fn push(&mut self, data: &Bound<'_, PyBytes>) -> PyResult<Vec<u32>> {
        if self.finished {
            return Err(PyRuntimeError::new_err("stream is finished; call reset()"));
        }
        let mut output = Vec::new();
        let mut state = self.state.clone();
        for &byte in data.as_bytes() {
            if self.machine.base_tokens[usize::from(byte)].is_none() {
                return Err(PyValueError::new_err(format!(
                    "no base token for input byte {byte}"
                )));
            }
            let step = self
                .machine
                .step(&state, OtfDfaInput::Symbol(byte))
                .expect("every base byte has a transition");
            state = step.0;
            self.machine.drain_ready(&mut state, &mut output);
        }
        self.state = state;
        Ok(output)
    }

    /// Flush all pending merge state and return the remaining token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error when called more than once without `reset`.
    fn finish(&mut self) -> PyResult<Vec<u32>> {
        if self.finished {
            return Err(PyRuntimeError::new_err("stream is finished; call reset()"));
        }
        let mut state = self.machine.finalize(&self.state);
        let mut output = Vec::new();
        self.machine.finish(&mut state, &mut output);
        self.state = state;
        self.finished = true;
        Ok(output)
    }

    /// Reset the stream to its initial state.
    fn reset(&mut self) {
        self.state = self.machine.start_state();
        self.finished = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_model() -> OtfDfa {
        let vocab = HashMap::from([
            ("a".to_string(), 0),
            ("b".to_string(), 1),
            ("c".to_string(), 2),
            ("ab".to_string(), 3),
            ("bc".to_string(), 4),
            ("abc".to_string(), 5),
            ("cc".to_string(), 6),
        ]);
        let merges = vec![
            ("a".to_string(), "b".to_string()),
            ("b".to_string(), "c".to_string()),
            ("ab".to_string(), "c".to_string()),
            ("c".to_string(), "c".to_string()),
        ];
        OtfDfa::new(vocab, merges).expect("valid toy BPE")
    }

    #[test]
    fn atomic_transitions_produce_canonical_tokens() {
        let model = toy_model();
        let mut state = model.start_state();
        let mut output = Vec::new();
        for &byte in b"bcababcc" {
            let step = model
                .step(&state, OtfDfaInput::Symbol(byte))
                .expect("base transition");
            assert!(step.1.is_none());
            state = step.0;
            model.machine.drain_ready(&mut state, &mut output);
        }
        state = model.finalize(&state);
        model.machine.finish(&mut state, &mut output);
        assert_eq!(output, [4, 3, 5, 2]);
        assert!(model.is_final(&state));
    }
}
