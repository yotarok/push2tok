//! On-the-fly canonical byte-level BPE without a statically composed FST.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

struct MergeRule {
    left: u32,
    right: u32,
    merged: u32,
}

struct OtfDfaMachine {
    base_tokens: Vec<Option<u32>>,
    rules: Vec<MergeRule>,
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

    fn feed(&self, pending: &mut [Option<u32>], layer: usize, token: u32, output: &mut Vec<u32>) {
        let mut queue = VecDeque::from([(layer, token)]);
        while let Some((layer, token)) = queue.pop_front() {
            let Some(rule) = self.rules.get(layer) else {
                output.push(token);
                continue;
            };
            match pending[layer] {
                None if token == rule.left => {
                    pending[layer] = Some(rule.left);
                }
                None => queue.push_back((layer + 1, token)),
                Some(_) if token == rule.right => {
                    pending[layer] = None;
                    queue.push_back((layer + 1, rule.merged));
                }
                Some(left) if token == left && rule.left != rule.right => {
                    // Keep the new left token pending while flushing the older
                    // one. This implements leftmost, non-overlapping merges.
                    queue.push_back((layer + 1, left));
                }
                Some(left) => {
                    pending[layer] = None;
                    queue.push_back((layer + 1, left));
                    queue.push_back((layer + 1, token));
                }
            }
        }
    }

    fn finish(&self, pending: &mut [Option<u32>], output: &mut Vec<u32>) {
        for layer in 0..self.rules.len() {
            if let Some(token) = pending[layer].take() {
                self.feed(pending, layer + 1, token, output);
            }
        }
    }
}

/// An immutable on-the-fly deterministic byte-level BPE model.
#[pyclass(name = "OtfDFA", module = "push2tok._native")]
pub struct OtfDfa {
    machine: Arc<OtfDfaMachine>,
}

#[pymethods]
impl OtfDfa {
    #[new]
    fn new(vocab: HashMap<String, u32>, merges: Vec<(String, String)>) -> PyResult<Self> {
        Ok(Self {
            machine: Arc::new(OtfDfaMachine::new(vocab, merges)?),
        })
    }

    #[getter]
    fn merge_count(&self) -> usize {
        self.machine.rules.len()
    }

    fn stream(&self) -> OtfDfaStream {
        OtfDfaStream {
            machine: self.machine.clone(),
            pending: vec![None; self.machine.rules.len()],
            finished: false,
        }
    }

    fn transduce(&self, data: &Bound<'_, PyBytes>) -> PyResult<Vec<u32>> {
        let mut stream = self.stream();
        let mut output = stream.push(data)?;
        output.extend(stream.finish()?);
        Ok(output)
    }
}

/// An independent streaming state for on-the-fly deterministic BPE.
#[pyclass(name = "OtfDFAStream", module = "push2tok._native")]
pub struct OtfDfaStream {
    machine: Arc<OtfDfaMachine>,
    pending: Vec<Option<u32>>,
    finished: bool,
}

#[pymethods]
impl OtfDfaStream {
    #[getter]
    fn pending_layers(&self) -> usize {
        self.pending.iter().filter(|token| token.is_some()).count()
    }

    fn push(&mut self, data: &Bound<'_, PyBytes>) -> PyResult<Vec<u32>> {
        if self.finished {
            return Err(PyRuntimeError::new_err("stream is finished; call reset()"));
        }
        let mut output = Vec::new();
        let mut pending = self.pending.clone();
        for &byte in data.as_bytes() {
            let token = self.machine.base_tokens[usize::from(byte)].ok_or_else(|| {
                PyValueError::new_err(format!("no base token for input byte {byte}"))
            })?;
            self.machine.feed(&mut pending, 0, token, &mut output);
        }
        self.pending = pending;
        Ok(output)
    }

    fn finish(&mut self) -> PyResult<Vec<u32>> {
        if self.finished {
            return Err(PyRuntimeError::new_err("stream is finished; call reset()"));
        }
        let mut output = Vec::new();
        self.machine.finish(&mut self.pending, &mut output);
        self.finished = true;
        Ok(output)
    }

    fn reset(&mut self) {
        self.pending.fill(None);
        self.finished = false;
    }
}
