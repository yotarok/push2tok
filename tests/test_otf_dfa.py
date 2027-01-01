"""On-the-fly canonical BPE streaming tests."""

import unittest
from itertools import product

from push2tok import OtfDFA

VOCAB = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5, "cc": 6}
MERGES = [("a", "b"), ("b", "c"), ("ab", "c"), ("c", "c")]


def canonical_bpe(text):
    tokens = list(text)
    for left, right in MERGES:
        output = []
        index = 0
        while index < len(tokens):
            if index + 1 < len(tokens) and tokens[index] == left and tokens[index + 1] == right:
                output.append(left + right)
                index += 2
            else:
                output.append(tokens[index])
                index += 1
        tokens = output
    return [VOCAB[token] for token in tokens]


class OtfDFATests(unittest.TestCase):
    def test_all_inputs_and_chunk_sizes_match_canonical_bpe(self):
        model = OtfDFA(VOCAB, MERGES)
        self.assertEqual(model.merge_count, 4)
        for length in range(1, 7):
            for characters in product("abc", repeat=length):
                text = "".join(characters)
                expected = canonical_bpe(text)
                self.assertEqual(model.transduce(text.encode()), expected, text)
                for chunk_size in range(1, 6):
                    stream = model.stream()
                    actual = []
                    for offset in range(0, len(text), chunk_size):
                        actual.extend(stream.push(text[offset:offset + chunk_size].encode()))
                    actual.extend(stream.finish())
                    self.assertEqual(actual, expected, (text, chunk_size))

    def test_early_output_is_safe_for_all_continuations(self):
        model = OtfDFA(VOCAB, MERGES)
        continuations = [""] + [
            "".join(characters)
            for length in range(1, 4)
            for characters in product("abc", repeat=length)
        ]
        for length in range(1, 5):
            for characters in product("abc", repeat=length):
                prefix = "".join(characters)
                stream = model.stream()
                committed = stream.push(prefix.encode())
                for continuation in continuations:
                    expected = canonical_bpe(prefix + continuation)
                    self.assertEqual(expected[:len(committed)], committed,
                                     (prefix, continuation))

    def test_reset_finish_and_invalid_chunk_rollback(self):
        stream = OtfDFA(VOCAB, MERGES).stream()
        with self.assertRaisesRegex(ValueError, "no base token"):
            stream.push(b"ax")
        self.assertEqual(stream.push(b"a"), [])
        self.assertGreater(stream.pending_layers, 0)
        self.assertEqual(stream.finish(), [0])
        with self.assertRaises(RuntimeError):
            stream.push(b"a")
        stream.reset()
        self.assertEqual(stream.pending_layers, 0)
        self.assertEqual(stream.push(b"bc"), [4])
        self.assertEqual(stream.finish(), [])

    def test_rejects_non_proper_merges(self):
        with self.assertRaisesRegex(ValueError, "earlier merge"):
            OtfDFA(VOCAB, [("ab", "c")])


if __name__ == "__main__":
    unittest.main()
