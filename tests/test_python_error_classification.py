# -*- coding:utf-8 -*-
"""
Error classification matrix for the pure-python backend.

The gateway retrier routes parsing failures by exception type:
``IncompleteJSONError`` goes to the wait-and-resume queue (the stream was cut
off mid-token, more data may fix it), while every other ``JSONError`` goes to
the data-corruption alarm. These tests pin down which token shapes land in
which channel so the two can never be conflated again.
"""
import io
import sys

import pytest

from ijson import common, utils
from ijson.backends import python as python_backend
from ijson.backends.python import (
    NUMBER_PREFIX_RE,
    NUMBER_RE,
    unpack_message,
)

from .test_base import INCOMPLETE_JSON_TOKENS


# ---------------------------------------------------------------------------
# Classification matrix
# ---------------------------------------------------------------------------

# Tokens cut off by the end of the data source that can still be completed
# into a valid JSON number (or a keyword) -> IncompleteJSONError, i.e. the
# wait-and-resume queue.
INCOMPLETE_TOKEN_CASES = [
    b'-',            # bare minus sign, a valid number prefix
    b'1e',           # exponent marker without digits
    b'1E',
    b'1e-',          # exponent sign without digits
    b'1.2e+',
    b'1.',           # fraction part cut off (Decimal would accept this!)
    b'-0.',
    b'[1, 1.',       # truncated number inside a container (prev-replay path)
    b'[1, 1e',
    b'{"key": 1e',
    b'{"key": 1.',
]

# Genuinely invalid number shapes -> JSONError (but never IncompleteJSONError),
# i.e. the data-corruption alarm. Their classification must not change just
# because they happen to sit at the end of the stream.
INVALID_NUMBER_CASES = [
    b'.5',           # fraction without an integer part
    b'-.5',
    b'1.e5',         # empty fraction before an exponent
    b'1.E5',
    b'12-',          # trailing sign: not a prefix of any valid number
    b'1e2e3',        # double exponent
    b'1..2',         # double decimal point
    b'+1',           # leading plus sign
    b'01',           # leading zero
    b'[1e]',         # truncated-looking token actually terminated by "]"
    b'[1.]x',        # "1." followed by more data is invalid, not incomplete
]

# Well-formed documents that must never be misclassified, including complete
# numbers sitting right at the end of the stream (the Lexer flags every
# end-of-buffer lexeme as potentially truncated, so this guards against
# over-eager incomplete detection).
WELLFORMED_CASES = [
    (b'0', [('number', 0)]),
    (b'12', [('number', 12)]),
    (b'1.2', None),
    (b'1e3', None),
    (b'-0.5E+2', None),
    (b'[1,2,3]', None),
    (b'123  ', None),   # trailing whitespace after a complete number
]

FLOAT_OVERFLOW_CASES = [b'1e400', b'-1e400']


def _run_pull(data, **kwargs):
    return list(python_backend.basic_parse(io.BytesIO(data), **kwargs))


def _run_push(data, **kwargs):
    # One byte per send() forces the Lexer through its continuation loop on
    # every single token, exercising the truncation bookkeeping directly.
    events = utils.sendable_list()
    coro = python_backend.basic_parse_basecoro(events, **kwargs)
    for byte in data:
        coro.send(bytes([byte]))
    coro.close()
    return events


@pytest.fixture(params=[_run_pull, _run_push], ids=["pull", "push"])
def runner(request):
    return request.param


class TestErrorClassificationMatrix:
    """The three-way split: incomplete content / invalid data / overflow."""

    @pytest.mark.parametrize("data", INCOMPLETE_TOKEN_CASES)
    def test_truncated_number_tokens_are_incomplete(self, runner, data):
        """Stream-end truncated number tokens join the resume queue."""
        with pytest.raises(common.IncompleteJSONError):
            runner(data)

    @pytest.mark.parametrize("data", INVALID_NUMBER_CASES)
    def test_invalid_number_shapes_stay_invalid(self, runner, data):
        """Truly invalid numbers keep raising a non-incomplete JSONError."""
        with pytest.raises(common.JSONError) as excinfo:
            runner(data)
        assert not isinstance(excinfo.value, common.IncompleteJSONError)

    @pytest.mark.parametrize("data, expected", WELLFORMED_CASES)
    def test_wellformed_inputs_are_not_misclassified(self, runner, data, expected):
        """Complete documents, including EOF-adjacent numbers, parse fine."""
        events = runner(data)
        if expected is not None:
            assert events == expected

    @pytest.mark.parametrize("data", FLOAT_OVERFLOW_CASES)
    def test_float_overflow_has_its_own_identifiable_error(self, runner, data):
        """Overflow must surface as a dedicated JSONError, not an unexpected
        symbol, and must never masquerade as incomplete content."""
        with pytest.raises(common.JSONError) as excinfo:
            runner(data, use_float=True)
        assert not isinstance(excinfo.value, common.IncompleteJSONError)
        assert "float overflow" in str(excinfo.value)

    @pytest.mark.parametrize("data", FLOAT_OVERFLOW_CASES)
    def test_overflow_does_not_affect_decimal_path(self, runner, data):
        """Without use_float the Decimal representation has no overflow."""
        events = runner(data, use_float=False)
        assert events[0][0] == 'number'

    def test_overlong_integer_passthrough_behavior_kept(self, runner):
        """An integer longer than sys.get_int_max_str_digits() must still
        surface int()'s own ValueError (the existing passthrough behavior)."""
        if not hasattr(sys, "get_int_max_str_digits"):
            pytest.skip("no int max str digits limit")
        data = b'[' + b'1' * (sys.get_int_max_str_digits() + 1) + b']'
        with pytest.raises(ValueError, match="integer string conversion"):
            runner(data)

    @pytest.mark.parametrize("data", INCOMPLETE_JSON_TOKENS)
    def test_truncated_keyword_tokens_stay_incomplete(self, runner, data):
        """Regression guard: keyword fragments keep their IncompleteJSONError."""
        with pytest.raises(common.IncompleteJSONError):
            runner(data)


class TestCapabilityAlignment:
    """The declared capability switches must match actual behavior."""

    def test_python_backend_declares_incomplete_token_detection(self):
        assert python_backend.capabilities.incomplete_json_tokens_detection is True

    def test_declaration_matches_behavior_for_number_tokens(self, runner):
        """The capability promise is now actually honored for number tokens,
        not only for keyword fragments."""
        for data in (b'1e', b'1.', b'-'):
            with pytest.raises(common.IncompleteJSONError):
                runner(data)


class TestLexerMessageProtocol:
    """Unit-level checks for the truncation flag carried between coroutines."""

    def test_unpack_regular_two_tuple_message(self):
        assert unpack_message((3, 'abc')) == (3, 'abc', False)

    def test_unpack_truncated_three_tuple_message(self):
        assert unpack_message((3, '1e', True)) == (3, '1e', True)

    @pytest.mark.parametrize(
        "symbol, expected",
        [
            # truncatable number prefixes
            ('-', True), ('1', True), ('1.', True), ('1.2', True),
            ('1e', True), ('1E', True), ('1e-', True), ('1.2e+', True),
            ('0', True), ('-0.', True),
            # not a prefix of any JSON number
            ('.5', False), ('12-', False), ('1e2e3', False),
            ('1..2', False), ('e3', False), ('1.e5', False),
        ],
    )
    def test_number_prefix_regex(self, symbol, expected):
        assert bool(NUMBER_PREFIX_RE.match(symbol)) is expected

    @pytest.mark.parametrize(
        "symbol",
        ['0', '12', '-1', '1.2', '1e3', '-0.5E+2', '1.0e-7'],
    )
    def test_complete_numbers_match_full_number_regex(self, symbol):
        assert NUMBER_RE.match(symbol) is not None

    @pytest.mark.parametrize(
        "symbol",
        ['1.', '1e', '1e-', '-', '1.2e+'],
    )
    def test_truncated_numbers_do_not_match_full_number_regex(self, symbol):
        assert NUMBER_RE.match(symbol) is None
