"""Tests for devtool.errors — every error is typed, attributable and actionable."""

import inspect

import pytest

from devtool import errors

ALL_ERRORS = [
    cls
    for _, cls in inspect.getmembers(errors, inspect.isclass)
    if issubclass(cls, errors.DevtoolError)
]


@pytest.mark.parametrize("cls", ALL_ERRORS)
def test_carries_provider_model_and_hint(cls):
    error = cls("it broke", provider_name="work", model="m1", hint="fix it")
    assert str(error) == error.message == "it broke"
    assert (error.provider_name, error.model, error.hint) == ("work", "m1", "fix it")


def test_each_concrete_error_has_its_own_title():
    titles = [cls.title for cls in ALL_ERRORS]
    assert len(titles) == len(set(titles))


def test_provider_and_policy_errors_are_distinct_families():
    assert not issubclass(errors.PolicyError, errors.ProviderError)
    assert issubclass(errors.QuotaExceededError, errors.ProviderError)
    assert issubclass(errors.InsecureTransportError, errors.PolicyError)
