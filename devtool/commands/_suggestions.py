"""Finds the name that was meant, when a provider does not have a model (RFC 028 §5.1)."""

from .. import container
from ..errors import DevtoolError, ModelNotFoundError
from ..utils.model_lists import read_lists
from ..utils.providers.catalog import read_list, suggest_name


def suggest_model(error: DevtoolError) -> None:
    """Add the closest name to the hint of an error, if it is about an unknown model.

    The provider has just answered, so it is asked what it has. If it does not tell, the
    list that it gave earlier may still help.
    """
    if not isinstance(error, ModelNotFoundError) or not error.model:
        return
    provider = container.get_config().provider(error.provider_name)
    if provider is None:
        return
    try:
        models = read_list(container.list_models(provider))
    except DevtoolError:
        kept = read_lists([provider]).get(provider.name)
        models = list(kept.models) if kept else []
    question = suggest_name(error.model, models)
    error.hint = " If not: ".join(filter(None, (question, error.hint)))
