import typer
from rich.console import Console

from . import container
from .commands._errors import handle_errors, show_warning
from .commands._options import (
    AllowCloudOption,
    AnonymizeOption,
    LocalOnlyOption,
    ModelOption,
    ProfileOption,
    ProviderOption,
    VerboseOption,
    YesOption,
)
from .config.model import PrivacyFlags

app = typer.Typer(
    help="AI help for commits, reviews, security audits, tests and documentation. Local "
    "first, with the models of your choice.",
    no_args_is_help=True,
    # A crash report must not contain a key. Older versions of Typer show variables.
    pretty_exceptions_show_locals=False,
)
console = Console()

WITHOUT_MODELS = ("anonymize", "config")


@app.callback()
@handle_errors
def main(
    context: typer.Context,
    model: ModelOption = None,
    provider: ProviderOption = None,
    profile: ProfileOption = None,
    local_only: LocalOnlyOption = False,
    allow_cloud: AllowCloudOption = False,
    anonymize: AnonymizeOption = False,
    yes: YesOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Read the options in front of the command."""
    container.reset()
    privacy = PrivacyFlags(local_only, allow_cloud, anonymize, yes)
    container.apply_overrides(
        models=model or (),
        provider=provider,
        profile=profile,
        privacy=privacy,
        verbose=verbose,
    )
    command = context.invoked_subcommand
    is_used = model or provider or profile or verbose or privacy != PrivacyFlags()
    if is_used and command in WITHOUT_MODELS:
        show_warning(
            f"The options in front of {command} change nothing: it asks no model."
        )


from .commands.commit import commit_cmd  # noqa: E402

app.command("commit")(commit_cmd)

from .commands.doctor import doctor_cmd, replaced_cmd  # noqa: E402

app.command("doctor")(doctor_cmd)
app.command("debug-ollama", hidden=True)(replaced_cmd)

from .commands.pre_review import pre_review_cmd  # noqa: E402

app.command("review")(pre_review_cmd)

from .commands.sec_audit import sec_audit_cmd  # noqa: E402

app.command("sec-audit")(sec_audit_cmd)

from .commands.docgen import docgen_cmd  # noqa: E402

app.command("docgen")(docgen_cmd)

from .commands.testgen import testgen_cmd  # noqa: E402

app.command("testgen")(testgen_cmd)

from .commands.repo_analysis import repo_analysis_cmd  # noqa: E402

app.command("repo-analysis")(repo_analysis_cmd)

from .commands.rag import ask_cmd, index_cmd  # noqa: E402

app.command("index")(index_cmd)
app.command("ask")(ask_cmd)

from .commands.anonymize import anonymize_cmd  # noqa: E402

app.command("anonymize")(anonymize_cmd)

from .commands.mock_data import mock_data_cmd  # noqa: E402

app.command("mock-data")(mock_data_cmd)

from .commands.use import use_cmd  # noqa: E402

app.command("use")(use_cmd)

from .commands.config import app as config_app  # noqa: E402

app.add_typer(config_app, name="config")

from .commands.providers import app as providers_app  # noqa: E402

app.add_typer(providers_app, name="providers")

from .commands.models import app as models_app  # noqa: E402

app.add_typer(models_app, name="models")
