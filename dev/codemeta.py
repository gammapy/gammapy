# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Utility script to work with the codemeta.json file."""

import json
import logging
import tomllib
import click
from datetime import UTC, datetime

log = logging.getLogger(__name__)

README_URL = "https://github.com/gammapy/gammapy/blob/main/README.rst"


def _rename_key(obj, old, new):
    """Recursively rename a dictionary key, leaving all values untouched."""
    if isinstance(obj, dict):
        return {
            (new if key == old else key): _rename_key(value, old, new)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [_rename_key(item, old, new) for item in obj]
    return obj


def update_codemeta(maintainers, filename, setup_file=None):
    log.info(f"Updating {filename}")
    # add potentially missing content
    with open(filename, "r") as f:
        data = json.load(f)

    # fix attributes mislabelled by cffconvert: renaming keys only, so that
    # values containing these words (e.g. descriptions, URLs) stay intact
    data = _rename_key(data, "legalName", "name")
    if "version" in data:
        data["softwareVersion"] = data.pop("version")

    data["maintainer"] = [
        a for a in data["author"] if a.get("familyName") in maintainers
    ]
    data["author"].insert(0, {"@type": "Organization", "name": "Gammapy team"})
    data["funding"] = [
        "10.13039/501100000780::101129751",
        "10.13039/501100000780::824064",
    ]  # , "10.3030/101131928::101131928"]
    data["readme"] = README_URL
    data["issueTracker"] = "https://github.com/gammapy/gammapy/issues"
    data["developmentStatus"] = ("active",)
    data["email"] = "GAMMAPY-COORDINATION-L@IN2P3.FR"

    modified_date = str(datetime.now(tz=UTC).date())
    data["dateModified"] = modified_date

    if setup_file:
        # complete with software requirements from pyproject.toml
        with open(setup_file, "rb") as fp:
            conf = tomllib.load(fp)
            requirements = conf["project"]["dependencies"]

            if "" in requirements:
                requirements.remove("")
            data["softwareRequirements"] = requirements

    with open(filename, "w") as f:
        json.dump(data, f, indent=4)


@click.command()
@click.option(
    "--maintainers",
    multiple=True,
    default=["Feijen", "Khélifi", "Remy", "Sinha", "Terrier"],
    help="Maintainers name.",
)
@click.option(
    "--filename", default="../codemeta.json", type=str, help="codemeta filename"
)
@click.option(
    "--setup_file", default="../pyproject.toml", type=str, help="setup filename"
)
@click.option(
    "--log_level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING"]),
    help="log level",
)
def cli(maintainers, filename, log_level, setup_file):
    logging.basicConfig(level=log_level)
    log.setLevel(level=log_level)
    update_codemeta(maintainers=maintainers, filename=filename, setup_file=setup_file)


if __name__ == "__main__":
    cli()
