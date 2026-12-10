"""Overhead capture for the tracer: the loop's own county-first capture into a private temp folder."""
from pathlib import Path

from ..loop.site import Site
from ..loop import aerial


def load_site(photo, out, lot=None, cars=None, daylight=None):
    """The photo's camera prior and lot mask, as `lines loop` reads them."""
    return Site(Path(photo), Path(out), daylight and Path(daylight), lot and Path(lot), cars and Path(cars)).load()


def capture(site, temp, county_directory=None):
    """County aerial first, managed-Chrome Google satellite as the backup (`loop/aerial.capture`).

    `temp` must be outside the repository; the caller deletes it after the run.
    """
    temp = Path(temp).resolve()
    repo = Path(__file__).resolve().parents[4]
    if temp.is_relative_to(repo):
        raise ValueError('overhead pixels must stay outside the repository')
    return aerial.capture(site, temp, county_directory or aerial.COUNTY)
