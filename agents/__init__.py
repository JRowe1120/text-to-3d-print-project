import logging
import sys


def setup_logging(logfile="agents.log"):
    """Print log lines to the screen and also save them to agents.log."""
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    log = logging.getLogger("agents")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(logfile)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log
