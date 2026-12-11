"""Fetch the authors' tree at the recorded revision and apply the research adapter."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream" / "SUSD"
PIN = (ROOT / "configs/upstream.txt").read_text().strip()
URL = "https://github.com/hadi-hosseini/SUSD.git"
PATCH = ROOT / "configs/gunner.patch"


def git(*args):
    return subprocess.check_output(["git", "-C", str(SOURCE), "--git-dir=.git", "--work-tree=.", *args])


def verify():
    if git("rev-parse", "HEAD").decode().strip() != PIN:
        raise RuntimeError("Upstream HEAD differs from configs/upstream.txt")
    if git("diff", "--full-index", "--no-ext-diff", "--no-color", "HEAD") != PATCH.read_bytes():
        raise RuntimeError("Upstream edits differ from configs/gunner.patch")


def prepare():
    if not SOURCE.exists():
        SOURCE.mkdir(parents=True)
        git("init", "--quiet")
        git("remote", "add", "origin", URL)
    if git("remote", "get-url", "origin").decode().strip() != URL:
        raise RuntimeError("Unexpected upstream remote")
    head = subprocess.run(["git", "-C", str(SOURCE), "--git-dir=.git", "rev-parse", "-q", "--verify", "HEAD"],
                          stdout=subprocess.DEVNULL)
    if head.returncode != 0:
        git("fetch", "--quiet", "--depth=1", "origin", PIN)
        git("checkout", "--quiet", "--detach", PIN)
    if git("rev-parse", "HEAD").decode().strip() == PIN and not git("diff", "HEAD"):
        git("apply", "--check", str(PATCH))
        git("apply", str(PATCH))
    verify()
    print(f"Prepared {SOURCE} at {PIN}")


if __name__ == "__main__":
    prepare()
