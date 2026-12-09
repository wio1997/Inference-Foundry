"""Use the same paired lookup probe with scalar UVA addresses per row."""

from engram_lookup_rowloop import gather_rowloop
import probe_engram_lookup_tiled as probe


if __name__ == "__main__":
    probe.gather_tiled = gather_rowloop
    probe.main()
