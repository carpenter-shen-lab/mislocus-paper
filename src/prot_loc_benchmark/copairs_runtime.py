"""Independent per-call copairs null simulations."""
from tempfile import TemporaryDirectory
from copairs import map as copairs_map

def mean_average_precision(*args, **kwargs):
    with TemporaryDirectory(prefix='copairs-') as cache:
        return copairs_map.mean_average_precision(*args, cache_dir=cache, **kwargs)


from contextlib import contextmanager


@contextmanager
def bounded_thread_pool(workers: int):
    """Cap copairs' implicit thread use at `workers` during a call.

    - copairs.compute.parallel_map sizes its ThreadPool by os.cpu_count(); it writes results by item
      index, so the pool size changes scheduling only, not values.
    - copairs.matching opens throwaway duckdb.connect(':memory:') instances, which default to one
      thread per host CPU; the queries themselves run on the default connection.
    """
    from multiprocessing.pool import ThreadPool
    import duckdb
    from copairs import compute, matching
    pool, connect = compute.ThreadPool, matching.duckdb.connect

    def bounded_connect(database=':memory:', *args, config=None, **kwargs):
        return connect(database, *args, config={'threads': workers, **(config or {})}, **kwargs)

    compute.ThreadPool = lambda size, *args, **kwargs: ThreadPool(min(size, workers), *args, **kwargs)
    duckdb.connect = bounded_connect
    try:
        yield
    finally:
        compute.ThreadPool, duckdb.connect = pool, connect
