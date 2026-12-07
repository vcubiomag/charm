import pytest

from charm.pipeline.run import _stage_worker
from charm.segmentation import gems
from charm.subject import SubjectFiles
from charm.utils.parallel import BackgroundTasks, WorkerProcess


def _square(x):
    return x * x


def _fail(x):
    raise ValueError(x)


def test_results_come_back_in_order():
    assert BackgroundTasks(2, _square, [(i,) for i in range(5)]).wait() == [0, 1, 4, 9, 16]


def test_exceptions_reach_the_caller():
    with pytest.raises(ValueError):
        BackgroundTasks(2, _fail, [(1,)]).wait()


def _nothing():
    pass


def test_worker_process_returns_results_and_raises():
    with WorkerProcess(_nothing) as worker:
        assert worker.run(_square, 3) == 9
        with pytest.raises(ValueError):
            worker.run(_fail, 1)


def test_worker_process_submit_returns_a_future():
    with WorkerProcess(_nothing) as worker:
        future = worker.submit(_square, 4)
        assert worker.run(_square, 3) == 9
        assert future.result() == 16


def _number_of_threads():
    return gems.get_number_of_threads()


def test_stage_workers_get_the_thread_limit(tmp_path):
    sub_files = SubjectFiles(subpath=str(tmp_path))
    with _stage_worker(sub_files, 3, True) as worker:
        assert worker.run(_number_of_threads) == 3
